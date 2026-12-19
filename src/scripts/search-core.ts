/**
 * 站内搜索的查询规整、候选校验与摘要生成。
 *
 * Pagefind 对中文按单字/词切分后默认做宽松匹配：整句「量子纠缠火星基地」仍会
 * 命中 21 篇（只因为出现了「量」「地」等单字），而给多词中文短语加引号会直接
 * 归零。这里采用两层策略：
 *   1. 先按空白 / 标点 / 常见疑问词把查询拆成若干关键 token，再交给 Pagefind
 *      取候选（保持召回，同时让多词查询按 AND 缩小候选集）；
 *   2. 用候选页的 fragment 全文做确定性的子串 / 二元组覆盖率校验，过滤假命中
 *      并重新排序，最后基于命中位置生成干净、带高亮的摘要。
 * 索引很小（数十页），校验只处理命中的候选，单次开销在毫秒级。
 */

export interface SearchHit {
	url: string;
	title: string;
	excerpt: string;
}

type SearchResult = {
	url: string;
	content?: string;
	meta?: {
		title?: string;
	};
};

type PagefindItem = {
	id?: string;
	data: () => Promise<SearchResult>;
};

type PagefindLike = {
	search: (term: string) => Promise<{
		results: PagefindItem[];
	}>;
};

type CachedPage = {
	url: string;
	title: string;
	text: string;
	lower: string;
};

const PAGE_CACHE = new Map<string, Promise<CachedPage>>();
const PAGE_CACHE_LIMIT = 96;
const BIGRAM_RATIO = 0.5;
const EXCERPT_RADIUS = 30;
const EXCERPT_LENGTH = 96;
const MAX_RESULTS = 30;

const CJK_CHAR = /[㐀-鿿぀-ヿ가-힯]/;
const ZERO_WIDTH = /[​-‍⁠﻿]/g;
const WHITESPACE = /\s+/g;
const TOKEN_SPLIT = /[\s,，。.;；:：!！?？、/\\|()[\]{}"'“”‘’<>《》【】]+/;
const CJK_INTERROGATIVE =
	/(?:为什么|为何|什么是|什么|怎么样|怎么|如何|哪些|哪个|请问|介绍一下|以及|或者|还是|关于|有关)/;
const EDGE_PARTICLES_LEAD = /^[的了和与及或]+/;
const EDGE_PARTICLES_TRAIL = /[的了和与及或]+$/;
const CJK_STOP = new Set([
	"的",
	"了",
	"和",
	"与",
	"及",
	"或",
	"在",
	"是",
	"有",
	"吗",
	"呢",
	"啊",
	"吧",
	"为什么",
	"为何",
	"什么",
	"怎么",
	"如何",
	"哪些",
	"哪个",
	"请问",
	"以及",
	"或者",
	"还是",
]);
const EN_STOP = new Set([
	"a",
	"an",
	"the",
	"and",
	"or",
	"of",
	"to",
	"in",
	"on",
	"for",
	"with",
	"is",
	"are",
	"was",
	"were",
	"be",
	"by",
	"as",
	"at",
	"it",
	"this",
	"that",
	"from",
	"how",
	"what",
	"why",
	"which",
	"does",
	"do",
	"can",
	"you",
	"me",
	"my",
	"i",
]);

/** 去除 Pagefind 分词插入的零宽分隔符并规整空白。 */
function cleanPageText(raw: string): string {
	return raw.replace(ZERO_WIDTH, "").replace(WHITESPACE, " ").trim();
}

function escapeRegExp(value: string): string {
	return value.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

function escapeHtml(value: string): string {
	return value
		.replace(/&/g, "&amp;")
		.replace(/</g, "&lt;")
		.replace(/>/g, "&gt;")
		.replace(/"/g, "&quot;")
		.replace(/'/g, "&#39;");
}

function stripEdges(token: string): string {
	return token
		.replace(EDGE_PARTICLES_LEAD, "")
		.replace(EDGE_PARTICLES_TRAIL, "");
}

/** 把用户输入拆成用于校验的关键 token（CJK 连续段 + 英文/数字词）。 */
export function tokenizeQuery(raw: string): string[] {
	const tokens: string[] = [];
	const parts = raw.toLowerCase().split(TOKEN_SPLIT).filter(Boolean);

	const pushToken = (token: string) => {
		if (!token || CJK_STOP.has(token) || EN_STOP.has(token)) return;
		if (!tokens.includes(token)) tokens.push(token);
	};

	for (const part of parts) {
		if (CJK_CHAR.test(part)) {
			for (const chunk of part.split(CJK_INTERROGATIVE)) {
				for (const match of chunk.matchAll(/[㐀-鿿぀-ヿ가-힯]+|[a-z0-9_+#]+/g)) {
					const piece = match[0];
					pushToken(CJK_CHAR.test(piece) ? stripEdges(piece) : piece);
				}
			}
		} else {
			for (const match of part.matchAll(/[a-z0-9_+#]+/g)) {
				pushToken(match[0]);
			}
		}
	}
	return tokens;
}

function buildGrams(token: string): string[] {
	if (!CJK_CHAR.test(token)) return [token];
	const chars = Array.from(token);
	if (chars.length <= 1) return [token];
	const grams: string[] = [];
	for (let i = 0; i < chars.length - 1; i++) {
		grams.push(chars[i] + chars[i + 1]);
	}
	return grams;
}

/** ASCII token 用词首边界匹配，避免 l2 / kv / sft 命中别的单词内部。 */
function hasAsciiToken(lowerText: string, token: string): boolean {
	const pattern = new RegExp(`(?:^|[^a-z0-9])${escapeRegExp(token)}`);
	return pattern.test(lowerText);
}

function hasGram(lowerText: string, gram: string): boolean {
	return CJK_CHAR.test(gram)
		? lowerText.includes(gram)
		: hasAsciiToken(lowerText, gram);
}

interface Score {
	coverage: number;
	exact: number;
	matchedGrams: string[];
}

function scoreText(lowerText: string, tokens: string[]): Score | null {
	let coverageSum = 0;
	let exactSum = 0;
	const matchedGrams: string[] = [];

	for (const token of tokens) {
		const grams = buildGrams(token);
		let matched = 0;
		for (const gram of grams) {
			if (hasGram(lowerText, gram)) {
				matched++;
				matchedGrams.push(gram);
			}
		}
		// 短词（2-3 字）必须完整出现；更长的中文串允许最多一半二元组缺失，
		// 既容纳「显存优化 → 显存 + 优化」，又拦住只沾一个字的假命中。
		const required =
			grams.length <= 2 ? grams.length : Math.ceil(grams.length * BIGRAM_RATIO);
		if (matched < required) return null;
		coverageSum += matched / grams.length;
		// ASCII 和单个二元组已在 hasGram 中做过完整匹配。
		if (grams.length === 1 || lowerText.includes(token)) exactSum++;
	}

	return {
		coverage: coverageSum / tokens.length,
		exact: exactSum / tokens.length,
		matchedGrams,
	};
}

function hasTextToken(lowerText: string, token: string): boolean {
	return CJK_CHAR.test(token)
		? lowerText.includes(token)
		: hasAsciiToken(lowerText, token);
}

// Pagefind 每次 data() 都会重算内置摘要和小节。站内使用自己的摘要，
// 只按 fragment ID 复用与查询无关的内容，排名与高亮仍逐次计算。
async function readPage(item: PagefindItem): Promise<CachedPage> {
	const data = await item.data();
	const text = cleanPageText(data.content || "");
	return {
		url: data.url,
		title: data.meta?.title || data.url,
		text,
		lower: text.toLowerCase(),
	};
}

function getCachedPage(item: PagefindItem): Promise<CachedPage> {
	const id = item.id;
	if (!id) return readPage(item);
	const cached = PAGE_CACHE.get(id);
	if (cached) return cached;

	// 连续查询共享尚在加载的片段，失败时只清理自身，允许下次重试。
	const page = readPage(item).catch((error) => {
		if (PAGE_CACHE.get(id) === page) PAGE_CACHE.delete(id);
		throw error;
	});
	if (PAGE_CACHE.size >= PAGE_CACHE_LIMIT) {
		const oldest = PAGE_CACHE.keys().next().value;
		if (oldest !== undefined) PAGE_CACHE.delete(oldest);
	}
	PAGE_CACHE.set(id, page);
	return page;
}

function isSentenceBoundary(text: string, index: number): boolean {
	const ch = text[index];
	if (
		ch === "。" ||
		ch === "！" ||
		ch === "？" ||
		ch === "!" ||
		ch === "?" ||
		ch === "；" ||
		ch === ";"
	) {
		return true;
	}
	if (ch === ".") {
		// 排除小数 / 版本号里的点
		const prev = text[index - 1] || "";
		const next = text[index + 1] || "";
		return !/\d/.test(prev) && !/\d/.test(next);
	}
	return false;
}

function findAnchor(
	lowerText: string,
	tokens: string[],
	matchedGrams: string[],
): number {
	const candidates: string[] = [];
	for (const token of tokens) {
		if (token.length >= 2 && hasTextToken(lowerText, token))
			candidates.push(token);
	}
	for (const gram of matchedGrams) {
		if (gram.length >= 2 && !candidates.includes(gram)) candidates.push(gram);
	}
	if (!candidates.length) {
		// 仅剩单字 token 时退回第一个命中的 token
		for (const token of tokens) candidates.push(token);
	}
	candidates.sort((a, b) => b.length - a.length);

	let bestPos = -1;
	let bestLen = -1;
	for (const candidate of candidates) {
		const pos = lowerText.indexOf(candidate);
		if (pos < 0) continue;
		if (
			candidate.length > bestLen ||
			(candidate.length === bestLen && pos < bestPos)
		) {
			bestLen = candidate.length;
			bestPos = pos;
		}
	}
	return bestPos;
}

function buildHighlightPattern(
	tokens: string[],
	matchedGrams: string[],
	lowerSnippet: string,
): RegExp | null {
	const terms = new Set<string>();
	for (const token of tokens) {
		if (token.length < 2) continue;
		if (lowerSnippet.includes(token)) terms.add(token);
		if (CJK_CHAR.test(token)) {
			// 只枚举较短一侧的子串，粘贴长文本时也最多枚举一个摘要。
			const [short, long] =
				token.length <= lowerSnippet.length
					? [token, lowerSnippet]
					: [lowerSnippet, token];
			for (let len = short.length; len >= 2; len--) {
				for (let start = 0; start + len <= short.length; start++) {
					const part = short.slice(start, start + len);
					if (part !== token && long.includes(part)) terms.add(part);
				}
			}
		}
	}
	for (const gram of matchedGrams) {
		if (gram.length >= 2) terms.add(gram);
	}
	const list = Array.from(terms).sort((a, b) => b.length - a.length);
	if (!list.length) return null;
	const sources = list.map((term) => escapeRegExp(escapeHtml(term)));
	return new RegExp(sources.join("|"), "gi");
}

function buildExcerpt(
	page: CachedPage,
	tokens: string[],
	matchedGrams: string[],
): string {
	const { text, lower } = page;
	if (!text) return "";

	const anchor = findAnchor(lower, tokens, matchedGrams);
	let start = anchor >= 0 ? Math.max(0, anchor - EXCERPT_RADIUS) : 0;

	// 起点尽量对齐到前一个句子边界，避免从半句 / 标点开头
	if (anchor >= 0) {
		for (let i = anchor - 1; i >= start; i--) {
			if (isSentenceBoundary(text, i)) {
				start = i + 1;
				break;
			}
		}
	}
	// 不把英文单词从中间切开
	let adjust = 0;
	while (
		adjust < 14 &&
		start + adjust > 0 &&
		start + adjust < text.length &&
		/[A-Za-z0-9]/.test(text[start + adjust - 1]) &&
		/[A-Za-z0-9]/.test(text[start + adjust])
	) {
		adjust++;
	}
	if (adjust < 14) start += adjust;

	let end = Math.min(text.length, start + EXCERPT_LENGTH);
	// 终点优先收束在句号 / 分号处
	for (let i = end - 1; i >= start + Math.floor(EXCERPT_LENGTH * 0.55); i--) {
		if (isSentenceBoundary(text, i)) {
			end = i + 1;
			break;
		}
	}
	if (end < text.length) {
		let cutBack = 0;
		while (
			cutBack < 16 &&
			end - cutBack > start &&
			/[A-Za-z0-9]/.test(text[end - cutBack - 1]) &&
			/[A-Za-z0-9]/.test(text[end - cutBack])
		) {
			cutBack++;
		}
		if (cutBack < 16) end -= cutBack;
	}

	let snippet = text.slice(start, end);
	snippet = snippet.replace(/^[\s,，。.;；:：、!?！？·…—–-]+/, "");
	snippet = snippet.replace(/[\s,，、]+$/, "");

	const html = escapeHtml(snippet);
	const pattern = buildHighlightPattern(
		tokens,
		matchedGrams,
		snippet.toLowerCase(),
	);
	const marked = pattern ? html.replace(pattern, "<mark>$&</mark>") : html;
	const prefix = start > 0 ? "…" : "";
	const suffix = end < text.length ? "…" : "";
	return `${prefix}${marked}${suffix}`;
}

/**
 * 运行一次带校验与摘要的站内搜索。
 * @param rawQuery 用户原始输入
 * @param pagefind 已加载完成的 Pagefind 模块
 */
export async function runVerifiedSearch(
	rawQuery: string,
	pagefind: PagefindLike,
	isCurrent: () => boolean = () => true,
): Promise<SearchHit[]> {
	const tokens = tokenizeQuery(rawQuery);
	if (!tokens.length) return [];

	// 多 token 用空格交给 Pagefind 做 AND 取候选；截断前 30 条避免长文全量解码
	const response = await pagefind.search(tokens.join(" "));
	if (!isCurrent()) return [];
	const items = await Promise.all(
		response.results.slice(0, MAX_RESULTS).map(getCachedPage),
	);
	if (!isCurrent()) return [];

	const scored: Array<{
		hit: SearchHit;
		score: number;
		rank: number;
	}> = [];

	items.forEach((page, rank) => {
		if (!page.lower) return;
		const score = scoreText(page.lower, tokens);
		if (!score) return;
		scored.push({
			hit: {
				url: page.url,
				title: page.title,
				excerpt: buildExcerpt(page, tokens, score.matchedGrams),
			},
			// 覆盖率为主，整词命中加权；同分时保持 Pagefind 原始相关度顺序
			score: score.coverage * 0.75 + score.exact * 0.25,
			rank,
		});
	});

	scored.sort((a, b) => b.score - a.score || a.rank - b.rank);
	return scored.map((entry) => entry.hit);
}
