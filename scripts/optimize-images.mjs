#!/usr/bin/env node
/**
 * 为文章中的大尺寸图生成响应式 WebP 候选（480 / 720 / 1080 / 1440）。
 * 输出到 public/images/_responsive/，由 rehype-image-optimize 自动注入 srcset/sizes。
 * 仅处理实际被 Markdown 引用的本地图片；原图保留用于 src 回退与 PhotoSwipe 全尺寸查看。
 *
 * 用法：node scripts/optimize-images.mjs
 */
import { existsSync, mkdirSync, readdirSync, readFileSync, statSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import sharp from "sharp";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const PUBLIC = path.join(ROOT, "public");
const OUT_DIR = path.join(ROOT, "public/images/_responsive");
const WIDTHS = [480, 720, 1080, 1440];
const MIN_SOURCE_WIDTH = 1100;
const MIN_SOURCE_BYTES = 80 * 1024;

function walk(dir, exts) {
	const out = [];
	for (const entry of readdirSync(dir, { withFileTypes: true })) {
		const full = path.join(dir, entry.name);
		if (entry.isDirectory()) out.push(...walk(full, exts));
		else if (exts.some((ext) => entry.name.toLowerCase().endsWith(ext))) out.push(full);
	}
	return out;
}

const markdownFiles = walk(path.join(ROOT, "src/content"), [".md", ".mdx"]);
const refs = new Set();
for (const file of markdownFiles) {
	const text = readFileSync(file, "utf8");
	for (const match of text.matchAll(/(?:!\[[^\]]*\]\(|<img[^>]*\bsrc=["'])(\/images\/[^)\s"']+)/g)) {
		refs.add(match[1].split(/[?#]/)[0]);
	}
}

let totalBefore = 0;
let totalAfter = 0;
let generated = 0;
mkdirSync(OUT_DIR, { recursive: true });

for (const rawRef of [...refs].sort()) {
	let rel = rawRef;
	try {
		rel = decodeURIComponent(rawRef);
	} catch {
		// keep raw
	}
	if (!/\.(png|jpe?g|webp)$/i.test(rel)) continue;
	let abs = path.join(PUBLIC, rel.replace(/^\//, ""));
	if (/\.png$/i.test(rel)) {
		const webpRel = rel.replace(/^\/images\//, "/images/_webp/").replace(/\.png$/i, ".webp");
		const webpAbs = path.join(PUBLIC, webpRel.replace(/^\//, ""));
		if (existsSync(webpAbs)) {
			rel = webpRel;
			abs = webpAbs;
		}
	}
	if (!existsSync(abs)) {
		console.warn(`missing referenced image: ${rawRef}`);
		continue;
	}
	const size = statSync(abs).size;
	if (size < MIN_SOURCE_BYTES) continue;

	const meta = await sharp(abs).metadata();
	if (!meta.width || !meta.height || meta.width < MIN_SOURCE_WIDTH) continue;

	const key = rel.replace(/^\/images\//, "").replace(/\.[^./]+$/, "");
	const widths = WIDTHS.filter((w) => w <= meta.width * 0.92);
	const parts = [];
	let chosenBytes = size;
	for (const width of widths) {
		const outRel = `/images/_responsive/${key}-${width}.webp`;
		const outAbs = path.join(PUBLIC, outRel.replace(/^\//, ""));
		mkdirSync(path.dirname(outAbs), { recursive: true });
		await sharp(abs).resize({ width, withoutEnlargement: true }).webp({ quality: 82, effort: 5 }).toFile(outAbs);
		const bytes = statSync(outAbs).size;
		parts.push(`${width}w=${Math.round(bytes / 1024)}KB`);
		if (width === 1080 || (width === 720 && widths.length === 1)) chosenBytes = bytes;
		generated++;
	}
	totalBefore += size;
	totalAfter += chosenBytes;
	console.log(`${rel}: ${Math.round(size / 1024)}KB -> ${parts.join("  ")}`);
}

console.log(`\n${generated} variants generated; reference (1080w) ${Math.round(totalBefore / 1024)}KB -> ${Math.round(totalAfter / 1024)}KB`);
