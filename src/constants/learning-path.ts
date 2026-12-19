/** Learning order is independent of publication dates and legacy series numbers. */
export type LearningPathKind = "mainline" | "branch" | "foundation";

export type LearningPathEntry = {
	slug: string;
	title: string;
	shortTitle?: string;
	kind: LearningPathKind;
	prerequisites: readonly string[];
	/** Mainline article to return to after an optional entry. */
	returnSlug?: string;
};

export const KNOWLEDGE_MAP_SLUG = "2026-06-03-llm-knowledge-map";

export const learningPathEntries: readonly LearningPathEntry[] = [
	{
		slug: "2026-05-16-llm-tokenization-guide",
		title: "大语言模型如何分词？词表训练与文本编码",
		shortTitle: "分词",
		kind: "mainline",
		prerequisites: [],
	},
	{
		slug: "2024-04-10-perplexity",
		title: "如何用困惑度（Perplexity）评估语言模型？",
		shortTitle: "困惑度",
		kind: "mainline",
		prerequisites: ["2026-05-16-llm-tokenization-guide"],
	},
	{
		slug: "2024-04-19-kullback-leibler-divergence",
		title: "KL 散度与交叉熵有什么关系？以高斯分布为例推导计算公式",
		kind: "foundation",
		prerequisites: ["2024-04-10-perplexity"],
		returnSlug: "2024-04-10-perplexity",
	},
	{
		slug: "2024-04-13-text-generator-with-transformer-decoder",
		title: "用 PyTorch 实现基于 Transformer Decoder 的字符级文本生成器",
		shortTitle: "解码器",
		kind: "mainline",
		prerequisites: [
			"2026-05-16-llm-tokenization-guide",
			"2024-04-10-perplexity",
		],
	},
	{
		slug: "2026-05-16-llm-rope-rotary-position-embedding",
		title: "RoPE 如何将相对位置信息引入注意力计算？",
		shortTitle: "RoPE",
		kind: "mainline",
		prerequisites: ["2024-04-13-text-generator-with-transformer-decoder"],
	},
	{
		slug: "2026-05-16-llm-decoding-strategies",
		title: "大模型如何选择下一个 token？贪心解码、采样与束搜索",
		shortTitle: "采样",
		kind: "mainline",
		prerequisites: ["2024-04-13-text-generator-with-transformer-decoder"],
	},
	{
		slug: "2026-06-12-llm-mem-opt-1-fundamentals",
		title: "大模型显存（一）：如何估算推理与训练的显存占用",
		shortTitle: "显存",
		kind: "mainline",
		prerequisites: ["2024-04-13-text-generator-with-transformer-decoder"],
	},
	{
		slug: "2026-05-16-llm-quantization-guide",
		title: "大模型权重量化：INT4 编码、GPTQ 误差补偿与 AWQ 通道缩放",
		shortTitle: "量化",
		kind: "mainline",
		prerequisites: ["2026-06-12-llm-mem-opt-1-fundamentals"],
	},
	{
		slug: "2024-04-20-weight-decay-and-l2-regularization",
		title: "为什么 AdamW 的权重衰减与 L2 正则化效果不同？",
		kind: "branch",
		prerequisites: ["2024-04-20-l1-and-l2-regularization"],
		returnSlug: "2026-06-16-llm-mem-opt-5-sft",
	},
	{
		slug: "2026-06-15-llm-mem-opt-4-zero",
		title: "大模型显存（二）：ZeRO 如何通过状态分片降低单卡显存占用",
		kind: "branch",
		prerequisites: [
			"2026-06-12-llm-mem-opt-1-fundamentals",
			"2024-04-20-weight-decay-and-l2-regularization",
		],
		returnSlug: "2026-06-16-llm-mem-opt-5-sft",
	},
	{
		slug: "2026-06-16-llm-mem-opt-5-sft",
		title: "大模型显存（三）：监督微调中的显存开销与优化方法",
		shortTitle: "微调",
		kind: "mainline",
		prerequisites: [
			"2024-04-13-text-generator-with-transformer-decoder",
			"2026-05-16-llm-quantization-guide",
			"2026-06-12-llm-mem-opt-1-fundamentals",
		],
	},
	{
		slug: "2026-06-13-llm-mem-opt-2-inference",
		title: "大模型显存（四）：如何估算推理显存并排查显存不足",
		shortTitle: "推理",
		kind: "mainline",
		prerequisites: [
			"2026-06-16-llm-mem-opt-5-sft",
			"2026-06-12-llm-mem-opt-1-fundamentals",
			"2026-05-16-llm-rope-rotary-position-embedding",
		],
	},
	{
		slug: "2026-06-14-llm-mem-opt-3-flashattention",
		title: "大模型显存（五）：FlashAttention 为什么能节省显存？",
		kind: "branch",
		prerequisites: ["2026-06-13-llm-mem-opt-2-inference"],
		returnSlug: "2026-06-13-llm-mem-opt-2-inference",
	},
	{
		slug: "2026-05-16-llm-long-context-yarn",
		title: "大模型如何扩展上下文窗口？位置插值、NTK-aware 与 YaRN",
		kind: "branch",
		prerequisites: ["2026-05-16-llm-rope-rotary-position-embedding"],
		returnSlug: "2026-05-16-llm-rope-rotary-position-embedding",
	},
	{
		slug: "2025-12-05-a-series-on-llm-training-i",
		title: "大语言模型对齐入门：RLHF 中的奖励建模、PPO 与直接偏好优化（DPO）",
		kind: "branch",
		prerequisites: [
			"2026-06-16-llm-mem-opt-5-sft",
			"2024-04-19-kullback-leibler-divergence",
			"2024-04-30-deep-reinforcement-learning",
		],
		returnSlug: "2026-06-16-llm-mem-opt-5-sft",
	},
	{
		slug: "2024-04-30-deep-reinforcement-learning",
		title: "深度强化学习中的策略梯度、价值估计与 PPO",
		kind: "foundation",
		prerequisites: ["2024-04-19-kullback-leibler-divergence"],
		returnSlug: "2026-06-16-llm-mem-opt-5-sft",
	},
	{
		slug: "2024-04-11-sampling-method",
		title: "从概率分布中采样：逆变换、拒绝采样与后验采样",
		kind: "foundation",
		prerequisites: [],
		returnSlug: "2026-05-16-llm-decoding-strategies",
	},
	{
		slug: "2024-04-20-l1-and-l2-regularization",
		title: "为什么 L1 正则化比 L2 更容易得到稀疏解？",
		kind: "foundation",
		prerequisites: [],
		returnSlug: "2024-04-20-weight-decay-and-l2-regularization",
	},
];

export const learningMainline: readonly LearningPathEntry[] =
	learningPathEntries.filter((entry) => entry.kind === "mainline");

export type LearningPathNavigation = {
	entry: LearningPathEntry | undefined;
	isKnowledgeMap: boolean;
	/** One-based on the mainline; zero for the map and optional entries. */
	position: number;
	total: number;
	previous: LearningPathEntry | undefined;
	next: LearningPathEntry | undefined;
	returnTo: LearningPathEntry | undefined;
	prerequisites: readonly LearningPathEntry[];
	optional: readonly LearningPathEntry[];
};

export function getLearningPathEntry(
	slug: string,
): LearningPathEntry | undefined {
	return learningPathEntries.find((entry) => entry.slug === slug);
}

export function getLearningPathNavigation(
	slug: string,
): LearningPathNavigation | undefined {
	const isKnowledgeMap = slug === KNOWLEDGE_MAP_SLUG;
	const entry = getLearningPathEntry(slug);
	if (!entry && !isKnowledgeMap) return undefined;

	const index = learningMainline.findIndex((item) => item.slug === slug);
	const prerequisites = (entry?.prerequisites ?? [])
		.map(getLearningPathEntry)
		.filter((item): item is LearningPathEntry => item !== undefined);

	return {
		entry,
		isKnowledgeMap,
		position: index + 1,
		total: learningMainline.length,
		previous: index > 0 ? learningMainline[index - 1] : undefined,
		next: isKnowledgeMap
			? learningMainline[0]
			: index >= 0
				? learningMainline[index + 1]
				: undefined,
		returnTo: entry?.returnSlug
			? getLearningPathEntry(entry.returnSlug)
			: undefined,
		prerequisites,
		optional: learningPathEntries.filter(
			(item) => item.returnSlug === slug && item.kind !== "mainline",
		),
	};
}
