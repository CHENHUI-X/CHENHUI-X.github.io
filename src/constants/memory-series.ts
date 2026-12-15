/** Editorial reading order, not a prerequisite chain or the beginner mainline. */
export const MEMORY_SERIES_ID = "llm-memory";
export const memorySeriesEntries = [
	{
		slug: "2026-06-12-llm-mem-opt-1-fundamentals",
		title: "大模型显存（一）：如何估算推理与训练的显存占用",
		purpose:
			"根据张量的形状和精度，估算权重、梯度、优化器状态、激活和缓存各占多少显存。",
	},
	{
		slug: "2026-06-15-llm-mem-opt-4-zero",
		title: "大模型显存（二）：ZeRO 如何通过状态分片降低单卡显存占用",
		purpose:
			"比较 ZeRO 三个阶段如何在多张 GPU 之间分配训练状态，以及每种方式能节省多少显存、需要传输多少数据。",
	},
	{
		slug: "2026-06-16-llm-mem-opt-5-sft",
		title: "大模型显存（三）：监督微调中的显存开销与优化方法",
		purpose:
			"结合监督微调的实际开销，分析 LoRA、QLoRA、激活检查点和梯度累积各能解决哪些显存问题。",
	},
	{
		slug: "2026-06-13-llm-mem-opt-2-inference",
		title: "大模型显存（四）：如何估算推理显存并排查显存不足",
		purpose:
			"分别估算预填充和解码阶段的显存需求，结合权重与 KV Cache 的大小排查显存不足的原因。",
	},
	{
		slug: "2026-06-14-llm-mem-opt-3-flashattention",
		title: "大模型显存（五）：FlashAttention 为什么能节省显存？",
		purpose:
			"通过分块计算和在线 softmax 的算例，说明如何避免在显存中保存完整的注意力矩阵。",
	},
] as const;

export type MemorySeriesEntry = (typeof memorySeriesEntries)[number];
export type MemorySeriesNavigation = {
	entry: MemorySeriesEntry;
	position: number;
	total: number;
	previous: MemorySeriesEntry | undefined;
	next: MemorySeriesEntry | undefined;
};

export function getMemorySeriesNavigation(
	slug: string,
): MemorySeriesNavigation | undefined {
	const index = memorySeriesEntries.findIndex((entry) => entry.slug === slug);
	if (index < 0) return undefined;
	return {
		entry: memorySeriesEntries[index],
		position: index + 1,
		total: memorySeriesEntries.length,
		previous: memorySeriesEntries[index - 1],
		next: memorySeriesEntries[index + 1],
	};
}
