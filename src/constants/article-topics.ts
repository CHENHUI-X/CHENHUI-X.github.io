/** Each published post has exactly one topic home; chronology remains in Archive. */
export type TopicArticle = { slug: string; title: string; purpose: string };
export type ArticleTopic = {
	id: string;
	title: string;
	description: string;
	articles: readonly TopicArticle[];
	series?: { title: string; labels: readonly string[] };
};
export const articleTopics: readonly ArticleTopic[] = [
	{
		id: "llm-start",
		title: "LLM 入门主线",
		description:
			"先了解分词、模型结构和解码，再学习显存估算、量化与微调。学习路线按这九篇文章的阅读顺序编排。",
		articles: [
			{
				slug: "2026-05-16-llm-tokenization-guide",
				title: "大语言模型如何分词？词表训练与文本编码",
				purpose: "介绍分词算法、词表训练，以及文本与 token ID 之间的转换。",
			},
			{
				slug: "2024-04-10-perplexity",
				title: "如何用困惑度（Perplexity）评估语言模型？",
				purpose: "解释困惑度的计算方法，以及比较不同模型时需要统一的评估条件。",
			},
			{
				slug: "2024-04-13-text-generator-with-transformer-decoder",
				title: "用 PyTorch 实现基于 Transformer Decoder 的字符级文本生成器",
				purpose:
					"从注意力计算开始，实现一个能够训练和生成文本的 Decoder 示例。",
			},
			{
				slug: "2026-05-16-llm-rope-rotary-position-embedding",
				title: "RoPE 如何将相对位置信息引入注意力计算？",
				purpose:
					"用二维旋转解释相对位置如何改变 query 和 key 的点积，再用 PyTorch 实现 RoPE。",
			},
			{
				slug: "2026-05-16-llm-decoding-strategies",
				title: "大模型如何选择下一个 token？贪心解码、采样与束搜索",
				purpose: "介绍温度采样、Top-K、Top-P 和束搜索如何选择下一个 token。",
			},
			{
				slug: "2026-05-16-llm-quantization-guide",
				title: "大模型权重量化：INT4 编码、GPTQ 误差补偿与 AWQ 通道缩放",
				purpose: "解释量化编码、量化误差和分组方式，进一步推导 GPTQ 与 AWQ。",
			},
		],
	},
	{
		id: "llm-memory",
		series: {
			title: "大模型显存",
			labels: ["显存估算", "ZeRO", "监督微调", "推理显存", "分块计算"],
		},
		title: "大模型 · 显存子系列",
		description:
			"从权重、梯度和缓存算起，看看训练和推理各需要多少显存。只做单卡微调，读完第一篇就可以跳到第三篇。",
		articles: [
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
		],
	},
	{
		id: "llm-deep",
		title: "LLM 进阶专题",
		description: "这三篇文章分别讨论上下文扩展、优化器和偏好对齐。",
		articles: [
			{
				slug: "2026-05-16-llm-long-context-yarn",
				title: "大模型如何扩展上下文窗口？位置插值、NTK-aware 与 YaRN",
				purpose: "比较 PI、NTK-aware 和 YaRN 的位置编码调整方法与适用条件。",
			},
			{
				slug: "2024-04-20-weight-decay-and-l2-regularization",
				title: "为什么 AdamW 的权重衰减与 L2 正则化效果不同？",
				purpose:
					"比较不同优化器中的 L2 正则化与权重衰减，解释 AdamW 的更新规则。",
			},
			{
				slug: "2025-12-05-a-series-on-llm-training-i",
				title:
					"大语言模型对齐入门：RLHF 中的奖励建模、PPO 与直接偏好优化（DPO）",
				purpose: "介绍奖励模型、PPO 和 DPO，解释语言模型如何从偏好数据中学习。",
			},
		],
	},
	{
		id: "applications",
		title: "LLM 应用与部署",
		description:
			"了解提示词、检索与工具调用的配合方式，并学习 Agent 部署和故障排查。",
		articles: [
			{
				slug: "2024-04-24-lang-chain-series",
				title: "用 LangChain 开发文档问答助手：提示词、检索与工具调用",
				purpose:
					"以文档问答为例，介绍提示模板、检索、工具调用和 Agent 执行流程。",
			},
			{
				slug: "2026-05-15-hermes-agent-wsl-setup",
				title: "在 WSL2 上部署 Hermes Agent：接入微信、配置浏览器和后台服务",
				purpose: "介绍 WSL 环境下的安装、消息网关、后台服务和故障定位。",
			},
		],
	},
	{
		id: "foundations",
		title: "数学与模型基础",
		description:
			"介绍概率分布、模型评估、正则化和强化学习中的基础概念与计算方法。",
		articles: [
			{
				slug: "2024-04-19-kullback-leibler-divergence",
				title: "KL 散度与交叉熵有什么关系？以高斯分布为例推导计算公式",
				purpose:
					"解释 KL 散度与熵、交叉熵的关系，并推导高斯分布之间的 KL 散度。",
			},
			{
				slug: "2024-04-11-sampling-method",
				title: "从概率分布中采样：逆变换、拒绝采样与后验采样",
				purpose:
					"推导逆变换采样和拒绝采样的原理，再用后验采样解决多臂老虎机问题。",
			},
			{
				slug: "2024-04-10-gama-beta-dirichlet",
				title: "从抛硬币到多分类：理解 Gamma、Beta 与 Dirichlet 分布",
				purpose: "介绍三种分布的定义、相互关系，以及如何用它们表示概率。",
			},
			{
				slug: "2024-04-20-l1-and-l2-regularization",
				title: "为什么 L1 正则化比 L2 更容易得到稀疏解？",
				purpose: "从优化目标、几何约束和概率先验解释 L1、L2 正则化。",
			},
			{
				slug: "2024-04-30-deep-reinforcement-learning",
				title: "深度强化学习中的策略梯度、价值估计与 PPO",
				purpose:
					"介绍智能体如何根据奖励学习动作，推导策略梯度、PPO 和 Q-learning。",
			},
			{
				slug: "2024-04-10-probability-calibration",
				title: "分类模型的概率校准：从校准曲线到 sigmoid 和保序回归",
				purpose: "解释概率校准的含义、常用方法，以及它与排序指标的区别。",
			},
			{
				slug: "2024-04-12-auc-gauc",
				title: "如何计算 AUC？为什么推荐系统还要看 GAUC？",
				purpose: "解释 ROC 曲线、AUC 的计算方法，以及 GAUC 如何按组汇总结果。",
			},
			{
				slug: "2024-04-11-gan-loss-derivation",
				title: "GAN 损失函数是怎么推导出来的？",
				purpose: "推导生成器与判别器的损失函数，解释它们各自优化什么。",
			},
		],
	},
	{
		id: "causal",
		series: { title: "因果推断", labels: ["辛普森悖论", "处理效应"] },
		title: "因果推断",
		description:
			"介绍潜在结果与处理效应，以及从观测数据推断因果关系所需的假设。",
		articles: [
			{
				slug: "2024-04-26-introduction-to-causal-inference-i",
				title: "因果推断（一）：从辛普森悖论到平均处理效应的调整公式",
				purpose: "从辛普森悖论出发，解释潜在结果和平均处理效应。",
			},
			{
				slug: "2025-02-05-introduction-to-causal-inference-ii",
				title: "因果推断（二）：ITE、ATE、ATT 与 CATE 的定义和计算",
				purpose:
					"区分不同人群的处理效应，介绍从观测数据识别这些效应所需的假设。",
			},
		],
	},
	{
		id: "guides",
		title: "学习路线与服务推荐",
		description: "查找学习顺序，或了解文中推荐的服务。",
		articles: [
			{
				slug: "2026-06-03-llm-knowledge-map",
				title: "大模型学习路线：从文本生成到显存优化和微调",
				purpose: "提供大模型学习路线，并列出各个专题及其阅读要求。",
			},
			{
				slug: "2026-05-06-recommendations",
				title: "XMRth 机场与 PackyAPI 大模型 API 中转服务推荐",
				purpose: "介绍 XMRth 机场和 PackyAPI 大模型 API 中转服务。",
			},
		],
	},
];

export function getArticleTopic(slug: string): ArticleTopic | undefined {
	return articleTopics.find((topic) =>
		topic.articles.some((article) => article.slug === slug),
	);
}
