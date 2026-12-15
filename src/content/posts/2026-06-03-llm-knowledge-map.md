---
title: 大模型学习路线：从文本生成到显存优化和微调
published: 2026-06-03
description: 整理 LLM 文本生成、显存优化与微调的入门路线，说明先读哪篇、每篇讲什么，以及需要哪些基础。
category: Guide
tags:
  - llm
  - guide
  - learning-path
  - navigation
draft: false
pin: true
---

<span id="0-这张图怎么用"></span>

<span id="0-阅读对象与使用方法"></span>

## 0. 适合谁看，怎么读

一段话写到「今天天气」，模型为什么会接着写「很好」？它每次能看到多少字？同一段话再问一遍，答案为什么会变？顺着这几个问题读下去，就能把分词、模型计算和生成连起来。

- 会写一点 Python，想自己跑出第一段文本，可以从下表的第 1 步读到第 3 步。
- 已经跑过模型，想知道显存花在哪儿，直接看第 6 步。准备微调就接着读第 7、8 步，排查推理时显存不足则看第 9 步。
- 想查某个概念，可以翻到后面的专题表，或去[全站主题目录](/topics/)找因果推断、分类指标等其他文章。

<span id="1-入门主线先把流程走通"></span>

## 1. 入门路线：文本生成、显存与微调

看下面这张动画时，盯住最上面新出来的那一小段文字。下一轮开始，它又出现在了输入里。

![Jay Alammar 的 GPT-2 原始动画：已有 token 经过 Decoder 层，输出下一个 token 并继续生成](/images/llm-series/sourced/jay-gpt2-generation.gif)

动画底部的编号代表 token。它们经过紫色的 Decoder 层，模型就能给下一个位置的候选 token 打分。从中选出一个，接回原文，再算下一步。我们看到的一整段回答，就是这样逐步写出来的。

图里的 GPT-2 最多能看 1024 个 token，靠学习到的位置向量区分先后。第 4 步会讲另一种做法，叫作旋转位置编码（RoPE）。

| 步骤 | 文章 | 这篇讲什么 |
| --- | --- | --- |
| 1 | [Tokenization：从文字到 token](/posts/2026-05-16-llm-tokenization-guide/) | 字符、子词与词表；BPE、WordPiece、Unigram 和 SentencePiece 的关系 |
| 2 | [Perplexity：语言模型怎样评分](/posts/2024-04-10-perplexity/) | 条件概率、交叉熵、PPL，以及比较模型时需要统一的评测条件 |
| 3 | [Transformer Decoder：从零生成文本](/posts/2024-04-13-text-generator-with-transformer-decoder/) | Q/K/V、causal mask、label shift、最小训练和生成代码 |
| 4 | [RoPE：旋转位置编码](/posts/2026-05-16-llm-rope-rotary-position-embedding/) | 位置怎样影响 Q/K 的内积，用矩阵和三角函数推导 |
| 5 | [Decoding：怎样选下一个 token](/posts/2026-05-16-llm-decoding-strategies/) | Greedy、Temperature、Top-K、Top-P 与 Beam Search |
| 6 | [显存基础：单位、精度与各类数据的占用](/posts/2026-06-12-llm-mem-opt-1-fundamentals/) | 哪些张量长期保留，哪些只在某个阶段存在 |
| 7 | [量化入门：scale、zero-point 与误差](/posts/2026-05-16-llm-quantization-guide/) | 降低存储位数带来的近似误差；后半 GPTQ/AWQ 为数学选读 |
| 8 | [SFT：数据与显存优化实战](/posts/2026-06-16-llm-mem-opt-5-sft/) | 用示范问答做 LoRA 微调，打包样本时隔离不同对话 |
| 9 | [推理显存：完整算例与 OOM 排查](/posts/2026-06-13-llm-mem-opt-2-inference/) | 权重、注意力结构、历史缓存与临时工作区；跟着算例核对容量 |

第一次读到 RoPE，先想清楚旋转角度和两个词之间的距离有什么关系。读到量化，拿一组小数试着编成整数，再还原回来看看差了多少。复数推导、GPTQ 和 AWQ 可以留到第二遍。

## 大模型显存子系列：从模型保存的数据到节省显存的方法

同一个模型，能装进显卡跑推理，换成训练却可能立刻报显存不足。训练要保存梯度和优化器状态，生成长文本又要给不断增长的 KV Cache 留空间。这五篇分别把这些开销算一遍，也可以从[显存系列目录](/topics/#llm-memory)按需选读。

| 篇次 | 文章 | 与前文的关系与阅读建议 |
| --- | --- | --- |
| 一 | [模型运行时要存什么](/posts/2026-06-12-llm-mem-opt-1-fundamentals/) | 认识权重、梯度、优化器状态、激活和缓存，学习怎样计算大小；也是入门路线第 6 步 |
| 二 | [ZeRO 如何分摊训练显存](/posts/2026-06-15-llm-mem-opt-4-zero/) | 先看训练时需要保存的状态，再讨论多卡分片与通信；多卡选读 |
| 三 | [微调时怎样节省显存](/posts/2026-06-16-llm-mem-opt-5-sft/) | 将训练中的显存问题应用到微调，选择 LoRA/QLoRA、激活检查点和梯度累积；对应入门路线第 8 步 |
| 四 | [从 Prefill、Decode 到 KV Cache](/posts/2026-06-13-llm-mem-opt-2-inference/) | 微调完成后进入推理，区分不再保存的训练状态与新增的历史 K/V，计算权重和 KV 占用；对应入门路线第 9 步 |
| 五 | [FlashAttention 为什么能省显存](/posts/2026-06-14-llm-mem-opt-3-flashattention/) | 进一步追踪注意力中间矩阵、分块与在线 softmax；深入选读 |

只有一张显卡，想试试 QLoRA，可以从第一篇跳到[量化专题](/posts/2026-05-16-llm-quantization-guide/)，了解权重怎么压到 4 bit，再接着读第三篇。准备把训练分到多张卡上时，再看 AdamW 和第二篇 ZeRO。

<span id="2-深入专题按问题选择"></span>

<span id="2-长上下文优化器与对齐专题"></span>

## 2. 想继续深入，可以按问题选专题

| 问题 | 对应文章 | 所需基础 |
| --- | --- | --- |
| RoPE 怎样扩展到更长文本？ | [长上下文：PI、NTK-aware 与 YaRN](/posts/2026-05-16-llm-long-context-yarn/) | RoPE 的频率和旋转 |
| AdamW 的权重衰减和 L2 是否一样？ | [AdamW：更新规则与状态](/posts/2024-04-20-weight-decay-and-l2-regularization/) | 梯度、L1/L2 基础 |
| 注意力中间矩阵为什么占显存，怎样避免完整保存？ | [FlashAttention：分块与在线 softmax](/posts/2026-06-14-llm-mem-opt-3-flashattention/) | 推理显存、Q/K/V 与 softmax |
| 多张卡怎样分担训练状态？ | [训练显存与 ZeRO](/posts/2026-06-15-llm-mem-opt-4-zero/) | 显存基础、Adam/AdamW |
| SFT 后怎样学习人类偏好？ | [LLM 对齐：RLHF、PPO 与 DPO](/posts/2025-12-05-a-series-on-llm-training-i/) | SFT、KL；PPO 部分再补通用 RL |

<span id="3-基础与应用需要时再进入"></span>

<span id="3-数学基础应用开发与部署"></span>

## 3. 补数学基础，或动手搭应用

| 文章 | 主要内容 |
| --- | --- |
| [KL 散度](/posts/2024-04-19-kullback-leibler-divergence/) | 比较分布；熵、交叉熵、支撑集和高斯 KL |
| [采样方法](/posts/2024-04-11-sampling-method/) | 逆变换与拒绝采样；LLM 候选分布的选择另见 Decoding |
| [L1/L2 正则化](/posts/2024-04-20-l1-and-l2-regularization/) | 统计、几何、先验和稀疏性；优化器差异另见 AdamW |
| [通用深度强化学习](/posts/2024-04-30-deep-reinforcement-learning/) | MDP、Policy Gradient、GAE、PPO 与 Q-learning；token 级对齐另见对齐专题 |
| [LLM 应用：Prompt、RAG、Tools 与 Agent](/posts/2024-04-24-lang-chain-series/) | 用 LangChain 搭应用；检索向量怎样用、怎样调用工具、哪些步骤交给 agent |
| [Hermes Agent：WSL 部署与排错](/posts/2026-05-15-hermes-agent-wsl-setup/) | 运行环境、终端、系统服务和网关；按消息从入口到模型的路径排错 |

想搭一个能查资料的问答助手，可以直接从 LangChain 篇开始。等它能在终端回答问题了，再看 Hermes 的部署案例，了解如何让手机发来的消息也能得到回复。

<span id="4-知识版图已经覆盖什么还缺什么"></span>

<span id="4-各领域的内容覆盖情况"></span>

## 4. 哪些内容已经讲过，哪些还没讲

如果只想知道某个问题能读到哪一步，可以从下面八个主题里找。比如同样是多卡训练，ZeRO 篇算了要传多少数据，至于换一套机器能跑多快，就得看硬件和实测结果了。

<span id="一数据表示-representation"></span>

### 一、文本怎样变成模型输入

分词篇讲了词表怎样从语料里训练出来，也介绍了 token ID、embedding 查表、特殊 token 和对话模板。

至于 embedding 本身怎样训练、EOS、SEP 和 MASK 分别放在哪儿，以及 ALiBi 和其他位置编码的区别，还没有专篇。

<span id="二模型架构-architecture"></span>

### 二、模型由哪些部分组成

Decoder 篇把 Q/K/V、因果掩码和 padding mask 放到同一段代码里，RoPE 篇继续推导位置如何影响注意力分数。MHA、GQA/MQA、FFN、LayerNorm 与残差连接都有简要介绍。

这里以一个小型 Decoder 为主。归一化和激活函数怎么选，Cross-Attention、MLA 和滑动窗口怎么实现，MoE 怎么分派 token、设置专家容量、平衡负载，以及该选稠密模型还是 MoE，这些还没细讲。

<span id="三推理-inference"></span>

### 三、模型怎样生成文本

解码篇讲怎么选下一个 token，推理篇算 KV Cache 的大小，也简要介绍分页缓存、前缀共享和分块预填充。FlashAttention 篇接着讲注意力分块、在线 softmax，以及反向传播时怎样重算权重。

还没写到的是完整 GPU 算子、重复惩罚、推测解码、预填充与解码分离、连续批处理、SplitFuse、分布式注意力，以及不同模型格式和推理后端的比较。

<span id="四训练原理-training-mechanics"></span>

### 四、怎样训练模型

训练相关的文章讲了数值精度、AdamW、SFT 的样本划分和损失计算，以及怎样减少激活占用。文中也简要介绍了混合精度、梯度累积、学习率和梯度裁剪。

如果想搭一套完整的训练流程，还缺损失缩放、FP8 训练、学习率调度、8-bit Adam、分布式采样，以及用性能分析工具检查数据吞吐和通信重叠的例子。

<span id="五分布式训练-distributed-training"></span>

### 五、多张 GPU 怎样一起训练

ZeRO 篇用同一组参数比较三个阶段的显存和通信量，顺带介绍 DDP、集合通信、卸载和 FSDP。

多种并行方式（TP、PP、EP、SP）怎么组合，通信拓扑怎样影响 NCCL 性能，多机训练怎么启动和容错，这些还没有单独讲。

<span id="六微调与对齐-fine-tuning-and-alignment"></span>

### 六、微调与对齐

微调篇讲 SFT 和 LoRA/QLoRA。对齐篇从偏好数据讲到奖励模型、KL 正则、token 级 PPO 和 DPO，也提到在线强化学习和工具兼容性。

Prefix Tuning、Prompt Tuning、GRPO 的完整推导与训练、ORPO、KTO、蒸馏和对齐评测还没有专篇。

<span id="七数学与评估基础-foundations"></span>

### 七、数学基础与模型评估

有单篇推导的主题包括 PPL、KL、采样、L1/L2 和强化学习。如果你做的是分类或排序，还可以看[概率校准](/posts/2024-04-10-probability-calibration/)和 [AUC、GAUC](/posts/2024-04-12-auc-gauc/)。

至于怎么设计评测集、排查数据污染、识别模型当裁判时的偏差，以及评估回答的事实性和安全性，还需要另外展开。

<span id="八工具与框架-ecosystem"></span>

### 八、工具、框架和部署

应用篇用问答任务串起检索、工具和 Agent，部署篇讲 WSL 上的服务管理。TRL、DeepSpeed、PEFT 的用法分散在各篇的代码示例里。

离生产部署还差几块内容，比如搭建模型服务平台、设计 RAG 检索对照实验，以及给 Agent 做权限审计、故障追踪和操作回滚。

<span id="按目标选择下一步"></span>

<span id="用小实验检查理解"></span>

## 读完就做一个小实验

拿[推理篇的 Llama-3-8B 算例](/posts/2026-06-13-llm-mem-opt-2-inference/#24-llama-3-8b-的-kv-容量算例)试试。单个请求用 BF16 存储 KV，把已缓存的 token 数从 4096 增加到 8192。每个 token 的 K 和 V 合计占 128 KiB，新增的 4096 个 token 就要多占 512 MiB。模型权重一字节也没变。你也可以把自己模型的层数、KV 头数和每个头的维度代进去，看看多留一段对话要花多少显存。

<details class="image-credits" data-pagefind-ignore>
<summary>配图来源与许可</summary>

1. Jay Alammar，[The Illustrated GPT-2](https://jalammar.github.io/illustrated-gpt2/)，[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)。

</details>
