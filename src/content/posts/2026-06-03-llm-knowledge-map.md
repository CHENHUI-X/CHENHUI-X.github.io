---
title: 大模型学习路线：从文本生成到显存优化和微调
published: 2026-06-03
description: 从训练一个能续写文本的小模型开始，逐步学习分词、注意力、解码、显存估算和监督微调。每个专题都列出了阅读顺序和需要的基础知识。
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

<span id="0-适合谁看怎么读"></span>

## 0. 根据自己的目标选择阅读顺序

给语言模型输入「今天天气」，它可能接着写「很好」，也可能写「有点冷」。模型是怎么读懂这几个字、选出后面的词的？为什么输入相同的文字，两次生成的结果却可能不同？我把相关的文章按解决这些问题的顺序排在了一起，方便大家边读边写代码。

- **想动手写一个文本生成器**，可以从第 1 步开始，只需具备基本的 Python 知识。读到第 3 步，你就能训练一个小模型，让它根据提示续写文本。
- **已经跑过模型，想解决显存不足的问题**，可以从第 6 步了解哪些数据占用显存。准备微调模型，接着读第 7、8 步。生成长文本时显存不足，则重点看第 9 步。
- **想弄懂某个具体概念**，可以按后面的专题表查找。因果推断、分类指标等文章也收录在[全站主题目录](/topics/)中。

<span id="1-入门主线先把流程走通"></span>

## 1. 入门路线：文本生成、显存与微调

下面的动画展示了 GPT-2 生成文本的过程。留意每轮出现在顶部的新词，下一轮开始时，它就成了输入的一部分。

![GPT-2 根据已有的 token 预测下一个 token，并把它追加到输入序列中，继续生成文本。](/images/llm-series/sourced/jay-gpt2-generation.gif)

动画底部的数字是各个 token 在词表中的编号。模型根据编号查出对应的词向量，结合位置信息，经过多层 Decoder 计算后，为词表中每个可能接在后面的 token 打分。解码程序根据这些分数选出一个 token，追加到原序列中，再用更新后的序列预测下一个 token。重复这个过程，模型就能逐步生成一段完整的回答。

图中的 GPT-2 最多能处理 1024 个 token，它通过训练得到的位置向量区分各个 token 的先后顺序。读到第 4 步时，可以对照另一种常见做法，看看旋转位置编码（RoPE）如何把相对位置引入注意力计算。

| 步骤 | 文章 | 这篇讲什么 |
| --- | --- | --- |
| 1 | [Tokenization：从文字到 token](/posts/2026-05-16-llm-tokenization-guide/) | 比较 BPE、WordPiece 和 Unigram，了解分词器如何训练词表、编码文本，以及 SentencePiece 的作用。 |
| 2 | [Perplexity：语言模型怎样评分](/posts/2024-04-10-perplexity/) | 根据模型给真实 token 分配的概率计算困惑度，了解比较不同模型时需要统一哪些评测条件。 |
| 3 | [Transformer Decoder：从零生成文本](/posts/2024-04-13-text-generator-with-transformer-decoder/) | 用 PyTorch 实现因果注意力，将预测结果与下一个字符对齐，训练模型并生成文本。 |
| 4 | [RoPE：旋转位置编码](/posts/2026-05-16-llm-rope-rotary-position-embedding/) | 通过矩阵运算和三角函数，推导两个位置的距离如何影响 query 和 key 的点积。 |
| 5 | [Decoding：怎样选下一个 token](/posts/2026-05-16-llm-decoding-strategies/) | 用具体算例比较贪心解码、温度采样、Top-K、Top-P 和束搜索。 |
| 6 | [显存基础：单位、精度与各类数据的占用](/posts/2026-06-12-llm-mem-opt-1-fundamentals/) | 根据张量的形状、精度和保留时间，估算训练与推理各阶段的显存占用。 |
| 7 | [量化入门：scale、zero-point 与误差](/posts/2026-05-16-llm-quantization-guide/) | 用缩放因子和零点将浮点数映射为整数，计算还原后的误差。后半篇介绍 GPTQ 和 AWQ。 |
| 8 | [SFT：数据与显存优化实战](/posts/2026-06-16-llm-mem-opt-5-sft/) | 用示范问答进行 LoRA 微调，了解打包多条样本时如何避免不同对话互相影响。 |
| 9 | [推理显存：完整算例与 OOM 排查](/posts/2026-06-13-llm-mem-opt-2-inference/) | 结合算例估算权重、KV Cache 和临时工作区的显存占用，排查显存不足的原因。 |

第一次读 RoPE 时，可以先用二维向量理解旋转角度与两个 token 之间距离的关系。读到量化时，试着把一组小数编码成整数，再还原为浮点数，比较每个数的误差。等这两个例子算明白了，再回头看复数形式的推导和 GPTQ、AWQ 的优化方法。

<span id="大模型显存子系列从模型保存的数据到节省显存的方法"></span>

## 显存系列的五篇文章应该怎么读？

同一个模型在一张显卡上能正常推理，一开始训练却可能报显存不足。原因之一是训练还要保存梯度、优化器状态和反向传播需要的中间结果。推理时虽然省去了这些开销，但随着对话变长，KV Cache 又会占用越来越多的显存。[显存系列](/topics/#llm-memory)分别计算了这些开销，并介绍了相应的优化方法。

| 篇次 | 文章 | 阅读建议 |
| --- | --- | --- |
| 一 | [模型运行时要存什么](/posts/2026-06-12-llm-mem-opt-1-fundamentals/) | 对应第 6 步，先学会计算权重、梯度、优化器状态、激活和缓存各占多少显存。 |
| 二 | [ZeRO 如何分摊训练显存](/posts/2026-06-15-llm-mem-opt-4-zero/) | 准备做多卡训练时，比较三种分片方式能节省多少显存、需要传输多少数据。 |
| 三 | [微调时怎样节省显存](/posts/2026-06-16-llm-mem-opt-5-sft/) | 对应第 8 步，根据显存主要消耗在哪个环节，选择 LoRA、QLoRA、激活检查点或梯度累积。 |
| 四 | [从 Prefill、Decode 到 KV Cache](/posts/2026-06-13-llm-mem-opt-2-inference/) | 对应第 9 步，分别估算处理输入和逐步生成文本时的显存需求。 |
| 五 | [FlashAttention 为什么能省显存](/posts/2026-06-14-llm-mem-opt-3-flashattention/) | 想深入了解注意力计算，可以继续看分块计算和在线 softmax 如何减少中间结果的存储。 |

如果你只有一张显卡，打算用 QLoRA 微调模型，读完第一篇后可以先看[量化专题](/posts/2026-05-16-llm-quantization-guide/)，了解如何用 4 bit 存储权重，再读第三篇。准备做多卡训练时，建议先了解 AdamW 需要维护哪些状态，再读第二篇，看看 ZeRO 如何将这些状态分配到不同的显卡上。

<span id="2-深入专题按问题选择"></span>

<span id="2-长上下文优化器与对齐专题"></span>

<span id="2-想继续深入可以按问题选专题"></span>

## 2. 长上下文、训练优化与偏好对齐专题

| 问题 | 对应文章 | 所需基础 |
| --- | --- | --- |
| 使用 RoPE 的模型如何扩展上下文窗口？ | [长上下文：PI、NTK-aware 与 YaRN](/posts/2026-05-16-llm-long-context-yarn/) | RoPE 的频率和旋转 |
| 为什么在 Adam 中加入 L2 正则项与使用 AdamW 的效果不同？ | [AdamW：更新规则与状态](/posts/2024-04-20-weight-decay-and-l2-regularization/) | 梯度、L1/L2 基础 |
| FlashAttention 如何避免在显存中保存完整的注意力矩阵？ | [FlashAttention：分块与在线 softmax](/posts/2026-06-14-llm-mem-opt-3-flashattention/) | 推理显存、Q/K/V 与 softmax |
| 多张卡怎样分担训练状态？ | [训练显存与 ZeRO](/posts/2026-06-15-llm-mem-opt-4-zero/) | 显存基础、Adam/AdamW |
| 经过监督微调的模型如何继续学习人类偏好？ | [LLM 对齐：RLHF、PPO 与 DPO](/posts/2025-12-05-a-series-on-llm-training-i/) | 监督微调与 KL 散度。阅读 PPO 部分还需要了解强化学习 |

<span id="3-基础与应用需要时再进入"></span>

<span id="3-数学基础应用开发与部署"></span>

<span id="3-补数学基础或动手搭应用"></span>

## 3. 数学基础与应用开发

| 文章 | 主要内容 |
| --- | --- |
| [KL 散度](/posts/2024-04-19-kullback-leibler-divergence/) | 结合交叉熵理解预测分布与真实分布之间的差异，并推导高斯分布的 KL 散度。 |
| [采样方法](/posts/2024-04-11-sampling-method/) | 解释逆变换采样和拒绝采样如何从目标分布生成样本。语言模型如何选择候选词，见解码篇。 |
| [L1/L2 正则化](/posts/2024-04-20-l1-and-l2-regularization/) | 从几何约束和概率先验解释为什么 L1 正则化更容易得到稀疏解。 |
| [通用深度强化学习](/posts/2024-04-30-deep-reinforcement-learning/) | 用马尔可夫决策过程描述智能体的行动，推导策略梯度、GAE、PPO 和 Q-learning。 |
| [LLM 应用：Prompt、RAG、Tools 与 Agent](/posts/2024-04-24-lang-chain-series/) | 用 LangChain 搭建问答助手，让模型根据问题检索文档或调用工具。 |
| [Hermes Agent：WSL 部署与排错](/posts/2026-05-15-hermes-agent-wsl-setup/) | 在 WSL 中配置后台服务和消息网关，沿着微信消息的传递过程定位故障。 |

如果你想搭建一个能查阅资料的问答助手，可以从 LangChain 篇开始，了解如何让模型引用检索到的文档。Hermes 篇则介绍了另一个实际问题，即怎样让后台运行的 Agent 接收微信消息，并把处理结果发回手机。

<span id="4-知识版图已经覆盖什么还缺什么"></span>

<span id="4-各领域的内容覆盖情况"></span>

<span id="4-哪些内容已经讲过哪些还没讲"></span>

## 4. 各个专题讲到了哪一步？

同样是学习多卡训练，估算 ZeRO 的通信量和判断一套机器每秒能训练多少个 token，需要的知识并不相同。前者可以根据参数量和分片方式推算，后者还要结合硬件与实测结果。下面按八个主题列出已有文章讲到的内容，以及需要另行查阅的部分。

<span id="一数据表示-representation"></span>

### 一、文本怎样变成模型输入

分词篇从一段原始文本出发，解释如何用语料训练词表、把文本转换为 token ID，再从嵌入矩阵中查出对应的向量。文中还用对话模板展示了特殊 token 的作用。

如果想进一步了解嵌入矩阵的训练方式、EOS、SEP 和 MASK 各自的使用场景，或比较 ALiBi 与其他位置编码方法，目前还需要参考其他资料。

<span id="二模型架构-architecture"></span>

### 二、模型由哪些部分组成

Decoder 篇用一段 PyTorch 代码展示了 Q、K、V 如何参与计算，以及因果掩码和填充掩码分别屏蔽哪些位置。RoPE 篇接着推导位置如何影响注意力分数。有关 MHA、GQA、MQA、前馈网络、层归一化和残差连接，相关章节也介绍了它们在模型中的作用。

这个小型 Decoder 主要用来说明基本结构。更复杂的架构设计还涉及归一化与激活函数的选择，Cross-Attention、MLA 和滑动窗口的实现，以及稠密模型与 MoE 的取舍。MoE 中的专家路由、容量设置与负载均衡也值得单独讨论。

<span id="三推理-inference"></span>

### 三、模型怎样生成文本

想知道模型为什么选中了某个词，可以读解码篇。想知道生成过程为什么会占用越来越多的显存，可以读推理篇，其中还介绍了分页缓存、前缀共享和分块预填充。FlashAttention 篇进一步解释了如何分块计算注意力、在线更新 softmax 结果，以及怎样在反向传播时重算权重。

从这些原理到完整的推理服务，还涉及 GPU 算子实现、重复惩罚、推测解码、预填充与解码分离、连续批处理、SplitFuse 和分布式注意力。不同模型格式与推理后端的性能比较也不在现有算例的范围内。

<span id="四训练原理-training-mechanics"></span>

### 四、怎样训练模型

训练相关的文章讲了数值精度、AdamW、SFT 的样本划分和损失计算，以及怎样减少激活占用。文中也简要介绍了混合精度、梯度累积、学习率和梯度裁剪。

如果想搭一套完整的训练流程，还缺损失缩放、FP8 训练、学习率调度、8-bit Adam、分布式采样，以及用性能分析工具检查数据吞吐和通信重叠的例子。

<span id="五分布式训练-distributed-training"></span>

### 五、多张 GPU 怎样一起训练

ZeRO 篇用同一个模型比较三个阶段的单卡显存占用和通信量，解释参数、梯度和优化器状态如何分片。为了说明分片前后的差别，文中也介绍了 DDP、集合通信、卸载和 FSDP。

如果要将训练扩展到多台机器，还需考虑如何组合张量并行（TP）、流水线并行（PP）、专家并行（EP）与序列并行（SP），以及通信拓扑对 NCCL 性能的影响。多机启动和故障恢复则需要结合具体环境来讨论。

<span id="六微调与对齐-fine-tuning-and-alignment"></span>

### 六、微调与对齐

微调篇介绍了怎样用示范问答做监督微调，以及 LoRA 和 QLoRA 分别节省了哪些显存。对齐篇接着讨论如何让模型从人们对两条候选回答的偏好中学习，涵盖奖励模型、KL 正则、逐 token 计算的 PPO 和 DPO，也提到了在线强化学习和工具兼容性。

Prefix Tuning、Prompt Tuning、GRPO 的完整推导与训练、ORPO、KTO、蒸馏和对齐评测还没有专篇。

<span id="七数学与评估基础-foundations"></span>

### 七、数学基础与模型评估

困惑度、KL 散度、采样、L1 与 L2 正则化和强化学习都有单独的推导。对于分类和排序任务，[概率校准](/posts/2024-04-10-probability-calibration/)关注预测概率与实际发生频率是否吻合，而 [AUC、GAUC](/posts/2024-04-12-auc-gauc/)关注正负样本的相对排序。

至于怎么设计评测集、排查数据污染、识别模型当裁判时的偏差，以及评估回答的事实性和安全性，还需要另外展开。

<span id="八工具与框架-ecosystem"></span>

### 八、工具、框架和部署

LangChain 篇用文档问答案例展示了检索、工具调用和 Agent 如何配合。Hermes 篇介绍如何在 WSL 中运行和管理后台服务。需要查询 TRL、DeepSpeed 或 PEFT 的具体用法时，可以直接参考微调和多卡训练文章里的代码。

把这些示例用于生产环境，还需要解决模型服务平台的搭建、RAG 检索效果的对照评测，以及 Agent 的权限审计、故障追踪与操作回滚等问题。

<span id="按目标选择下一步"></span>

<span id="用小实验检查理解"></span>

<span id="读完就做一个小实验"></span>

## 练习：对话长度翻倍，显存占用也会翻倍吗？

沿用[推理篇的 Llama-3-8B 算例](/posts/2026-06-13-llm-mem-opt-2-inference/#24-llama-3-8b-的-kv-容量算例)，假设只有一个请求，KV Cache 采用 BF16 存储。每个 token 在所有层的 K 和 V 合计占用 128 KiB。缓存长度从 4096 增加到 8192 个 token 时，新增的 4096 个 token 需要 $4096\times128\ \text{KiB}=512\ \text{MiB}$ 的显存。

这时 KV Cache 的数据量翻了一倍，模型权重占用的显存却没有变化。要估算自己的模型多保留一轮对话需要多少显存，可以把模型的层数、KV 头数和每个头的维度代入同一个公式，再乘以这一轮新增的 token 数。

<details class="image-credits" data-pagefind-ignore>
<summary>配图来源与许可</summary>

1. Jay Alammar，[The Illustrated GPT-2](https://jalammar.github.io/illustrated-gpt2/)，[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)。

</details>
