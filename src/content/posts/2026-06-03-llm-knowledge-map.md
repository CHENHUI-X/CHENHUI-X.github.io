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

给语言模型输入「今天天气」，它可能接着写「很好」，也可能写「有点冷」。模型是怎么把这四个字变成一组候选词的？为什么输入相同，生成的结果却可能不同？

如果你想自己写一个能续写文本的小模型，有一点 Python 基础就可以开始。先读第 1 至 3 步，把文字变成模型输入，训练模型，再让它生成文本。随后读第 4、5 步，分别看模型如何区分词序、如何选择下一个 token。

如果你已经在跑模型，可以直接从遇到的问题入手。

- **想用自己的数据微调模型**，从第 6 步开始估算显存，再读量化和监督微调两篇。
- **生成长文本时显存不足**，直接看第 9 步，先算已缓存的对话占了多少显存。
- **想用现成模型搭建问答助手**，可以跳到第 3 节的 LangChain 和 Hermes 实例。

因果推断、分类指标等文章另见[全站主题目录](/topics/)。

<span id="1-入门主线先把流程走通"></span>

## 1. 入门路线：文本生成、显存与微调

下面的动画展示了 GPT-2 生成文本的过程。留意每轮出现在顶部的新词，下一轮开始时，它就成了输入的一部分。

![GPT-2 根据已有的 token 预测下一个 token，并把它追加到输入序列中，继续生成文本。](/images/llm-series/sourced/jay-gpt2-generation.gif)

动画底部的数字是 token 在词表中的编号。模型先根据编号查出向量，加入位置信息，再通过多层 Decoder 为下一个位置的每个候选 token 打分。

接下来轮到解码程序选择一个 token。假设分词器把「很」和「有」各编码为一个 token，模型给「很」的分数最高，给「有」的分数稍低。每次都选最高分，下一步的输入就是「今天天气很」。如果按概率采样，也可能选中「有」，这时模型将根据「今天天气有」继续预测。只要有一步选择不同，后面的输入就变了。

图中的 GPT-2 最多能处理 1024 个 token，靠训练得到的位置向量区分先后。第 4 步会介绍另一种常用的方法，旋转位置编码（RoPE）。

| 步骤 | 文章 | 这篇讲什么 |
| --- | --- | --- |
| 1 | [Tokenization：从文字到 token](/posts/2026-05-16-llm-tokenization-guide/) | 同一个单词前加一个空格，分词结果为什么会变？ |
| 2 | [Perplexity：语言模型怎样评分](/posts/2024-04-10-perplexity/) | 模型给真实答案的概率越高，困惑度怎样变化？ |
| 3 | [Transformer Decoder：从零生成文本](/posts/2024-04-13-text-generator-with-transformer-decoder/) | 训练一个字符级生成器时，输入和预测目标如何对齐？ |
| 4 | [RoPE：旋转位置编码](/posts/2026-05-16-llm-rope-rotary-position-embedding/) | 模型怎样利用旋转角表示两个 token 的相对距离？ |
| 5 | [Decoding：怎样选下一个 token](/posts/2026-05-16-llm-decoding-strategies/) | 贪心解码、采样和束搜索各自会选出什么结果？ |
| 6 | [显存基础：单位、精度与各类数据的占用](/posts/2026-06-12-llm-mem-opt-1-fundamentals/) | 参数量相同的模型，训练为什么比推理更占显存？ |
| 7 | [量化入门：scale、zero-point 与误差](/posts/2026-05-16-llm-quantization-guide/) | 把浮点权重压缩到 4 bit，误差从哪里来？ |
| 8 | [SFT：数据与显存优化实战](/posts/2026-06-16-llm-mem-opt-5-sft/) | 怎样用自己的问答数据做 LoRA 微调并验证训练目标？ |
| 9 | [推理显存：完整算例与 OOM 排查](/posts/2026-06-13-llm-mem-opt-2-inference/) | 模型已经加载成功，为什么生成长文本时还会耗尽显存？ |

第一次读到 RoPE 时，可以先画出两个二维向量，观察它们转过的角度与位置间隔有什么关系。读到量化时，试着把一组小数编码成整数，再还原为浮点数，看看哪些值的误差最大。有了这两个直观印象，再读复数推导、GPTQ 和 AWQ 会容易一些。

<span id="大模型显存子系列从模型保存的数据到节省显存的方法"></span>

## 显存系列的五篇文章应该怎么读？

同一个模型，推理时放得进显卡，开始训练后却可能立刻耗尽显存。原因是训练还要保存梯度、优化器状态和反向传播需要的激活。反过来，推理时虽然省去了这些开销，但生成的文本越长，KV Cache 占用的显存也越多。

下面按遇到问题的阶段列出[显存系列](/topics/#llm-memory)的五篇文章。其中第一、三、四篇也是上面九步路线的一部分。

| 篇次 | 文章 | 这篇能帮你解决什么问题？ |
| --- | --- | --- |
| 一 | [模型运行时要存什么](/posts/2026-06-12-llm-mem-opt-1-fundamentals/) | 权重、梯度、激活和缓存各占多少显存？ |
| 二 | [ZeRO 如何分摊训练显存](/posts/2026-06-15-llm-mem-opt-4-zero/) | 用多张卡分摊训练状态，能节省多少显存，需要多少通信？ |
| 三 | [微调时怎样节省显存](/posts/2026-06-16-llm-mem-opt-5-sft/) | 微调时应该减少可训练参数，还是减少保存的激活？ |
| 四 | [从 Prefill、Decode 到 KV Cache](/posts/2026-06-13-llm-mem-opt-2-inference/) | 处理输入和逐步生成文本时，显存峰值分别由什么决定？ |
| 五 | [FlashAttention 为什么能省显存](/posts/2026-06-14-llm-mem-opt-3-flashattention/) | 怎样分块计算注意力，避免保存完整的注意力矩阵？ |

单卡做 QLoRA 微调，读完第一篇后，可以先看[量化专题](/posts/2026-05-16-llm-quantization-guide/)里的 4 bit 权重存储，再读第三篇。准备做多卡训练时，建议先了解 AdamW 为每个参数保存哪些状态，再看第二篇里 ZeRO 如何分配这些状态。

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

下面每个主题都给出一个可以动手验证的问题。读完对应文章后，试着先预测结果，再用文中的代码或公式核对。各节末尾列出了还可以继续研究的方向。

<span id="一数据表示-representation"></span>

### 一、文本怎样变成模型输入

给 `Egg` 前面加一个空格，为什么 GPT-2 分词器反而少用了一个 token？[分词篇](/posts/2026-05-16-llm-tokenization-guide/)展示了空格怎样参与合并，以及模型如何根据 token ID 查出对应的向量。读懂这个例子后，再看对话模板和特殊 token 在输入中各占哪些位置。

如果要从头训练模型，还可以继续了解嵌入矩阵的训练方式，以及 EOS、SEP 和 MASK 在不同训练任务中的用途。

<span id="二模型架构-architecture"></span>

### 二、模型由哪些部分组成

把「我喜欢你」换成「你喜欢我」，模型靠什么分辨两句话？[Decoder 篇](/posts/2024-04-13-text-generator-with-transformer-decoder/)介绍了查询、键、值和注意力掩码，[RoPE 篇](/posts/2026-05-16-llm-rope-rotary-position-embedding/)则从交换词序的实验出发，推导相对位置怎样影响注意力分数。

理解基本结构后，可以继续比较 RoPE 和 ALiBi，或研究滑动窗口怎样限制每个位置能读取的内容。

<span id="三推理-inference"></span>

### 三、模型怎样生成文本

如果输入和模型权重都不变，只调低温度，原本最有可能出现的 token 会不会改变？[解码篇](/posts/2026-05-16-llm-decoding-strategies/)用同一组候选演示概率如何变化。想了解每生成一个 token 需要保留哪些数据，可以接着看推理篇的 KV Cache 算例。

部署多人使用的生成服务时，还需要考虑连续批处理、推测解码，以及如何安排预填充与逐步解码。

<span id="四训练原理-training-mechanics"></span>

### 四、怎样训练模型

同样每训练 16 条样本就更新一次参数，一次处理 16 条和每次处理 2 条、累积 8 次梯度，显存峰值差在哪里？[显存基础篇](/posts/2026-06-12-llm-mem-opt-1-fundamentals/)计算激活的大小，[微调篇](/posts/2026-06-16-llm-mem-opt-5-sft/#gradient-accumulation-example)进一步解释长短回答放在一起时，为什么要按有效目标 token 数计算平均损失。

搭建完整训练流程时，还可以继续研究精度选择、学习率调度、分布式采样和吞吐量分析。

<span id="五分布式训练-distributed-training"></span>

### 五、多张 GPU 怎样一起训练

一张卡存不下训练状态，换成 8 张卡，单卡的开销会降到八分之一吗？[ZeRO 篇](/posts/2026-06-15-llm-mem-opt-4-zero/)用同一个模型比较三个阶段，分别计算每张卡保留了多少参数、梯度和优化器状态，以及需要传输多少数据。

要估算实际训练速度，还需要了解不同并行方式如何组合，并测量机器之间的通信带宽。

<span id="六微调与对齐-fine-tuning-and-alignment"></span>

### 六、微调与对齐

如果有一条问题和一份示范回答，可以用 SFT 让模型学习生成这份回答。如果同一个问题有两份候选回答，标注者只告诉我们更喜欢哪一份，又该怎样训练？[对齐篇](/posts/2025-12-05-a-series-on-llm-training-i/)用同一对回答比较奖励建模、PPO 和 DPO。

想进一步了解在线强化学习，可以从模型如何采集新回答、如何比较同一组回答的表现入手，再研究 GRPO。

<span id="七数学与评估基础-foundations"></span>

### 七、数学基础与模型评估

把所有商品的预测点击率都平方，商品排序会不会改变？如果排序不变，预测的概率还准吗？[AUC 与 GAUC](/posts/2024-04-12-auc-gauc/)解释如何评价相对排序，[概率校准](/posts/2024-04-10-probability-calibration/)则检查预测概率是否与实际发生频率吻合。

评估生成式模型时，还要考虑评测集是否混入训练数据，以及用另一个模型评分会引入哪些偏差。

<span id="八工具与框架-ecosystem"></span>

### 八、工具、框架和部署

助手能回答你直接粘贴的文章，却读不到链接里的内容，问题出在哪里？LangChain 篇介绍检索和工具调用，Hermes 篇用同一篇文章分别测试模型和浏览器，帮助区分模型调用、网页读取与消息传递中的故障。

将问答助手部署给其他人使用时，还要评估检索质量，限制工具权限，并保留足够的记录来追踪故障。

<span id="按目标选择下一步"></span>

<span id="用小实验检查理解"></span>

<span id="读完就做一个小实验"></span>

## 练习：对话长度翻倍，显存占用也会翻倍吗？

沿用[推理篇的 Llama-3-8B 算例](/posts/2026-06-13-llm-mem-opt-2-inference/#24-llama-3-8b-的-kv-容量算例)。假设只有一个请求，KV Cache 使用 BF16，每个 token 在所有层的 K 和 V 合计占用 128 KiB。

| 缓存长度 | KV Cache 数据量 |
| ---: | ---: |
| 4096 个 token | $4096\times128\ \text{KiB}=512\ \text{MiB}$ |
| 8192 个 token | $8192\times128\ \text{KiB}=1024\ \text{MiB}$ |

缓存长度翻倍，KV Cache 多用了 512 MiB，模型权重占用的显存却没有变化。要估算自己的模型多保留一轮对话需要多少缓存，可以先根据层数、KV 头数和每个头的维度算出单个 token 的开销，再乘以这一轮新增的 token 数。

<details class="image-credits" data-pagefind-ignore>
<summary>配图来源与许可</summary>

1. Jay Alammar，[The Illustrated GPT-2](https://jalammar.github.io/illustrated-gpt2/)，[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)。

</details>
