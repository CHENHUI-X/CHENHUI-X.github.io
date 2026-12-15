---
title: 大模型显存（三）：监督微调中的显存开销与优化方法
published: 2026-06-16
description: 以 TRL SFTTrainer 为例，分析模型权重、优化器状态、激活和词表投影在监督微调中占用的显存，并结合单卡 QLoRA 训练说明如何验证标签、梯度和优化效果。
category: Deep Learning
tags:
- llm
- memory
- llm-memory-optimization-series
- sft
- trl
- fine-tuning
draft: false
---

<span id="sft-训练实战数据处理与显存优化"></span>

一张 24 GB 的显卡能装下用 BF16 存储的 7B 模型，为什么一开始微调就可能耗尽显存？换成 LoRA 后，短对话能正常训练，为什么把同样数量的样本换成长对话，显存又不够了？

排查这类问题，我通常先看显存在哪一步突然增加。第一次更新参数时显存陡增，先检查优化器状态。只有长对话出现问题，先检查激活和计算损失时生成的词表分数。

[第一篇](/posts/2026-06-12-llm-mem-opt-1-fundamentals/)介绍了显存的估算方法，[上一篇](/posts/2026-06-15-llm-mem-opt-4-zero/)讨论了如何用 ZeRO 将训练状态分摊到多张显卡。本篇回到单卡，从一条对话怎样参与监督微调（SFT）讲起，最后用 QLoRA 微调 Qwen3-8B。打包样本时用到的 FlashAttention 另见[第五篇](/posts/2026-06-14-llm-mem-opt-3-flashattention/)。

文中的配置以 [TRL v1.14.1](https://github.com/huggingface/trl/releases/tag/v1.14.1) 为准。复现实验时，建议一并记录 Transformers、PEFT、bitsandbytes、PyTorch、CUDA 和注意力算子的版本。

<span id="0-消费级单卡-sft-7b-的工程难题"></span>

<span id="0-单卡微调-7b-模型的显存需求"></span>

<span id="0-单卡微调-7b显存花在哪里"></span>

## 0. 单卡全参数微调 7B 模型需要多少显存

7B 模型约有 70 亿个参数。每个参数用 BF16 保存，占 2 字节，加载权重需要约 14 GB。剩下的 10 GB 够不够训练？沿用[显存基础](/posts/2026-06-12-llm-mem-opt-1-fundamentals/)里的混合精度 Adam 配置，把训练过程中需要保留的数据逐项算一遍。

| 需要保存的数据 | 每个参数占用 | 7B 模型合计 |
| --- | ---: | ---: |
| BF16 权重 | 2 字节 | 14 GB |
| BF16 梯度 | 2 字节 | 14 GB |
| FP32 主权重 | 4 字节 | 28 GB |
| Adam 的一阶矩和二阶矩（FP32） | 4 + 4 字节 | 56 GB |
| 合计 | 16 字节 | 112 GB |

仅梯度一项就要 14 GB，已经超过剩余的 10 GB。所有训练状态合计约 **112 GB（104.3 GiB）**，还没算前向传播的激活和临时张量。即使每次只训练一条样本，这些状态也得保留。

在单卡上做全参数微调，可以将部分数据卸载到 CPU 或 NVMe。如果允许只更新少量参数，可以用 LoRA 冻结原有权重，只为新增的低秩矩阵保存梯度和优化器状态。基模型本身太大时，还可以用 QLoRA 压缩权重。这两种方法的显存开销见第 4 节。

接下来先看另一个问题。模型和训练状态已经装得下，怎样减少处理每批样本时额外占用的显存？

<span id="1-sft-trainer-快速入门"></span>

<span id="1-先用-sfttrainer-跑通一次训练"></span>

## 1. 使用 SFTTrainer 进行对话模型的监督微调

<span id="11-一个小模型的起点"></span>

<span id="11-小模型训练示例"></span>

### 1.1 使用 Qwen3-0.6B 验证训练流程

训练对话模型时，我们给模型看用户的问题和一份示范回答。模型读到问题末尾时，要预测回答的第一个 token。再给它看第一个 token，它就要预测第二个。模型给正确答案分配的概率越低，这一步的损失就越大。

训练时可以在一次前向传播中算出所有位置的预测分数。为了在反向传播时求出梯度，模型还要保留一部分中间结果，也就是**激活**。每批样本越多、序列越长，需要同时保留的激活通常就越多。相应的反向计算完成后，这部分显存就可以释放。

先用 Qwen3-0.6B 在支持 BF16 的 GPU 上做两次参数更新，确认数据读取、损失计算和反向传播都正常。这里使用常规损失函数 `nll`，方便与第 6 节的分块计算对比。

```python
from datasets import load_dataset
from trl import SFTConfig, SFTTrainer

trainer = SFTTrainer(
    model="Qwen/Qwen3-0.6B",
    args=SFTConfig(
        output_dir="sft-smoke",
        max_length=512,
        per_device_train_batch_size=1,
        max_steps=2,
        loss_type="nll",
        report_to="none",
    ),
    train_dataset=load_dataset("trl-lib/Capybara", split="train[:8]"),
)
trainer.train()
```

这里有三个容易混淆的数字。`train[:8]` 选了 8 条对话，`per_device_train_batch_size=1` 让每张卡每次处理 1 条，`max_steps=2` 则让训练在第二次参数更新后结束。因此，这次单卡试跑无需遍历全部 8 条对话。

训练结果保存在 `sft-smoke`，`report_to="none"` 关闭外部实验记录。按 TRL 的[默认配置](https://github.com/huggingface/trl/blob/v1.14.1/trl/trainer/base_config.py)，未指定 FP16 时会启用 BF16，激活重算也默认开启。

<span id="gradient-accumulation-example"></span>

<span id="每次放两条为什么也能完成八条样本的一次更新"></span>

<span id="梯度累积如何减小单次前向计算的显存开销"></span>

#### 梯度累积与显存开销

梯度累积的做法是把一个大批次拆成多个微批次（micro-batch）。每个微批次分别完成前向计算和反向传播，所有微批次都使用同一组模型参数。等梯度累积完毕，优化器再更新一次参数。

例如，同样是每训练 16 条样本更新一次参数，可以一次处理 16 条，也可以每次处理 2 条，累积 8 次梯度。后一种做法每次只需保留 2 条样本的激活，反向传播结束后就可以释放。梯度始终累加在同一块缓冲区里，无需保存 8 份。

如果有 $D$ 张卡并行训练，每张卡每次处理 $b$ 条样本，累积 $A$ 次梯度，那么一次参数更新涉及的样本数为

$$
B_{\mathrm{effective}}=bAD.
$$

所以，要在保持有效批次大小不变的同时降低激活峰值，就要**减小微批次，相应地增加梯度累积次数**。如果一条长序列就会耗尽显存，可以缩短序列，或使用第 9 节介绍的激活检查点。

#### 梯度累积时，语言模型的平均损失怎么算？

语言模型通常按有效目标 token 计算平均损失。比如只对助手的回答计算损失时，回答越长，参与计算的 token 就越多。

假设两个微批次分别包含 10 个和 90 个有效目标 token，平均损失分别为 1 和 3。按 token 和按微批次取平均，会得到两个不同的结果。

- **按 token 平均**：$\dfrac{10\times1+90\times3}{100}=2.8$
- **按微批次平均**：$\dfrac{1+3}{2}=2$

第二种算法让两个微批次各占一半权重。第一个微批次中，每个 token 占总权重的 $1/20$，第二个微批次中，每个 token 只占 $1/180$。前者的权重是后者的 9 倍。

要让每个有效 token 的权重相同，**应将所有有效目标的损失相加，再除以本次更新的有效目标 token 总数**。多卡训练要合计各卡的有效目标数，最后一组不足预设的累积步数时按实际数量计算。具体实现可参考 [Accelerate 的梯度累积示例](https://huggingface.co/docs/accelerate/usage_guides/gradient_accumulation)。

<span id="12-数据格式不等于损失范围"></span>

<span id="12-数据格式与参与监督的-token"></span>

<span id="12-数据怎么写哪些-token-计算-loss"></span>

### 1.2 训练数据的组织方式如何影响监督范围

同样是「天空是什么颜色」这条训练样本，模型要学习预测整段对话，还是只学习预测回答？先看 `SFTTrainer` 如何读取下面三种数据。

```python
# 普通语言建模
{"text": "The sky is blue."}

# 对话形式的语言建模
{"messages": [
    {"role": "user", "content": "What color is the sky?"},
    {"role": "assistant", "content": "It is blue."},
]}

# Prompt-Completion
{"prompt": "The sky is", "completion": " blue."}
```

第一条的全文和第三条拼接后的文本都是 `The sky is blue.`，训练目标却不同。使用 `text` 时，训练器默认对所有有效位置计算损失。拆成 `prompt` 和 `completion` 后，训练器默认只计算补全部分 ` blue.` 的损失，也可以用 `completion_only_loss=True` 明确指定这一行为。

第二条用 `messages` 保存对话。默认情况下，用户问题和助手回答都要参与损失计算。如果只想训练模型回答问题，可以设置 `assistant_only_loss=True`，前提是对话模板能标出哪些 token 属于助手回复。

两个选项同时开启时，只有既属于补全部分、又属于助手回复的 token 才计入损失。要验证[监督范围](https://github.com/huggingface/trl/blob/v1.14.1/docs/source/sft_trainer.md)，最直接的办法是打印一条应用过对话模板的样本，对照输入和标签检查问题、回答与结束符的位置。

<span id="13-shiftpadding-mask-和-response-mask-各管什么"></span>

<span id="13-标签对齐注意力掩码与损失掩码"></span>

<span id="13-标签怎样错位三种-mask-分别管什么"></span>

### 1.3 下一 token 的标签对齐与三种掩码的作用

假设一条样本包含一个问题和两个 token 的回答，我们只想让模型学习生成回答，并在合适的位置停止。用文字代替 token ID，输入和标签可以写成下面这样。

```text
input_ids:       [BOS, 问题, 回答1, 回答2, EOS, PAD]
labels:          [-100, -100, 回答1, 回答2, EOS, -100]
attention_mask:  [1,    1,    1,     1,     1,   0]
```

BOS、EOS 和 PAD 分别表示序列开始、序列结束和补齐标记。注意，`labels` 里的「回答1」与输入中的「回答1」在同一列，可训练时预测它的是前一列，也就是「问题」所在的位置。

| 模型已经读到 | 预测目标 |
| --- | --- |
| 问题 | 回答1 |
| 回答1 | 回答2 |
| 回答2 | EOS |

因果语言模型的损失函数会将 `logits[:, :-1, :]` 与 `labels[:, 1:]` 配对。因此，**准备数据时保留标签的原始位置即可**。如果手动把标签提前一位，训练时模型就会跳过紧邻的 token。

![SFT 标签对齐示例，位置 0 至 8 的预测分数分别对应位置 1 至 9 的标签](/images/llm-series/trl-sft-figure-zh.svg)

上图把序列扩展到 10 个位置。预测分数矩阵的每一列对应一个输入位置，每一行对应一个候选 token。沿箭头看，位置 0 至 8 的分数依次对应位置 1 至 9 的标签。去掉首个标签和最后一列分数后，还要排除标签为 `-100` 的位置。

#### 为什么模型能读到问题，却不用预测问题？

这里有两个不同的决定。计算注意力时，要确定模型能读到哪些内容。计算损失时，要确定哪些预测值得计分。

- **因果掩码**限制每个位置只能读取当前位置和前文，防止模型提前看到答案。
- **补齐掩码**让模型忽略补齐位置，对应示例中 `attention_mask` 末尾的 0。
- **损失掩码**决定哪些目标计入损失。例如「问题」的 `attention_mask` 为 1，标签却是 `-100`。模型可以利用问题生成回答，无需为预测问题本身计算损失。

有些分词器让 PAD 和 EOS 共用一个 ID。这时要按实际补齐位置屏蔽标签。若把这个 ID 一律替换成 `-100`，连回答末尾的 EOS 也会被忽略，模型就失去了学习何时结束回答的机会。

#### 从三个有效目标算出整批损失

假设模型为「回答1」「回答2」和 EOS 分配的概率分别为 $0.5$、$0.25$ 和 $0.5$。每个位置的损失是正确目标概率的负对数，三个位置取平均，得到

$$
\mathcal L=-\frac{\ln 0.5+\ln 0.25+\ln 0.5}{3}\approx0.924.
$$

分母是 3，因为这条样本只有三个有效目标。即使再补齐十个位置，分母也不会变。这就是前面计算梯度累积时需要统计的数量。

推广到 $B$ 条长度为 $S$ 的序列，用 $m_{b,t+1}$ 标记第 $b$ 条序列中位置 $t+1$ 的标签是否有效，取 1 表示参与监督，取 0 表示忽略。整个批次的有效目标数为

$$
N_{\mathrm{valid}}=\sum_{b=1}^{B}\sum_{t=0}^{S-2}m_{b,t+1}.
$$

模型根据截至位置 $t$ 的输入 $x_{b,\le t}$ 预测下一个 token $x_{b,t+1}$。把单个位置的负对数概率记为 $\ell_{b,t+1}$。对所有有效位置的损失求和，再除以上面的总数，就得到 SFT 的平均损失。这里 $p_\theta$ 是模型给出的条件概率，$\log$ 取自然对数。

$$
\begin{aligned}
\ell_{b,t+1}&=-\log p_\theta(x_{b,t+1}\mid x_{b,\le t}),\\
\mathcal L_{\mathrm{SFT}}
&=\frac{\sum_{b=1}^{B}\sum_{t=0}^{S-2}
m_{b,t+1}\ell_{b,t+1}}{N_{\mathrm{valid}}}.
\end{aligned}
$$

如果 $N_{\mathrm{valid}}=0$，整个批次就没有可供学习的目标。除了检查标签，还要看回答是否在截断时被删掉了。

<span id="2-truncation控制单条样本的长度"></span>

## 2. 序列截断（Truncation）与批内补齐开销

<span id="21-为什么需要"></span>

<span id="21-长样本造成的-padding-开销"></span>

<span id="21-一条长样本为什么会增加整批开销"></span>

### 2.1 最长样本如何影响整个批次的显存占用

采用动态补齐（dynamic padding）时，训练器会将同一批次内的短序列补齐到最长序列的长度。如下图所示，8 条样本中有 7 条的长度都不超过 8 个 token，但由于第 5 条样本长达 15 个 token，整个批次都需要按照 15 个 token 的长度分配空间。

![8 条样本的长度上限从 15 降至 8，减少了 49 个补齐位置，同时截去了 7 个真实 token](/images/llm-series/trl-truncation-zh.svg)

| 每批 8 条样本 | 真实 token | 补齐位置 | 总位置数 | 补齐占比 |
| --- | ---: | ---: | ---: | ---: |
| 截断前 | 58 | 62 | 120 | 52% |
| 截断后 | 51 | 13 | 64 | 20% |

把长度上限从 15 降到 8，一共少了 56 个位置。对 7 条短样本来说，每条少补 7 个位置，合计省去 49 个空位。剩下的 7 个位置却是第 5 条样本的真实内容，可能恰好包含回答的结尾。

如果主要目的是减少补齐开销，可以把长度相近的样本分到同一批，或者让特别长的样本单独组成一个批次。这样就能保留完整回答。

<span id="22-配置与取舍"></span>

<span id="22-设置长度上限并检查有没有截掉答案"></span>

### 2.2 如何设置长度上限并检查截断后的训练标签

```python
from trl import SFTConfig

training_args = SFTConfig(max_length=2048)
```

TRL v1.14.1 默认保留序列开头，截去超出 `max_length` 的尾部内容。假设一条单轮问答只对助手回答计算损失，而提示词和用户问题已经占满 2048 个 token。按上面的设置，**输入长度达到了上限，回答却被全部截掉了**。所有标签都是 `-100`，这条样本对训练没有贡献。

我一般先用对话模板处理数据，再统计 token 数，参考长度分布的第 90 和第 95 百分位数（P90、P95）选择几个候选上限。然后抽查超长样本，确认最后一轮回答、代码结尾和 EOS 是否完整。

如果截掉的内容太多，可以缩短历史对话、提高长度上限，或把长对话拆成几段，每段都保留一组完整问答。处理完再过滤掉没有有效目标的样本。

<span id="3-packing把短样本放进同一个窗口"></span>

## 3. 样本打包（Packing）与独立样本的注意力隔离

<span id="31-先看目的再看边界"></span>

<span id="31-窗口利用率与样本隔离"></span>

<span id="31-把窗口填满但别让独立样本互相看见"></span>

### 3.1 多条样本共享一个窗口时如何保留上下文边界

如果样本普遍很短，即使按长度分组，窗口里也可能有大量空位。样本打包（Packing）允许多条样本共用一个窗口。这样可以减少空位，但需要明确每条样本从哪里开始、在哪里结束。

![在长度为 7 的窗口中打包样本，短样本 C 和 B 共享一个窗口，长样本 E 拆成三个片段](/images/llm-series/trl-packing-zh.svg)

上图用 A 到 H 表示 8 条样本，每个窗口最多容纳 7 个 token。左图对每条样本单独截断和补齐，右图则将长样本分段，并把长度合适的短样本拼接到同一个窗口中。

- **短样本 C 和 B** 分别包含 4 个和 3 个 token。左图为每条样本分配一个窗口，共有 7 个灰色空位。右图将两条样本拼接后，恰好占满一个窗口。
- **长样本 E** 包含 15 个 token。左图截去了末尾的 8 个 token，右图则将样本拆成长度分别为 7、7、1 的三个片段。虽然保留了全部文字，但分段计算注意力时，后续片段无法利用前一段的上下文。

对于 C 和 B 这样的独立问答，我们希望模型回答 B 时只能看到 B 自己的上下文。仅在两条样本之间插入 EOS，普通因果注意力仍然允许 B 读取 C。

要让打包前后的训练目标保持一致，需要同时处理两个边界。计算注意力时按段隔离，防止 B 读取 C。计算损失时屏蔽 B 的首个标签，防止模型根据 C 的结尾预测 B 的开头。

<span id="32-本版策略"></span>

<span id="32-trl-v1141-的打包策略"></span>

### 3.2 TRL 的三种打包策略及其边界处理方式

```python
training_args = SFTConfig(
    packing=True,
    packing_strategy="bfd",
    max_length=2048,
    model_init_kwargs={"attn_implementation": "flash_attention_2"},
)
```

代码中将窗口长度设为 2048，选择了 `bfd` 策略。三种策略的主要区别，可以用上图中长度为 15 的样本 E 来理解。假设窗口长度为 7，`bfd` 只保留前 7 个 token，`bfd_split` 则保留图中的三个片段。示例选用 FlashAttention 2，需要模型和显卡支持并安装对应算子。

| 打包策略 | 超长序列的处理方式 | 对样本边界的影响 |
|------|----------------|------------|
| `bfd` | 截断超出窗口上限的内容 | 保留各段长度，用于恢复样本边界 |
| `bfd_split` | 将超长序列拆分成多个片段后打包 | 各片段独立计算注意力 |
| `wrapped` | 拼接成连续的 token 流，再按窗口长度切分 | 窗口边界可能落在样本内部，窗口内的样本也不再相互隔离 |

在 TRL v1.14.1 中，选择 `bfd` 或 `bfd_split` 后，[SFTTrainer](https://github.com/huggingface/trl/blob/v1.14.1/trl/trainer/sft_trainer.py) 会自动启用第 7 节介绍的 Padding-Free。数据整理器根据 `seq_lengths` 记录的长度，为每段单独生成从 0 开始的位置编号。

以上图的 C 和 B 为例，两段长度分别为 4 和 3，拼接后的 `position_ids` 为 `[0,1,2,3,0,1,2]`。第二个 0 就是 B 的起点。数据整理器把各段首个标签设为 `-100`，支持变长序列的 FlashAttention 根据各段的边界分别计算注意力。若注意力后端忽略边界，单独重置位置编号仍然无法隔离两条问答。

如果训练任务本来就把文档当作连续文本流，可以使用 [`wrapped`](https://github.com/huggingface/trl/blob/v1.14.1/trl/data_utils.py)。多卡训练还要留意一个限制：这个版本启用上下文并行（`cp_size > 1`）后无法保留打包所需的注意力边界，因此禁止同时开启 Packing。

<span id="4-peftlora只训练少量新增参数"></span>

## 4. 参数高效微调（PEFT）：LoRA 如何减少可训练参数

如果仅训练状态就要占用 112 GB，再怎么缩短序列，也无法把它们放进 24 GB 显存。LoRA 的做法是冻结基模型，在原来的线性层旁边增加一条可训练的分支，让它学习如何调整原来的输出。

![LoRA 冻结蓝色的预训练权重，训练橙色低秩分支中的 A 和 B，再将两条分支的输出相加。](/images/llm-series/annotated/mt-lora-zh.webp)

图中，输入 $x$ 同时经过两条分支。左侧使用冻结的权重计算 $Wx$。右侧先用矩阵 $A$ 把输入压缩到 $r$ 维，再用矩阵 $B$ 把结果映射回输出维度。将两条分支的结果相加，得到

$$
y=Wx+\frac{\alpha}{r}B(Ax).
$$

[LoRA 论文](https://arxiv.org/abs/2106.09685)的图中省略了缩放系数。这里采用标准 LoRA，设置 `r=16, lora_alpha=32` 时，新增分支的输出要乘以 $32/16=2$。

把输入、输出维度分别记作 $d_{\mathrm{in}}$ 和 $d_{\mathrm{out}}$。从结果来看，增加这条分支相当于把原权重 $W$ 换成 $W'$，但训练时只用依次计算 $Ax$ 和 $B(Ax)$，无需构造完整的增量矩阵。

$$
\begin{gathered}
W'=W+\frac{\alpha}{r}BA,\\
A\in\mathbb R^{r\times d_{\mathrm{in}}},\quad
B\in\mathbb R^{d_{\mathrm{out}}\times r}.
\end{gathered}
$$

**LoRA 能减少多少可训练参数？**

以输入和输出都是 4096 维的线性层为例。全参数微调需要更新 $W$ 的每个元素。使用 LoRA 时，只需更新 $A$ 和 $B$。

| 微调方式 | 可训练参数的计算方法 | 参数量 |
| --- | --- | ---: |
| 全参数微调 | $4096\times4096$ | 16,777,216 |
| LoRA（$r=16$） | $16\times4096+4096\times16$ | 131,072 |

可训练参数只剩原来的 **1/128**，为这个线性层保存的梯度和优化器状态也会相应减少。代价是 $BA$ 的秩最多为 $r$。以 $r=1$ 为例，$A$ 只有一行，$BA$ 的每一行都是这一行的倍数。增大 $r$ 可以让模型学习更多彼此独立的变化方向，也会增加可训练参数量。

**为什么只把矩阵 B 初始化为零？**

我们希望刚加入 LoRA 分支时，模型仍能给出原来的预测。让 $B=0$ 就能保证初始增量 $BA=0$。至于 $A$，原论文采用正态分布随机初始化，PEFT 的线性层默认采用 Kaiming 均匀初始化。

如果把 $A$ 也设为零，会发生什么？令 $c=\alpha/r$，$G=\partial L/\partial W'$。对两个矩阵分别求导，得到

$$
\frac{\partial L}{\partial A}=cB^\top G,\qquad
\frac{\partial L}{\partial B}=cGA^\top.
$$

$A$ 的梯度取决于 $B$，$B$ 的梯度又取决于 $A$。如果两者初始值都是零，两个梯度就始终为零。随机初始化 $A$ 后，第一次反向传播就有机会更新 $B$。等 $B$ 有了非零值，$A$ 也能开始学习。

把两个矩阵简化成标量 $a,b$，取损失 $L=(ba-1)^2/2$，用学习率为 0.1 的 SGD 更新参数。下面只看第一次更新前后，两个梯度是怎样变化的。

| 计算时机 | $a$ | $b$ | 输出 $ba$ | $\partial L/\partial a$ | $\partial L/\partial b$ |
| --- | ---: | ---: | ---: | ---: | ---: |
| 更新前 | 2 | 0 | 0 | 0 | −2 |
| 更新后 | 2 | 0.2 | 0.4 | −0.12 | −1.2 |

第一次更新使 $b$ 从 0 变为 $0-0.1\times(-2)=0.2$。再做一次反向传播，$a$ 的梯度就变成了 $(0.4-1)\times0.2=-0.12$。

**在 Qwen3-8B 中只训练 Q 和 V 的 LoRA 分支**

下面将秩设为 16，只为注意力层的 Q 和 V 投影添加 LoRA。

```python
from peft import LoraConfig

lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules=["q_proj", "v_proj"],  # 这里采用 Qwen 的层名
    task_type="CAUSAL_LM",
)
```

[Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B/blob/main/config.json) 的 Q 和 V 投影接收同一个 4096 维输入，每个注意力头的维度都是 128。由于查询头有 32 个，值头只有 8 个，两条分支的输出维度和参数量也不同。

| 投影 | 输出维度 | 每层新增的参数量 |
| --- | ---: | ---: |
| Q | $32\times128=4096$ | $16(4096+4096)=131{,}072$ |
| V | $8\times128=1024$ | $16(4096+1024)=81{,}920$ |

整个模型有 36 层，所以第 12 节的训练代码应当打印出 $36\times(131{,}072+81{,}920)=7{,}667{,}712$ 个可训练参数。如果数量更多，可以检查是否开启了偏置训练，或通过 `modules_to_save` 指定了其他可训练层。

这也解释了开头的第二个问题。**LoRA 大幅减少了梯度和优化器状态，但梯度仍需经过后续的冻结层。** 为了计算前面各层中 LoRA 分支的梯度，模型仍需保留部分激活。对话越长，这部分开销就越大。[第一篇的两层算例](/posts/2026-06-12-llm-mem-opt-1-fundamentals/#saved-activations-chain-rule)演示了梯度如何通过冻结层。

<span id="41-qlora存储精度与计算精度要分开"></span>

<span id="41-qlora-的量化存储与浮点计算"></span>

<span id="41-qlora基模型用-4-bit-存储lora-用浮点数训练"></span>

### 4.1 QLoRA 如何进一步压缩冻结的基模型权重

LoRA 冻结了基模型，加载时仍要为原来的权重分配显存。以开头的 7B 模型为例，BF16 权重约占 14 GB。如果把每个权重从 16 bit 压缩到 4 bit，光是权重编码就只需要 $7\times10^9\times4/8$ 字节，也就是 **3.5 GB**。

QLoRA 用 4 bit 存储基模型中的大矩阵，在计算时按需反量化。比如 [bitsandbytes](https://huggingface.co/docs/transformers/en/quantization/bitsandbytes) 的 `bnb_4bit_compute_dtype=torch.bfloat16` 指定量化线性层用 BF16 计算。新增的 LoRA 分支仍用浮点数训练。

估算整张卡的显存时，还要加上量化常数、未量化的层、LoRA 训练状态、激活和临时工作区。3.5 GB 只对应上面假设中的权重编码。

[QLoRA 论文](https://arxiv.org/abs/2305.14314)的作者在一张 48 GB 的显卡上微调了 65B 模型。除了用 NF4 编码近似服从正态分布的权重，他们还把量化常数再量化一次，平均每个参数额外节省约 0.37 bit。遇到短暂的显存峰值时，分页优化器还能借助统一内存在显存和主存之间迁移优化器状态。

[量化专题](/posts/2026-05-16-llm-quantization-guide/)解释了编码与反量化的原理，第 12 节给出了 NF4 和双重量化的配置。


<span id="5-liger-kernel减少算子中间张量"></span>

## 5. Liger Kernel 如何通过算子融合减少中间张量

以计算交叉熵为例，模型先把隐藏状态投影到词表，得到每个候选 token 的分数，再根据这些分数计算损失。若两个算子分别执行，前一个算子要把分数写入显存，后一个算子再读回来。将两步融合后，部分结果可以直接在片上复用。

[Liger Kernel](https://github.com/linkedin/Liger-Kernel) 提供了基于 Triton 的融合交叉熵、RMSNorm、RoPE、SwiGLU 等算子。可以在训练配置中开启它。

```python
training_args = SFTConfig(use_liger_kernel=True, loss_type="nll")
```

哪些算子会被替换取决于具体模型。要验证输出层节省了多少显存，先确认融合交叉熵已经生效。在 TRL v1.14.1 中，Liger 与下一节的 `chunked_nll` 不能同时开启。使用 Liger 时保留默认的 `nll` 即可。

<span id="6-chunked-nll不要一次生成所有位置的-logits"></span>

<span id="6-chunked-nll分块计算-logits-与损失"></span>

## 6. 分块计算负对数似然（Chunked NLL）

<span id="61-大词表为什么占显存"></span>

### 6.1 词表大小如何影响输出层的显存开销

假设一个批次有 4 条序列，每条长 2048 个 token，总共只有 8192 个位置。为什么仅仅计算损失就可能多占几 GB 显存？

原因在于模型对每个位置都要给出一整组词表分数（logits）。以 Qwen3-8B 为例，预测一个位置就要为 151,936 个候选 token 打分。把批次大小记作 $B$，序列长度记作 $S$，词表大小记作 $V$，一次性生成的 logits 张量形状就是 `[B, S, V]`。

每个分数用 BF16 存储，占 2 字节，因此

$$
\begin{aligned}
M_{\mathrm{logits}} &= BSV\times 2\\
&=4\times2048\times151936\times2\\
&=2{,}489{,}319{,}424\ \mathrm{byte}.
\end{aligned}
$$

这 **2.49 GB（2.32 GiB）** 只用于保存预测分数。部分实现还会在计算交叉熵时将分数转换为 FP32，反向传播也要占用临时空间。

<span id="62-分块做同一件事"></span>

<span id="62-分块计算与损失归一化"></span>

<span id="62-每次只算一块-logits再合并损失"></span>

### 6.2 按目标位置分块计算 logits 并合并损失

计算一个位置的负对数似然（NLL）时，softmax 需要同一位置上所有候选 token 的分数。不同位置的损失却可以分别计算。因此，**分块时保留完整词表，每次只处理一部分位置**，最后仍然能得到同一个交叉熵损失。

沿用上一节的例子，把每次输出投影的规模从 8192 个位置降到 256 个位置。词表大小不变，单块 logits 的元素数就降到了原来的 $1/32$。即使按 FP32 保存，一块也只占 $256\times151936\times4$ 字节，约 **148.4 MiB**。

分块后怎样合并损失？[TRL 的实现](https://github.com/huggingface/trl/blob/v1.14.1/trl/trainer/sft_trainer.py)先把隐藏状态与下一位置的标签对齐，再把有效目标集中到前面。假设有 300 个有效目标，第一块有 256 个，第二块只有 44 个。如果两块的平均损失分别为 $L_1$ 和 $L_2$，整个批次的平均损失就是

$$
\mathcal L=\frac{256L_1+44L_2}{300}.
$$

这里和梯度累积遵循同一个原则，每个有效目标权重相同。第二块中标签为 `-100` 的位置不参与计数。为避免所有分块的 logits 一直占用显存，TRL 在反向传播时按块重算所需的中间结果。

TRL v1.14.1 在未启用 Liger 时默认采用分块计算，也可以显式指定以下配置。

```python
training_args = SFTConfig(loss_type="chunked_nll", use_liger_kernel=False)
```

<span id="63-兼容性文档与代码存在分歧"></span>

<span id="63-哪些模型能用这一版文档和代码有出入"></span>

### 6.3 PEFT 和视觉语言模型使用分块损失的条件

判断能否使用分块损失，先看模型的输出层。分块代码直接读取 `lm_head` 的权重。如果给 `lm_head` 添加了 LoRA 分支，直接读取权重就会遗漏该分支的增量，训练器会拒绝这种配置。第 12 节只对 Q 和 V 投影使用 LoRA，输出层保持不变。

这也解释了为什么需要核对具体模型。TRL v1.14.1 的[显存优化指南](https://github.com/huggingface/trl/blob/v1.14.1/docs/source/reducing_memory_usage.md)把 PEFT 和视觉语言模型（VLM）列为不兼容，同版本源码已经支持部分配置。[官方测试](https://github.com/huggingface/trl/blob/v1.14.1/tests/test_sft_trainer.py)中可以看到两种损失实现的结果和梯度对比。

指南中的 Qwen3-1.7B 实验测得，分块计算让单卡峰值显存下降约 30%，在 4 卡 FSDP2 配置下最高下降约 50%。换成自己的模型，我会固定权重和输入批次，分别用 `nll` 和 `chunked_nll` 训练，先核对损失和梯度，再比较显存峰值。

<span id="7-padding-free减少组-batch-时的补齐"></span>

<span id="7-padding-free减少批内-padding"></span>

## 7. Padding-Free 如何通过批内展平减少补齐开销

第 3 节的 Packing 会重新组合样本，尽量把窗口装满。如果已经选好了每批样本，只想去掉为了对齐长度而补上的位置，可以使用 Padding-Free。它将同一批里的序列首尾相接，保留原来的批次划分。

![每批包含两条样本，批内展平后四个批次占用的总位置数从 74 降至 58](/images/llm-series/trl-padding-free-zh.svg)

看图中的第三批，两条样本分别有 15 个和 4 个 token。常规做法把两条都补到 15 个位置，一共占用 30 个位置。展平后只需 $15+4=19$ 个位置，省掉了灰色的 11 个补齐位置。四个批次合计从 74 个位置减少到 58 个，真实内容一个也没少。

竖线标出了两条样本之间的边界。和 Packing 一样，展平后需要由注意力后端按段计算，避免第二条样本读取第一条样本的内容。

```python
training_args = SFTConfig(
    packing=False,
    padding_free=True,
    max_length=None,
    model_init_kwargs={"attn_implementation": "flash_attention_2"},
)
```

每批只有一条样本且未启用 Packing 时，原本就没有批内补齐开销。每批有多条样本、长度又相差较大时，使用 Padding-Free 才更有价值。

上面的配置适用于 TRL v1.14.1 的 `SFTTrainer`。单独启用 Padding-Free 时要设置 `max_length=None`，因此超长样本需要在组批前处理。如果还设置了 `pad_to_multiple_of`，展平后可能会在末尾补齐少量位置。同版本的 `DPOTrainer` 遇到 Padding-Free 配置会发出警告，回退到普通补齐方式。

<span id="8-activation-offloading把部分激活暂存到-cpu"></span>

## 8. 激活卸载（Activation Offloading）：用主机内存换取显存空间

前面的层最早完成前向计算，反向传播却要到最后才用到它们的激活。在这段等待时间里，可以先把激活从 GPU 传到主机内存，等反向传播快到这一层时再传回来。这就是激活卸载。

```python
training_args = SFTConfig(activation_offloading=True)
```

TRL 通过 [PyTorch 的 saved-tensor hooks](https://pytorch.org/tutorials/intermediate/autograd_saved_tensors_hooks_tutorial.html) 在保存和读取激活时安排传输。传输与计算可以重叠时，GPU 不必一直等待。张量很大、带宽又有限时，往返传输一次可能比重新计算还慢。

<span id="9-gradient-checkpointing用重算减少保存"></span>

<span id="9-gradient-checkpointing反向时重算激活"></span>

## 9. 激活检查点（Gradient Checkpointing）与反向重算

如果反向传播时可以重新算出某个中间结果，前向计算结束后就不必一直保存它。激活检查点（Gradient Checkpointing）只保留一段计算的输入，等反向传播需要这段的中间结果时，再从输入开始重算。

![左侧的常规前向计算保存三个中间张量，右侧只保存检查点区域的输入，在反向传播时重新计算所需的中间结果。](/images/llm-series/annotated/mt-activation-checkpoint-zh.webp)

左图有 3 个张量需要保留到反向传播。右图把黑框里的操作划为一个重算区域，只保留这段计算的 1 个输入张量。保存的张量从 3 个减少到 1 个，实际节省多少显存，还取决于每个张量的大小和重算时需要的临时空间。

```python
training_args = SFTConfig(gradient_checkpointing=True)
```

TRL v1.14.1 默认开启激活重算。重算区域划得越大，前向传播需要保存的输入越少，但反向传播一次要重算的层数也越多。

假设一个模型有 100 层，每层激活大小接近。把模型分成 10 段，每段 10 层。前向传播时只需保留 10 个段首输入，反向传播时一次重算一段，临时激活大约还需要 10 层的空间。推广到 $L$ 层，均分成约 $\sqrt L$ 段，两部分开销都在 $O(\sqrt L)$ 量级。这就是常见的[分段重算估算方法](https://arxiv.org/abs/1604.06174)。

[重算结果应与原始前向计算一致](https://docs.pytorch.org/docs/2.8/checkpoint.html)。训练时通常会关闭推理用的 KV Cache，还要注意随机数、原地修改和全局状态对重算的影响。PEFT 与 ZeRO-3 同时使用时，训练器会专门处理输入梯度和重算模式。调整 `use_reentrant=False` 等配置后，建议检查可训练参数的梯度。

<span id="10-其他工程开关与选读支线"></span>

<span id="10-长度对齐与在线-rl-的显存配置"></span>

## 10. 补充配置：序列长度对齐与在线强化学习的显存管理

<span id="101-pad_to_multiple_of对齐不是越大越好"></span>

<span id="101-pad_to_multiple_of-的对齐开销"></span>

<span id="101-pad_to_multiple_of-会多补多少-token"></span>

### 10.1 pad_to_multiple_of 对补齐开销和吞吐量的影响

```python
training_args = SFTConfig(pad_to_multiple_of=8)
```

假设一条序列有 513 个 token。按 8 的倍数对齐，补 7 个位置就到了 520。如果要求长度是 2048 的倍数，就得再算 1535 个补齐位置。

有些算子在长度对齐后运行得更快，但新增的位置也要消耗算力。比较不同设置时，我会固定输入样本，测量每秒处理的**有效 token 数**。把补齐位置也算进去，很容易高估实际的训练速度。

<span id="102-在线-rl生成与训练争抢显存"></span>

<span id="102-在线-rl-中的生成与训练显存"></span>

### 10.2 在线强化学习中生成与训练共用显卡时的显存管理

做 SFT 时，训练样本已经给出了示范回答。到了 GRPO 等[在线强化学习](/posts/2024-04-30-deep-reinforcement-learning/)任务，模型要先生成回答，再根据奖励更新参数。两个阶段共用显卡时，生成引擎保留的权重和缓存会挤占训练空间。具体怎么处理，取决于用什么引擎生成回答。

**用 Transformers 生成回答。** 在 ZeRO-3 下，生成前一次性收集完整权重可能造成显存峰值。下面的配置保留权重分片，代价是生成速度可能下降。

```python
from trl import GRPOConfig

training_args = GRPOConfig(
    use_vllm=False,
    ds3_gather_for_generation=False,
)
```

**用 vLLM 生成回答。** [GRPOConfig](https://github.com/huggingface/trl/blob/v1.14.1/trl/trainer/grpo_config.py) 要求使用 vLLM 时开启 `ds3_gather_for_generation`，因此不能照搬上面的设置。生成和训练共用显卡时，可以在训练期间让生成引擎休眠。

```python
from trl import GRPOConfig

training_args = GRPOConfig(
    use_vllm=True,
    vllm_mode="colocate",
    vllm_enable_sleep_mode=True,
    ds3_gather_for_generation=True,
)
```

在同卡模式（`colocate`）下，vLLM 可以在参数更新阶段休眠，释放部分显存。下一轮生成开始前，训练器再唤醒引擎并同步权重。具体释放哪些数据取决于休眠级别，例如 [vLLM 的一级休眠](https://docs.vllm.ai/en/latest/features/sleep_mode/)会将权重备份到主机内存，并丢弃 KV cache。

<span id="11-按瓶颈选方法"></span>

## 11. 根据显存峰值出现的阶段选择优化方法

排查显存不足时，先确定哪一步出现峰值，再决定调整哪个设置。比如模型一加载就耗尽显存，应该先看权重的存储精度。这时即便缩短输入，也改变不了加载权重的开销。

| 优化方法 | 主要减少的开销 | 使用条件与代价 |
|------|----------------|----------------|
| 梯度累积 | 减小微批次后，同时保存的激活更少 | 需要按有效目标数合并损失，单条样本仍要能放入显存 |
| Truncation | 长序列产生的激活和计算量 | 截断可能删除回答和结束标记 |
| Packing | 短样本产生的空闲位置 | 需要隔离独立样本，检查长样本的切分方式 |
| LoRA | 参数梯度和优化器状态 | 冻结的基模型权重和部分激活仍占用显存 |
| QLoRA | 冻结的基模型权重占用的显存 | 需要量化后端和额外的工作区，并核对计算精度 |
| Liger Kernel | 受支持算子的中间张量 | 取决于模型支持情况，与本版分块损失互斥 |
| Chunked NLL | 同时保存的词表预测分数 | 要求输出层支持分块计算，反向时逐块重算 |
| Padding-Free | 批内逐条补齐的开销 | 注意力后端需要识别样本边界 |
| Activation Offloading | 保存在显存中的激活 | 增加主机内存和传输带宽需求 |
| Gradient Checkpointing | 为反向传播保存的激活 | 增加重算开销，需要验证梯度和缓存行为 |
| ZeRO-1/2/3 | 多卡间重复保存的模型状态 | 需要考虑通信开销、权重收集峰值和分片粒度 |

如果第一次更新参数时显存突然增加，检查 Adam 是否刚为可训练参数创建了一阶矩和二阶矩。如果只在长对话上出错，先看同批样本的补齐比例，再分别测量输出投影前后的显存占用，区分激活和 logits 带来的开销。

<span id="12-从能验证的小配置开始"></span>

<span id="12-单卡-qlora-配置与验证步骤"></span>

## 12. 单卡 QLoRA 微调的训练配置与验证步骤

<span id="121-单卡-qlora-起步示例"></span>

### 12.1 使用 NF4 和 LoRA 微调 Qwen3-8B

下面用 Qwen3-8B 将前面讨论的量化、低秩微调和梯度累积结合起来。为了便于定位问题，初次训练只取少量样本，限制序列长度，并使用常规的 `nll` 损失。确认数据和梯度正常后，再逐项尝试样本打包、算子融合和激活卸载。运行示例需要支持 BF16 和相应 bitsandbytes 后端的 GPU。

```python
import torch
from datasets import load_dataset
from peft import LoraConfig
from transformers import BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer

quantization_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True,
)

training_args = SFTConfig(
    output_dir="qlora-smoke",
    max_length=512,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=4,
    max_steps=2,
    learning_rate=1e-4,
    bf16=True,
    loss_type="nll",
    packing=False,
    gradient_checkpointing=True,
    model_init_kwargs={"dtype": torch.bfloat16},
    report_to="none",
)

trainer = SFTTrainer(
    model="Qwen/Qwen3-8B",
    args=training_args,
    train_dataset=load_dataset("trl-lib/Capybara", split="train[:16]"),
    quantization_config=quantization_config,
    peft_config=LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=["q_proj", "v_proj"],
        task_type="CAUSAL_LM",
    ),
)
trainer.model.config.use_cache = False
trainer.model.print_trainable_parameters()
trainer.train()
```

这段代码运行后，可以用前文的三个结果核对配置。

- **训练了哪些参数？** 这里传给 `SFTTrainer` 的是模型名称，训练器会按 `quantization_config` 加载 4-bit 基模型，再给 Q 和 V 投影添加 LoRA。`print_trainable_parameters()` 应显示第 4 节算出的 7,667,712 个可训练参数。若传入已实例化的模型，需要在加载时完成量化，训练器会忽略这里的量化参数。
- **实际处理了几条样本？** 从训练集取出 16 条样本，单卡每次处理 1 条，累积 4 次梯度后更新参数。按[第 1.1 节](#gradient-accumulation-example)的公式，完成两次更新只用到 $1\times4\times2=8$ 条样本。
- **哪些 token 参与了训练？** 示例沿用 `messages` 的默认设置，用户提问和助手回答都参与损失计算。如果只训练助手回答，先核对模板生成的助手标记，再设置 `assistant_only_loss=True`。

<span id="122-每次只改一类变量"></span>

<span id="122-数据梯度与显存的逐项验证"></span>

<span id="122-先检查数据和梯度再测显存"></span>

### 12.2 如何验证训练结果并测量显存峰值

1. 解码几条实际输入，核对提示词、回答和 EOS 对应的标签，确认对齐后仍有有效目标。
2. 训练几步，检查损失是否为有限值、可训练参数是否获得梯度，以及保存的适配器能否重新加载。
3. 等优化器完成状态初始化后，记录显存峰值（allocated 和 reserved）以及每秒处理的有效目标 token 数。为避免 CUDA 异步执行影响计时，在计时前后都要同步 CUDA。
4. 每次只调整一个设置，例如增大序列长度、开启 Packing、分块计算损失或启用 Liger。更换损失实现时比较损失和梯度，开启 Packing 后检查样本边界。
5. 在独立验证集上比较优化前后的模型表现，排查截断、掩码错误或跨样本信息泄漏造成的影响。

如果改用多卡全参数微调，可以按[第二篇 ZeRO](/posts/2026-06-15-llm-mem-opt-4-zero/)中的方法估算每张卡的常驻状态，并为临时收集的权重、激活和通信缓冲预留空间。

<a id="13-系列总结"></a>

<span id="13-从这篇走向下一步"></span>

<span id="13-小结与后续训练方法"></span>

<span id="13-小结先保证训练正确再减少显存"></span>

## 13. 小结：显存优化前后如何验证训练目标的一致性

最后回到第 3 节的两条独立问答 C 和 B。开启 Packing 后，如果训练速度变快、损失也下降得更快，我会先检查一个问题：更换 C 的内容，会不会改变模型对 B 的预测？

固定模型权重和问答 B，关闭 dropout。先用原来的 C 和 B 做一次前向计算，再把 C 换成另一条 token 数相同的问答，重新计算 B 的预测分数。保持长度相同，可以让 B 在两次计算中的起始位置保持一致。

如果两个样本相互隔离，B 的预测分数应当在数值误差范围内保持一致。若差异明显，就要检查注意力后端是否识别了样本边界。确认模型仍在学习预期的内容后，再比较显存峰值、吞吐量和验证集表现，才知道这次优化是否值得。

微调完成后，推理阶段无需再保存梯度和优化器状态，但随着对话变长，KV Cache 会持续占用更多显存。下一篇[《大模型显存（四）：如何估算推理显存并排查显存不足》](/posts/2026-06-13-llm-mem-opt-2-inference/)将分析输入处理和逐步生成阶段的显存开销。如果希望继续了解偏好对齐，也可以阅读 [RLHF、PPO 与 DPO](/posts/2025-12-05-a-series-on-llm-training-i/)。

## 参考资料

- [TRL v1.14.1 release](https://github.com/huggingface/trl/releases/tag/v1.14.1)
- [固定版本 SFTConfig](https://github.com/huggingface/trl/blob/v1.14.1/trl/trainer/sft_config.py)、[SFTTrainer](https://github.com/huggingface/trl/blob/v1.14.1/trl/trainer/sft_trainer.py)、[SFT 测试](https://github.com/huggingface/trl/blob/v1.14.1/tests/test_sft_trainer.py)
- [固定版本显存优化指南](https://github.com/huggingface/trl/blob/v1.14.1/docs/source/reducing_memory_usage.md)（其 PEFT/VLM 的 chunked loss 描述与实现有分歧，见第 6 节）
- [固定版本 GRPOConfig](https://github.com/huggingface/trl/blob/v1.14.1/trl/trainer/grpo_config.py)
- Hu et al. *LoRA: Low-Rank Adaptation of Large Language Models*. ICLR 2022. [arXiv:2106.09685](https://arxiv.org/abs/2106.09685)
- Dettmers et al. *QLoRA: Efficient Finetuning of Quantized LLMs*. NeurIPS 2023. [arXiv:2305.14314](https://arxiv.org/abs/2305.14314)
- [Transformers bitsandbytes 量化说明](https://huggingface.co/docs/transformers/en/quantization/bitsandbytes)
- [Liger Kernel](https://github.com/linkedin/Liger-Kernel)
- [vLLM Sleep Mode](https://docs.vllm.ai/en/latest/features/sleep_mode/)

<details class="image-credits" data-pagefind-ignore>
<summary>配图来源与许可</summary>

1. [标签对齐](https://huggingface.co/docs/trl/sft_trainer)，Hugging Face TRL（[Apache-2.0 许可](https://github.com/huggingface/trl/blob/main/LICENSE)）。根据示例重绘，[查看原图](/images/llm-series/sourced/trl-sft-figure.png)。
2. [截断](https://huggingface.co/docs/trl/reducing_memory_usage)，Hugging Face TRL（[Apache-2.0 许可](https://github.com/huggingface/trl/blob/main/LICENSE)）。根据示例重绘，[查看原图](/images/llm-series/sourced/trl-why-you-should-truncate.png)。
3. [样本拼接](https://huggingface.co/docs/trl/reducing_memory_usage)，Hugging Face TRL（[Apache-2.0 许可](https://github.com/huggingface/trl/blob/main/LICENSE)）。根据示例重绘，[查看原图](/images/llm-series/sourced/trl-packing-3.png)。
4. Edward J. Hu 等，[LoRA，Figure 1](https://arxiv.org/html/2106.09685v2#S1.F1)，添加中文标注，[原始 SVG](/images/llm-series/sourced/mt-lora-original.svg)。
5. [批内展平](https://huggingface.co/docs/trl/reducing_memory_usage)，Hugging Face TRL（[Apache-2.0 许可](https://github.com/huggingface/trl/blob/main/LICENSE)）。根据示例重绘，[查看原图](/images/llm-series/sourced/trl-padding-free.png)。
6. PyTorch Foundation，[Current and New Activation Checkpointing Techniques](https://pytorch.org/blog/activation-checkpointing-techniques/)，添加中文标注，[查看原图](/images/llm-series/sourced/mt-activation-checkpoint-original.png)。

</details>
