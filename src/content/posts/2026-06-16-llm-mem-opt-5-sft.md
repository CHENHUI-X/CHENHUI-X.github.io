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

一个 7B 模型用 BF16 保存权重，约占 14 GB 显存。把它加载到一张 24 GB 的显卡上，似乎还有 10 GB 的余量。但如果直接用 Adam 做全参数微调，仅梯度和优化器状态就可能远远超过这部分余量。即使改用 LoRA，原本可以训练的短对话换成长文本后，显存也可能再次不足。

这两种情况都发生在监督微调（SFT）中，原因却不同。前者的主要开销来自需要更新的模型参数，后者则与序列长度有关。序列越长，模型在前向计算中产生的激活越多，计算损失时需要处理的预测结果也越多。**判断应该优化哪一部分，既要知道显存用在了哪里，也要知道这些数据在训练的哪个阶段同时存在。**

在这个系列的[第一篇](/posts/2026-06-12-llm-mem-opt-1-fundamentals/)中，我们估算了训练所需的显存，[上一篇](/posts/2026-06-15-llm-mem-opt-4-zero/)则介绍了 ZeRO 如何在多张显卡之间分摊模型状态。本篇以单卡上的对话微调为例，从一条训练样本如何参与损失计算讲起，分析不同阶段的显存开销，最后给出一份 QLoRA 训练配置。样本打包时会用到 FlashAttention，具体原理见[第五篇](/posts/2026-06-14-llm-mem-opt-3-flashattention/)。

文中的配置和实现以 [TRL v1.14.1](https://github.com/huggingface/trl/releases/tag/v1.14.1) 为准。复现实验时，建议同时记录 Transformers、PEFT、bitsandbytes、PyTorch、CUDA 和注意力算子的版本，方便排查兼容性问题。

<span id="0-消费级单卡-sft-7b-的工程难题"></span>

<span id="0-单卡微调-7b-模型的显存需求"></span>

<span id="0-单卡微调-7b显存花在哪里"></span>

## 0. 单卡全参数微调 7B 模型需要多少显存

沿用[显存基础](/posts/2026-06-12-llm-mem-opt-1-fundamentals/)中的混合精度 Adam 配置，模型在前向和反向计算中使用低精度权重和梯度，每个参数分别占用 2 字节。为了更新参数，优化器还要保存 FP32 主权重，以及梯度的一阶矩和二阶矩，每项各占 4 字节。因此，一个参数对应的训练状态合计占用 $2+2+4+4+4=16$ 字节。

对于 70 亿个参数的模型，这些状态共占用 $7\times10^9\times16=112\times10^9$ 字节，即 **112 GB（约 104.3 GiB）**。这已经超过了 24 GB 的显存容量，尚未计入前向激活和计算过程中产生的临时张量。如果更换优化器或调整存储精度，需要按照实际保存的状态及其精度重新估算。

单卡训练时，无法通过 ZeRO 将这些状态分摊到其他显卡。除了将部分数据卸载到 CPU 或 NVMe，还可以根据显存开销的来源选择相应的优化方法。

- LoRA 通过减少**可训练参数**来降低显存开销。它 冻结基模型，只训练新增的低秩矩阵，从而减少**梯度和优化器状态**的存储开销。QLoRA 在此基础上进一步压缩基模型权重。
- 对于**输入序列**，截断（Truncation）限制单条样本的长度，样本打包（Packing）和批内展平（Padding-Free）则减少因样本长短不一而产生的补齐开销。
- 在**词表投影与损失计算**阶段，Chunked NLL 分块计算预测分数，Liger Kernel 通过融合算子减少中间张量。
- **反向传播所需的激活**可以部分暂存到主机内存，也可以在反向传播时重新计算。

<span id="1-sft-trainer-快速入门"></span>

<span id="1-先用-sfttrainer-跑通一次训练"></span>

## 1. 使用 SFTTrainer 进行对话模型的监督微调

<span id="11-一个小模型的起点"></span>

<span id="11-小模型训练示例"></span>

### 1.1 使用 Qwen3-0.6B 验证训练流程

在对话模型的监督微调中，每条样本包含用户的问题和示范回答。分词器将文本转换为 token 序列，模型根据每个位置及其之前的内容预测下一个 token。损失函数比较模型的预测和样本中的目标 token，得到训练损失（loss）。随后，模型通过反向传播计算梯度，优化器根据梯度更新参数。

模型权重会在下一批样本的计算中继续使用，而前向计算产生的许多中间结果只需保存到相应的反向计算完成。这些中间结果称为**激活**。一次处理的样本越多、序列越长，通常就需要同时保存越多激活。

下面在支持 BF16 的 GPU 上，以 Qwen3-0.6B 为例进行两次参数更新。示例显式选择常规损失函数 `nll`，以便与第 6 节的分块计算比较。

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

`train[:8]` 选取训练集中的前 8 条对话，`per_device_train_batch_size=1` 表示每张卡每次处理 1 条。由于 `max_steps=2` 限制的是优化器更新次数，训练会在第二次更新后结束，无需遍历这 8 条样本。训练结果保存在 `sft-smoke` 目录下，`report_to="none"` 则关闭外部实验记录。

这次短训练的目的是确认数据能够正常读取，损失和梯度也能正常计算。按照 TRL 的[默认配置](https://github.com/huggingface/trl/blob/v1.14.1/trl/trainer/base_config.py)，未指定 FP16 时会启用 BF16，激活重算也默认开启。`SFTTrainer` 负责分词、应用对话模板、截断和组批，实际参与损失计算的文本范围则由训练标签决定。

<span id="gradient-accumulation-example"></span>

<span id="每次放两条为什么也能完成八条样本的一次更新"></span>

#### 梯度累积如何减小单次前向计算的显存开销

单张显卡在一次前向和反向计算中处理的一组样本称为微批次（microbatch）。假设每张卡的微批次大小为 $b$，每累积 $A$ 个微批次的梯度才更新一次参数，共有 $D$ 张显卡参与数据并行。如果每个微批次都包含 $b$ 条样本，一次参数更新对应的有效批次大小 $B_{\mathrm{effective}}$ 为

$$
B_{\mathrm{effective}}=bAD.
$$

在单卡上取 $b=2,A=4,D=1$，一次更新对应 8 条样本。模型每处理完两条样本，就释放本次反向传播已经用完的激活，并将梯度累加到同一组参数上。等四个微批次全部处理完，优化器再更新一次参数。整个过程中，Adam 只需维护一份优化器状态。

梯度累积之所以能实现一次大批量更新，关键在于**所有微批次都使用更新前的同一组参数**。以线性模型 $y=wx$ 为例，设目标值为 0，单条样本的损失为 $L=(wx)^2/2$，对 $w$ 求导可得 $wx^2$。当 $w=1$ 时，输入 $x=1$ 和 $x=3$ 对应的梯度分别为 1 和 9。

将两条样本的损失分别记作 $L_1$ 和 $L_2$。如果训练目标是最小化平均损失，分别对 $L_1/2$ 和 $L_2/2$ 做反向传播，累积得到的梯度为 $(1+9)/2=5$，与直接对 $(L_1+L_2)/2$ 求导的结果相同。如果在处理完第一条样本后立即更新参数 $w$，第二条样本的梯度就会基于新的 $w$ 计算，结果也会随之改变。

在有效批次大小相同的前提下，梯度累积通过减小微批次来降低激活的显存峰值。如果每次仍处理两条样本，只将累积次数从 4 增加到 8，一次更新就会覆盖 16 条样本，每次前向计算却仍需保存两条样本的激活。后续的前向计算还会与之前累积的梯度同时占用显存。因此，当单条长文本就足以耗尽显存时，需要考虑缩短序列或减少激活的存储开销。

将这个例子推广到语言模型时，还要确定平均损失的计算单位。假设两个微批次分别有 10 个和 90 个有效目标 token，各自的平均损失为 1 和 3。若希望每个有效目标权重相同，整个批次的平均损失应为 $(10\times1+90\times3)/100=2.8$。如果直接对两个均值取平均，结果为 2，相当于让前一个微批次中每个目标的权重变成后一个微批次的 9 倍。

因此，按 token 计算平均损失时，应以一次参数更新中所有微批次的有效目标总数为分母。多卡训练需要合计各卡的有效目标数，最后一个批次不足时则按实际数量计算。具体实现可以参考 [Accelerate 的梯度累积示例](https://huggingface.co/docs/accelerate/usage_guides/gradient_accumulation)。上面的推导假设各条样本独立计算，实际训练中的跨样本统计、随机操作和浮点误差也会影响两种计算方式的一致性。

<span id="12-数据格式不等于损失范围"></span>

<span id="12-数据格式与参与监督的-token"></span>

<span id="12-数据怎么写哪些-token-计算-loss"></span>

### 1.2 训练数据的组织方式如何影响监督范围

有效目标 token 的数量取决于样本中哪些部分参与损失计算。下面用同一个主题展示 `SFTTrainer` 支持的三种常见数据格式。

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

即使文本内容相同，训练器也会根据数据格式选择不同的默认监督范围。

- **语言建模数据**使用 `text` 或 `messages` 字段，默认对全部有效目标计算损失。因此，第二个例子中用户提出的问题也在监督范围内。
- **提示与补全数据**使用 `prompt` 和 `completion` 两个字段，默认只对 `completion` 计算损失。也可以通过 `completion_only_loss=True` 显式指定这一行为。
- **多轮对话数据**如果只需要监督助手的回答，可以设置 `assistant_only_loss=True`，前提是对话模板能够标记助手回复所对应的 token。

两个选项同时开启时，只有同时属于 completion 和助手回复的 token 才计入损失。确定[监督范围](https://github.com/huggingface/trl/blob/v1.14.1/docs/source/sft_trainer.md)后，建议打印一条应用过对话模板的样本，核对问题、回答和结束符对应的标签。

<span id="13-shiftpadding-mask-和-response-mask-各管什么"></span>

<span id="13-标签对齐注意力掩码与损失掩码"></span>

<span id="13-标签怎样错位三种-mask-分别管什么"></span>

### 1.3 下一 token 的标签对齐与三种掩码的作用

模型在位置 $t$ 的输出用于预测位置 $t+1$ 的 token $x_{b,t+1}$。因此，计算损失时，需要将当前位置的预测分数与下一个位置的标签对齐。

设一个批次有 $B$ 条长度为 $S$ 的序列，第 $b$ 条序列为 $x_{b,0},\ldots,x_{b,S-1}$。用 $\theta$ 表示模型参数，$p_\theta$ 表示模型给出的下一 token 的条件概率。掩码 $m_{b,t+1}\in\{0,1\}$ 表示目标位置是否参与监督，取 1 时计入损失，取 0 时忽略。令 $\log$ 表示自然对数，则平均损失为

$$
\mathcal L_{\mathrm{SFT}}
=-\frac{1}{N_{\mathrm{valid}}}
\sum_{b=1}^{B}\sum_{t=0}^{S-2}
m_{b,t+1}\log p_\theta(x_{b,t+1}\mid x_{b,\le t}),
\qquad
N_{\mathrm{valid}}=\sum_{b=1}^{B}\sum_{t=0}^{S-2}m_{b,t+1}.
$$

式中 $N_{\mathrm{valid}}$ 是对齐后参与监督的目标 token 总数。例如，只监督两个位置，模型给正确目标分配的概率分别为 $0.5$ 和 $0.25$，平均损失就是 $-(\log0.5+\log0.25)/2\approx1.040$。即使再补齐 10 个位置，只要这些位置的掩码为 0，分子和分母就都不会改变。如果整批样本都没有有效目标，分母将为 0，此时需要检查截断和标签设置。

下面是一条只对助手回答和结束符计算损失的样本。为便于对照，示例用文字代替每个位置的 token ID。

```text
input_ids:       [BOS, 问题, 回答1, 回答2, EOS, PAD]
labels:          [-100, -100, 回答1, 回答2, EOS, -100]
attention_mask:  [1,    1,    1,     1,     1,   0]
```

BOS、EOS 和 PAD 分别表示序列开始、序列结束和补齐标记。模型读到「问题」时预测「回答1」，读到「回答2」时预测 EOS。因果语言模型的损失函数已经将 `logits[:, :-1, :]` 与 `labels[:, 1:]` 对齐，因此准备数据时应让标签与对应的输入 token 保持同一位置。上例中只有回答1、回答2 和 EOS 这 3 个有效目标。

这条样本中的「问题」需要作为回答的上下文，但它本身不参与损失计算。要理解这个区别，需要区分三种掩码。

- **因果掩码**（Causal mask）限制每个位置只能关注当前位置和前文。
- **补齐掩码**（Padding attention mask）阻止真实 token 关注补齐位置，对应示例中 `attention_mask` 末尾的 0。
- **损失掩码**（Loss mask）决定哪些目标参与监督。上例将「问题」对应的标签设为 `-100`，交叉熵会忽略这个目标，但模型仍能从输入中读取问题。

如果 PAD 和 EOS 共用一个 token ID，应根据实际补齐位置屏蔽标签。直接屏蔽所有等于该 ID 的标签，会同时排除回答末尾的 EOS，使模型失去预测结束符的训练信号。

![SFT 标签对齐示例，位置 0 至 8 的预测分数分别对应位置 1 至 9 的标签](/images/llm-series/trl-sft-figure-zh.svg)

上图以长度为 10 的序列为例。矩阵的每一列对应一个输入位置，每一行对应词表中的一个候选 token。位置 0 至 8 的预测分数分别与位置 1 至 9 的标签配对，因此首个标签和最后一列分数都不参与配对。对齐后，损失函数还会忽略标签值为 `-100` 的位置，只对有效目标计算交叉熵。

<span id="2-truncation控制单条样本的长度"></span>

## 2. 序列截断（Truncation）与批内补齐开销

<span id="21-为什么需要"></span>

<span id="21-长样本造成的-padding-开销"></span>

<span id="21-一条长样本为什么会增加整批开销"></span>

### 2.1 最长样本如何影响整个批次的显存占用

采用动态补齐（dynamic padding）时，训练器会将同一批次内的短序列补齐到最长序列的长度。如下图所示，8 条样本中有 7 条的长度都不超过 8 个 token，但由于第 5 条样本长达 15 个 token，整个批次都需要按照 15 个 token 的长度分配空间。

![8 条样本的长度上限从 15 降至 8，减少了 49 个补齐位置，同时截去了 7 个真实 token](/images/llm-series/trl-truncation-zh.svg)

- **截断前（上图）**，整个批次共占 $8\times15=120$ 个位置。其中只有 58 个位置存放真实内容（蓝色），其余 62 个都是补齐标记（黄色），约占 52%。
- **截断后（下图）**，长度上限改为 8，整个批次只需分配 64 个位置，其中 13 个用于补齐，占比降至约 20%。

上图的虚线标出了截断位置。7 条较短的样本各减少 7 个补齐位置，合计减少 49 个。第 5 条样本也缩短了 7 个位置，但截去的是原始内容。如果这部分恰好包含回答的结尾，模型就失去了相应的训练目标。为了保留完整的回答，可以将长度相近的样本分到同一批，或者让特别长的样本单独组成一个批次。

<span id="22-配置与取舍"></span>

<span id="22-设置长度上限并检查有没有截掉答案"></span>

### 2.2 如何设置长度上限并检查截断后的训练标签

```python
from trl import SFTConfig

training_args = SFTConfig(max_length=2048)
```

TRL v1.14.1 默认保留序列开头，截去超出 `max_length` 的尾部内容。设置长度上限前，我建议先对应用过对话模板的样本统计 token 数量，参考长度分布的第 90 和第 95 百分位数（P90、P95）选择候选值。随后抽查超过上限的样本，确认截断后是否保留了最后一轮回答、代码结尾和 EOS。

上例将长度上限设为 2048。如果只对助手回答计算损失，而历史对话和当前问题已经占用 2048 个 token，截断就会删除整个回答。此时输入序列虽然达到了长度上限，标签却全部为 `-100`，样本没有提供任何有效监督。针对这类数据，可以缩短历史对话、提高长度上限，或将长对话切分为各自包含问题和回答的片段，再过滤掉仍无有效目标的样本。

<span id="3-packing把短样本放进同一个窗口"></span>

## 3. 样本打包（Packing）与独立样本的注意力隔离

<span id="31-先看目的再看边界"></span>

<span id="31-窗口利用率与样本隔离"></span>

<span id="31-把窗口填满但别让独立样本互相看见"></span>

### 3.1 多条样本共享一个窗口时如何保留上下文边界

当一个批次中有大量短样本时，逐条补齐会占用不少空间。以长度分别为 900、700 和 400 个 token 的三条样本为例，按最长样本补齐需要分配 $3\times900=2700$ 个位置，其中 700 个用于补齐。采用 Packing 后，三条样本可以共享一个长度上限为 2048 的窗口，实际内容占 2000 个位置，窗口还剩 48 个位置。

![在长度为 7 的窗口中打包样本，短样本 C 和 B 共享一个窗口，长样本 E 拆成三个片段](/images/llm-series/trl-packing-zh.svg)

上图用 A 到 H 表示 8 条样本，每个窗口最多容纳 7 个 token。左图对每条样本单独截断和补齐，右图则将长样本分段，并把长度合适的短样本拼接到同一个窗口中。

- **短样本 C 和 B** 分别包含 4 个和 3 个 token。左图为每条样本分配一个窗口，共有 7 个灰色空位。右图将两条样本拼接后，恰好占满一个窗口。
- **长样本 E** 包含 15 个 token。左图截去了末尾的 8 个 token，右图则将样本拆成长度分别为 7、7、1 的三个片段。虽然保留了全部文字，但分段计算注意力时，后续片段无法利用前一段的上下文。

如果 C 和 B 分别代表两条独立问答，我们希望打包前后每条回答能使用的上下文保持一致。仅在两者之间插入 EOS，普通因果注意力仍允许 B 访问 C 的内容。因此，既要**按段计算注意力**，又要**屏蔽后一段的首个标签**，避免模型根据 C 的结尾预测 B 的开头。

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

上例使用 `bfd` 策略，要求模型和显卡支持 FlashAttention 2，并已安装相应的算子。TRL v1.14.1 提供的三种策略主要在超长序列的处理方式和样本边界的保留方式上有所区别。

| 打包策略 | 超长序列的处理方式 | 对样本边界的影响 |
|------|----------------|------------|
| `bfd` | 截断超出窗口上限的内容 | 保留各段长度，用于恢复样本边界 |
| `bfd_split` | 将超长序列拆分成多个片段后打包 | 各片段独立计算注意力 |
| `wrapped` | 拼接成连续的 token 流，再按窗口长度切分 | 窗口边界可能落在样本内部，窗口内的样本也不再相互隔离 |

选用 `bfd` 或 `bfd_split` 时，[SFTTrainer](https://github.com/huggingface/trl/blob/v1.14.1/trl/trainer/sft_trainer.py) 会自动开启第 7 节介绍的 Padding-Free。组批时，数据整理器（collator）根据 `seq_lengths` 记录的各段长度，分别为每段生成从 0 开始的位置编号。

例如，两段序列的长度分别为 3 和 2，拼接后的 `position_ids` 就是 `[0,1,2,0,1]`。数据整理器将两个位置编号为 0 的段首标签设为 `-100`，支持变长序列的 FlashAttention 则根据这些边界分段计算注意力。如果注意力后端忽略了边界信息，即使重置了位置编号，后一条样本仍能读取前文。

[`wrapped`](https://github.com/huggingface/trl/blob/v1.14.1/trl/data_utils.py) 适合将文档视为连续文本流的训练任务，独立问答通常采用前两种策略。多卡训练时还需注意，TRL v1.14.1 在启用上下文并行（`cp_size > 1`）后无法保留打包所需的注意力边界，因此禁止同时开启 Packing。

<span id="4-peftlora只训练少量新增参数"></span>

## 4. 参数高效微调（PEFT）：LoRA 如何减少可训练参数

前面几节主要讨论了如何减少单批样本的显存开销。如果仅模型的训练状态就已经超过了显卡容量，还需要减少参与更新的参数。LoRA 是一种常用的参数高效微调方法，它冻结原有权重，只学习一个低秩的权重增量。

设线性层的输入为列向量 $x\in\mathbb R^{d_{\mathrm{in}}}$，权重为 $W\in\mathbb R^{d_{\mathrm{out}}\times d_{\mathrm{in}}}$。标准 LoRA 冻结 $W$，用两个较小的矩阵 $A$ 和 $B$ 表示权重增量，微调后的等效权重为

$$
W'=W+\frac{\alpha}{r}BA,\qquad
A\in\mathbb R^{r\times d_{\mathrm{in}}},\quad
B\in\mathbb R^{d_{\mathrm{out}}\times r}.
$$

其中，$r$ 是两个矩阵相乘时的中间维度，$\alpha$ 对应配置中的 `lora_alpha`。例如，设置 `r=16, lora_alpha=32` 时，标准 LoRA 的缩放系数 $\alpha/r$ 为 2。

![LoRA 冻结蓝色的预训练权重，训练橙色低秩分支中的 A 和 B，再将两条分支的输出相加。](/images/llm-series/annotated/mt-lora-zh.webp)

如图所示，输入 $x$ 同时经过两条分支。左侧的基模型分支使用冻结的权重计算 $Wx$，右侧的 LoRA 分支先用 $A$ 将输入投影到 $r$ 维，再用 $B$ 将结果映射到输出维度。两条分支合并后的输出为 $Wx+(\alpha/r)B(Ax)$，因此训练时无需在每一步显式构造完整的 $W'$。[LoRA 论文](https://arxiv.org/abs/2106.09685)的示意图省略了缩放系数，这里采用标准 LoRA 的定义，rsLoRA 等变体的缩放方式有所不同。

我们可以用一个 $4\times4$ 的矩阵来理解**低秩约束**。当 $r=1$ 时，$A$ 只有一行，$B$ 只有一列，两者共有 8 个参数。虽然乘积 $BA$ 包含 16 个元素，但它的每一行都是同一个行向量 $A$ 的倍数。推广到一般情况，$BA$ 的秩最多为 $r$。增大 $r$ 能让权重增量表达更多独立的变化方向，同时也会增加可训练参数的数量。

图中两个矩阵的初始化方式也值得注意。论文从正态分布中随机初始化 $A$，PEFT 的线性层默认采用 Kaiming 均匀初始化，两种做法都将 $B$ 初始化为零。这样，初始增量 $BA$ 为零，模型的输出与添加 LoRA 之前完全相同。

如果将 $A$ 和 $B$ 同时初始化为零，也能保持原有输出，但会影响梯度传播。设 $c=\alpha/r$，$G=\partial L/\partial W'$，根据 $W'=W+cBA$ 应用链式法则可得

$$
\frac{\partial L}{\partial A}=cB^\top G,\qquad
\frac{\partial L}{\partial B}=cGA^\top.
$$

第一次反向传播时，$B=0$，因此 $A$ 的损失梯度为零。由于 $A$ 有随机初值，$B$ 仍可能获得非零梯度。待 $B$ 更新后，$A$ 也有机会获得非零梯度。如果两个矩阵的初值都为零，则两式右侧始终为零，优化器无法通过损失梯度更新这条分支。

用一维的例子可以直接算出前后两步的差别。取 $c=1$、$W=0$、$a=2$、$b=0$，输入和目标均为 1，损失为 $(ba-1)^2/2$。初始输出为 0，对 $a,b$ 的梯度分别为 0 和 $-2$。使用学习率为 0.1 的普通 SGD 更新一次后，$a$ 仍为 2，$b$ 变为 0.2，输出也随之变为 0.4。此时再对 $a$ 求导，梯度就是 $(0.4-1)\times0.2=-0.12$。

回到显存开销，LoRA 将单个线性层需要更新的权重数量从 $d_{\mathrm{out}}d_{\mathrm{in}}$ 减少至 $r(d_{\mathrm{in}}+d_{\mathrm{out}})$。对于一个 $4096\times4096$ 的方阵，取 $r=16$，可训练参数量就从 16,777,216 个降至 131,072 个，仅占原来的 **0.78125%**。下面将这一配置应用到注意力层的 Q 和 V 投影。

```python
from peft import LoraConfig

lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules=["q_proj", "v_proj"],  # 这里采用 Qwen 的层名
    task_type="CAUSAL_LM",
)
```

以第 12 节使用的 [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B/blob/main/config.json) 为例，Q 和 V 的输入维度都是 4096，每个注意力头的维度为 128，但两者的头数不同。

- Q 有 32 个头，输出维度为 $32\times128=4096$，因此 Q 投影正好对应上面的方阵，每层新增 131,072 个参数。
- V 有 8 个头，输出维度为 $8\times128=1024$，因此 V 分支每层新增 $16\times(4096+1024)=81{,}920$ 个参数。

仅对 36 层中的 Q 和 V 投影使用 LoRA，可训练参数总数为 $36\times(131{,}072+81{,}920)=7{,}667{,}712$。如果同时训练偏置项（bias），或通过 `modules_to_save` 指定其他可训练层，参数量还会增加。

冻结基模型后，大部分权重不再需要梯度和优化器状态，但权重本身仍占用显存。为了计算较早层中 LoRA 分支的梯度，反向传播还要经过后续的冻结层，因此仍需保存部分激活，[第一篇的两层算例](/posts/2026-06-12-llm-mem-opt-1-fundamentals/#saved-activations-chain-rule)演示了这一过程。这也解释了开头提到的现象，使用 LoRA 后，序列变长仍可能使激活占用的显存超过剩余容量。

第 12 节的训练示例将初始学习率设为 `1e-4`，正式训练时可以根据验证集表现调整。

<span id="41-qlora存储精度与计算精度要分开"></span>

<span id="41-qlora-的量化存储与浮点计算"></span>

<span id="41-qlora基模型用-4-bit-存储lora-用浮点数训练"></span>

### 4.1 QLoRA 如何进一步压缩冻结的基模型权重

当基模型权重本身就占用了大部分显存时，可以采用 QLoRA，以 4 bit 存储基模型中的大矩阵。前向计算和反向传播需要用到这些权重时，再按需反量化。例如，[bitsandbytes](https://huggingface.co/docs/transformers/en/quantization/bitsandbytes) 中的 `bnb_4bit_compute_dtype=torch.bfloat16` 指定的是量化线性层的计算精度。

仍以 7B 模型为例。假设全部权重都按 4 bit 编码，权重编码本身占用 $7\times10^9\times4/8=3.5\times10^9$ 字节，即 3.5 GB。实际加载时还需要为每组权重的量化常数、未量化的层以及临时工作区预留空间。LoRA 分支继续使用浮点数训练，优化器为这些可训练参数保存状态，激活的大小则取决于序列长度和计算精度等因素。

[QLoRA 论文](https://arxiv.org/abs/2305.14314)的作者在一张 48 GB 的显卡上微调了 65B 模型。他们采用 NF4 对近似服从正态分布的权重进行编码，并对量化常数再次量化（Double Quantization），平均每个参数额外节省约 0.37 bit。为应对训练过程中短暂的显存峰值，他们还使用了分页优化器（Paged Optimizers），借助统一内存在显存和主存之间迁移优化器状态。

关于量化原理，可以参考[量化：基础与进阶推导](/posts/2026-05-16-llm-quantization-guide/)。第 12 节将演示如何在单卡微调中使用 NF4 和双重量化。


<span id="5-liger-kernel减少算子中间张量"></span>

## 5. Liger Kernel 如何通过算子融合减少中间张量

[Liger Kernel](https://github.com/linkedin/Liger-Kernel) 为大模型训练提供了多种基于 Triton 的算子，涵盖 RMSNorm、RoPE、SwiGLU 和融合交叉熵等计算。将相邻的计算步骤融合后，部分中间结果可以直接在片上存储中复用，从而减少显存读写和临时张量的分配。

```python
training_args = SFTConfig(use_liger_kernel=True, loss_type="nll")
```

例如，在支持融合交叉熵的模型上，Liger 可以将输出投影与交叉熵合并计算，避免完整保存所有位置的词表分数。实际收益取决于模型支持哪些融合算子，测量吞吐量和显存峰值前应确认哪些算子已被替换。在 TRL v1.14.1 中，启用 Liger 后默认使用 `nll`，同时指定 `chunked_nll` 会导致训练器报错。

<span id="6-chunked-nll不要一次生成所有位置的-logits"></span>

<span id="6-chunked-nll分块计算-logits-与损失"></span>

## 6. 分块计算负对数似然（Chunked NLL）

<span id="61-大词表为什么占显存"></span>

### 6.1 词表大小如何影响输出层的显存开销

模型的输出层（LM head）将每个位置的隐藏状态投影到词表空间，为每个候选 token 生成一个分数（logit）。如果一次性计算整个批次的预测分数，就会得到形状为 `[B, S, V]` 的 logits 张量，三个维度依次表示批次大小、序列长度和词表大小。

以 Qwen3-8B 的词表为例，假设每批包含 4 条长度为 2048 的序列，以 BF16 存储每个分数，则 logits 的显存占用为

$$
B=4,\ S=2048,\ V=151936,\qquad
M_{\mathrm{logits}}=BSV\times2
=2{,}489{,}319{,}424\ \mathrm{byte}.
$$

仅 logits 就需要 **2.49 GB（2.32 GiB）** 显存。计算交叉熵时，部分实现还会将分数转为 FP32，反向传播也需要临时工作区。如果显存占用在计算损失时突然增加，就值得检查输出层是否一次生成了全部 logits。

<span id="62-分块做同一件事"></span>

<span id="62-分块计算与损失归一化"></span>

<span id="62-每次只算一块-logits再合并损失"></span>

### 6.2 按目标位置分块计算 logits 并合并损失

在这里，负对数似然（NLL）与标准交叉熵对应同一个训练目标。计算正确 token 的概率时，需要用到当前位置的整个词表来做归一化，但各个位置的损失可以独立计算。因此，我们可以沿序列位置分块，每次只为一部分位置生成完整的词表分数。

[TRL 的实现](https://github.com/huggingface/trl/blob/v1.14.1/trl/trainer/sft_trainer.py)将隐藏状态与下一位置的标签对齐后，把有效目标集中到前面，每 256 个位置执行一次输出投影。假设一个批次有 300 个有效目标，第一块包含 256 个，第二块包含剩余的 44 个。第二块中还可能包含标签为 `-100` 的位置，交叉熵会忽略这些标签。将两块的损失之和除以 300，就得到整个批次的平均损失。

为了避免反向传播前仍需保存所有分块的 logits，TRL 使用第 9 节介绍的激活重算，在反向传播时重新计算各块所需的中间结果。

设分块大小为 $C$，单次输出投影生成的分数就从 $BSV$ 个减少到最多 $CV$ 个。沿用上一节的词表大小，单块 logits 即使转为 FP32，也只占 $256\times151936\times4$ 字节，约 **148.4 MiB**。未启用 Liger 时，TRL v1.14.1 默认采用这种分块计算方式。

```python
training_args = SFTConfig(loss_type="chunked_nll", use_liger_kernel=False)
```

<span id="63-兼容性文档与代码存在分歧"></span>

<span id="63-哪些模型能用这一版文档和代码有出入"></span>

### 6.3 PEFT 和视觉语言模型使用分块损失的条件

TRL v1.14.1 的[显存优化指南](https://github.com/huggingface/trl/blob/v1.14.1/docs/source/reducing_memory_usage.md)将 PEFT 和视觉语言模型（VLM）列为不兼容，但同版本源码已经支持其中的部分配置，[官方测试](https://github.com/huggingface/trl/blob/v1.14.1/tests/test_sft_trainer.py)也比较了两种损失实现的计算结果和梯度。具体到某个模型，关键是输出层的实现方式。

例如，分块计算会直接读取 `lm_head` 的权重。如果给 `lm_head` 也添加了 LoRA 分支，直接读取权重就会遗漏该分支的增量，因此训练器会拒绝这种配置。第 12 节只对 Q 和 V 投影使用 LoRA，输出层保持不变。对于视觉语言模型，同样需要核对其输出层结构是否受支持。

在指南给出的 Qwen3-1.7B 测试中，相比常规损失计算，分块计算使单卡峰值显存下降约 30%，在 4 卡 FSDP2 配置下最高下降约 50%。测试自己的模型时，我建议固定模型权重和输入批次，分别使用 `nll` 和 `chunked_nll`，先核对两种方式算出的损失和可训练参数的梯度，再比较显存峰值。

<span id="7-padding-free减少组-batch-时的补齐"></span>

<span id="7-padding-free减少批内-padding"></span>

## 7. Padding-Free 如何通过批内展平减少补齐开销

第 3 节的 Packing 改变了样本在窗口中的组合方式。Padding-Free 则保留每个批次原有的样本组合，将批内不同长度的序列展平后送入模型，从而省去逐条补齐的开销。

![每批包含两条样本，批内展平后四个批次占用的总位置数从 74 降至 58](/images/llm-series/trl-padding-free-zh.svg)

如图所示，每批包含两条样本。以第三批为例，青色样本有 15 个 token，蓝色样本只有 4 个。常规组批需要将蓝色样本补齐到 15 个 token，因此两条样本共占 30 个位置，其中 11 个是灰色的补齐标记。展平后，两条样本只占 $15+4=19$ 个位置。按同样的方式计算，图中四个批次分别占用 12、13、19 和 14 个位置，总数从 74 降到 58。

图中的竖线标出了展平后同一批次内两条样本的边界。和第 3 节的样本打包一样，训练器需要使用支持分段计算的注意力后端，确保每条样本只能访问自己的上下文。

```python
training_args = SFTConfig(
    packing=False,
    padding_free=True,
    max_length=None,
    model_init_kwargs={"attn_implementation": "flash_attention_2"},
)
```

如果单独使用 Padding-Free，TRL v1.14.1 要求设置 `max_length=None`，因此需要在组批前处理超长样本。若同时设置了 `pad_to_multiple_of`，展平后的序列仍可能需要少量补齐以满足长度对齐要求。每批只有一条样本且未启用 Packing 时，原本就没有批内长度差异，通常无需额外开启 Padding-Free。

上述配置适用于 `SFTTrainer`。同版本的 `DPOTrainer` 在启用 Padding-Free 时会发出警告，并回退到普通的补齐方式。

<span id="8-activation-offloading把部分激活暂存到-cpu"></span>

## 8. 激活卸载（Activation Offloading）：用主机内存换取显存空间

反向传播依次处理各层，前向计算较早的层往往要等到反向传播接近结束时才会用到对应的激活。激活卸载利用这段间隔，将部分激活暂存到主机内存，等反向传播需要时再传回 GPU。

```python
training_args = SFTConfig(activation_offloading=True)
```

TRL 通过 [PyTorch 的 saved-tensor hooks](https://pytorch.org/tutorials/intermediate/autograd_saved_tensors_hooks_tutorial.html) 在保存和读取激活时安排传输。卸载减少了激活占用的显存，代价是增加了主机内存占用和 CPU 与 GPU 之间的传输量。如果数据传输能与计算重叠，GPU 的等待时间就会缩短。如果张量较大、传输带宽有限，重新计算激活反而可能比往返传输更快。

<span id="9-gradient-checkpointing用重算减少保存"></span>

<span id="9-gradient-checkpointing反向时重算激活"></span>

## 9. 激活检查点（Gradient Checkpointing）与反向重算

以一段前向计算 $h_0\to h_1\to h_2\to h_3$ 为例，假设反向传播需要用到 $h_1,h_2$。常规做法是从前向计算结束一直保存这两个中间结果，直到相应的反向计算完成。设置激活检查点后，只需保存这段计算的输入 $h_0$，反向传播到这一段时再从 $h_0$ 重新计算所需的中间结果。

![左侧的常规前向计算保存三个中间张量，右侧只保存检查点区域的输入，在反向传播时重新计算所需的中间结果。](/images/llm-series/annotated/mt-activation-checkpoint-zh.webp)

如图所示，左侧黑线表示有 3 个张量需要从前向阶段保存到反向阶段。右侧将黑框内的操作划为一个重算区域，只需保存该区域的 1 个输入张量。实际节省的显存取决于这些张量的大小，以及重算过程中额外分配的临时空间。如果显存峰值出现在重算区域之外的输出层，还可以结合第 6 节的分块损失计算。

```python
training_args = SFTConfig(gradient_checkpointing=True)
```

TRL v1.14.1 默认开启激活重算。常见的 $O(\sqrt L)$ 激活显存估算来自一种[分段策略](https://arxiv.org/abs/1604.06174)。假设模型有 $L$ 层，各层激活大小相近。将模型均分成约 $\sqrt L$ 段后，前向计算需要保存约 $\sqrt L$ 个段首输入，反向传播一次只重算一段，临时激活也只占约 $\sqrt L$ 层的空间。具体训练时，检查点的划分方式决定了这两部分开销的大小。

[重算结果应与原始前向计算一致](https://docs.pytorch.org/docs/2.8/checkpoint.html)。训练时通常会关闭推理用的 KV cache，还应留意随机数、原地修改和全局状态变化对计算结果的影响。PEFT 与 ZeRO-3 同时使用时，这版训练器会专门处理输入梯度和重算模式。调整 `use_reentrant=False` 等配置后，建议检查所有可训练参数是否获得了预期的梯度。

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

对于长度为 513 的序列，按 8 的倍数对齐只需补齐 7 个位置，长度就能达到 520。如果按 2048 的倍数对齐，则需要额外补齐 1535 个位置。虽然长度对齐能提高部分算子的执行效率，但新增的位置也会带来计算开销。比较不同设置时，可以固定输入样本，测量每秒处理的有效 token 数，判断算子加速能否抵消额外的补齐开销。

<span id="102-在线-rl生成与训练争抢显存"></span>

<span id="102-在线-rl-中的生成与训练显存"></span>

### 10.2 在线强化学习中生成与训练共用显卡时的显存管理

与直接使用示范回答的 SFT 不同，GRPO 等在线强化学习方法需要模型在训练过程中生成回答，再根据奖励更新参数。当生成和训练共用同一张显卡时，生成阶段的权重和缓存会影响参数更新时可用的显存。算法背景可参考[深度强化学习](/posts/2024-04-30-deep-reinforcement-learning/)。

在 ZeRO-3 下使用 Transformers 生成回答时，如果在生成前一次性收集完整权重，可能出现新的显存峰值。下面的配置关闭了这一步。

```python
from trl import GRPOConfig

training_args = GRPOConfig(
    use_vllm=False,
    ds3_gather_for_generation=False,
)
```

将 `ds3_gather_for_generation` 设为 `False` 可以减少一次性收集权重的显存开销，代价是生成速度下降。根据 [GRPOConfig](https://github.com/huggingface/trl/blob/v1.14.1/trl/trainer/grpo_config.py) 的要求，使用 vLLM 生成时必须开启该选项，所以上例还设置了 `use_vllm=False`。

如果使用 vLLM 并与训练进程共用显卡，可以保留权重收集，同时开启生成引擎的休眠模式。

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

| 优化方法 | 主要减少的开销 | 使用条件与代价 |
|------|----------------|----------------|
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

如果模型在加载时就耗尽显存，优先检查权重的存储精度。如果显存占用在第一次参数更新时突然增加，检查优化器是否刚刚创建了状态。对于只在长对话上出现的显存不足，则要结合序列长度和每批的补齐比例，分别检查激活和词表投影的开销。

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

这段代码沿用 `messages` 的默认监督范围，用户提问和助手回答都参与损失计算。如果只希望监督助手的回答，需要先核对对话模板生成的助手标记，再开启 `assistant_only_loss=True`。示例从训练集选取前 16 条样本，每次前向处理一条，累积四次梯度后才更新一次参数，因此单卡完成两次更新共处理 8 条样本，详见[第 1.1 节](#gradient-accumulation-example)。

这里传给 `SFTTrainer` 的是模型名称，训练器会按照 `quantization_config` 加载 4-bit 基模型，再对 Q 和 V 投影应用 LoRA。可以将 `print_trainable_parameters()` 输出的可训练参数量与第 4 节算出的 7,667,712 对照。如果传入的是已经实例化的模型，训练器就会忽略这个量化参数，需要在加载模型时完成量化。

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

以 Packing 为例，开启后每秒处理的 token 数可能增加，训练损失也可能下降得更快。此时我会额外检查两条独立问答之间是否发生了信息泄漏，因为后一条问答一旦能读取前一条的内容，模型实际使用的上下文就已经改变了。

一个简单的验证方法是固定模型权重和第二条问答，关闭 dropout，只将第一条问答替换为另一条 token 数相同的样本，再比较两次计算中第二条问答的预测分数。如果注意力边界正确，两次预测应在数值误差范围内保持一致。若差异明显，就需要检查注意力后端是否识别了样本边界。

因此，评估显存优化时，我建议以第 12 节的训练配置为基准，在对照显存峰值和吞吐量的同时，核对标签、梯度及验证集表现，确认模型仍在学习预期的内容。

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
