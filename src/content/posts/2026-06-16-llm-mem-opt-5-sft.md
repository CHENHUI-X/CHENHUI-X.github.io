---
title: 大模型显存（三）：微调时怎样节省显存
published: 2026-06-16
description: 同样是微调，有人加载模型就爆显存，有人到了反向传播才出问题。用 TRL SFTTrainer 跑一遍训练，看看什么时候该用 LoRA、压缩权重、减少补齐，什么时候该分块算损失或重算激活。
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

微调一个 7B 模型，光存一份 BF16 权重就要 14 GB。一张 24 GB 的显卡能装下它，为什么一训练就可能爆显存？如果换成 LoRA，为什么短对话能跑，一换成长文章又放不下了？

这一篇讲监督微调（SFT）。给模型一段问题和示范回答，让它练习预测下一个 token。训练时，除了模型权重，显卡还要存梯度、优化器状态，以及反向传播要用的中间结果。**显存在哪一步用完，往往能告诉我们该先改什么。**

这是显存系列的第三篇。[第一篇](/posts/2026-06-12-llm-mem-opt-1-fundamentals/)讲训练时要存哪些数据，[上一篇 ZeRO](/posts/2026-06-15-llm-mem-opt-4-zero/)讲多张卡如何分摊它们。这里从单卡开始，用一小批对话跑通训练，再看怎样把模型和长文本放进同一张卡。后面打包样本会用到 FlashAttention，它的计算原理放在[第五篇](/posts/2026-06-14-llm-mem-opt-3-flashattention/)。

示例采用 [TRL v1.14.1](https://github.com/huggingface/trl/releases/tag/v1.14.1)。复现实验时，也记下 Transformers、PEFT、bitsandbytes、PyTorch、CUDA 和注意力算子的版本，方便排查兼容性问题。

<span id="0-消费级单卡-sft-7b-的工程难题"></span>

<span id="0-单卡微调-7b-模型的显存需求"></span>

## 0. 单卡微调 7B，显存花在哪里

先算全参微调。沿用[显存基础](/posts/2026-06-12-llm-mem-opt-1-fundamentals/)里的一种混合精度 Adam 配置，每个参数要存一份低精度权重和一份低精度梯度，各占 2 字节。优化器还要一份 FP32 主权重，以及一阶矩和二阶矩，各占 4 字节。合计每个参数占 $2+2+4+4+4=16$ 字节。

按 70 亿个参数算，光这些常驻状态就有 $7\times10^9\times16=112\times10^9$ 字节，约 **112 GB（104.3 GiB）**。训练时还要给激活和临时张量留空间。换了优化器或存储精度，把上面相应的字节数换掉就能重新估算。

单卡没法像多卡那样用 ZeRO 分摊这些状态。除了把一部分数据挪到 CPU 或 NVMe 上，还可以从训练的各个环节省显存。

- **要更新多少参数？** LoRA 只训练新增的小矩阵，QLoRA 进一步压缩冻结的基模型权重。
- **每批要处理多长的序列？** Truncation 限制长度，Packing 和 Padding-Free 减少补齐。
- **算损失时要同时存多少分数？** Chunked NLL 分块计算，Liger Kernel 可以融合多个算子。
- **反向传播需要哪些中间结果？** 有些可以临时搬到 CPU，有些可以等用到时再算。

<span id="1-sft-trainer-快速入门"></span>

## 1. 先用 SFTTrainer 跑通一次训练

<span id="11-一个小模型的起点"></span>

### 1.1 小模型训练示例

一批文本变成 token 后，模型先做前向计算，预测每个位置的下一个 token。损失函数把预测和示范答案对照，算出 loss。接着反向传播算出梯度，优化器再按梯度更新参数。

这里有个时间差。下一批数据还要用到模型权重，而前向产生的许多中间结果，只要反向用完就能释放。这些中间结果叫**激活**。一次送进模型的文本越长、越多，通常就要同时留住越多激活。

先在支持 BF16 的 GPU 上用一个小模型跑两步。这里显式选普通的 `nll`，方便后面和分块计算做对照。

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

`train[:8]` 从训练集取前 8 条对话，每张卡一次处理 1 条。`max_steps=2` 让训练在优化器更新两次后结束。训练产物写到 `sft-smoke`，`report_to="none"` 关闭外部实验记录。跑这两步主要看数据能否读进来、loss 和梯度是否正常。

按这版的[默认配置](https://github.com/huggingface/trl/blob/v1.14.1/trl/trainer/base_config.py)，没指定 FP16 时会启用 BF16，激活重算也默认开启。`SFTTrainer` 会处理分词、对话模板、截断和组批。至于究竟让模型学哪部分文本，我们还得看实际生成的标签。

<span id="gradient-accumulation-example"></span>

#### 每次放两条，为什么也能完成八条样本的一次更新

每次前向和反向实际放入显卡的小批次称为 **microbatch**。假设每张卡一次处理 $b$ 条，累计 $A$ 次才更新一次参数，有 $D$ 张数据并行卡，且每次都装满，则一次更新覆盖的样本数 $B_{\mathrm{effective}}$ 为：

$$
B_{\mathrm{effective}}=bAD.
$$

单卡取 $b=2,A=4,D=1$，一次更新就能用上 8 条样本。先把两条送进模型，做完前向和反向，释放用完的激活，留下梯度。再处理下一对，把新梯度加进去。等四对都算完，优化器才更新一次参数。整个过程只需要一份 Adam 状态。

举个能手算的例子。模型是 $y=wx$，目标是 0，每条样本的损失为 $L=(wx)^2/2$，对 $w$ 求导得到 $wx^2$。固定 $w=1$，分别送入 $x=1$ 和 $x=3$，得到的梯度是 1 和 9。

把两条样本的损失记作 $L_1$ 和 $L_2$。要最小化它们的平均值，可以分别对 $L_1/2$ 和 $L_2/2$ 做反向，累积的梯度就是 $(1+9)/2=5$。把两条放在一起，对 $(L_1+L_2)/2$ 求导也得到 5。关键在于两次计算都用同一个 $w$。第一条算完就更新参数，第二条用的 $w$ 就变了。

省显存靠的是**每次少放几条**。假如每次仍放两条，只把累积次数从 4 改成 8，一次更新能覆盖 16 条，但每次前向仍要存两条的激活，后几次还要给之前累积的梯度留空间。单条长文本都放不下时，就得从长度或激活本身入手。

语言模型还有个容易算错的地方。假如两批分别有 10 个和 90 个有效目标 token，平均 loss 分别是 1 和 3。按 token 平均，结果应为 $(10\times1+90\times3)/100=2.8$。直接把两个均值相加再除以 2，会得到 2，相当于把短回答里的每个 token 看得更重。

所以做梯度累积时，先看整个更新窗口有多少个有效目标，再按这个总数归一化。多卡训练还要算上其他卡的有效目标，最后一批按实际数量算。[Accelerate 的示例](https://huggingface.co/docs/accelerate/usage_guides/gradient_accumulation)给出了具体写法。上面的手算假设每条样本独立计算，实际训练中的跨样本统计、随机操作和浮点误差也会影响结果。

<span id="12-数据格式不等于损失范围"></span>

<span id="12-数据格式与参与监督的-token"></span>

### 1.2 数据怎么写，哪些 token 计算 loss

三种常见格式：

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

比如同一句提问，写进 `messages` 还是 `prompt`，默认学的内容就不同。

- `text` 和 `messages` 默认让模型预测全部有效目标，包括对话里的用户提问。
- 拆成 `prompt` 和 `completion` 后，默认只对 `completion` 计分，也可以显式设置 `completion_only_loss=True`。
- 多轮对话只想学助手的回答，可以设 `assistant_only_loss=True`。这需要对话模板能标出助手回复所在的 token。

两个选项同时开启时，只有既属于 completion 又属于助手回复的 token 计入 loss。选好[监督范围](https://github.com/huggingface/trl/blob/v1.14.1/docs/source/sft_trainer.md)后，打印一条套过模板的样本，看看问题、答案和结束符分别落在哪些位置。

<span id="13-shiftpadding-mask-和-response-mask-各管什么"></span>

<span id="13-标签对齐注意力掩码与损失掩码"></span>

### 1.3 标签怎样错位，三种 mask 分别管什么

这里 $\theta$ 表示模型参数，$p_\theta$ 是当前模型给下一 token 的条件概率，$\log$ 取自然对数。

令输入 token 为 $x_{b,0},\ldots,x_{b,S-1}$，batch 大小为 $B$、长度为 $S$。位置 $t$ 的输出预测 $x_{b,t+1}$。设 $m_{b,t+1}\in\{0,1\}$ 表示这个**目标位置**是否参与监督，则 token 平均损失为：

$$
\mathcal L_{\mathrm{SFT}}
=-\frac{1}{N_{\mathrm{valid}}}
\sum_{b=1}^{B}\sum_{t=0}^{S-2}
m_{b,t+1}\log p_\theta(x_{b,t+1}\mid x_{b,\le t}),
\qquad
N_{\mathrm{valid}}=\sum_{b=1}^{B}\sum_{t=0}^{S-2}m_{b,t+1}.
$$

$N_{\mathrm{valid}}$ 数的是对齐后参与计分的目标 token。比如只监督两个位置，模型给正确答案的概率分别是 $0.5$ 和 $0.25$，那么平均损失就是 $-(\log0.5+\log0.25)/2\approx1.040$。再补 10 个 padding，分子、分母都不变。要是整批一个有效目标也没剩下，分母就变成了 0，这时应回头查截断和标签。

看一条只学回答和结束符的样本。为了方便读，每格用文字代替一个 token ID。

```text
input_ids:       [BOS, 问题, 回答1, 回答2, EOS, PAD]
labels:          [-100, -100, 回答1, 回答2, EOS, -100]
attention_mask:  [1,    1,    1,     1,     1,   0]
```

BOS 表示开头，EOS 表示结束，PAD 用来补齐。模型读到「问题」时，要预测「回答1」，读到「回答2」时，要预测 EOS。所以普通因果语言模型的损失函数会自动把 `logits[:, :-1, :]` 和 `labels[:, 1:]` 配对。上例有 3 个有效目标，分别是回答1、回答2 和 EOS。准备数据时把 `labels` 留在原位，手动再挪一次就会错一格。

三种 mask 各管一件事。

- **Causal mask** 让每个位置只能看到自己和前文。
- **Padding attention mask** 让真实 token 忽略补齐的位置。
- **Loss mask** 用 `-100` 标出不用计分的标签。上例里「问题」的标签就是 `-100`，它仍在输入中，模型要读到它才能作答。

如果 PAD 和 EOS 共用一个 ID，按补齐的位置屏蔽标签。按 ID 一刀切，会连真实的结束符也一起屏蔽。

![SFT 的 logits 与下一 token 标签错位对齐](/images/llm-series/annotated/trl-sft-figure-zh.webp)

看图中橙色的矩阵，每一列是一个位置对整个词表打出的分数。最后一列没有下一个目标，最左边的标签也没有前一个位置来预测它，所以图上划掉了这两端。剩下的列和目标一一配对，再跳过标签为 `-100` 的位置，计算交叉熵。

## 2. Truncation：控制单条样本的长度

<span id="21-为什么需要"></span>

<span id="21-长样本造成的-padding-开销"></span>

### 2.1 一条长样本为什么会增加整批开销

一批里有 8 条样本，7 条都不超过 8 个 token，只有一条长达 15 个。用普通的动态 padding，这 8 条都得补到 15。下面的图把真实内容涂成蓝色，补上去的部分涂成黄色。

![截断长序列可减少批内补齐，但也会删除真实内容](/images/llm-series/annotated/trl-truncation-zh.webp)

上半图一共 $8\times15=120$ 格，黄色就占了 62 格，约 52%。如果把长度上限设成 8，下半图只剩 64 格，其中 13 格是补齐，约占 20%。

再看第五行。右边被划掉的 7 格全是蓝色，可能恰好是答案的结尾。想把这段内容留下来，可以先试试把长度相近的样本分到同一批，或者让特别长的样本单独跑。

<span id="22-配置与取舍"></span>

### 2.2 设置长度上限，并检查有没有截掉答案

```python
from trl import SFTConfig

training_args = SFTConfig(max_length=2048)
```

这版 TRL 默认保留开头，超长的部分从尾部截掉。先套好对话模板再统计 token 长度，看看 P90、P95 附近的样本有多长。然后抽几条超过上限的长对话，重点看最后一段回答、代码结尾和 EOS 还能不能留下来。

比如把上限设为 2048，只在回答上算 loss，偏偏问题和历史对话就占了 2048 个 token。截完看似满满一整条，标签却全是 `-100`，模型从中学不到回答。可以缩短历史对话、提高长度上限，或者把长对话切成各自带有问题和回答的片段，再过滤掉没有有效目标的样本。

## 3. Packing：把短样本放进同一个窗口

<span id="31-先看目的再看边界"></span>

<span id="31-窗口利用率与样本隔离"></span>

### 3.1 把窗口填满，但别让独立样本互相看见

三条样本分别有 900、700、400 个 token。按最长的补齐，要给它们分配 $3\times900=2700$ 个位置，其中 700 个是空的。用 Packing 把三条放进一个长度上限为 2048 的窗口，正好装下 2000 个 token，还能再放 48 个。

![TRL 的七 token 窗口 packing 示例](/images/llm-series/annotated/trl-packing-zh.webp)

图里把窗口缩到 7 格。右下角一条黄色样本有 4 格，橙色有 3 格，拼起来刚好占满一行。再看青色的长样本，左图截掉了后 8 格，右图则把 15 格拆成了 7、7、1 三段。拆开后能保留文字，但后一段也就看不到前一段的上下文了。

**两条问答放在同一行，怎么让它们各答各的？** 只在中间插一个 EOS，普通因果注意力仍允许橙色样本读到黄色样本。我们得让注意力按段计算，还得把橙色的第一个标签屏蔽掉，否则模型会学着用黄色的结尾预测橙色的开头。

<span id="32-本版策略"></span>

### 3.2 TRL v1.14.1 的打包策略

```python
training_args = SFTConfig(
    packing=True,
    packing_strategy="bfd",
    max_length=2048,
    model_init_kwargs={"attn_implementation": "flash_attention_2"},
)
```

这段配置需要模型和显卡支持 FlashAttention 2，并装好对应的算子。三种策略最容易看出区别的地方，是碰到一条比窗口还长的样本时怎么处理。

| 策略 | 长样本怎么处理 | 要注意什么 |
|------|----------------|------------|
| `bfd` | 超过窗口的序列截断 | 保留各段长度，用于恢复边界 |
| `bfd_split` | 超长序列分段后再装箱 | 新片段从自己的开头读起 |
| `wrapped` | 拼成 token 流后按窗口切块 | 不保留原始样本隔离语义，可能中途切断样本 |

选 `bfd` 或 `bfd_split` 时，[SFTTrainer](https://github.com/huggingface/trl/blob/v1.14.1/trl/trainer/sft_trainer.py) 会自动开启第 7 节的 Padding-Free。组批时，collator 根据 `seq_lengths` 生成每段的位置编号。例如两段长度分别是 3 和 2，`position_ids` 就是 `[0,1,2,0,1]`。两个编号为 0 的位置都是段首，标签设为 `-100`。兼容的变长 FlashAttention 会识别这些边界，让每段只看自己。换成忽略边界的后端，就算位置编号重置了也会串样本。

[`wrapped`](https://github.com/huggingface/trl/blob/v1.14.1/trl/data_utils.py) 适合把文档当连续文本流来训练，独立问答通常选前两种。还有一个多卡限制，v1.14.1 在上下文并行（`cp_size > 1`）时无法保留打包后的注意力边界，会直接拒绝开启 packing。

## 4. PEFT（LoRA）：只训练少量新增参数

PEFT 是参数高效微调这一类方法，LoRA 是其中一种。对输入列向量 $x\in\mathbb R^{d_{\mathrm{in}}}$，设原线性层权重为 $W\in\mathbb R^{d_{\mathrm{out}}\times d_{\mathrm{in}}}$。标准 LoRA 冻结 $W$，学习一个低秩增量：

$$
W'=W+\frac{\alpha}{r}BA,\qquad
A\in\mathbb R^{r\times d_{\mathrm{in}}},\quad
B\in\mathbb R^{d_{\mathrm{out}}\times r}.
$$

$r$ 决定中间层有多窄，$\alpha$ 对应 `lora_alpha`。例如 `r=16, lora_alpha=32`，标准 LoRA 的缩放系数就是 2。

![LoRA 论文原图加中文标注：冻结蓝色主权重，输入经过橙色低秩 A、B 分支后相加](/images/llm-series/annotated/mt-lora-zh.webp)

顺着图从下往上看，左边照常算 $Wx$，右边先用 $A$ 把输入压到 $r$ 维，再用 $B$ 映射到输出维度。把右边的结果乘以 $\alpha/r$ 加到左边，就得到了 $Wx+(\alpha/r)B(Ax)$。训练时沿着这两条路算，就用不着每步都拼出完整的 $W'$。[LoRA 论文](https://arxiv.org/abs/2106.09685)的示意图省略了缩放系数，这里用的是标准 LoRA，rsLoRA 的缩放方式有所不同。

为什么叫“低秩”？拿 $4\times4$ 的矩阵举例，取 $r=1$，$A$ 只有一行，$B$ 只有一列，加起来 8 个参数。它们相乘能得到 16 个数，但每行都是同一个行向量 $A$ 的倍数。一般来说，$BA$ 的秩最多为 $r$。增大 $r$，能调整的方向更多，要训练的参数也更多。

图里还有个容易忽略的细节。训练开始时，$A$ 随机初始化，$B$ 全是零。论文里 $A$ 服从正态分布，PEFT 的线性层默认用 Kaiming 均匀初始化。两种做法都让 $BA$ 从零开始，挂上 LoRA 时模型的输出保持原样。那为什么不干脆把两个矩阵都设成零？

设 $c=\alpha/r$，$G=\partial L/\partial W'$。沿着 $W'=W+cBA$ 求导，得到

$$
\frac{\partial L}{\partial A}=cB^\top G,\qquad
\frac{\partial L}{\partial B}=cGA^\top.
$$

第一步 $B=0$，所以 $A$ 的损失梯度为零。但 $A$ 有随机初值，$B$ 仍有机会得到非零梯度。等 $B$ 更新了，$A$ 也可以开始学。如果两个矩阵都从零开始，右边两项就始终是零，这条分支学不动。

把两个矩阵都缩成一个数看看。取 $c=1$、$W=0$、$a=2$、$b=0$，输入和目标都是 1，损失为 $(ba-1)^2/2$。第一步输出为 0，对 $a,b$ 的梯度分别是 0 和 $-2$。用学习率 0.1 做一次普通 SGD，$a$ 仍为 2，$b$ 变成 0.2，输出变成 0.4。下一步 $a$ 的梯度就是 $(0.4-1)\times0.2=-0.12$。

**这样省了多少训练参数？** 一个线性层原来要更新 $d_{\mathrm{out}}d_{\mathrm{in}}$ 个权重，换成 LoRA，只训练 $r(d_{\mathrm{in}}+d_{\mathrm{out}})$ 个参数。对 $4096\times4096$ 的方阵，取 $r=16$，就是从 16,777,216 个降到 131,072 个，只占原来的 **0.78125%**。

```python
from peft import LoraConfig

lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules=["q_proj", "v_proj"],  # 这里采用 Qwen 的层名
    task_type="CAUSAL_LM",
)
```

再看第 12 节的 [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B/blob/main/config.json)。每个注意力头有 128 维，Q 有 32 个头，V 只有 8 个头。因此 Q 投影正好是上面的方阵，V 投影只有 $8\times128=1024$ 个输出维度，所以 V 分支新增 $16\times(4096+1024)=81{,}920$ 个参数。36 层只给 Q、V 加 LoRA，一共训练 $36\times(131{,}072+81{,}920)=7{,}667{,}712$ 个参数。加上可训练的 bias，或者用 `modules_to_save` 指定其他层，参数量还会增加。

LoRA 省下了大部分梯度和优化器状态。冻结的权重还要留在显存里，反向传播也要穿过这些层，把梯度传给更早的 LoRA 分支。[第一篇的两层算例](/posts/2026-06-12-llm-mem-opt-1-fundamentals/#saved-activations-chain-rule)演示了这个过程。这就解释了开头的现象，短对话能跑，长对话仍可能因为激活太多而爆显存。

第 12 节先用 `1e-4` 的学习率试跑。正式训练时，再根据验证集表现调整。

<span id="41-qlora存储精度与计算精度要分开"></span>

<span id="41-qlora-的量化存储与浮点计算"></span>

### 4.1 QLoRA：基模型用 4-bit 存储，LoRA 用浮点数训练

如果冻结的权重本身就快把显卡塞满，可以再走一步，用 QLoRA 把基模型里的大矩阵压成 4 bit 存储。前向计算和反向传梯度时，需要用到的权重会按需反量化。例如 [bitsandbytes](https://huggingface.co/docs/transformers/en/quantization/bitsandbytes) 的 `bnb_4bit_compute_dtype=torch.bfloat16`，指定的就是这些量化线性层计算时用的精度。

还拿 7B 举例。假设全部权重都能按 4 bit 编码，光编码要 $7\times10^9\times4/8=3.5\times10^9$ 字节，也就是 3.5 GB。实际加载还得算上每组权重的量化常数、未量化的层和临时工作区。LoRA 分支继续用浮点数训练，优化器为这些可训练参数保存状态，激活的大小还取决于序列长度和计算精度。

[QLoRA 论文](https://arxiv.org/abs/2305.14314)的作者在一张 48 GB 的显卡上微调了 65B 模型。他们用 NF4 编码近似正态分布的权重，再把量化常数也量化一次（Double Quantization），平均每个参数又省了约 0.37 bit。遇到临时显存压力时，分页优化器（Paged Optimizers）还能借助统一内存在显存和主存之间迁移优化器状态。

量化原理见 [量化：基础与进阶推导](/posts/2026-05-16-llm-quantization-guide/)，完整的起步配置放在第 12 节。


## 5. Liger Kernel：减少算子中间张量

[Liger Kernel](https://github.com/linkedin/Liger-Kernel) 提供面向 LLM 训练的 Triton kernels，例如融合线性投影与交叉熵、RMSNorm、RoPE、SwiGLU 等。这些 kernel 会把多个计算步骤合在一起，让中间结果尽量留在片上存储，减少写回 GPU 显存的次数，也少保存一些临时张量。

```python
training_args = SFTConfig(use_liger_kernel=True, loss_type="nll")
```

有些模型可以把输出投影和交叉熵融合起来，省掉一整块中间结果。先检查 Liger 实际替换了哪些算子，再测吞吐和峰值显存。TRL v1.14.1 开启 Liger 后默认用 `nll`，如果同时指定 `chunked_nll`，训练器会报错。

<span id="6-chunked-nll不要一次生成所有位置的-logits"></span>

## 6. Chunked NLL：分块计算 logits 与损失

### 6.1 大词表为什么占显存

模型读完一个位置，要给词表中的每个候选 token 打分。这些分数叫 logits。常规输出层（LM head）一次算完整批，得到形状为 `[B, S, V]` 的张量。沿用 Qwen3-8B 配置里的词表大小，假设每批 4 条，每条 2048 个 token，分数按 BF16 保存。

$$
B=4,\ S=2048,\ V=151936,\qquad
M_{\mathrm{logits}}=BSV\times2
=2{,}489{,}319{,}424\ \mathrm{byte}.
$$

光这个张量就占 **2.49 GB（2.32 GiB）**。交叉熵还可能把分数转成 FP32，反向计算也要分配临时空间。模型明明已经加载成功，却在算 loss 时突然爆显存，原因可能就出在这里。

<span id="62-分块做同一件事"></span>

<span id="62-分块计算与损失归一化"></span>

### 6.2 每次只算一块 logits，再合并损失

NLL 是负对数似然。在这里，每个目标 token 的损失就是正确答案概率的负对数，和标准交叉熵相同。算一个位置的概率需要整个词表的分数，但算完这一批位置，就可以把空间腾给下一批。

[TRL 的实现](https://github.com/huggingface/trl/blob/v1.14.1/trl/trainer/sft_trainer.py)先把隐藏状态和下一位置的标签对齐，再把有效目标排到前面，每 256 个位置做一次输出投影。比如有 300 个有效目标，前 256 个算一块，剩下 44 个再算一块。第二块可能带上部分 `-100` 的位置，算交叉熵时会忽略它们。最后把两块的损失总和除以 300，就得到了每个有效目标的平均损失。反向时用 checkpoint 重算块内结果，避免一直留着每块的分数。

这样一来，同时保存的分数从 $BSV$ 个降到最多 $CV$ 个，$C$ 是块大小。按上面的词表算，单块分数转为 FP32 后占 $256\times151936\times4$ 字节，约 **148.4 MiB**。这版 TRL 在未启用 Liger 时默认就走这条路径。

```python
training_args = SFTConfig(loss_type="chunked_nll", use_liger_kernel=False)
```

<span id="63-兼容性文档与代码存在分歧"></span>

### 6.3 哪些模型能用：这一版文档和代码有出入

[显存优化指南](https://github.com/huggingface/trl/blob/v1.14.1/docs/source/reducing_memory_usage.md)把 PEFT 和视觉语言模型（VLM）列为不兼容，但同版本源码已经处理了部分模型，[官方测试](https://github.com/huggingface/trl/blob/v1.14.1/tests/test_sft_trainer.py)也比较了它们的 loss 和梯度。实际用时，先看输出层。

比如用 LoRA 微调，分块代码会直接读取 `lm_head` 的权重。如果连 `lm_head` 都挂了 LoRA，就会漏掉新增的那条分支，所以训练器直接拒绝这种配置。第 12 节只给 Q、V 加 LoRA，避开了这个问题。视觉语言模型还要看输出层结构是否在支持范围内。

指南用 Qwen3-1.7B 测得单卡峰值显存下降约 30%，4 卡 FSDP2 最高约 50%。换成自己的模型，可以像第 12 节那样先跑普通 `nll`，再用同一份权重、同一批输入切到 `chunked_nll`，核对损失和可训练参数的梯度，再比较显存。

<span id="7-padding-free减少组-batch-时的补齐"></span>

## 7. Padding-Free：减少批内 padding

Packing 管的是哪些样本装进同一个窗口。Padding-Free 管的是一批样本送进模型时怎样排布。即使完全不改组批顺序，也能通过展平输入省下补齐的空间。

![TRL 的 padding-free 批内展平示例](/images/llm-series/annotated/trl-padding-free-zh.webp)

看第三批。青色样本有 15 个 token，蓝色只有 4 个。按最长样本补齐，两个样本一共要占 30 格，其中 11 格是灰色的 padding。把两条首尾相接，只要 19 格。照这样算，图中四批分别占 12、13、19、14 格，一共从 74 格降到 58 格。

展平后，颜色交界处仍然是两条样本的分界。和第 3 节一样，要用支持分段计算的注意力后端，让两条样本各自读自己的上下文。

```python
training_args = SFTConfig(
    packing=False,
    padding_free=True,
    max_length=None,
    model_init_kwargs={"attn_implementation": "flash_attention_2"},
)
```

只开 Padding-Free、不开 Packing 时，这版训练器要求设 `max_length=None`，需要提前处理好超长样本。若设置了 `pad_to_multiple_of`，展平后的整体长度可能还要再补几格。每批原本就只有一条样本时，已经没有长短样本互相补齐的开销，可以跳过这一步。

如果用的是这版 `DPOTrainer`，开启 Padding-Free 会收到警告，随后回退到普通 padding。

## 8. Activation Offloading：把部分激活暂存到 CPU

前向时把原本为反向保存的部分 tensor 搬到 CPU，需要时再取回。这减少 GPU 上的激活驻留，但会增加主机内存需求和 CPU↔GPU 传输。

```python
training_args = SFTConfig(activation_offloading=True)
```

底层用 [PyTorch 的 saved-tensor hooks](https://pytorch.org/tutorials/intermediate/autograd_saved_tensors_hooks_tutorial.html) 在保存和读取激活时安排传输。能把传输和计算重叠起来，等待时间就短。反过来，如果张量很大、带宽又低，GPU 可能得停下来等数据。这时可以对比一下下一节的做法，看看搬一次和重算一次哪个更快。

<span id="9-gradient-checkpointing用重算减少保存"></span>

## 9. Gradient Checkpointing：反向时重算激活

比如一段前向计算是 $h_0\to h_1\to h_2\to h_3$，反向会用到 $h_1,h_2$。常规做法是把它们一直留到反向。开启激活重算后，只要保留这段的输入 $h_0$，等反向走到这里，再从 $h_0$ 算一遍所需的中间结果。

![PyTorch 激活检查点原图加中文说明：左侧保存三个中间张量，右侧保存区域输入并在反向重算](/images/llm-series/annotated/mt-activation-checkpoint-zh.webp)

图左侧的黑线跨过前向和反向，表示有 3 个张量要一直留着。右边框住一段计算后，只需留 1 个输入张量。实际能省多少，要看这些张量各有多大，以及重算时要用多少临时空间。如果峰值出现在框外的输出层，就该回头看第 6 节的分块损失。

```python
training_args = SFTConfig(gradient_checkpointing=True)
```

这版 TRL 默认开启激活重算。常见的 $O(\sqrt L)$ 显存估算来自一种[分段策略](https://arxiv.org/abs/1604.06174)。把 $L$ 层均分成约 $\sqrt L$ 段，前向保留每段的输入，反向一次重算一段。如果各层激活大小相近，段间留下的输入和段内临时激活各占约 $\sqrt L$ 层的空间。实际开销得看框架在哪里划分检查点。

[重算要复现原来的前向](https://docs.pytorch.org/docs/2.8/checkpoint.html)。训练时通常关掉推理用的 KV cache，也要留意随机数、原地修改和会变化的全局状态。PEFT 和 ZeRO-3 一起用时，这版训练器会专门处理输入梯度和重算模式。换环境后先检查可训练参数的梯度，再决定是否手动设置 `use_reentrant=False`。

<span id="10-其他工程开关与选读支线"></span>

## 10. 长度对齐与在线 RL 的显存配置

<span id="101-pad_to_multiple_of对齐不是越大越好"></span>

<span id="101-pad_to_multiple_of-的对齐开销"></span>

### 10.1 pad_to_multiple_of 会多补多少 token

```python
training_args = SFTConfig(pad_to_multiple_of=8)
```

同样是 513 个 token，按 8 的倍数对齐只多补 7 个，按 2048 的倍数对齐就得多补 1535 个。对齐能让某些算子跑得更快，但多出来的格子也要参与计算。拿同一批真实样本测一下每秒能处理多少有效 token，就能看出这笔开销值不值。

<span id="102-在线-rl生成与训练争抢显存"></span>

### 10.2 在线 RL 中的生成与训练显存

只做 SFT 可以跳过这一节。在 GRPO 这类在线强化学习方法里，模型先生成回答，再根据奖励更新参数。生成和训练共用一张卡时，就得考虑怎样让两边错开显存峰值。算法背景见[深度强化学习](/posts/2024-04-30-deep-reinforcement-learning/)。

若使用 ZeRO-3 和普通 Transformers 生成，生成阶段收集完整权重可能制造峰值。可以考虑：

```python
from trl import GRPOConfig

training_args = GRPOConfig(
    use_vllm=False,
    ds3_gather_for_generation=False,
)
```

关掉 `ds3_gather_for_generation` 后，能省下生成前一次性收集完整权重的空间，代价是生成变慢。[GRPOConfig](https://github.com/huggingface/trl/blob/v1.14.1/trl/trainer/grpo_config.py) 要求用 vLLM 生成时保留这个开关，所以上例还设置了 `use_vllm=False`。

若使用与训练同卡的 vLLM，可以考虑另一条路线：

```python
from trl import GRPOConfig

training_args = GRPOConfig(
    use_vllm=True,
    vllm_mode="colocate",
    vllm_enable_sleep_mode=True,
    ds3_gather_for_generation=True,
)
```

用同卡模式（`colocate`）时，可以让 vLLM 在参数更新阶段休眠，腾出显存。等到下一轮生成，再唤醒引擎并同步权重。具体释放哪些数据取决于休眠级别。例如 [vLLM 的一级休眠](https://docs.vllm.ai/en/latest/features/sleep_mode/)会把权重备份到 CPU，直接丢弃 KV cache。

## 11. 按瓶颈选方法

| 方法 | 主要减少哪一项 | 主要代价或前提 |
|------|----------------|----------------|
| Truncation | 长序列带来的激活与计算 | 可能删除答案和结束标记 |
| Packing | 短序列空槽位 | 检查样本隔离、长样本切分语义 |
| LoRA | 可训练参数的梯度与优化器状态 | 冻结基模型与激活仍占显存 |
| QLoRA | 冻结基模型权重，再配合 LoRA | 量化后端、dtype 与额外工作区 |
| Liger Kernel | 受支持算子的中间张量 | 需支持相应模型，与本版分块损失互斥 |
| Chunked NLL | 同时驻留的词表 logits | 输出层须支持分块，反向时逐块重算 |
| Padding-Free | batch 内逐条补齐 | 分段 attention 边界必须正确 |
| Activation Offloading | GPU 驻留激活 | CPU 内存与传输带宽 |
| Gradient Checkpointing | 为反向保存的激活 | 增加重算，核对梯度与缓存行为 |
| ZeRO-1/2/3 | 多卡之间重复的模型状态 | 通信、收集峰值与分片粒度 |

可以从报错的时机倒推。加载模型就放不下，先看权重精度。第一次更新时突然爆显存，查优化器是否刚创建了状态。只有遇到长对话才出问题，再看激活、补齐和词表投影。

<span id="12-从能验证的小配置开始"></span>

## 12. 单卡 QLoRA 配置与验证步骤

### 12.1 单卡 QLoRA 起步示例

首次运行时，先用少量样本、短上下文与普通 loss 检查数据和训练，再逐项尝试 packing、外部 kernel 和 offloading，便于定位问题。以下示例需要支持 BF16 和相应 bitsandbytes 后端的 GPU：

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

这段代码沿用 `messages` 的默认设置，用户提问和助手回答都参与训练。想只学回答，就先核对模板生成的助手标记，再打开 `assistant_only_loss=True`。每次前向处理一条，累积四次才更新，所以单卡跑两步一共用到 8 条样本，计算过程见[第 1.1 节](#gradient-accumulation-example)。

这里给 `SFTTrainer` 传的是模型名，它会按 `quantization_config` 加载 4-bit 基模型，再给 Q、V 投影加 LoRA。打印出的可训练参数量可以和第 4 节的 7,667,712 对照。如果传入已经实例化的模型，训练器会忽略这个量化参数，需要在加载模型时就完成量化。

<span id="122-每次只改一类变量"></span>

<span id="122-数据梯度与显存的逐项验证"></span>

### 12.2 先检查数据和梯度，再测显存

1. 解码几条实际输入，检查 prompt、回答和 EOS，确认对齐后还有有效目标
2. 先训练几步，检查 loss 是否为有限值，可训练参数是否收到梯度，保存的 adapter 能否重新加载
3. 等优化器状态建好，记录显存峰值（allocated 和 reserved）及每秒处理的有效目标 token 数。计时前后都要同步 CUDA
4. 逐项尝试增大长度、开启 Packing、分块计算损失或启用 Liger。更换损失实现时比较 loss 与梯度，开启 Packing 时检查样本边界
5. 用独立验证集确认质量没有因截断、mask 或跨样本信息泄漏变差

做多卡全参微调时，再按[第二篇 ZeRO](/posts/2026-06-15-llm-mem-opt-4-zero/)的方法估算每张卡的常驻状态，给临时收集的权重、激活和通信缓冲留出空间。

<a id="13-系列总结"></a>

<span id="13-从这篇走向下一步"></span>

<span id="13-小结与后续训练方法"></span>

## 13. 小结：先保证训练正确，再减少显存

假设你打开 Packing 后，每秒能处理的 token 多了，训练 loss 也降得更快。可以做个简单检查，固定第二条问答，只替换前面那条等长的问答，关掉 dropout，再比较第二条的预测。如果两条问答确实独立，第二条的预测应该在数值误差范围内保持一致。要是差得很远，先查注意力边界。

这种检查和看显存曲线一样重要。拿第 12 节的短训练作起点，每次改一个设置，把标签、梯度和验证集效果一起对照，才知道省下来的显存有没有影响模型该学的内容。

微调完成后，梯度和优化器状态可以卸下了，为什么对话越长，显存还会越用越多？下一篇[《大模型显存（四）：从 Prefill、Decode 到 KV Cache》](/posts/2026-06-13-llm-mem-opt-2-inference/)接着讲推理。想继续研究偏好对齐，也可以读 [RLHF、PPO 与 DPO](/posts/2025-12-05-a-series-on-llm-training-i/)。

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

1. [标签对齐](https://huggingface.co/docs/trl/sft_trainer)，Hugging Face TRL（[Apache-2.0 许可](https://github.com/huggingface/trl/blob/main/LICENSE)）。添加中文标注，[查看原图](/images/llm-series/sourced/trl-sft-figure.png)。
2. [截断](https://huggingface.co/docs/trl/reducing_memory_usage)，Hugging Face TRL（[Apache-2.0 许可](https://github.com/huggingface/trl/blob/main/LICENSE)）。添加中文标注，[查看原图](/images/llm-series/sourced/trl-why-you-should-truncate.png)。
3. [样本拼接](https://huggingface.co/docs/trl/reducing_memory_usage)，Hugging Face TRL（[Apache-2.0 许可](https://github.com/huggingface/trl/blob/main/LICENSE)）。添加中文标注，[查看原图](/images/llm-series/sourced/trl-packing-3.png)。
4. Edward J. Hu 等，[LoRA，Figure 1](https://arxiv.org/html/2106.09685v2#S1.F1)，添加中文标注，[原始 SVG](/images/llm-series/sourced/mt-lora-original.svg)。
5. [批内展平](https://huggingface.co/docs/trl/reducing_memory_usage)，Hugging Face TRL（[Apache-2.0 许可](https://github.com/huggingface/trl/blob/main/LICENSE)）。添加中文标注，[查看原图](/images/llm-series/sourced/trl-padding-free.png)。
6. PyTorch Foundation，[Current and New Activation Checkpointing Techniques](https://pytorch.org/blog/activation-checkpointing-techniques/)，添加中文标注，[查看原图](/images/llm-series/sourced/mt-activation-checkpoint-original.png)。

</details>
