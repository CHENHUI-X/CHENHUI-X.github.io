---
title: 用 PyTorch 实现基于 Transformer Decoder 的字符级文本生成器
published: 2024-04-13
description: 从字符序列构造训练样本，用 PyTorch 实现多头自注意力和因果掩码，逐步说明填充位置如何影响标签对齐、交叉熵损失与自回归生成。
category: Deep Learning
tags:
- deep learning
- nlp
- transformer
draft: false
---

<span id="0-前言"></span>

<span id="0-字符级文本生成器的实现目标"></span>

<span id="0-这个生成器要做什么"></span>

## 0. 字符级语言模型的预测目标

给定前缀 `cat`，我们希望模型预测下一个字符 `s`。在训练语料 `cats rule the world` 中，`s` 就出现在 `t` 的右边。如果模型能直接读取右侧的字符，即使训练损失很低，真正续写时也用不上这种能力。

因此，实现字符级生成器的关键是让训练时每个位置能利用的信息，与生成时一致。**标签决定模型要预测哪个字符，因果掩码决定它可以根据哪些字符做出预测。** 下面我们用 PyTorch 实现一个只有两层的 Transformer Decoder，从 `cats` 这四个字符出发，逐步构造训练样本、计算损失，最后再用同一个模型续写 `cat`。

:::note
本文把每个普通字符当作一个 token。真实语言模型的一个 token 可能包含多个字符，具体切分方式见[文字如何变成 token](/posts/2026-05-16-llm-tokenization-guide/)。
:::

<span id="1-准备先看完整流程"></span>

<span id="1-数据模型训练与生成流程"></span>

<span id="1-从训练数据到生成文本"></span>

## 1. 从训练样本到自回归生成的完整流程

训练时，我们可以用一次前向计算完成三个预测。将 `cat` 作为输入，`ats` 作为标签，因果掩码（causal mask）负责限制每个位置能读取的内容。

| 输入位置 | 该位置能读取的前缀 | 训练标签 |
| --- | --- | --- |
| 0（`c`） | `c` | `a` |
| 1（`a`） | `ca` | `t` |
| 2（`t`） | `cat` | `s` |

例如，位置 1 的输入是 `a`，模型可以利用 `c` 和 `a`，但必须屏蔽位置 2 的 `t`，因为 `t` 正是这个位置要预测的字符。模型为每个位置输出一组词表分数（logits），再用相应的标签计算交叉熵损失，三个位置都能为这次参数更新提供训练信号。

生成时，提示词 `cat` 已经给出了前两个位置的答案，我们只需要最后一个位置的预测。如果模型选中 `s`，下一轮就以 `cats` 为输入，继续预测后面的字符。这种不断将预测结果追加到输入末尾的方式称为**自回归生成**。

<span id="2-数据构造"></span>

<span id="2-准备训练数据"></span>

## 2. 字符编码与训练样本的构造

<span id="21-字符token-id-和-embedding"></span>

### 2.1 从字符编号到可学习的嵌入向量

要把上表中的 `cat` 送进模型，首先得把三个字符转换为整数编号（token ID），再用这些编号从嵌入表中取出对应的向量。

生成器的词表包含 26 个小写英文字母、10 个数字、空格、逗号和句号。为了让同一批次能同时处理不同长度的序列，并且能从空提示词开始生成，还需要两个特殊 token。

- `<pad>` 用于将长度不足的序列补齐到指定长度，补齐的位置不参与损失计算。
- `<bos>` 标记序列的起点。即使提示词为空，模型也能根据这个标记预测第一个字符。

词表一共有 **26 + 10 + 3 + 2 = 41** 项。按下面代码的顺序从 0 开始编号，PAD 的 ID 是 0，数字占用 1 到 10，字母 `a` 从 11 开始。因此 `cat` 对应 `[13, 11, 30]`，空格和 BOS 的 ID 分别为 39 和 40。

```python
class Tokenizer:
    def __init__(self):
        tokens = (
            ['<pad>']
            + list('0123456789')
            + list('abcdefghijklmnopqrstuvwxyz')
            + [',', '.', ' ', '<bos>']
        )
        self.dictionary = {token: i for i, token in enumerate(tokens)}
        self.reverse_dictionary = {i: token for token, i in self.dictionary.items()}
        self.pad_id = self.dictionary['<pad>']
        self.bos_id = self.dictionary['<bos>']

    def tokenize(self, text):
        unsupported = sorted(set(text) - set('0123456789abcdefghijklmnopqrstuvwxyz,. '))
        if unsupported:
            raise ValueError(f'Unsupported characters: {unsupported}')
        return [self.dictionary[c] for c in text]

    def character_to_token(self, character):
        return self.dictionary[character]

    def token_to_character(self, token):
        return self.reverse_dictionary[token]

    def size(self):
        return len(self.dictionary)
```

`Tokenizer` 决定每个字符的编号，模型通过训练学习各个编号对应的向量。设嵌入维度 $d_{\text{model}}=64$，嵌入表的形状就是 $41\times64$。输入 `cat` 时，模型分别读取索引 13、11、30 对应的三行，得到一个 $3\times64$ 的矩阵，每一行描述一个字符。

下文将一批序列的特征形状写作 `(B, T, d)`。其中 `B` 表示序列数，`T` 表示补齐后每条序列的长度，`d` 表示每个位置的特征维度。只输入一条 `cat` 且不补齐时，嵌入层输出的形状就是 `(1, 3, 64)`。

<span id="22-输入和标签错开一位"></span>

### 2.2 利用滑动窗口构造输入序列和下一字符标签

对于长度为 $L$ 的输入，构造一对输入和标签需要连续的 $L+1$ 个字符。取前 $L$ 个作为输入，后 $L$ 个作为标签，再将窗口向右滑动一个位置，就能得到下一组训练样本。

以 $L=3$ 为例，从 `cats rule the world` 的开头取出 `cats`，就得到第 1 节的 `cat → ats`。窗口向右滑动一位，得到 `ats␣`（`␣` 表示空格），对应的训练样本是 `ats → ts␣`。两个窗口都包含预测 `s` 的任务，但能利用的前文不同，前一个窗口提供 `cat`，后一个窗口只提供 `at`。

直接从 `cats` 开始滑动，首字符 `c` 永远只会出现在输入中。为了让模型也能学习如何生成首字符，我们在语料开头依次添加 **$L-1$ 个 PAD 和 1 个 BOS**。这样，第一个窗口的输入就以 BOS 结尾，对应的预测目标正好是 `c`。

下面的代码将 13 句英文用句号和空格连接成连续文本，训练窗口取 $L=20$。句末不添加结束符 EOS，因此生成时由程序控制输出长度。

```python
def tokenize_and_pad_training_data(max_sequence_length, tokenizer, training_data):
    if max_sequence_length < 1:
        raise ValueError('max_sequence_length must be positive')
    return (
        [tokenizer.pad_id] * (max_sequence_length - 1)
        + [tokenizer.bos_id]
        + tokenizer.tokenize(training_data)
    )


def create_training_sequences(max_sequence_length, tokenized_training_data):
    if max_sequence_length < 1:
        raise ValueError('max_sequence_length must be positive')
    # A window has L + 1 tokens. The last legal start index is N - L - 1.
    return [
        tokenized_training_data[i:i + max_sequence_length + 1]
        for i in range(len(tokenized_training_data) - max_sequence_length)
    ]


def split_inputs_and_labels(sequences, pad_id):
    inputs = [window[:-1] for window in sequences]
    # A PAD query must not be trained to predict BOS or any real character.
    labels = [
        [target if source != pad_id else pad_id
         for source, target in zip(window[:-1], window[1:])]
        for window in sequences
    ]
    return inputs, labels


tokenizer = Tokenizer()
max_sequence_length = 20
training_data = '. '.join([
    'cats rule the world',
    'dogs are the best',
    'elephants have long trunks',
    'monkeys like bananas',
    'pandas eat bamboo',
    'tigers are dangerous',
    'zebras have stripes',
    'lions are the kings of the savannah',
    'giraffes have long necks',
    'hippos are big and scary',
    'rhinos have horns',
    'penguins are birds',
    'polar bears are white',
])
stream = tokenize_and_pad_training_data(max_sequence_length, tokenizer, training_data)
sequences = create_training_sequences(max_sequence_length, stream)
input_rows, label_rows = split_inputs_and_labels(sequences, tokenizer.pad_id)
```

上述语料共有 301 个字符。补上 19 个 PAD 和 1 个 BOS 后，序列长度为 $N=321$。每个窗口占 $L+1=21$ 个位置，起点从 0 到 $N-L-1=300$，恰好得到 301 个窗口。一般地，长度为 $N$ 的序列可以构造 $\max(0,N-L)$ 个这样的窗口。

<span id="23-把第一组和最后一组摊开看"></span>

<span id="23-滑动窗口与标签对齐示例"></span>

<span id="23-用-cats-检查每个位置的输入和标签"></span>

### 2.3 以 cats 为例说明填充位置与训练标签的对齐

为了核对最初几个窗口的标签，我们仍用 `cats` 和 $L=3$ 手算。补齐后的序列为 `PAD PAD BOS c a t s`，其中 PAD 和 BOS 各占一个位置。每次取出 4 个 token，共得到以下 4 组样本。

| 滑动窗口 | 输入 `x` | 原始标签 | 实际训练标签 `y` |
| --- | --- | --- | --- |
| `PAD PAD BOS c` | `PAD PAD BOS` | `PAD BOS c` | `PAD PAD c` |
| `PAD BOS c a` | `PAD BOS c` | `BOS c a` | `PAD c a` |
| `BOS c a t` | `BOS c a` | `c a t` | `c a t` |
| `c a t s` | `c a t` | `a t s` | `a t s` |

第一行的第二个输入是 PAD，标签却是 BOS。如果直接计算损失，模型就要学习根据填充符预测序列开始标记。为此，`split_inputs_and_labels` 将所有 PAD 输入对应的标签也改为 PAD，再由损失函数的 `ignore_index` 跳过这些位置。

因此，第一行只有 `BOS → c` 参与训练，第二行多了 `BOS c → a`，后两行各有三个有效标签。**这四个窗口共有 12 个位置，实际参与损失计算的只有 $1+2+3+3=9$ 个。**

上述处理只解决了哪些位置计算损失的问题。即使 PAD 不作为训练目标，其他位置仍可能通过自注意力读取它。下一步还需要控制注意力层的可见范围。

<span id="3-mask-attention"></span>

<span id="3-带掩码的自注意力"></span>

## 3. 多头自注意力与 Decoder 的实现

<span id="31-先把-qkv-和维度讲清楚"></span>

<span id="31-qkv-的计算与张量维度"></span>

<span id="31-怎样算出-qkv它们有多大"></span>

### 3.1 Q、K、V 的线性投影与多头注意力计算

以 `cat` 中的 `a` 为例，模型要根据 `ca` 预测 `t`，就需要在 `a` 的特征中融入前文 `c` 的信息。自注意力将这个过程分为两步。先计算当前位置应该给各个位置分配多少权重，再按权重汇总这些位置的特征。

具体来说，设自注意力的输入为 $X\in\mathbb{R}^{B\times T\times d_{\text{model}}}$。通过三组线性变换，每个位置都能得到查询向量（Query）、键向量（Key）和值向量（Value）：

$$
Q=XW_Q,\quad K=XW_K,\quad V=XW_V.
$$

本例中，三个投影矩阵的形状都是 $d_{\text{model}}\times d_{\text{model}}$，各位置共享投影参数。公式中省略了偏置，代码中用一个 `nn.Linear` 一次算出三组投影。

**Q 与 K 决定各个位置的权重，V 提供实际参与加权求和的特征。** 例如，计算 `a` 的输出时，用 `a` 的查询向量分别与 `c` 和 `a` 的键向量做点积。分数越高，对应的值向量在输出中所占的权重越大。

为了看清每一步的计算，下面暂时只考虑两个位置，并允许它们互相访问。设一个注意力头的向量维度为 2，两个位置的键向量分别为 $k_0=(1,0)$、$k_1=(0,1)$，值向量分别为 $v_0=(2,0)$、$v_1=(0,4)$。先计算位置 0 的输出，取它的查询向量 $q=q_0=(1,0)$。

1. **匹配**：点积是对应坐标乘积的和，所以 $q\cdot k_0=1$，$q\cdot k_1=0$。
2. **缩放**：每个向量有两维，把点积除以 $\sqrt 2$，得到 $(1/\sqrt 2,0)$。这样可以控制维度增大时点积的波动。
3. **转成权重**：softmax 先取指数，再除以两项的和。第一个位置的权重是 $a=e^{1/\sqrt 2}/(e^{1/\sqrt 2}+1)\approx0.6698$，另一个是 $1-a\approx0.3302$。
4. **汇总**：输出为 $av_0+(1-a)v_1=(2a,4(1-a))\approx(1.3395,1.3210)$。

如果另一个位置的查询向量为 $q_1=(0,1)$，它与两个键的点积就分别变为 0 和 1，权重也随之互换。位置 1 的输出为 $(1-a)v_0+av_1\approx(0.6605,2.6790)$。这两个位置使用了相同的键和值，只因查询向量不同，汇总出的特征就不同。

将两个查询向量按行排列成矩阵 $Q$，一次矩阵乘法就能同时计算两个位置的匹配分数。下面将这一过程推广到一批长度为 $T$ 的序列。多头注意力将 Q、K、V 分别沿特征维度等分为 $H$ 组，每组独立计算注意力，每个头的维度为 $d_h=d_{\text{model}}/H$。表中的 $M$ 是用来限制可见范围的加性掩码，暂时取 0。

| 张量 | 形状 | 含义 |
| --- | --- | --- |
| Q、K、V | $B\times H\times T\times d_h$ | 每个注意力头的查询、键和值向量 |
| $S=QK^\mathsf{T}/\sqrt{d_h}$ | $B\times H\times T\times T$ | 归一化之前的匹配分数 |
| $A=\operatorname{softmax}(S+M)$ | $B\times H\times T\times T$ | 沿最后一个维度归一化的权重 |
| $AV$ | $B\times H\times T\times d_h$ | 加权汇总的结果 |

分数矩阵 $S$ 的最后两维都是 $T$，因为每个查询位置都要与 $T$ 个键逐一匹配。这里的转置只交换 K 的最后两维。对每一行应用 softmax 后，权重矩阵 $A$ 中的第 $i$ 行第 $j$ 列就表示计算位置 $i$ 的输出时，值向量 $v_j$ 对应的权重。各头分别计算 $AV$ 后，模型将结果拼接回 $B\times T\times d_{\text{model}}$，再做输出投影。对应公式见 [Transformer 原论文](https://arxiv.org/html/1706.03762v7#S3.SS2)。

![两个查询位置的单头注意力计算。权重矩阵 A 的第一行与值矩阵 V 相乘，得到位置 0 的输出向量，约为 (1.3395, 1.3210)](/images/llm-series/foundation-attention-matrix-zh.svg)

图中 $AV$ 的两行就是刚才算出的两个输出。现在将位置 0 和 1 分别对应到 `c` 和 `a`，就能看出为什么需要掩码。位置 0 本应根据 `c` 预测 `a`，但它的输出里已经包含了约 $0.3302v_1$，也就是来自目标字符 `a` 的信息。

加入因果掩码后，位置 0 只能访问自身，两个权重变为 $(1,0)$，输出也就变为 $v_0=(2,0)$。位置 1 仍能访问两个位置，输出保持不变。

<span id="32-两类-mask-各管什么"></span>

<span id="32-因果掩码与-padding-掩码"></span>

### 3.2 因果掩码与填充掩码如何限制可见范围

上例中的掩码解决了提前读取答案的问题。如果同一批次中还包含长度不足的序列，就需要同时考虑填充位置。对于一个有效的查询位置，只有同时满足以下两项条件的键才可见。

1. **因果掩码（causal mask）** 将位置 $i$ 的可见范围限制在 $j\le i$。由于目标是第 $i+1$ 个 token，当前位置的输入可以参与预测。
2. **填充掩码（key padding mask）** 屏蔽注意力矩阵中所有 PAD 对应的列，避免有效位置从填充符中读取信息。PAD 自身作为查询位置时对应的是矩阵的行，需要单独处理。

例如，设输入为 `cats`，长度 $T=4$。由于没有 PAD，只需要因果掩码。下表中 `1 / True` 表示允许访问，`0 / False` 表示屏蔽，行对应查询位置，列对应键的位置。

| query \ key | 0 | 1 | 2 | 3 |
| --- | --- | --- | --- | --- |
| 0 | 1 | 0 | 0 | 0 |
| 1 | 1 | 1 | 0 | 0 |
| 2 | 1 | 1 | 1 | 0 |
| 3 | 1 | 1 | 1 | 1 |

<!-- concept-figure:causal-mask -->

![四个位置的注意力分数在应用因果掩码前后的变化。位置 1 只能访问位置 0 和 1，位置 2 和 3 的权重均为 0](/images/llm-series/foundation-attention-mask-zh.svg)

上图给出了这四个位置的一组示例分数。以蓝框中的位置 1（`a`）为例，左图的原始分数依次为 $(0.19,0.50,0.30,0.48)$。由于这个位置要预测 `t`，右图只保留 `c` 和 `a` 对应的分数，得到 $(0.19,0.50,-\infty,-\infty)$。逐项取指数再归一化后，权重约为 $(0.4231,0.5769,0,0)$，因此 `t` 和 `s` 都不会参与这一位置的特征计算。

这里容易把布尔掩码里的 0 和加性掩码里的 0 混淆。前者表示屏蔽，后者表示给原分数加 0，也就是保持不变。要在加性掩码中屏蔽未来位置，需要加上 $-\infty$，因为 $e^{-\infty}=0$。如果直接把未来位置的分数设为 0，$e^0=1$，这些位置仍会分到正的权重。

<!-- /concept-figure:causal-mask -->

:::warning
PyTorch 的不同接口对布尔掩码有不同的约定。本文使用的 [scaled_dot_product_attention](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html)（SDPA）用 `True` 表示允许访问，而 [MultiheadAttention](https://docs.pytorch.org/docs/stable/generated/torch.nn.MultiheadAttention.html) 的布尔 `attn_mask` 和 `key_padding_mask` 均用 `True` 表示屏蔽。切换接口时，需要同时调整掩码的取值和形状。
:::

<span id="33-pad-query-不能只靠遮-key-处理"></span>

<span id="33-pad-query-的全屏蔽行处理"></span>

<span id="33-pad-这一行全部被屏蔽时怎么办"></span>

### 3.3 避免填充位置的注意力分数被整行屏蔽

把第 2.3 节第三行的 `BOS c a` 从 3 个位置补齐到 5 个位置。采用左侧填充时，输入为 `PAD PAD BOS c a`。前两行根据因果规则只能访问 PAD，再屏蔽所有 PAD 列，这两行就没有任何可见位置了。如果直接计算 softmax，分子和分母都会变成 0，结果可能为 NaN。

处理办法是**让每个 PAD 位置只访问自己，再将它的输出清零**。这样，每行至少有一个有限的分数，同时有效位置仍然无法读取 PAD。左侧填充对应的掩码如下。

| query \ key | PAD₀ | PAD₁ | BOS | c | a |
| --- | --- | --- | --- | --- | --- |
| PAD₀ | 1 | 0 | 0 | 0 | 0 |
| PAD₁ | 0 | 1 | 0 | 0 | 0 |
| BOS | 0 | 0 | 1 | 0 | 0 |
| c | 0 | 0 | 1 | 1 | 0 |
| a | 0 | 0 | 1 | 1 | 1 |

换成右侧填充，输入变为 `BOS c a PAD PAD`。最后两个位置原本可以访问前面的有效字符，因此只把对角线设为 1 还不够，需要将整个 PAD 行替换为单位矩阵的对应行。比较上下两张表可以发现，`BOS c a` 对应的 $3\times3$ 子矩阵完全相同。

| query \ key | BOS | c | a | PAD₃ | PAD₄ |
| --- | --- | --- | --- | --- | --- |
| BOS | 1 | 0 | 0 | 0 | 0 |
| c | 1 | 1 | 0 | 0 | 0 |
| a | 1 | 1 | 1 | 0 | 0 |
| PAD₃ | 0 | 0 | 0 | 1 | 0 |
| PAD₄ | 0 | 0 | 0 | 0 | 1 |

下面的函数接收形状为 `(B, T)` 的 token ID 张量，返回形状为 `(B, 1, T, T)` 的布尔掩码和有效位置标记 `valid`。掩码的第二维为 1，因此所有注意力头可以通过广播共享同一份掩码。

```python
import torch
from torch import nn
from torch.nn import functional as F


def make_safe_allow_mask(token_ids, pad_id):
    valid = token_ids.ne(pad_id)                  # (B, T)
    length = token_ids.shape[1]
    causal = torch.ones(
        length, length, dtype=torch.bool, device=token_ids.device
    ).tril()
    diagonal = torch.eye(length, dtype=torch.bool, device=token_ids.device)
    real_rows = valid[:, :, None] & valid[:, None, :] & causal[None, :, :]
    pad_rows = (~valid[:, :, None]) & diagonal[None, :, :]
    allowed = real_rows | pad_rows
    return allowed[:, None, :, :], valid
```

左侧填充的序列 `PAD PAD BOS c a` 中，只有最后三个位置包含有效输入，所以 `valid` 为 `[[False, False, True, True, True]]`。同一个标记要用两次。

- `valid[:, :, None]` 的形状为 `(1, 5, 1)`，用来选出有效的查询行。
- `valid[:, None, :]` 的形状为 `(1, 1, 5)`，用来选出有效的键列。

两个张量通过广播做逻辑与，选中最后三行和最后三列的交叉区域。再与 `tril()` 生成的下三角取交集，就得到了上表右下角的有效区域。

`pad_rows` 从单位矩阵中取出前两行，与上述结果合并后，恰好得到第一张表中的完整掩码。这样处理也能避免全 PAD 序列出现整行屏蔽，但这类序列没有训练目标，可以在准备数据时直接过滤。

<span id="34-把-attention-放回-decoder"></span>

<span id="34-decoder-block-与完整模型"></span>

<span id="34-把注意力前馈网络和残差接成模型"></span>

### 3.4 组合多头自注意力、前馈网络与残差连接

一个 Decoder Block 中有两次特征更新。以 `a` 所在的位置为例，自注意力负责将 `c` 和 `a` 的信息汇总到当前位置，前馈网络（FFN）则只在当前位置上进一步组合这些特征。两个子层都采用 pre-norm 结构，先做层归一化（LayerNorm），再将子层的输出与归一化前的隐藏状态相加。

- **自注意力与残差连接**。`norm1` 按每个位置的特征均值和方差进行标准化，再做可学习的缩放和平移。`qkv` 根据归一化后的特征计算 Q、K、V。各头的注意力结果拼接后，`out` 将它们投影回 64 维，从而可以通过 `hidden + attended` 与原输入逐项相加。
- **前馈网络与残差连接**。`ffn(norm2(hidden))` 先对更新后的特征做归一化，再将 64 维向量映射到 256 维，经过 GELU 后映射回 64 维，最后与本次更新前的向量相加。这里的 GELU 引入了非线性，否则两次线性变换仍然可以合并为一次。

下面的 `TinyDecoder` 默认包含两个 Decoder Block。进入第一个 Block 前，模型将字符嵌入与位置嵌入相加，让同一个字符在不同位置拥有不同的输入特征。经过最后一个 Block 和 LayerNorm 后，输出层 `lm_head` 将每个位置的 64 维特征映射成 41 个词表分数。

这里采用的是加法位置编码。另一种做法是让 Q 和 K 随位置旋转，具体推导见 [RoPE 位置编码](/posts/2026-05-16-llm-rope-rotary-position-embedding/)。

```python
class DecoderBlock(nn.Module):
    def __init__(self, d_model, num_heads):
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError('d_model must be divisible by num_heads')
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out = nn.Linear(d_model, d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Linear(4 * d_model, d_model),
        )

    def forward(self, hidden, allowed, valid):
        batch, length, width = hidden.shape
        qkv = self.qkv(self.norm1(hidden))
        qkv = qkv.reshape(batch, length, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        attended = F.scaled_dot_product_attention(
            q, k, v, attn_mask=allowed, dropout_p=0.0, is_causal=False
        )
        attended = attended.transpose(1, 2).reshape(batch, length, width)
        # Clear after the output projection too, since the projection has a bias.
        attended = self.out(attended).masked_fill(~valid[:, :, None], 0.0)
        hidden = hidden + attended
        hidden = hidden + self.ffn(self.norm2(hidden))
        return hidden.masked_fill(~valid[:, :, None], 0.0)


class TinyDecoder(nn.Module):
    def __init__(self, vocab_size, pad_id, max_length, d_model=64,
                 num_heads=4, num_layers=2):
        super().__init__()
        self.pad_id = pad_id
        self.max_length = max_length
        self.token_embedding = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        self.position_embedding = nn.Embedding(max_length, d_model)
        self.blocks = nn.ModuleList([
            DecoderBlock(d_model, num_heads) for _ in range(num_layers)
        ])
        self.final_norm = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size)

    def forward(self, token_ids):
        if token_ids.ndim != 2 or not 1 <= token_ids.shape[1] <= self.max_length:
            raise ValueError('Expected (B, T), with 1 <= T <= max_length')
        allowed, valid = make_safe_allow_mask(token_ids, self.pad_id)
        # Count real tokens, so left/right padding does not shift their positions.
        positions = (valid.long().cumsum(dim=1) - 1).clamp_min(0)
        hidden = self.token_embedding(token_ids) + self.position_embedding(positions)
        hidden = hidden.masked_fill(~valid[:, :, None], 0.0)
        for block in self.blocks:
            hidden = block(hidden, allowed, valid)
        return self.lm_head(self.final_norm(hidden))  # (B, T, vocab_size), logits
```

对照第 3.1 节的形状表，代码中的 `d_model=64`、`num_heads=4` 对应 $d_h=64/4=16$。`qkv` 一次生成三组投影，因此每个位置有 $3\times64=192$ 个输出值，具体拆分过程如下。

```text
hidden                         (B, T, 64)
→ norm1，再经过 qkv 线性层      (B, T, 192)
→ reshape(B, T, 3, 4, 16)       (B, T, 3, 4, 16)
→ permute(2, 0, 3, 1, 4)        (3, B, 4, T, 16)
→ unbind(0)                    Q、K、V 各为 (B, 4, T, 16)
```

`reshape` 将这 192 个数按投影组、注意力头和头内特征拆分为 `(3, 4, 16)`。`permute` 把投影组移到第一个维度后，`unbind(0)` 就可以沿这个维度拆出 `q, k, v`。

左右填充还涉及一个容易忽略的问题。第 3.3 节中，`BOS c a` 对应的注意力掩码虽然相同，但如果直接按列编号，左侧填充时 `a` 的位置是 4，右侧填充时却是 2。这样，即便读取的字符相同，模型也会加上不同的位置嵌入。

为此，`TinyDecoder.forward` 只对有效 token 编号。左侧填充时，`valid.long()` 为 `[0, 0, 1, 1, 1]`，累加后得到 `[0, 0, 1, 2, 3]`。再减 1 并将负数截断为 0，就得到 `[0, 0, 0, 1, 2]`。前两个 PAD 的特征随后被清零，剩下的 `BOS c a` 与右侧填充时一样，位置编号都是 0、1、2。

因果约束已经包含在 `allowed` 中，所以调用 SDPA 时设置 `is_causal=False`。每个 Block 都在注意力输出投影后和第二次残差相加后将 PAD 特征清零。由于 `lm_head` 带有偏置，PAD 对应的词表分数仍可能非零，计算损失时还需按标签过滤。

本例将 `dropout_p` 固定为 0。若希望仅在训练时启用 dropout，需要在调用 SDPA 时显式传入 `dropout_p=p if self.training else 0.0`，因为该函数直接使用传入的概率。

<span id="4-训练与文本生成"></span>

## 4. 模型训练与自回归文本生成

<span id="41-只在有效标签上计算-loss"></span>

<span id="41-有效标签的交叉熵与参数更新"></span>

<span id="41-计算-loss再更新模型参数"></span>

### 4.1 在有效预测位置上计算交叉熵并更新参数

以第 1 节的 `cat → ats` 为例，模型在 `c`、`a`、`t` 三个位置分别预测 `a`、`t`、`s`。设模型为正确字符分配的概率为 $p$，该位置的交叉熵损失就是 $-\ln p$。假设三个目标的预测概率如下。

| 可见前缀 | 目标字符 | 目标概率 $p$ | 损失 $-\ln p$ |
| --- | --- | ---: | ---: |
| `c` | `a` | 0.5 | 0.693 |
| `ca` | `t` | 0.25 | 1.386 |
| `cat` | `s` | 0.1 | 2.303 |

三个目标中，模型给 `s` 的概率最低，因此这一项损失最大。该窗口的平均损失为 $-(\ln 0.5+\ln 0.25+\ln 0.1)/3\approx1.461$。

计算整个批次的损失时，**分母应当是有效标签的总数**。例如，第 2.3 节的四个窗口分别提供 1、2、3、3 个有效标签。将这 9 项损失相加后除以 9，每个标签的权重都是 $1/9$。如果先求每个窗口的平均损失，再对四个窗口取平均，第一个窗口中唯一的标签就会占总权重的 $1/4$，相当于最后一个窗口中每个标签权重（$1/12$）的 3 倍。

下面的 `next_token_loss` 将形状为 $(B,T,41)$ 的 logits 展平为 `(B*T, 41)`，再由 `F.cross_entropy` 直接根据原始分数计算交叉熵。`reduction='sum'` 对有效位置求和，最后除以有效标签数 `count`。

```python
def next_token_loss(logits, labels, token_ids, pad_id):
    labels = labels.masked_fill(token_ids.eq(pad_id), pad_id)
    count = labels.ne(pad_id).sum()
    if count.item() == 0:
        raise ValueError('This batch has no supervised tokens')
    total = F.cross_entropy(
        logits.reshape(-1, logits.shape[-1]),
        labels.reshape(-1),
        ignore_index=pad_id,
        reduction='sum',
    )
    return total / count


if not input_rows:
    raise ValueError('Training text must contain at least one supported character')
inputs = torch.tensor(input_rows, dtype=torch.long)
labels = torch.tensor(label_rows, dtype=torch.long)
model = TinyDecoder(tokenizer.size(), tokenizer.pad_id, max_sequence_length)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

# One training step; repeat with batches to actually train the model.
model.train()
optimizer.zero_grad(set_to_none=True)
loss = next_token_loss(model(inputs), labels, inputs, tokenizer.pad_id)
loss.backward()
optimizer.step()
```

在实际训练数据中，301 个窗口各有 20 个位置，一共是 6020 个位置。左侧的 PAD 从第一个窗口的 19 个逐步减少到 0，共有 $19+18+\cdots+1=190$ 个。因此，代码中的 `count` 为 **6020 − 190 = 5830**。同一个字符作为标签出现在不同窗口中，每次都计入分母。

[PyTorch 的 `ignore_index`](https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html) 跳过的是标签为 PAD 的位置。对于其余位置，交叉熵仍然在全部 41 个类别上计算，PAD 也在归一化的分母中。

一次更新包括四步。`zero_grad` 清除已有梯度，模型前向计算得到当前损失，`loss.backward()` 通过反向传播计算各参数的梯度，最后由 `optimizer.step()` 更新参数。

训练阶段用损失更新参数，评估阶段则固定参数，在未参与训练的数据上计算损失。对同一批有效目标的平均负对数概率取指数，就得到相应的[困惑度](/posts/2024-04-10-perplexity/#3-和交叉熵的关系)。如果训练语料由指令和回答组成，还需要决定哪些位置参与损失计算，详见 [SFT 的标签与掩码](/posts/2026-06-16-llm-mem-opt-5-sft/#13-shiftpadding-mask-和-response-mask-各管什么)。

<span id="42-从一次预测到自回归生成"></span>

### 4.2 根据最后一个有效位置的预测结果逐字符生成文本

训练时，同一个窗口内的每个有效位置都有标签。生成时，前面的字符已经确定，只有**最后一个有效位置**的输出用于预测新字符。下面仍以 `cat` 为提示词，将窗口缩短到 5 个位置，假设接下来依次生成 `s`、空格和 `r`。

| 步骤 | 送入模型的 token | 读取哪个位置的 logits | 假设选出的字符 |
| --- | --- | --- | --- |
| 1 | `PAD BOS c a t` | 最后一个有效位置 `t` | `s` |
| 2 | `BOS c a t s` | `s` | 空格 |
| 3 | `c a t s 空格` | 空格 | `r` |

第二轮选出空格后，`BOS c a t s 空格` 共有 6 个 token，超过窗口上限。第三轮计算时，程序移除最左侧的 BOS，保留最近的 5 个 token，重新从 0 开始编号。窗口移动只改变下一次预测时模型能读取的内容，已经生成的字符仍保留在返回结果中。

![GPT-2 依次生成 A robot may not，每次生成的 token 都会成为下一步的输入。](/images/llm-series/sourced/jay-alammar-autoregression.gif)

动画中，顶部 Output 新增的 token 会成为下一轮底部 Input 的一部分。下面的实现没有使用 KV Cache，每轮都对当前窗口重新计算注意力。

第 3.3 节比较过左右两种填充方式。虽然它们在有效位置上的预测应该一致，但最后一个有效位置的列号可能不同。`generate_greedy` 只处理一条提示词，统一在左侧补齐，所以可以直接读取 `model(inputs)[0, -1]`。即使提示词为空，最后一列也有 BOS。若改为右侧填充，`BOS c a PAD PAD` 就应该读取索引 2，而非最后一列。

```python
@torch.no_grad()
def generate_greedy(model, tokenizer, prompt, max_new_tokens=30):
    if max_new_tokens < 0:
        raise ValueError('max_new_tokens must be nonnegative')
    model.eval()
    device = next(model.parameters()).device
    token_ids = [tokenizer.bos_id] + tokenizer.tokenize(prompt)
    for _ in range(max_new_tokens):
        context = token_ids[-model.max_length:]
        context = [tokenizer.pad_id] * (model.max_length - len(context)) + context
        inputs = torch.tensor([context], dtype=torch.long, device=device)
        next_logits = model(inputs)[0, -1].clone()
        # PAD/BOS are not ordinary continuation characters.
        next_logits[[tokenizer.pad_id, tokenizer.bos_id]] = float('-inf')
        next_id = int(next_logits.argmax().item())
        token_ids.append(next_id)
    return ''.join(tokenizer.token_to_character(i) for i in token_ids[1:])
```

`generate_greedy` 使用**贪心解码（greedy decoding）**。词表共有 41 项，其中 PAD 用于补齐，BOS 用于标记起点。函数先将这两项的分数设为负无穷，再从剩余的 39 个普通字符中选出得分最高的一项。由于 softmax 保持分数的大小顺序，直接对 logits 取 `argmax` 即可。

如果希望同一个提示词产生多种续写结果，可以将候选字符的分数转换为概率，再根据这个分布随机采样。贪心解码与随机采样的区别可参见 [Hugging Face 生成策略文档](https://huggingface.co/docs/transformers/v4.45.2/en/generation_strategies#decoding-strategies)。关于 Temperature、Top-K 和 Top-P 对候选分布的影响，详见[生成时如何选下一个 token](/posts/2026-05-16-llm-decoding-strategies/)。

当前函数生成 `max_new_tokens` 个字符后停止，并返回包含原提示词的完整文本。若希望模型根据上下文决定何时结束，需要在词表中加入结束符 EOS，将它作为训练序列末尾的预测目标，并在生成阶段检测到 EOS 时终止循环。

<span id="5-代码与验证边界"></span>

<span id="5-运行条件与测试情况"></span>

<span id="5-怎样运行示例还有哪些测试未做"></span>

## 5. 运行示例与验证不同填充方式下的预测结果

安装 PyTorch 后，将上述六段 Python 代码依次保存到同一个文件中，在末尾调用 `print(generate_greedy(model, tokenizer, "cat", max_new_tokens=30))`。返回值包含 3 个提示字符和 30 个新字符，所以总长度为 33。它可以超过训练窗口的长度 20，因为每轮计算只使用最近的 20 个 token。

在检查续写内容之前，可以先用第 3.3 节的例子验证掩码和位置编号。将 `BOS c a` 分别填充为 `PAD PAD BOS c a` 和 `BOS c a PAD PAD`，两次输入的有效部分完全相同，因此同一模型给出的三个有效位置的 logits 也应该在浮点误差范围内一致。下面的检查可以直接追加到脚本末尾。

```python
ids = [tokenizer.bos_id] + tokenizer.tokenize("ca")
pads = [tokenizer.pad_id] * 2
batch = torch.tensor([pads + ids, ids + pads], dtype=torch.long)
model.eval()
with torch.no_grad():
    scores = model(batch)
torch.testing.assert_close(scores[0, 2:], scores[1, :3], atol=1e-5, rtol=1e-5)
```

这里分别取左填充序列的后三个位置和右填充序列的前三个位置，逐一比较模型在 BOS、`c` 和 `a` 处的预测。如果结果不一致，可以从掩码中的有效区域和这三个位置的编号两处排查。

上述示例已在 CPU 上验证前向计算、反向传播、参数更新和文本生成，尚未测试 GPU 执行情况或评估生成质量。示例只更新了一次参数，因此初始输出可能还无法组成完整的单词。要观察模型如何学习续写，可以重复执行第 4.1 节中从 `zero_grad` 到 `optimizer.step()` 的四行代码，每隔几步记录训练损失，并比较同一提示词下的生成结果。

相关实验仓库 [Text-Generator-With-Decoder](https://github.com/CHENHUI-X/Text-Generator-With-Decoder/tree/main) 使用了另一套实现。复现本文示例时，建议配套使用文中的数据构造、BOS 编号和掩码逻辑。

<span id="reference"></span>

## 参考资料

- [Attention Is All You Need](https://arxiv.org/abs/1706.03762)：attention、causal mask 与训练并行性的原始说明
- [PyTorch scaled_dot_product_attention](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html)：mask 约定、张量形状与 dropout 参数
- [PyTorch MultiheadAttention](https://docs.pytorch.org/docs/stable/generated/torch.nn.MultiheadAttention.html)：key padding mask 与布尔屏蔽语义
- [PyTorch CrossEntropyLoss](https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html)：logits、类别标签与 ignore_index
- [Hugging Face generation strategies](https://huggingface.co/docs/transformers/v4.45.2/en/generation_strategies)：greedy 与随机采样
- [Building a language model](https://wingedsheep.com/building-a-language-model/)：原始实现思路的参考文章

<details class="image-credits" data-pagefind-ignore>
<summary>配图来源与许可</summary>

1. 注意力矩阵的计算原理参考 Jay Alammar 的[The Illustrated Transformer — Matrix Calculation of Self-Attention](https://jalammar.github.io/illustrated-transformer/#matrix-calculation-of-self-attention)，[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)。本文根据二维向量算例重新绘制。[原图](/images/llm-series/sourced/jay-alammar-attention-matrix.png)。
2. 因果掩码算例的分数来自 Jay Alammar 的[The Illustrated GPT-2](https://jalammar.github.io/illustrated-gpt2/)，[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)。本文重新绘制矩阵，并补充归一化后的权重。[原图](/images/llm-series/sourced/jay-alammar-attention-mask.png)。
3. [Jay Alammar，The Illustrated GPT-2](https://jalammar.github.io/illustrated-gpt2/)（[原动画](https://jalammar.github.io/images/xlnet/gpt-2-autoregression-2.gif)，[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)）。

</details>
