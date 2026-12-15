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

以 `cats rule the world` 这句话为例，字符级语言模型需要根据 `c` 预测 `a`，根据 `ca` 预测 `t`，再根据 `cat` 预测 `s`。训练时，我们希望在一次前向计算中完成这些预测，同时保证每个位置只能利用截至当前位置的输入。否则，模型预测 `t` 时就能直接从输入的下一个位置读到 `t`。

本文用 PyTorch 实现一个小型的 Transformer 文本生成器。模型采用 decoder-only 架构，每层通过因果自注意力汇总当前字符及其前文的信息，再由前馈网络更新各个位置的特征。我们将用 13 句英文构造训练样本，结合具体的输入和标签，说明如何在并行训练中实现上述限制。

:::note
下文用 `(B, T, d)` 表示一批文本的特征张量。`B` 是批次中的序列数，`T` 是每条序列补齐后的长度，`d` 是每个位置的特征维度。本文将每个普通字符视为一个 token，其他切分方式见[文字如何变成 token](/posts/2026-05-16-llm-tokenization-guide/)。
:::

<span id="1-准备先看完整流程"></span>

<span id="1-数据模型训练与生成流程"></span>

<span id="1-从训练数据到生成文本"></span>

## 1. 从训练样本到自回归生成的完整流程

1. **构造样本**。分词器将字符序列转换成 token ID 序列。构造训练样本时，每个位置的标签取下一个字符的 ID。
2. **计算预测分数**。模型将字符嵌入与位置嵌入相加，经过多层 Decoder 后，由输出层计算词表中每个候选的分数（logit）。
3. **更新参数**。训练时，根据有效位置的预测分数和目标标签计算交叉熵损失，再通过反向传播和优化器更新模型参数。
4. **生成文本**。给定提示词，模型根据最后一个有效位置的分数选出下一个 token。程序将它追加到输入序列末尾，作为下一轮预测的上下文。

模型的隐藏维度和词表大小分别决定了输出层的输入、输出维度。在本文的实现中，Decoder 为每个位置生成一个 64 维的隐藏向量。由于词表中有 41 个候选，输出层需要将这个向量映射为 41 个分数。

训练与生成的关键区别在于，训练样本已经包含完整的字符序列。以 `cat` 为输入时，模型借助因果掩码（causal mask），可以并行计算前缀 `c`、`ca` 和 `cat` 对应的预测结果。生成时，后续字符尚未确定，只有在本轮选出 `s` 后，下一轮才能以 `cats` 为前缀继续预测。这种将生成结果作为后续输入的方式称为自回归生成。

<span id="2-数据构造"></span>

<span id="2-准备训练数据"></span>

## 2. 字符编码与训练样本的构造

<span id="21-字符token-id-和-embedding"></span>

### 2.1 从字符编号到可学习的嵌入向量

字符编码分为两步。分词器先为每个字符分配一个整数编号，模型再根据编号查找对应的嵌入向量。例如，`cat` 的编码是 `[13, 11, 30]`，这三个编号分别对应嵌入表中的三行。

本文使用的字符级分词器支持 26 个小写英文字母、10 个数字，以及空格、逗号和句号。除此之外，词表中还包含两个特殊 token。

- `<pad>` 用于将长度不足的序列补齐到指定长度，补齐的位置不参与损失计算。
- `<bos>` 标记序列的起点。即使提示词为空，模型也能根据这个标记预测第一个字符。

因此，词表大小为 **26 + 10 + 3 + 2 = 41**。按下列代码中的顺序从 0 开始编号，PAD、`a`、`c`、空格和 BOS 的 ID 分别是 0、11、13、39 和 40。构造输入时，我们通过 `bos_id` 引用起始标记。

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

字符的 ID 决定了模型从嵌入表（embedding）中读取哪一行，而这行向量的具体取值由训练决定。例如，字符 `a` 对应索引 11。假设每个字符用三维向量表示，索引 11 处的向量可能是 `[0.2, -0.1, 0.7]`。后面的模型将向量维度 $d_{\text{model}}$ 设为 64，嵌入表的形状也就相应地变为 $41\times64$。

<span id="22-输入和标签错开一位"></span>

### 2.2 利用滑动窗口构造输入序列和下一字符标签

我们用句号和空格将 13 句英文连接成一段连续的文本。这样，模型除了学习句子内部的字符组合，也会学习句号、空格与下一句首字符之间的关系。本例没有在句末插入结束符 EOS，生成阶段由程序限制输出长度。

设输入长度为 $L=3$。对于连续的四个字符 `cats`，取前三个字符 `cat` 作为输入，取后三个字符 `ats` 作为标签。由于标签相对输入向后错开一位，三个位置分别对应以下预测任务。

- 第一个位置以 `c` 为前缀，目标字符是 `a`。
- 第二个位置以 `ca` 为前缀，目标字符是 `t`。
- 第三个位置以 `cat` 为前缀，目标字符是 `s`。

如果只对最后一个位置计算损失，这个窗口就只能提供 `cat → s` 这一条训练信号。对三个位置分别计算损失，模型还可以利用前两个较短的前缀学习预测。

为了让模型也能学习如何预测语料的第一个字符，我们在语料开头依次添加 **$L-1$ 个 PAD 和 1 个 BOS**，再以步长 1 滑动长度为 $L+1$ 的窗口。每个窗口的前 $L$ 个 token 构成输入，后 $L$ 个 token 构成原始标签。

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

对于长度为 $N$ 的序列，长度为 $L+1$ 的窗口最晚可以从索引 $N-L-1$ 开始。由于起始索引从 0 开始计数，合法窗口的数量为 $\max(0,N-L)$。上述语料共有 301 个字符，添加 19 个 PAD 和 1 个 BOS 后，总长度为 321。取 $L=20$，最终得到 $321-20=301$ 个训练窗口。

<span id="23-把第一组和最后一组摊开看"></span>

<span id="23-滑动窗口与标签对齐示例"></span>

<span id="23-用-cats-检查每个位置的输入和标签"></span>

### 2.3 以 cats 为例说明填充位置与训练标签的对齐

将语料缩短为 `cats`，并取 $L=3$，可以得到下表中的四个窗口。表中的 `PAD` 和 `BOS` 各占一个 token。

| 滑动窗口 | 输入 `x` | 原始标签 | 实际训练标签 `y` |
| --- | --- | --- | --- |
| `PAD PAD BOS c` | `PAD PAD BOS` | `PAD BOS c` | `PAD PAD c` |
| `PAD BOS c a` | `PAD BOS c` | `BOS c a` | `PAD c a` |
| `BOS c a t` | `BOS c a` | `c a t` | `c a t` |
| `c a t s` | `c a t` | `a t s` | `a t s` |

第一行的第二个输入是 PAD，对应的原始标签却是 BOS。如果直接使用原始标签，模型就会收到一项额外的训练任务，即根据填充符预测序列起点。为避免这种情况，`split_inputs_and_labels` 将所有 PAD 输入对应的标签改为 PAD，后续再通过 `ignore_index` 忽略这些位置。因此，第一行只有 `BOS → c` 参与损失计算。

同样的规则也适用于右侧填充。例如，输入 `BOS c a PAD PAD` 对应的标签可以是 `c a t PAD PAD`。只要输入与标签在同一侧补齐，三个有效位置的预测目标就保持不变。

<span id="3-mask-attention"></span>

<span id="3-带掩码的自注意力"></span>

## 3. 多头自注意力与 Decoder 的实现

<span id="31-先把-qkv-和维度讲清楚"></span>

<span id="31-qkv-的计算与张量维度"></span>

<span id="31-怎样算出-qkv它们有多大"></span>

### 3.1 Q、K、V 的线性投影与多头注意力计算

自注意力层需要为每个位置计算两类信息，即当前位置与其他位置的相关程度，以及从这些位置汇总的特征。设输入张量为 $X\in\mathbb{R}^{B\times T\times d_{\text{model}}}$，通过三组线性变换可以分别得到查询向量（Query）、键向量（Key）和值向量（Value）：

$$
Q=XW_Q,\qquad K=XW_K,\qquad V=XW_V.
$$

这三个权重矩阵的形状均为 $d_{\text{model}}\times d_{\text{model}}$，序列中的各个位置共享同一组投影参数。为简洁起见，公式中省略了偏置项。实现时，可以用一个 `nn.Linear` 同时计算三组投影。

对于一个给定的查询位置，模型将其 Q 向量与各个可见位置的 K 向量做点积，再将缩放后的分数转换为注意力权重。匹配分数越高，对应位置的 V 向量在加权求和时所占的权重就越大。

以单个注意力头为例，设当前查询向量为 $q=(1,0)$，两个可见位置的键向量分别为 $k_0=(1,0)$、$k_1=(0,1)$，值向量分别为 $v_0=(2,0)$、$v_1=(0,4)$。下面从投影后的向量开始计算。

1. **匹配**：点积是对应坐标乘积的和，所以 $q\cdot k_0=1$，$q\cdot k_1=0$。
2. **缩放**：每个向量有两维，把点积除以 $\sqrt 2$，得到 $(1/\sqrt 2,0)$。这样可以控制维度增大时点积的波动。
3. **转成权重**：softmax 先取指数，再除以两项的和。第一个位置的权重是 $a=e^{1/\sqrt 2}/(e^{1/\sqrt 2}+1)\approx0.6698$，另一个是 $1-a\approx0.3302$。
4. **汇总**：输出为 $av_0+(1-a)v_1=(2a,4(1-a))\approx(1.3395,1.3210)$。

这个例子只计算了一个查询位置的输出。将所有查询向量按行排列成矩阵，就可以通过矩阵乘法并行计算各个位置的注意力输出。此时得到的仍然是特征向量，词表中各字符的分数由最后的输出层计算。

多头注意力将 Q、K、V 各自沿特征维度等分为 $H$ 组，每组独立计算注意力权重和加权结果。每个头的维度为 $d_h=d_{\text{model}}/H$。例如，$d_{\text{model}}=64,H=4$ 时，每个头的维度为 16。下表列出了拆分后各张量的形状，其中 $S$ 为分数矩阵，$A$ 为权重矩阵，$M$ 为下一节介绍的加性掩码。

| 张量 | 形状 | 含义 |
| --- | --- | --- |
| Q、K、V | $B\times H\times T\times d_h$ | 每个 head 的查询、匹配和内容向量 |
| $S=QK^\mathsf{T}/\sqrt{d_h}$ | $B\times H\times T\times T$ | softmax 前的 attention scores |
| $A=\operatorname{softmax}(S+M)$ | $B\times H\times T\times T$ | 沿最后一个维度归一化的权重 |
| $AV$ | $B\times H\times T\times d_h$ | 加权汇总的结果 |

矩阵 $S$ 的最后两个维度分别对应查询位置和键的位置。由于 $K^\mathsf{T}$ 只交换 K 的最后两个维度，$S$ 中的第 $i$ 行第 $j$ 列就表示位置 $i$ 对位置 $j$ 的匹配分数。各个注意力头分别算出 $AV$ 后，模型沿特征维度拼接这些结果，得到形状为 $B\times T\times d_{\text{model}}$ 的张量，再进行输出投影。对应公式见 [Transformer 原论文](https://arxiv.org/html/1706.03762v7#S3.SS2)。

![两个查询位置的单头注意力计算。权重矩阵 A 的第一行与值矩阵 V 相乘，得到位置 0 的输出向量，约为 (1.3395, 1.3210)](/images/llm-series/foundation-attention-matrix-zh.svg)

沿用前面的算例，将查询向量 $q=(1,0)$ 记作 $q_0$，再令第二个位置的查询向量为 $q_1=(0,1)$。如图所示，将两个查询向量按行排列成矩阵 $Q$，与 $K^\mathsf{T}$ 相乘并除以 $\sqrt{2}$，就得到 $2\times2$ 的分数矩阵 $S$。对 $S$ 逐行应用 softmax，得到权重矩阵 $A$。每一行的两个权重分别对应 $v_0$ 和 $v_1$。按这两个权重对值向量加权求和，得到的就是该查询位置的输出。图中 $AV$ 的第一行与前面的手算结果一致，第二行则是位置 1 的输出，约为 $(0.6605,2.6790)$。

图中的两个位置可以互相访问。对于字符预测任务，第二个位置的字符正是第一个位置的预测目标。如果第一个位置能直接利用第二个位置的值向量，模型就会提前获得目标字符的信息。因此，Decoder 还需要在计算 softmax 前加入掩码 $M$，限制每个位置可以访问的上下文。

此外，模型还需要区分字符在序列中的位置。本文在输入层将可学习的位置嵌入与字符嵌入相加。另一种方案是在得到 Q 和 K 后，根据位置对这两个向量进行旋转，详见 [RoPE 位置编码](/posts/2026-05-16-llm-rope-rotary-position-embedding/)。

<span id="32-两类-mask-各管什么"></span>

<span id="32-因果掩码与-padding-掩码"></span>

### 3.2 因果掩码与填充掩码如何限制可见范围

对于任意一个有效的查询位置，模型需要同时满足两项约束。

1. **因果掩码（causal mask）** 将位置 $i$ 的可见范围限制在 $j\le i$。由于目标是第 $i+1$ 个 token，当前位置的输入可以参与预测。
2. **填充掩码（key padding mask）** 屏蔽注意力矩阵中所有 PAD 对应的列，避免有效位置从填充符中读取信息。PAD 自身作为查询位置时对应的是矩阵的行，需要单独处理。

下表以长度 $T=4$、不含填充符的序列为例，展示因果掩码的结构。`1 / True` 表示允许访问，`0 / False` 表示屏蔽。

| query \ key | 0 | 1 | 2 | 3 |
| --- | --- | --- | --- | --- |
| 0 | 1 | 0 | 0 | 0 |
| 1 | 1 | 1 | 0 | 0 |
| 2 | 1 | 1 | 1 | 0 |
| 3 | 1 | 1 | 1 | 1 |

<!-- concept-figure:causal-mask -->

![四个位置的注意力分数在应用因果掩码前后的变化。位置 1 只能访问位置 0 和 1，位置 2 和 3 的权重均为 0](/images/llm-series/foundation-attention-mask-zh.svg)

如图所示，左侧矩阵是应用掩码前的分数 $S$，右侧矩阵是加入因果掩码后的分数 $S+M$。以蓝框中的查询位置 1 为例，模型保留位置 0 和 1 的分数，将未来位置 2 和 3 的分数设为 $-\infty$。对这一行应用 softmax 后，四个位置的权重约为 $(0.4231,0.5769,0,0)$。

这里需要区分掩码值与加上掩码后的分数。主对角线及其下方的掩码值为 0，因此原始分数保持不变。主对角线上方对应未来位置，掩码值为 $-\infty$，使这些位置的指数项为 0。如果直接将未来位置的分数设为 0，由于 $e^0=1$，它们在归一化后仍会获得正的权重。

<!-- /concept-figure:causal-mask -->

:::warning
PyTorch 的不同接口对布尔掩码有不同的约定。本文使用的 [scaled_dot_product_attention](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html)（SDPA）用 `True` 表示允许访问，而 [MultiheadAttention](https://docs.pytorch.org/docs/stable/generated/torch.nn.MultiheadAttention.html) 的布尔 `attn_mask` 和 `key_padding_mask` 均用 `True` 表示屏蔽。切换接口时，需要同时调整掩码的取值和形状。
:::

<span id="33-pad-query-不能只靠遮-key-处理"></span>

<span id="33-pad-query-的全屏蔽行处理"></span>

<span id="33-pad-这一行全部被屏蔽时怎么办"></span>

### 3.3 避免填充位置的注意力分数被整行屏蔽

以左侧填充后的序列 `PAD PAD BOS c a` 为例。根据因果掩码，第一个位置只能访问自身，第二个位置只能访问前两个位置。由于这两个位置恰好都是 PAD，再叠加填充掩码后，前两行就没有任何可见的键了。直接对全为 $-\infty$ 的一行计算 softmax，分子与分母都会变成 0，结果可能为 NaN。

我们可以将有效位置和填充位置分开处理，保证每一行至少有一个有限的注意力分数。

- 对于有效的查询位置，只允许访问当前位置及之前的非 PAD 位置。
- 对于 PAD 对应的查询位置，将整行替换为单位矩阵的对应行，使其只能访问自身。
- 在注意力输出投影后将 PAD 对应的特征清零，并在计算损失时忽略相应的标签。

应用这套规则后，左侧填充序列的布尔掩码如下。

| query \ key | PAD₀ | PAD₁ | BOS | c | a |
| --- | --- | --- | --- | --- | --- |
| PAD₀ | 1 | 0 | 0 | 0 | 0 |
| PAD₁ | 0 | 1 | 0 | 0 | 0 |
| BOS | 0 | 0 | 1 | 0 | 0 |
| c | 0 | 0 | 1 | 1 | 0 |
| a | 0 | 0 | 1 | 1 | 1 |

对于右侧填充的输入 `BOS c a PAD PAD`，最后两个 PAD 原本都能访问前面的有效字符。如果只把主对角线上的元素设为 1，这些连接仍然存在。为了让两种填充方式采用一致的处理逻辑，我们同样替换整个 PAD 行，结果如下。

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

以只包含一条序列的批次为例，假设 `valid=[[False, True, True]]`。索引中的 `None` 用于插入一个维度，使 `valid[:, :, None]` 和 `valid[:, None, :]` 的形状分别为 `(1, 3, 1)` 和 `(1, 1, 3)`。前者标记有效的查询行，后者标记有效的键列。通过广播对二者做逻辑与（`&`），再与 `tril()` 生成的下三角矩阵取交集，就得到有效查询位置对应的可见范围。

对于剩余的 PAD 行，`pad_rows` 从 `torch.eye` 生成的单位矩阵中选出相应的行。两部分通过逻辑或（`|`）合并后，掩码的三行分别为 `[1,0,0]`、`[0,1,0]`、`[0,1,1]`。即使整条序列都是 PAD，掩码的每一行也至少保留一个可见位置。不过，这类样本没有有效的预测目标，构造训练数据时可以直接过滤。

<span id="34-把-attention-放回-decoder"></span>

<span id="34-decoder-block-与完整模型"></span>

<span id="34-把注意力前馈网络和残差接成模型"></span>

### 3.4 组合多头自注意力、前馈网络与残差连接

一个 Decoder Block 包含多头自注意力和前馈网络两个子层。本文采用 pre-norm 结构，在进入每个子层之前先进行层归一化（LayerNorm），再通过残差连接将归一化前的隐藏状态与子层的输出相加。具体计算过程如下。

1. `norm1(hidden)` 对每个位置的特征向量分别计算均值和方差，完成标准化后再进行可学习的缩放和平移。
2. `qkv` 根据归一化后的特征计算 Q、K、V。各个注意力头汇总可见位置的信息后，`out` 将拼接结果投影回原来的隐藏维度。
3. `hidden + attended` 将注意力子层的输出与原始隐藏状态相加，得到更新后的特征。
4. `ffn(norm2(hidden))` 先对更新后的特征进行归一化，再由前馈网络（FFN）独立处理每个位置的特征。前馈网络先将 64 维向量映射到 256 维，经过 GELU 激活函数后，再映射回 64 维。
5. 将前馈网络的输出与第 3 步得到的隐藏状态相加，作为当前 Decoder Block 的输出。

前馈网络中的两次线性变换如果直接串联，仍然可以合并为一次线性变换。因此，仅增加中间层的维度并不能增强网络的表达能力。GELU 在两次变换之间引入了非线性，使网络能够学习更复杂的特征组合。

下面的 `TinyDecoder` 默认包含两个这样的 Decoder Block。最后一层输出经过 LayerNorm 后，由 `lm_head` 映射为每个位置对应的 41 个词表分数。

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

在 `DecoderBlock.forward` 中，设 `d_model=64`、`num_heads=4`，则每个头的查询、键和值向量均为 16 维。下表展示了从隐藏状态到多头 Q、K、V 的形状变化。

```text
hidden                         (B, T, 64)
→ norm1，再经过 qkv 线性层      (B, T, 192)
→ reshape(B, T, 3, 4, 16)       (B, T, 3, 4, 16)
→ permute(2, 0, 3, 1, 4)        (3, B, 4, T, 16)
→ unbind(0)                    Q、K、V 各为 (B, 4, T, 16)
```

对于每个位置，`qkv` 输出的 192 个数依次对应 Q、K、V 三组投影。`reshape` 将最后一维拆成 `(3, 4, 16)`，分别表示投影组数、注意力头数和每个头的维度。随后，`permute` 将表示投影组的维度移到最前面，`unbind(0)` 再沿该维度拆分出 `q, k, v`。

`TinyDecoder.forward` 根据有效 token 的累计数量计算位置编号。例如，输入 `PAD PAD BOS c a` 时，`valid.long()` 为 `[0, 0, 1, 1, 1]`。沿序列维度累加后得到 `[0, 0, 1, 2, 3]`，将各项减 1 并把负数截断为 0，最终得到 `[0, 0, 0, 1, 2]`。前两个位置的隐藏状态随后会被清零。这样，无论左侧补齐多少个 PAD，有效序列 `BOS c a` 的位置编号始终为 0、1、2。

由于布尔掩码 `allowed` 已经包含因果约束，调用 SDPA 时使用 `is_causal=False`。每个 Decoder Block 都会在注意力输出投影后和第二次残差相加后，将 PAD 对应的特征清零。最后的 `lm_head` 带有偏置，仍可能在 PAD 位置产生非零分数，因此还需要在损失函数中过滤这些位置。

本例将 `dropout_p` 固定为 0。若希望仅在训练时启用 dropout，需要在调用 SDPA 时显式传入 `dropout_p=p if self.training else 0.0`，因为该函数直接使用传入的概率。

<span id="4-训练与文本生成"></span>

## 4. 模型训练与自回归文本生成

<span id="41-只在有效标签上计算-loss"></span>

<span id="41-有效标签的交叉熵与参数更新"></span>

<span id="41-计算-loss再更新模型参数"></span>

### 4.1 在有效预测位置上计算交叉熵并更新参数

模型输出的 logits 形状为 $(B,T,41)$，每个有效位置的标签是下一个字符在词表中的 ID。设模型为这个字符分配的概率为 $p$，则该位置的交叉熵损失为 $-\ln p$。例如，当目标字符为 `a` 时，如果模型预测 `a` 的概率为 0.5，损失约为 0.693。如果概率降到 0.1，损失就会增大到约 2.303。

对所有有效位置的损失取平均，就得到本批次的训练损失。由于 `F.cross_entropy` 内部已经包含对数概率的计算，代码中只需将 logits 的前两维展平，将形状为 `(B*T, 41)` 的原始分数和展平后的标签一起传入函数。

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

每次更新参数前，优化器先通过 `zero_grad` 清除上一步累积的梯度。模型完成前向计算后，`loss.backward()` 通过反向传播计算损失对各参数的梯度，最后由 `optimizer.step()` 根据这些梯度更新参数。

损失函数中的 `count` 是参与预测的有效标签数。以上述训练数据为例，301 个窗口各有 20 个位置，共计 6020 个位置。第一个窗口左侧有 19 个 PAD，此后窗口每向右滑动一位，PAD 的数量就减少一个，直至为 0。因此，填充位置共有 $19+18+\cdots+1=190$ 个，计算平均损失时的分母为 **6020 − 190 = 5830**。同一字符作为标签出现在多个重叠窗口中时，每次出现都计入分母。

[PyTorch 的 `ignore_index`](https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html) 会跳过标签为 PAD 的位置。在其余位置上，softmax 仍然对词表中的全部 41 类做归一化。

训练阶段用损失更新参数，评估阶段则固定参数，在未参与训练的数据上计算损失。对同一批有效目标的平均负对数概率取指数，就得到相应的[困惑度](/posts/2024-04-10-perplexity/#3-和交叉熵的关系)。如果训练语料由指令和回答组成，还需要决定哪些位置参与损失计算，详见 [SFT 的标签与掩码](/posts/2026-06-16-llm-mem-opt-5-sft/#13-shiftpadding-mask-和-response-mask-各管什么)。

<span id="42-从一次预测到自回归生成"></span>

### 4.2 根据最后一个有效位置的预测结果逐字符生成文本

假设提示词为 `cat`，为便于展示，将输入窗口的最大长度设为 5。下表以模型连续选出 `s`、空格和 `r` 为例，说明每轮预测如何改变下一轮的输入。

| 步骤 | 送入模型的 token | 读取哪个位置的 logits | 假设选出的字符 |
| --- | --- | --- | --- |
| 1 | `PAD BOS c a t` | 最后一个有效位置 `t` | `s` |
| 2 | `BOS c a t s` | `s` | 空格 |
| 3 | `c a t s 空格` | 空格 | `r` |

一次前向计算会输出所有位置的 logits，但续写时只使用**最后一个有效位置**的结果。第二轮的输入已经占满整个窗口，因此在末尾追加空格后，程序需要移除最左侧的 BOS，保留最近的五个 token，并从 0 开始重新为它们编号。

![GPT-2 依次生成 A robot may not，每次生成的 token 都会成为下一步的输入。](/images/llm-series/sourced/jay-alammar-autoregression.gif)

如动画所示，模型每生成一个 token，程序就将顶部 Output 中新增的 token 追加到底部 Input 的末尾。下面的实现没有使用 KV Cache，每轮都会对当前窗口内的全部 token 重新计算注意力。

`generate_greedy` 每次处理一条提示词，并在左侧补齐 PAD。因此，索引 `-1` 始终对应最后一个有效位置。即使提示词为空，该位置也包含 BOS，可以用于预测首字符。若改用右侧填充的批量输入，则需要根据每条序列的有效长度分别确定最后一个有效位置。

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

`generate_greedy` 采用**贪心解码（greedy decoding）**。函数先屏蔽 PAD 和 BOS，再从剩余的字符中选择分数最高的一项。由于 softmax 保持分数的大小顺序，直接对 logits 取 `argmax` 与选择概率最高的字符等价。

如果希望同一个提示词产生多种续写结果，可以将候选字符的分数转换为概率，再根据这个分布随机采样。贪心解码与随机采样的区别可参见 [Hugging Face 生成策略文档](https://huggingface.co/docs/transformers/v4.45.2/en/generation_strategies#decoding-strategies)。关于 Temperature、Top-K 和 Top-P 对候选分布的影响，详见[生成时如何选下一个 token](/posts/2026-05-16-llm-decoding-strategies/)。

当前函数生成 `max_new_tokens` 个字符后停止，并返回包含原提示词的完整文本。若希望模型根据上下文决定何时结束，需要在词表中加入结束符 EOS，将它作为训练序列末尾的预测目标，并在生成阶段检测到 EOS 时终止循环。

<span id="5-代码与验证边界"></span>

<span id="5-运行条件与测试情况"></span>

<span id="5-怎样运行示例还有哪些测试未做"></span>

## 5. 运行示例与验证不同填充方式下的预测结果

安装 PyTorch 后，按顺序将上述六段 Python 代码保存到同一个文件中，并在末尾调用 `print(generate_greedy(model, tokenizer, "cat", max_new_tokens=30))`。由于返回值包含提示词和续写内容，输出应以 `cat` 开头，总长度为 33 个字符。

除了检查输出长度，还可以验证填充方向是否影响预测。将 `BOS c a` 分别补齐为 `PAD PAD BOS c a` 和 `BOS c a PAD PAD`，用同一个模型比较三个有效位置的 logits。由于这三个位置的编号和可见范围相同，两组结果应在浮点误差范围内一致。如果差异明显，可以从位置编号和填充掩码两处排查。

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
