---
title: 用 PyTorch 写一个 Transformer 文本生成器
published: 2024-04-13
description: 用 Python 和 PyTorch 实现字符级文本生成器，介绍训练样本、因果掩码、Padding 处理、位置嵌入，以及训练和自回归生成代码。
category: Deep Learning
tags:
- deep learning
- nlp
- transformer
draft: false
---

<span id="0-前言"></span>

<span id="0-字符级文本生成器的实现目标"></span>

## 0. 这个生成器要做什么

给模型看 `cats rule the world`，再输入 `cat`，它是怎么学会接一个 `s` 的？训练时整句话明明都摆在眼前，怎么防止它偷看答案？

我们用 PyTorch 写一个字符级生成器，拿十几句英文做训练。模型采用 decoder-only 架构，每层用因果自注意力读前文，再用前馈网络处理各个位置的特征。

:::note
读代码时先记住一个形状。`(B, T, d)` 是一个三维数组，一批有 `B` 条文本，每条有 `T` 个位置，每个位置存 `d` 个数。这里一个普通字符就是一个 token，其他切分方式见[文字如何变成 token](/posts/2026-05-16-llm-tokenization-guide/)。
:::

<span id="1-准备先看完整流程"></span>

<span id="1-数据模型训练与生成流程"></span>

## 1. 从训练数据到生成文本

- 数据：把文字转成 token ID，用每个位置后面的字符做标签
- 模型：token embedding + 位置信息 → 多层 Decoder → 词表中各个候选的 logits
- 训练：每个有效位置预测下一个 token，PAD 位置不计入 loss
- 生成：选出一个新 token，接到输入末尾，再预测下一步

这里容易混淆两个数字。模型用 64 个数描述一个位置的特征，这组数叫隐藏向量。输出层再把它转换成 41 个分数，每个分数对应词表中的一个候选。这 41 个分数就是 logits。

训练时，模型可以一口气算出 `c`、`ca`、`cat` 各自的下一个字符。因果掩码（causal mask）挡住每个位置右边的输入，让预测 `s` 的位置最多看到 `cat`。真正续写时，我们得等模型选出 `s`，才能把 `cats` 送进去预测下一个字符。

<span id="2-数据构造"></span>

## 2. 准备训练数据

### 2.1 字符、token ID 和 embedding

先给每个字符编个号。比如把 `cat` 变成 `[13, 11, 30]`，模型就能用这三个编号去查表。

本文使用字符级 tokenizer。词表包含 26 个小写英文字母、10 个数字、空格、逗号、句号，再加两个特殊 token：

- `<pad>`：把短序列补到指定长度，训练时跳过补齐的位置
- `<bos>`：表示序列开始，让空提示词也有一个有效位置来预测首字符

词表一共有 **26 + 10 + 3 + 2 = 41** 项。按下面的顺序从 0 编号，PAD 是 0，`a` 是 11，`c` 是 13，空格是 39，BOS 是 40。添加 BOS 时，直接把 `bos_id` 放在序列开头就行。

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

编号只管查表。比如 `a` 的 ID 是 11，模型就从 embedding 表里取出第 11 行（从 0 算起）。假设一行只有三个数，取出来的向量可能是 `[0.2, -0.1, 0.7]`。训练会逐步更新表里的数。后面我们把每一行的宽度 $d_{\text{model}}$ 设成 64。

### 2.2 输入和标签错开一位

语料由下面这些简单句子组成。它们用句号和空格连接成一个连续文本，因此模型也会学习句子之间的连接。这里不加入 EOS，生成长度稍后由程序限制。

假设输入长度 $L=3$，从 `cats` 中可以构造 `cat → ats`。这意味着：

- 看到 `c`，预测 `a`
- 看到 `ca`，预测 `t`
- 看到 `cat`，预测 `s`

三个位置都能提供训练信号。比如只训练最后一个位置，模型在这个窗口里就只学到了 `cat → s`。

为了从 BOS 开始学习，在语料前放 **$L-1$ 个 PAD + 1 个 BOS**，然后取所有长度为 $L+1$ 的窗口。每个窗口的前 $L$ 个 token 是输入，后 $L$ 个是原始标签。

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

从长度为 $N$ 的序列里取 $L+1$ 个连续 token，最后一个起点是 $N-L-1$。算上从 0 开始的第一组，共有 $\max(0,N-L)$ 个窗口。上面的语料有 301 个字符，前面又补了 19 个 PAD 和 1 个 BOS，所以能取出 $321-20=301$ 个窗口。

<span id="23-把第一组和最后一组摊开看"></span>

<span id="23-滑动窗口与标签对齐示例"></span>

### 2.3 用 cats 检查每个位置的输入和标签

用更短的 `cats` 和 $L=3$ 展示完整过程。符号 `PAD`、`BOS` 在表中各代表一个 token：

| 滑动窗口 | 输入 `x` | 原始标签 | 实际训练标签 `y` |
| --- | --- | --- | --- |
| `PAD PAD BOS c` | `PAD PAD BOS` | `PAD BOS c` | `PAD PAD c` |
| `PAD BOS c a` | `PAD BOS c` | `BOS c a` | `PAD c a` |
| `BOS c a t` | `BOS c a` | `c a t` | `c a t` |
| `c a t s` | `c a t` | `a t s` | `a t s` |

重点看第一行输入的第二个位置。它是 PAD，往后挪一位却正好对着 BOS。要是直接用原始标签，模型就得学着从一个填充符预测开头标记。所以只要输入是 PAD，就把对应标签也改成 PAD，稍后用 `ignore_index` 跳过。第一行最后只剩下 `BOS → c` 这一项。

右侧 padding 也遵守同样原则。例如输入 `BOS c a PAD PAD` 可以配标签 `c a t PAD PAD`。padding 的方向可以不同，但输入、标签和有效位置必须始终对齐。

<span id="3-mask-attention"></span>

## 3. 带掩码的自注意力

<span id="31-先把-qkv-和维度讲清楚"></span>

<span id="31-qkv-的计算与张量维度"></span>

### 3.1 怎样算出 Q、K、V，它们有多大

下面看模型如何根据前文更新每个位置的特征。把送进注意力层的向量排成张量 $X\in\mathbb{R}^{B\times T\times d_{\text{model}}}$，再对每个位置做三次线性变换，得到 Q、K、V：

$$
Q=XW_Q,\qquad K=XW_K,\qquad V=XW_V.
$$

三个权重矩阵的形状都是 $d_{\text{model}}\times d_{\text{model}}$，各个位置共用这三组权重。公式省略了偏置，代码里用一个 `nn.Linear` 一次算出这三组结果。

可以把 Q 理解成“我要找什么”，K 是“我能提供哪些线索”。Q 和 K 匹配得越好，对应位置的 V 就在汇总时占越大的权重。

先不考虑批处理和多个头，只看一个 query 怎样读取两个位置的信息。设当前 query 是 $q=(1,0)$，两个可见位置的 key 分别为 $k_0=(1,0)$、$k_1=(0,1)$，value 分别为 $v_0=(2,0)$、$v_1=(0,4)$。所有数值都是教学用的已投影向量。

1. **匹配**：点积是对应坐标乘积的和，所以 $q\cdot k_0=1$，$q\cdot k_1=0$。
2. **缩放**：每个向量有两维，把点积除以 $\sqrt 2$，得到 $(1/\sqrt 2,0)$。这样可以控制维度增大时点积的波动。
3. **转成权重**：softmax 先取指数，再除以两项的和。第一个位置的权重是 $a=e^{1/\sqrt 2}/(e^{1/\sqrt 2}+1)\approx0.6698$，另一个是 $1-a\approx0.3302$。
4. **汇总**：输出为 $av_0+(1-a)v_1=(2a,4(1-a))\approx(1.3395,1.3210)$。

这两个权重回答的是“从每个位置读多少信息”。把所有 query 摞成矩阵，就能同时算出每个位置读到的特征。等最后一层处理完，输出层才会给词表里的字符打分。

采用 $H$ 个 attention head，即让多组较小的 Q/K/V 各自计算一套匹配和汇总，并令 $d_h=d_{\text{model}}/H$。本文令每个 head 的 Q、K、V 维度都为 $d_h$。例如 $d_{\text{model}}=64,H=4$，每个 head 宽度就是 16。这里的 $S$ 表示分数矩阵，$A$ 表示权重矩阵，$M$ 表示后面要构造的加性 mask。拆分后形状如下：

| 张量 | 形状 | 含义 |
| --- | --- | --- |
| Q、K、V | $B\times H\times T\times d_h$ | 每个 head 的查询、匹配和内容向量 |
| $S=QK^\mathsf{T}/\sqrt{d_h}$ | $B\times H\times T\times T$ | softmax 前的 attention scores |
| $A=\operatorname{softmax}(S+M)$ | $B\times H\times T\times T$ | 沿最后一个维度归一化的权重 |
| $AV$ | $B\times H\times T\times d_h$ | 加权汇总的结果 |

读这张表时，先看分数矩阵的最后两维。**一行对应一个 query，一列对应一个 key**。$K^\mathsf{T}$ 只交换 K 的最后两个维度。每个头算完 $AV$ 后，把各头的特征拼回 $B\times T\times d_{\text{model}}$，再做输出投影。[Transformer 原论文](https://arxiv.org/html/1706.03762v7#S3.SS2)给出了对应公式。

![Jay Alammar 的注意力矩阵原图：紫色 Q 乘橙色 K 的转置，缩放与 softmax 后乘蓝色 V，得到粉色 Z](/images/llm-series/annotated/foundation-attention-matrix-zh.webp)

图里紫色的 Q 有两行，橙色的 Kᵀ 有两列，所以两者相乘得到一个 $2\times2$ 的矩阵。沿其中一行往右看，先除以 $\sqrt{d_h}$（图里写作 $\sqrt{d_k}$），再做 softmax，得到两个权重。用这两个权重把蓝色 V 的两行加权求和，就得到粉色 Z 的一行。

如果第一个位置读到了第二个位置的 V，它就已经看到了要预测的字符。下一节要加的掩码 $M$ 就用来堵住这条路。

我们还得告诉模型每个字符排在哪里。这里直接把一个可学习的位置向量加到字符向量上。另一种做法是在算出 Q 和 K 后按位置旋转它们，详见 [RoPE 位置编码](/posts/2026-05-16-llm-rope-rotary-position-embedding/)。

<span id="32-两类-mask-各管什么"></span>

### 3.2 因果掩码与 Padding 掩码

先只考虑有效 query：

1. **Causal mask**：位置 $i$ 只能看到 $j\le i$ 的 key，包括自己。当前输入 token 已知，而它要预测的是下一个 token，所以允许看自己不会泄漏答案
2. **Key padding mask**：不能把 PAD 位置当作有效 key。在注意力矩阵中，它屏蔽 PAD 对应的列，而 PAD query 对应的行仍需单独处理

本文用 `1 / True` 表示允许 attention，`0 / False` 表示禁止。无 padding 时，$T=4$ 的 causal allow-mask 是：

| query \ key | 0 | 1 | 2 | 3 |
| --- | --- | --- | --- | --- |
| 0 | 1 | 0 | 0 | 0 |
| 1 | 1 | 1 | 0 | 0 |
| 2 | 1 | 1 | 1 | 0 |
| 3 | 1 | 1 | 1 | 1 |

<!-- concept-figure:causal-mask -->

![Jay Alammar 的因果 attention mask 原图：左侧为四个位置的 softmax 前分数，右侧将主对角线上方的未来位置设为负无穷](/images/llm-series/annotated/foundation-attention-mask-zh.webp)

看右表里主对角线上方的格子。把这些分数设成 0，做 softmax 时就会得到 $e^0=1$，未来的字符仍会分到权重。要让它们的权重为 0，得在 softmax **之前**把分数设为 $-\infty$。写成前面的加性掩码 $M$，就是能读的位置加 0，要挡住的位置加 $-\infty$。

<!-- /concept-figure:causal-mask -->

:::warning
PyTorch 里有两种相反的写法。本文调用的 [scaled_dot_product_attention](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html) 用 `True` 表示允许读取。[MultiheadAttention](https://docs.pytorch.org/docs/stable/generated/torch.nn.MultiheadAttention.html) 的布尔 `attn_mask` 和 `key_padding_mask` 则用 `True` 表示屏蔽。换接口时，记得一起检查掩码的含义和形状。
:::

<span id="33-pad-query-不能只靠遮-key-处理"></span>

<span id="33-pad-query-的全屏蔽行处理"></span>

### 3.3 PAD 这一行全部被屏蔽时怎么办

输入 `PAD PAD BOS c a` 时，第一行按因果规则只能看自己，偏偏自己又是 PAD。第二行能看到的也全是 PAD。要是把这两行的分数都设成 $-\infty$，直接做 softmax 就会遇到分子、分母都是 0 的情况，结果可能是 NaN。

我们给 PAD 行单独留一个位置：

- 有效 query：只允许因果范围内的非 PAD key
- PAD query：**整行改为只允许自身位置**，为数值计算保留一个有限 score
- attention 计算后：把 PAD query 的输出清零；它的标签也不计入 loss

于是左 padding 的最终 allow-mask 是：

| query \ key | PAD₀ | PAD₁ | BOS | c | a |
| --- | --- | --- | --- | --- | --- |
| PAD₀ | 1 | 0 | 0 | 0 | 0 |
| PAD₁ | 0 | 1 | 0 | 0 | 0 |
| BOS | 0 | 0 | 1 | 0 | 0 |
| c | 0 | 0 | 1 | 1 | 0 |
| a | 0 | 0 | 1 | 1 | 1 |

再把 PAD 放到右边看。最后两行原本能读到 `BOS c a`，所以这里直接把 PAD 行换成单位矩阵的对应行，让左右两种填充方式遵守同一条规则。

| query \ key | BOS | c | a | PAD₃ | PAD₄ |
| --- | --- | --- | --- | --- | --- |
| BOS | 1 | 0 | 0 | 0 | 0 |
| c | 1 | 1 | 0 | 0 | 0 |
| a | 1 | 1 | 1 | 0 | 0 |
| PAD₃ | 0 | 0 | 0 | 1 | 0 |
| PAD₄ | 0 | 0 | 0 | 0 | 1 |

下面直接构造这一规则。输入为 `(B, T)`，返回 `(B, 1, T, T)` 的 mask，沿 head 维广播：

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

这里的 `None` 用来插入一个维度。比如一个批次只有一条序列，`valid=[[False, True, True]]`，`valid[:, :, None]` 把有效标记排成一列，管 query 行，`valid[:, None, :]` 把它排成一行，管 key 列。两者做逻辑与（`&`），再和 `tril()` 生成的下三角取交集，就得到有效位置能读的范围。

`pad_rows` 从 `torch.eye` 生成的单位矩阵中选出 PAD 行。两部分用 `|` 合并，三行依次是 `[1,0,0]`、`[0,1,0]`、`[0,1,1]`。每行至少有一个能读的位置。即使整条序列都是 PAD，这条规则也成立，只是这样的样本没有可学的目标，准备数据时可以直接过滤掉。

<span id="34-把-attention-放回-decoder"></span>

<span id="34-decoder-block-与完整模型"></span>

### 3.4 把注意力、前馈网络和残差接成模型

一个 Decoder Block 除了 attention，还包含归一化、残差连接和前馈网络。下面列出单层的计算过程：

1. `norm1(hidden)`：LayerNorm 在每个位置内部，把各特征按均值、方差规范化，再用可学习的缩放和平移调整。它不把不同 token 混在一起。
2. `qkv(...)` → attention → `out(...)`：由当前特征产生 Q/K/V，汇总可见位置，再把多头结果投影回原宽度。
3. `hidden + attended`：残差连接，保留旧特征，再加上这层新算出的更新；两边形状必须相同。
4. `ffn(norm2(hidden))`：前馈网络（FFN）分别处理每个位置的特征。本文先由 64 维扩到 256 维，经过 GELU 非线性函数，再压回 64 维。它不直接读别的位置，跨位置的信息已经由 attention 传来。
5. 再做一次残差相加，输出交给下一个 block。

为什么要在两层线性变换中间加 GELU？把两次线性变换直接串起来，仍然可以合并成一次。GELU 给中间层加了一步非线性变换，扩到 256 维的这一步才有机会学到更复杂的关系。

下面用两个这样的 block 组成 Decoder。每次做 attention 和 FFN 前都先做 LayerNorm，这个顺序叫 pre-norm。最后的 `lm_head` 把每个位置的特征映射成词表里的 41 个分数。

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

`DecoderBlock.forward` 中，Q/K/V 的张量形状经过以下几步变化。取 `d_model=64`、`num_heads=4`，每个 head 有 16 个数：

```text
hidden                         (B, T, 64)
→ norm1，再经过 qkv 线性层      (B, T, 192)
→ reshape(B, T, 3, 4, 16)       (B, T, 3, 4, 16)
→ permute(2, 0, 3, 1, 4)        (3, B, 4, T, 16)
→ unbind(0)                    Q、K、V 各为 (B, 4, T, 16)
```

`qkv` 输出的 192 个数可以拆成 3 组，每组再分 4 个头，每头 16 维。`reshape` 负责把这几层结构拆出来，`permute` 把长度为 3 的轴移到最前面，最后 `unbind(0)` 沿这条轴拆出 `q, k, v`。

再看位置编号。输入 `PAD PAD BOS c a` 时，`valid.long()` 是 `[0, 0, 1, 1, 1]`。累加得到 `[0, 0, 1, 2, 3]`，减 1 再把负数截到 0，得到 `[0, 0, 0, 1, 2]`。前两个位置的隐藏状态随后会被清零。这样无论左边补几个 PAD，`BOS c a` 用的始终是位置 0、1、2。

注意力调用里写着 `is_causal=False`，因果限制已经放进了 `allowed`。每个 block 在注意力输出投影后和整个 block 结束时，都会把 PAD 对应的特征清零。最后的 `lm_head` 带偏置，PAD 位置仍可能产生非零分数，所以计算 loss 时还要跳过这些位置。

这里把 `dropout_p` 固定为 0。如果训练时要启用 dropout，记得在调用 SDPA 时传入 `dropout_p=p if self.training else 0.0`。这个函数只看传入的概率。

## 4. 训练与文本生成

<span id="41-只在有效标签上计算-loss"></span>

<span id="41-有效标签的交叉熵与参数更新"></span>

### 4.1 计算 loss，再更新模型参数

模型输出的是未归一化的 logits，形状为 $(B,T,41)$。每个有效标签都是一个类别 ID。训练损失根据模型给真实下一个字符分配的概率计算。设该概率为 $p$，单个目标的损失为 $-\ln p$。例如真实答案为 `a`，模型给它 0.5，损失约 0.693；若只给 0.1，损失约 2.303，惩罚更大。对有效目标取平均，就是这里的交叉熵损失。下面将 logits 的前两维展平，再直接传入 cross entropy；这个接口接收未经 softmax 的分数。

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

每次训练先用 `zero_grad` 清掉上一步的梯度，再算出当前的 loss。`loss.backward()` 会从损失往回推，算出每个参数的梯度。最后，`optimizer.step()` 根据这些梯度更新参数。

这里该除以多少？301 个窗口各有 20 个位置，一共 6020 个。第一个窗口左边有 19 个 PAD，接下来是 18 个、17 个，一直减到 0。扣掉 $19+18+\cdots+1=190$ 个填充位置，分母就是 **5830**。一个字符可能出现在多个重叠窗口中，每次都算一次预测。

[PyTorch 的 `ignore_index`](https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html) 会跳过标签为 PAD 的位置。在其余位置上，softmax 仍然对词表中的全部 41 类做归一化。

训练和评估都可能计算目标 token 的负对数概率，但用途不同：这里用训练数据上的 loss 更新参数；评估时通常固定模型，用未参与训练的数据衡量表现。同一批有效目标的平均负对数损失取指数，可以得到对应的困惑度，具体计算和比较条件见[困惑度](/posts/2024-04-10-perplexity/#3-和交叉熵的关系)。对指令数据，还要决定 prompt 和回答哪些位置参与 loss，见 [SFT 的标签与掩码](/posts/2026-06-16-llm-mem-opt-5-sft/#13-shiftpadding-mask-和-response-mask-各管什么)。

### 4.2 从一次预测到自回归生成

假设提示词是 `cat`，窗口最多放 5 个 token。我们手动走三步，让模型依次选中 `s`、空格和 `r`：

| 步骤 | 送入模型的 token | 读取哪个位置的 logits | 假设选出的字符 |
| --- | --- | --- | --- |
| 1 | `PAD BOS c a t` | 最后一个有效位置 `t` | `s` |
| 2 | `BOS c a t s` | `s` | 空格 |
| 3 | `c a t s 空格` | 空格 | `r` |

一次前向会给每个位置打分，续写只取**最后一个有效位置**的结果。第二步的窗口已经满了。把新选出的空格放进去，第三步就得挤掉最左边的 BOS，剩下五个位置重新从 0 编号。

![Jay Alammar 的 GPT-2 自回归原动画：顶部输出依次增加 A robot may not，生成的 token 回填到底部输入的末尾](/images/llm-series/sourced/jay-alammar-autoregression.gif)

动画里，顶部 Output 每多一个 token，底部 Input 就跟着变长。下面的代码每次都会把当前窗口重新算一遍。

我们只处理一条提示词，短了就往左补 PAD。这样最后一列 `-1` 总是有效的，连空提示词也会在这一列放一个 BOS。换成右侧填充的批量输入时，就得分别找到每条文本最后一个有效位置。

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

这个函数用的是**贪心解码（greedy decoding）**。先排除 PAD 和 BOS，再从剩下的字符里选分数最高的。softmax 保持分数的大小顺序，所以这里可以直接对 logits 取 `argmax`。

如果想让同一个开头有机会接出不同的句子，可以改成随机采样。先把允许生成的字符分数换成概率，再按概率抽取。两者的区别可参见 [Hugging Face 生成策略文档](https://huggingface.co/docs/transformers/v4.45.2/en/generation_strategies#decoding-strategies)。Temperature、Top-K、Top-P 等留到[生成时如何选下一个 token](/posts/2026-05-16-llm-decoding-strategies/)中展开。

函数保留原提示词，接着生成 `max_new_tokens` 个字符。想让模型自己决定在哪儿停，就得把结束符 EOS 加入词表，在训练时把它放到应该结束的位置当标签，生成时遇到它就跳出循环。

<span id="5-代码与验证边界"></span>

<span id="5-运行条件与测试情况"></span>

## 5. 怎样运行示例，还有哪些测试未做

安装 PyTorch 后，把上面的六段 Python 代码按顺序放进同一个文件，最后加上 `print(generate_greedy(model, tokenizer, "cat", max_new_tokens=30))`。输出应该以 `cat` 开头，总长为 33 个字符。

这套代码已在 CPU 上跑过前向计算、反向传播、参数更新和生成。还有一个很实用的检查方法：把 `BOS c a` 分别补成 `PAD PAD BOS c a` 和 `BOS c a PAD PAD`，比较三个有效位置的 logits。它们在浮点误差范围内应该一致。如果差得很远，先查位置编号，再查 PAD 列有没有被挡住。

示例只更新一次参数，续写出来很可能是一串杂乱的字符。想看模型怎样逐渐学会续写，可以重复第 4.1 节从 `zero_grad` 到 `optimizer.step()` 的四行，每隔几步记录一次 loss 和同一提示词的输出。这里还没测 GPU 和生成质量。

相关实验仓库 [Text-Generator-With-Decoder](https://github.com/CHENHUI-X/Text-Generator-With-Decoder/tree/main) 采用了另一套实现。运行本文示例时，请把数据构造、BOS 和 mask 的代码配套使用。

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

1. Jay Alammar，[The Illustrated Transformer — Matrix Calculation of Self-Attention](https://jalammar.github.io/illustrated-transformer/#matrix-calculation-of-self-attention)，[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)，添加中文标注。[原图](/images/llm-series/sourced/jay-alammar-attention-matrix.png)。
2. Jay Alammar，[The Illustrated GPT-2](https://jalammar.github.io/illustrated-gpt2/)，[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)，添加中文标注，[原图](/images/llm-series/sourced/jay-alammar-attention-mask.png)。
3. [Jay Alammar，The Illustrated GPT-2](https://jalammar.github.io/illustrated-gpt2/)（[原动画](https://jalammar.github.io/images/xlnet/gpt-2-autoregression-2.gif)，[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)）。

</details>
