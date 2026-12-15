---
title: 大语言模型如何分词？词表训练与文本编码
published: 2026-05-16
description: 从同一句话在不同分词器中的切分结果出发，比较 BPE、WordPiece 和 Unigram 的训练与编码规则，介绍 SentencePiece 的文本处理方式，并结合 Python 示例分析词表大小对序列长度、参数量和计算量的影响。
category: Deep Learning
tags:
- llm
- tokenization
- nlp
- deep learning
draft: false
---

<span id="0-前言"></span>

<span id="0-tokentoken-id-与-embedding"></span>

<span id="0-文字token-id-和向量是什么关系"></span>

## 0. 从输入文本到 Token ID 和向量表示

`I love NLP` 有 3 个英文单词，GPT-2 却把它切成了 4 个片段（token）。其中 `love` 和前面的空格合在一起，`NLP` 反倒被拆开了。分词器（Tokenizer）为什么这样切？切完以后，模型拿到的又是什么？

先假设我们自己做一个按空格切分的分词器，给每个单词分配一个编号（Token ID），再为模型准备一张嵌入表。

| 切出的片段（Token） | 词表编号（Token ID） | 模型里的向量（Embedding） |
|---|---:|---|
| `I` | 0 | `[0.2, -0.1]` |
| `love` | 1 | `[0.7, 0.3]` |
| `NLP` | 2 | `[-0.4, 0.8]` |

分词器把这句话编码成 `[0, 1, 2]`，模型按编号从嵌入表中取出对应的向量。例如，`NLP` 的编号是 2，从 0 开始数，对应第 3 行的 `[-0.4, 0.8]`。词表决定了去哪里查，模型在训练中学习每一行向量的值。

这张嵌入表有 $V=3$ 行，每个向量有 $d=2$ 个分量。如果把 `I love NLP` 连续输入两遍，模型只需再读一次这 3 行。输入长度 $L$ 从 3 变成 6，查表结果从 $3\times2$ 变成 $6\times2$，嵌入表本身的大小不变。

也就是说，**嵌入表有多少行取决于词表大小，查表结果有多少行取决于输入长度**。两者的形状分别是 $V\times d$ 和 $L\times d$。

两个 `NLP` 最初取到的向量相同。经过 Transformer 各层计算后，它们的表示会随位置和上下文而变化，具体过程见[从数据到文本生成](/posts/2024-04-13-text-generator-with-transformer-decoder/#1-数据模型训练与生成流程)。

再看 GPT-2 的实际结果。`I love NLP` 对应 `I`、`Ġlove`、`ĠN` 和 `LP`，编号依次为 `[40, 1842, 399, 19930]`。这里的 `Ġ` 表示空格。GPT-2 的词表中有 `Ġlove`，却没有完整的 `ĠNLP`。

---

要弄清这些片段是怎么来的，需要区分两个过程。**训练分词器**时，算法从语料中挑选片段组成词表。**编码文本**时，分词器要在已有的片段中做选择。即使两种算法收录了相似的片段，切分结果也可能不同。

<span id="1-先想清楚-难点在哪"></span>

<span id="1-字符词与子词三种切分方式"></span>

## 1. 字符、词与子词的切分粒度

还是用 `I love NLP` 来比较。假如分词器没有收录完整的 `NLP`，分词器还能把这句话完整地交给模型吗？

<span id="11-字符级别-character-level"></span>

### 1.1 按字符切分（Character-level）

按字符切分，`I love NLP` 连同两个空格共占 10 个位置。只要词表收录了 `N`、`L` 和 `P`，分词器就能用 3 个 token 表示新词 `NLP`。代价是连常见的 `love` 也要用 4 个 token，长单词占用的位置更多。

在多语言场景中，还需要明确如何定义一个字符。例如，字母 `é` 既可以用一个 Unicode 码点表示，也可以由字母 `e` 和一个重音符号组合而成。如果按码点切分且不做规范化，同一个字母的两种写法会分别占用一个和两个 token。

<span id="12-词级别-word-level"></span>

### 1.2 按词切分（Word-level）

按空格切分，只需要 3 个 token。但如果词表里没有 `NLP`，简单的词级分词器通常会输出 `I`、`love`、`<UNK>`。专有名词、缩写和拼写变体都可能成为词表外的词（Out-of-Vocabulary，OOV）。一旦它们都被替换成 `<UNK>`，模型就无从区分原来的拼写。

按词切分还需要先确定词的边界。中文里相邻的词通常没有空格，如果直接套用英文示例中的规则，分词器就会把“我爱自然语言处理”整句话当成一个词。

<span id="13-子词级别-subword-level"></span>

### 1.3 按子词切分（Subword-level）

子词分词器可以把常见的 `Ġlove` 编成一个 token，遇到 `ĠNLP` 这样的词表外片段，再用更短的 `ĠN` 和 `LP` 拼出来。这样，整句话只占 4 个位置，还保留了原来的拼写和空格。子词的长短由训练语料和切分规则决定。

如果连单个字符都不在词表中，有些分词器会输出 `<UNK>`，另一些会把字符拆成 UTF-8 字节。只要基础词表覆盖全部 256 种字节，就能用字节序列表示这个字符。

---

<span id="2-bpe-byte-pair-encoding--最常用的方案"></span>

这也解释了为什么很难靠数单词估计输入长度。看下图的 `Egg`，GPT-2 把它切成 `E` 和 `gg`。在开头加一个空格，字符串变长了，编码却缩短为一个 token（`ĠEgg`）。

![GPT-2 将算式 1275 + 6773 = 8048 拆成八个 token。Egg 占两个 token，在前面加一个空格或把首字母改成小写后，都只占一个 token。](/images/llm-series/gpt2-token-boundaries.svg)

图中每个色块对应一个 token，下方的整数是模型接收的 Token ID。算式里的两个四位数也有不同的切法。`1275` 从中间拆成 `12` 和 `75`，而 `6773` 的首位数字和前面的空格组成 `Ġ6`，后三位组成 `773`。

<span id="2-bpe合并高频的相邻片段"></span>

## 2. BPE 如何从相邻片段的出现频次中学习合并规则

BPE（Byte Pair Encoding）最初用于数据压缩。[Sennrich 等人的论文第 3 节](https://aclanthology.org/P16-1162.pdf) 将这一思路用于机器翻译中的子词学习。我们先用字符演示怎样学出一套合并规则，再看 GPT-2 如何用同样的思路处理字节。

<span id="21-核心思路"></span>

<span id="21-bpe-的训练步骤"></span>

### 2.1 统计相邻片段并确定合并顺序

把相邻的 `l` 和 `o` 合成 `lo`，原来占两个位置的片段就只占一个位置。假如这对字符在语料中出现了 15 次，合并后整份语料就能少用 15 个 token。**BPE 每轮选择出现次数最多的一对相邻 token**，把互不重叠的匹配合并成一个新条目。

每次合并都会改变后续的统计。例如，`l o w` 变成 `lo w` 后，下一轮就要统计 `lo` 和 `w` 相邻出现了多少次。如此反复，直到词表达到目标大小或没有可合并的片段。训练时还要按顺序记下每条规则，编码新文本时会用到这个顺序。

<span id="22-一步一步的推导-带例子"></span>

<span id="22-从词频统计到合并规则"></span>

<span id="22-用-lownewer-等单词手算一次训练"></span>

### 2.2 训练示例：从 11 个基础条目扩展到 18 个词表条目

假设训练语料只包含下表中的 5 个单词，各词的出现次数和初始切分结果如下。

| 词 | 次数 | 初始 token 序列 |
|---|---:|---|
| low | 10 | `l o w </w>` |
| lowest | 5 | `l o w e s t </w>` |
| newer | 5 | `n e w e r </w>` |
| wider | 5 | `w i d e r </w>` |
| new | 2 | `n e w </w>` |

每个单词后面都有一个词尾标记 `</w>`。这份语料共有 10 种字符，加上词尾标记，初始词表共 11 项。统计相邻片段时，要把表中的单词出现次数也算进去。

例如，`(l, o)` 在 `low` 和 `lowest` 中各出现一次，乘以对应的词频，合计 $10+5=15$ 次。`(w, </w>)` 只出现在 `low` 和 `new` 的末尾，合计 $10+2=12$ 次。`(o, w)` 和 `(l, o)` 并列第一，都是 15 次。这里约定遇到并列时，按表格从上到下、每行从左到右的顺序选最先遇到的一对，因此先合并 `(l, o)`。

此时 `low` 和 `lowest` 都以 `lo w` 开头。原来排在第一位的 `(o, w)` 已经消失了，取而代之的是出现了 15 次的 `(lo, w)`，第二轮就把它们合并成 `low`。

每轮合并都会向词表中增加一个条目。沿用上述规则，词表从 11 项扩展到 18 项需要进行以下 7 次合并。

```text
1. (l, o)       → lo
2. (lo, w)      → low
3. (low, </w>)  → low</w>
4. (e, r)       → er
5. (er, </w>)   → er</w>
6. (n, e)       → ne
7. (ne, w)      → new
```

看第 3 条规则就能明白词尾标记的用处。单独出现的 `low` 可以合成 `low</w>`，而 `lowest` 中的 `low` 后面跟的是 `e`，仍然单独保留。算上词尾标记，7 轮合并后，整份语料从 143 个 token 缩短到了 69 个。

可以在 Philip Müller 和 Peter Steinbach 的 [BPE Explainer](https://philipmueller.dev/bpe-explainer/) 中观察每轮频次的变化，再切换到验证视图，试试这些规则怎么切新词。对照时记得保持预分词设置一致，它决定了哪些片段可以合并。

<span id="23-推理时如何分词"></span>

### 2.3 编码新文本时如何应用合并规则

编码新文本时，分词器沿用训练时的规范化和预分词配置，把每段文本拆成字符或字节。接下来只看当前能用的规则，优先应用训练时最早学到的那一条，也就是**合并顺序编号（merge rank）最小的规则**。每次合并后重新检查相邻片段，直到没有适用的规则。

例如，输入 `abc` 时，如果 `(b, c)` 比 `(a, b)` 更早学到，分词器就会先合并右侧的 `b` 和 `c`。假设没有进一步的合并规则，最终结果就是 `[a, bc]`。

再看训练语料中没出现过的 `newest`。第 2.2 节的前 5 条规则都用不上，第 6 条可以把开头的 `n e` 合成 `ne`，这时才轮到第 7 条。

```text
n e w e s t </w>
→ ne w e s t </w>
→ new e s t </w>
```

词表里没有完整的 `newest`，也没有能把后缀 `est` 合起来的规则。于是分词器保留学到的 `new`，再用单个字符表示剩下的部分，连同词尾标记共 5 个 token。第 6.4 节会用代码复现这个结果。

回到开头的 `Egg`。[GPT-2 的 Byte-level BPE](https://github.com/openai/gpt-2/blob/master/src/encoder.py) 先用正则表达式划分文本，再把每段转成 UTF-8 字节，在段内应用合并规则。对于 `Egg`，两个 `g` 能合成 `gg`，却没有把 `E` 和 `gg` 合起来的规则。如果前面有空格，`Ġ` 会先和 `E` 合成 `ĠE`，随后 `ĠE` 和 `gg` 就能合成词表里的 `ĠEgg`。

<span id="24-bpe-的优缺点"></span>

### 2.4 BPE 的切分效率与字符覆盖范围

GPT-2 收录了全部 $2^8=256$ 种字节，因此能表示任意合法的 UTF-8 文本。一个字符占几个 token，取决于它的字节能合并到哪一步。比如 `A` 只占一个字节 `41`，而 `你` 占三个字节 `E4 BD A0`（十六进制）。GPT-2 把 `E4 BD` 合成一个 token，`A0` 单独占一个。解码时要先拼回完整的字节序列，再按 UTF-8 还原字符。

BPE 根据频次学习合并规则，边界可能落在词根内部，甚至像上例一样落在汉字内部。如果改用字符级 BPE，则要考虑基础词表能覆盖哪些字符，以及遇到新字符时是否可以回退到字节。

---

<span id="3-wordpiece--bert-的选择"></span>

<span id="3-wordpiece词表学习与最长匹配"></span>

<span id="3-wordpiece训练词表分词时优先匹配最长片段"></span>

## 3. WordPiece 的词表训练与最长匹配策略

BERT 采用的 WordPiece 在编码时只需要词表，直接从当前位置寻找最长的匹配片段。下面先看这种词表是怎样学出来的，再按 [Google 发布的 BERT 实现](https://github.com/google-research/bert/blob/master/tokenization.py) 演示切分过程。

<span id="31-和-bpe-的区别"></span>

### 3.1 WordPiece 与 BPE 的词表训练目标

BPE 通常优先合并出现次数最多的相邻片段。[GNMT 论文第 4.1 节](https://arxiv.org/pdf/1609.08144) 描述的 WordPiece 训练方法则以语言模型的似然为依据，倾向于选择能让训练语料获得更高概率的词表。

原始 WordPiece 的训练细节公开得较少。[Hugging Face 的教学实现](https://huggingface.co/learn/llm-course/en/chapter6/6) 根据公开资料近似还原了训练过程，用一个简单的比值说明为什么出现次数最多的一对未必会被选中。

<span id="32-例子"></span>

<span id="32-相邻频率比值的计算示例"></span>

<span id="32-出现得多和经常一起出现有什么区别"></span>

### 3.2 相邻频次与单个片段的频次如何影响评分

用 $c(x)$ 表示片段 $x$ 在语料中出现的次数，用 $c(x,y)$ 表示 $x$ 后面紧跟 $y$ 的次数。教学实现将这对片段的相邻频次除以各自频次的乘积。

$$
\operatorname{score}(x,y)=\frac{c(x,y)}{c(x)c(y)}.
$$

假设有两对候选片段，代入公式得到下表。

| 候选对 | 相邻次数 | 前一个片段的次数 | 后一个片段的次数 | 得分 |
|---|---:|---:|---:|---:|
| `(a, b)` | 4 | 4 | 4 | $4/(4\times4)=0.25$ |
| `(c, d)` | 10 | 100 | 100 | $10/(100\times100)=0.001$ |

BPE 会优先合并相邻出现 10 次的 `(c, d)`。按上面的公式，`(a, b)` 得分更高。虽然 `a` 只出现了 4 次，但每次后面都是 `b`。相比之下，`c` 在 100 次出现中只有 10 次后面是 `d`，两者也经常与其他片段搭配。

统计 BERT 风格的词表条目时还要区分词首和词内位置。例如，词首的 `a` 和接在其他片段之后的 `##a` 属于不同的词表条目，需要分别计数。

<span id="33-实际使用最长匹配不重放合并规则"></span>

<span id="33-bert-如何用-wordpiece-词表分词"></span>

### 3.3 BERT 如何使用最长匹配规则切分单词

以 `unaffable` 为例。假设从词首开始，词表里能匹配的最长片段是 `un`。选定它后，还剩下 `affable`。接下来分词器只查带 `##` 前缀的词内条目，假设依次能匹配到的最长片段是 `##aff` 和 `##able`，最终结果就是

```text
["un", "##aff", "##able"]
```

这种策略叫贪心最长匹配（greedy longest-match-first）。一旦选定一个片段，分词器就不会回头尝试更短的切法。如果词表里没有 `##able`，剩下的 `able` 也无法用更短的片段表示，原始 BERT 实现会把整个 `unaffable` 替换成 `[UNK]`。

再看第 2.3 节的 `abc`。如果词表支持 `[a, ##bc]` 和 `[ab, ##c]` 两种切法，却没有完整的 `abc`，WordPiece 会先匹配较长的 `ab`，得到 `[ab, ##c]`。同样的输入，前面的 BPE 因为先合并了 `b` 和 `c`，得到的是 `[a, bc]`。

---

<span id="4-unigram--由概率说话"></span>

<span id="4-unigram用概率评价切分结果"></span>

<span id="4-unigram给每种切分计算概率"></span>

## 4. Unigram 如何根据概率选择切分路径

<span id="41-从候选词表开始逐步删减"></span>

<span id="41-切分路径与候选词表"></span>

<span id="41-同一段文字可以怎样切分"></span>

### 4.1 同一文本的多条切分路径及其概率

Unigram 给词表里的每个片段分配一个概率，再比较整条切分路径的概率。假设词表只有 `a`、`b`、`ab` 三个条目，概率分别为 $0.4$、$0.4$、$0.2$。模型假设各个 token 独立出现，因此一条路径的概率就是其中所有 token 的概率之积。

| 输入 | 切分路径 | 路径概率 |
|---|---|---:|
| `ab` | `[ab]` | $0.2$ |
| `ab` | `[a, b]` | $0.4\times0.4=0.16$ |

如果只需要一种切分结果，选概率更高的 `[ab]` 就可以了。训练分词器时，语料里只有原文 `ab`，并没有标注应该怎么切。既然两条路径都能得到原文，估计片段概率时就要考虑两条路径各自的贡献。

[Kudo 的 Unigram 论文第 3.2 节](https://aclanthology.org/P18-1007.pdf) 从训练语料中的字符和高频子串构建一个较大的候选词表。算法先估计各个片段的概率，再评估删除某个片段会使语料的似然下降多少，逐轮删除影响较小的候选，直到词表达到目标大小。

<span id="42-训练用边缘似然确定性分词用-viterbi"></span>

### 4.2 训练时计算边缘似然，编码时用 Viterbi 选择最优路径

把上面的例子写成公式。用 $X$ 表示输入文本，$\mathcal{S}(X)$ 表示它的所有合法切分。假设其中一条路径 $s=(t_1,\ldots,t_k)$ 包含 $k$ 个 token，每个 token 的概率为 $p(t_i)$。**同一条路径内的概率相乘，不同路径的概率相加**，就得到了文本的边缘概率。

$$
P(s)=\prod_{i=1}^{k}p(t_i),
\qquad
P(X)=\sum_{s\in\mathcal{S}(X)}P(s).
$$

例如，$P(\text{ab})=0.2+0.16=0.36$。这条样本的损失是 $-\log(0.36)\approx1.02$。如果训练集有 $N$ 条文本，把每条文本的损失加起来，就得到整个语料的负对数边缘似然。下面用 $X^{(n)}$ 表示第 $n$ 条文本。

$$
\mathcal{L}
=-\sum_{n=1}^{N}\log\left(
\sum_{s\in\mathcal{S}(X^{(n)})}\prod_{t\in s}p(t)
\right).
$$

训练时希望原文出现的概率尽可能高，也就是让上式的损失尽可能小。固定候选词表后，可以用 **soft EM** 交替估计每个 token 的出现次数和概率。假设训练集里只有刚才的 `ab`，我们来看一轮更新。

**E 步，估算每个 token 出现了多少次。** 已知原文是 `ab`，两种切法各占多大比例？把每条路径的概率除以原文的边缘概率，就得到它的后验概率。

| 切分路径 | 后验概率 | 对期望计数的贡献 |
|---|---:|---|
| `[ab]` | $0.2/0.36=5/9$ | `ab` 出现 $5/9$ 次 |
| `[a, b]` | $0.16/0.36=4/9$ | `a` 和 `b` 各出现 $4/9$ 次 |

这里两条路径的后验概率之和是 1，但 token 的期望总次数是 $5/9+2\times4/9=13/9$，因为第二种切法一次就产生两个 token。

**M 步，用期望次数更新概率。** 把每个 token 的期望次数除以 $13/9$，得到 $p(\text{ab})=5/13$，$p(\text{a})=p(\text{b})=4/13$。再代回最初的公式，原文的边缘概率就从 $0.36$ 提高到了 $5/13+(4/13)^2\approx0.48$。

实际训练时，前向后向算法（forward-backward）可以直接算出期望计数，省去逐条枚举路径的开销。算法汇总所有样本的计数后再更新概率，也可以加入平滑。迭代若干轮后，保留必要的基础单位，删掉对似然影响较小的候选片段，再用新词表重新估计概率。

**编码时，选择概率最高的路径。** 取对数不会改变路径概率的大小关系，还能把连乘改成求和，因此最优切分可以写成

$$
s^*=\operatorname*{argmax}_{s\in\mathcal{S}(X)}\sum_{t\in s}\log p(t).
$$

**Viterbi 算法**用动态规划记录每个前缀的最优切分。沿用更新前的概率，前缀 `a` 只有一种切法，概率为 $0.4$。扩展到 `ab` 时，可以在 `a` 后面接上 `b`，得到 $0.4\times0.4=0.16$，也可以直接选 `ab`，得到 $0.2$。这次取两者中较大的值，所以最终输出 `[ab]`。

:::note[选读：候选查找的计算量]
如果将词表存储在前缀树（trie）中，`a` 和 `ab` 可以共用表示 `a` 的节点。设输入长度为 $L$，词表中最长的 token 长度为 $M$，从每个起点查找候选片段最多需要遍历 $M$ 条边。假设沿边查找和更新最优分数的单次开销均为常数，则候选查找与 Viterbi 解码的总时间复杂度为 $O(LM)$。
:::

<span id="43-和-bpewordpiece-的对比"></span>

### 4.3 Unigram 与 BPE、WordPiece 的切分策略对比

再用 `abc` 比较三种方法。假设 Unigram 词表中 `a`、`b`、`c`、`ab`、`bc` 的概率依次是 $0.2$、$0.1$、$0.1$、$0.3$、$0.3$。三条路径的概率分别是 $P([a,bc])=0.06$、$P([ab,c])=0.03$ 和 $P([a,b,c])=0.002$。

| 方法 | 切分结果 | 选择依据 |
|---|---|---|
| 第 2.3 节的 BPE | `[a, bc]` | `(b, c)` 的合并优先级更高 |
| 第 3.3 节的 WordPiece | `[ab, ##c]` | 词首能匹配的最长片段是 `ab` |
| 这里的 Unigram | `[a, bc]` | 这条完整路径的概率最高 |

Unigram 还可以按后验概率采样，让同一段文本在训练下游模型的不同轮次中采用不同的切分结果。这种方法称为子词正则化（subword regularization）。

---

<span id="5-sentencepiece--把一切统一起来"></span>

<span id="5-sentencepiece子词训练与文本处理工具"></span>

<span id="5-sentencepiece训练和使用分词器的工具包"></span>

## 5. SentencePiece 如何从原始文本训练子词模型

[SentencePiece](https://aclanthology.org/D18-2012/) 是一个分词工具包，支持 BPE 和 Unigram 等算法。训练完成后，它会将词表与文本规范化、空白处理和编解码规则一起保存，便于在编码新文本时复用相同的处理流程。

<span id="51-sentencepiece-的核心思想"></span>

<span id="51-原始文本训练空格表示与规范化"></span>

<span id="51-怎样处理原始文本空格和字符形式"></span>

### 5.1 原始文本的规范化与空格表示

第 2 节的 BPE 示例从已经划分好的单词开始训练。SentencePiece 可以直接处理整句文本。默认情况下，它会在句首补一个空格，再用 `▁`（U+2581）表示空格。这样，`I love NLP` 就变成了 `▁I▁love▁NLP`。如果词表中有相应的片段，一种可能的切法就是 `['▁I', '▁love', '▁NLP']`。

保留空格标记还不足以还原原文的排版。比如把 `NLP` 换成全角的 `ＮＬＰ`，再在前面多加一个空格。默认的字符规范化规则基于 NFKC，会把全角字母转为半角，空白处理又会把连续空格合并为一个。两种输入经过规范化后完全一样，解码得到的都是 `I love NLP`。

如果需要原样保留拼写和排版，先核对 [SentencePiece 的训练选项](https://github.com/google/sentencepiece/blob/master/doc/options.md)中的规范化、空白处理和未知字符回退设置。训练时还可以指定片段能否跨越空格、不同文字系统（Unicode script）或数字的边界。

<span id="52-sentencepiece-bpe-与-byte-level-bpe-不能混为一谈"></span>

<span id="52-字符子词字节回退与-byte-level-bpe"></span>

### 5.2 字节回退与以字节为基本单位的 BPE

以一个训练时没见过的汉字为例。LLaMA 1/2 使用 SentencePiece BPE，先以字符为基础学习子词，遇到词表没有收录的字符时，才将它拆成 UTF-8 字节。GPT-2 从训练开始就以字节为基本单位，能否把这个汉字合成一个 token 取决于它学到的合并规则。LLaMA 原始论文介绍了这种[字符级分词与字节回退机制](https://arxiv.org/pdf/2302.13971)。

在 SentencePiece 中，`character_coverage=1.0` 只保证覆盖训练语料中出现的全部字符。能否用字节表示日后遇到的新字符，取决于 `byte_fallback`。

即使是同一系列的模型，分词器也可能变化。[Meta 的 Llama 3 实现](https://github.com/meta-llama/llama3/blob/main/llama/tokenizer.py) 改用了基于 tiktoken 的 BPE。另一个例子是 [T5 的分词器](https://huggingface.co/docs/transformers/model_doc/t5#transformers.T5Tokenizer)，它也使用 SentencePiece，采用的算法是 Unigram。

---

<span id="6-代码-手把手看-tokenizer-怎么工作"></span>

<span id="6-tokenizer-的训练与使用示例"></span>

## 6. 用 Python 训练分词器并验证编码结果

以下示例使用 `transformers==4.57.6` 和 `tokenizers==0.22.2` 复现。第 6.1 节只依赖 `tokenizers`，第 6.2、6.3 节还需要 `transformers`，第 6.4 节的简化版 BPE 则只使用 Python 标准库。

<span id="61-用-hugging-face-tokenizers-训练一个-bpe"></span>

### 6.1 使用 Hugging Face `tokenizers` 训练字节级 BPE 分词器

下面用三句话训练一个字节级 BPE 分词器，再给它一段含有新字符的文本。`initial_alphabet` 把全部 256 种字节放进基础词表，`ByteLevel` 预分词器和解码器负责文本与字节表示之间的转换。

```python
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

corpus = [
    "I love machine learning.",
    "I love tokenization.",
    "大语言模型通过 token 处理文字。",
]

tokenizer = Tokenizer(models.BPE(unk_token="<unk>"))
tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
tokenizer.decoder = decoders.ByteLevel()
trainer = trainers.BpeTrainer(
    vocab_size=300,
    min_frequency=2,
    special_tokens=["<unk>", "<s>", "</s>"],
    initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    show_progress=False,
)
tokenizer.train_from_iterator(corpus, trainer=trainer)

text = "I love machine learning. 你好🙂"
output = tokenizer.encode(text)
print(output.tokens)
print(output.ids)
assert tokenizer.decode(output.ids) == text
assert tokenizer.token_to_id("<unk>") not in output.ids
```

训练语料里没有 `🙂`，但构成它的 UTF-8 字节都在基础词表里。因此，最后两个断言都能通过，解码后可以还原原文，编码结果中也没有 `<unk>`。

这里把 `vocab_size` 设为 300，调用 `tokenizer.get_vocab_size()` 却只得到 270。原因是 `min_frequency=2` 要求候选片段对至少出现两次。完成 11 次合并后，剩下的片段对都不再满足条件，最终词表只有 $256+3+11=270$ 项，分别来自基础字节、特殊标记和新合并的片段。

输出中的 `Ġlove` 和 GPT-2 一样，表示前面带空格的 `love`。虽然词表还收录了 `<s>` 和 `</s>`，要自动在句首和句尾添加它们，还需要配置后处理规则，具体用法见 [Tokenizers 官方 Quicktour](https://huggingface.co/docs/tokenizers/python/latest/quicktour.html)。

<span id="62-查看一个真实-checkpoint-的-tokenizer"></span>

<span id="62-查看-gpt-2-的切分结果与-token-id"></span>

### 6.2 核对 GPT-2 的切分结果与 Token ID

这个示例只加载 GPT-2 的分词器，首次运行需要访问模型仓库。为了复现相同的切分结果，代码将 `REVISION` 固定到[指定提交](https://huggingface.co/openai-community/gpt2/tree/607a30d783dfa663caf39e06633721c8d4cfcd7e)。

```python
from importlib.metadata import version
from transformers import AutoTokenizer

MODEL_ID = "openai-community/gpt2"
REVISION = "607a30d783dfa663caf39e06633721c8d4cfcd7e"

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_ID, revision=REVISION, use_fast=True
)
print("model:", MODEL_ID, "revision:", REVISION)
print("transformers:", version("transformers"))
print("tokenizers:", version("tokenizers"))

for text in ["Tokenization is the first step", "大语言模型分词器"]:
    content_ids = tokenizer.encode(text, add_special_tokens=False)
    model_ids = tokenizer.encode(text, add_special_tokens=True)
    print(repr(text))
    print("tokens:", tokenizer.convert_ids_to_tokens(content_ids))
    print("content IDs:", content_ids)
    print("content count:", len(content_ids))
    print("with special tokens:", len(model_ids))
```

英文句子被切成 `Token`、`ization`、`Ġis`、`Ġthe`、`Ġfirst` 和 `Ġstep` 共 6 个 token，前两个 ID 分别是 30642 和 1634。中文的“大语言模型分词器”只有 8 个汉字，却占了 19 个 token，和第 2.4 节的“你”一样，有些汉字的字节被拆到了不同的 token 中。

对于这两条输入，GPT-2 在启用 `add_special_tokens` 后的序列长度均未改变。如果分词器默认只额外添加一个 BOS（序列起始标记），启用该选项后的计数就会比正文多 1。

<span id="63-token-长度分布测量什么就解释什么"></span>

<span id="63-统计文本的-token-数量"></span>

### 6.3 比较不同文本的 token 数量与平均编码长度

沿用上一节的 GPT-2 分词器，分别统计三段文本的 token 数量。Python 的 `len(text)` 统计字符串中的 Unicode 码点数，除以 token 数量，就能算出平均每个 token 对应多少个码点。

```python
texts = [
    ("English", "The quick brown fox jumps over the lazy dog"),
    ("中文", "大语言模型分词器的工作原理是什么"),
    ("混合", "BERT 的 WordPiece 和 LLaMA 的 BPE 有什么区别"),
]

for lang, text in texts:
    ids = tokenizer.encode(text, add_special_tokens=False)
    chars_per_token = len(text) / len(ids) if ids else 0.0
    print(f"{lang}: {len(ids)} tokens, {chars_per_token:.2f} code points/token")
```

| 示例 | 码点数 | token 数 | 平均每个 token 对应的码点数 |
|---|---:|---:|---:|
| 英文 | 43 | 9 | 4.78 |
| 中文 | 16 | 32 | 0.50 |
| 中英混合 | 36 | 29 | 1.24 |

中文示例中，16 个汉字占了 32 个 token，平均每个汉字要用两个 token。如果目的是估算上下文窗口能容纳多少文字，最好直接测量目标场景中的文章、对话或代码。

这三句话的内容不同。要比较同一段内容用中英文表达时各需多少 token，可以换成一批中英对照文本，固定分词器版本、规范化方式和特殊标记设置后再分别统计。

<span id="64-自己实现一个简化版-bpe"></span>

### 6.4 用 Python 标准库实现字符级 BPE

第 2 节用词频表推导了 7 条合并规则。下面用同一份语料实现训练和编码过程，验证代码能否得到相同的规则和 `newest` 的切分结果。

这里用元组保存 token 序列，因为合并规则只能作用于两个完整的 token。比如 `('ab', 'c')` 里没有 `('b', 'c')` 这对相邻 token。如果先把元组拼成 `abc` 再查找子串 `bc`，就会把已经合并的 `ab` 错误地拆开。

```python
from collections import Counter

EOW = "</w>"

def split_words(text):
    if EOW in text:
        raise ValueError("</w> is reserved by this teaching tokenizer")
    return [tuple(word) + (EOW,) for word in text.split()]

def merge_pair(symbols, pair):
    """Only merge complete, adjacent, non-overlapping token pairs."""
    merged = []
    i = 0
    while i < len(symbols):
        if i + 1 < len(symbols) and (symbols[i], symbols[i + 1]) == pair:
            merged.append(pair[0] + pair[1])
            i += 2
        else:
            merged.append(symbols[i])
            i += 1
    return tuple(merged)

def train_bpe(corpus, vocab_size):
    words = Counter(word for text in corpus for word in split_words(text))
    vocab = {token for word in words for token in word}
    if vocab_size < len(vocab):
        raise ValueError("vocab_size is smaller than the initial alphabet")

    merges = []
    while len(vocab) < vocab_size:
        pairs = Counter()
        for word, freq in words.items():
            for pair in zip(word, word[1:]):
                pairs[pair] += freq
        if not pairs:
            break

        # Python preserves insertion order: ties use the first encountered pair.
        best_pair = max(pairs, key=pairs.get)
        new_words = Counter()
        for word, freq in words.items():
            new_words[merge_pair(word, best_pair)] += freq
        words = new_words
        merges.append(best_pair)
        vocab.add(best_pair[0] + best_pair[1])
    return vocab, merges

def apply_bpe(text, vocab, merges):
    ranks = {}
    for rank, pair in enumerate(merges):
        ranks.setdefault(pair, rank)  # Keep the earliest rank if repeated.
    result = []
    for tokens in split_words(text):
        if any(token not in vocab for token in tokens):
            raise ValueError("unseen character: this example has no byte fallback")
        while len(tokens) > 1:
            candidates = (
                pair for pair in zip(tokens, tokens[1:]) if pair in ranks
            )
            best_pair = min(candidates, key=ranks.get, default=None)
            if best_pair is None:
                break
            tokens = merge_pair(tokens, best_pair)
        result.extend(tokens)
    return result

corpus = ["low"] * 10 + ["lowest"] * 5 + ["newer"] * 5
corpus += ["wider"] * 5 + ["new"] * 2
vocab, merges = train_bpe(corpus, vocab_size=18)
print(merges)
print(apply_bpe("newest", vocab, merges))
# ['new', 'e', 's', 't', '</w>']
```

运行后可以看到第 2.2 节的 7 条合并规则，以及 `newest` 对应的 5 个 token。训练和编码都要决定先合并哪一对，选择依据却不同。

- 训练时，`pairs[pair] += freq` 按词频累计每一对出现的次数，优先合并出现次数最多的一对。
- 编码时，`min(candidates, key=ranks.get, ...)` 优先选择训练时最早学到的规则。

选定规则后，两处都调用 `merge_pair`。每次匹配成功，程序就跳过已经合并的两个位置。因此给 `a a a` 应用 `(a, a)` 后得到 `aa a`，中间的 `a` 只参与一次合并。

为了便于观察合并规则，这段代码只返回片段序列。`split()` 会丢失原文中的空白格式，`apply_bpe` 遇到词表没有收录的字符时会直接报错。完整的分词器还需要处理文本规范化、未知字符回退和 ID 分配。

有 $R$ 条规则时，建立优先级表需要 $O(R)$ 时间。假设一个单词最初有 $T$ 个基本单位，第一轮需检查 $T-1$ 对相邻片段。每轮成功合并后至少少一个 token，下一轮最多检查 $T-2$ 对。这样逐轮扫描，最多检查 $(T-1)+(T-2)+\cdots+1=T(T-1)/2$ 对，时间复杂度为 $O(T^2)$。这里把单次检查视为常数时间，实际运行还要考虑字符串哈希和拼接的开销。

---

<span id="7-tokenizer-选型指南"></span>

<span id="7-怎样选择-tokenizer-和词表大小"></span>

## 7. 分词器选型与词表大小的权衡

<span id="71-比较词表大小先统一口径"></span>

<span id="71-常见模型的词表大小与统计口径"></span>

<span id="71-常见模型有多少词条这个数字包含什么"></span>

### 7.1 比较不同模型时如何确定词表大小

以初代 Llama 3 为例，128,000 和 128,256 都可以在资料中见到。前者只统计普通文本的可合并条目，后者还算上 256 个特殊 token 槽位。估算嵌入表的参数量时，要查模型实际为多少个 ID 分配了向量，通常可以从模型配置的 `vocab_size` 读出。

| 模型 | 分词方式 | 词表大小及统计范围 |
|---|---|---|
| [GPT-2](https://huggingface.co/openai-community/gpt2/blob/main/config.json) | Byte-level BPE | 50,257，含特殊 token |
| [BERT base uncased](https://huggingface.co/google-bert/bert-base-uncased/blob/main/config.json) | WordPiece | 30,522 |
| [LLaMA 1/2](https://huggingface.co/docs/transformers/model_doc/llama#transformers.LlamaConfig) | SentencePiece BPE，支持字节回退 | 32,000 |
| [初代 Llama 3](https://github.com/meta-llama/llama3/blob/main/llama/tokenizer.py) | 基于 tiktoken 的 Byte-level BPE | 128,256，[BOS 的 ID](https://github.com/meta-llama/llama3/blob/main/llama/test_tokenizer.py) 为 128,000 |
| [T5 small](https://huggingface.co/google-t5/t5-small/blob/main/config.json) | Unigram | 嵌入表有 32,128 行，分词器在 SentencePiece 词表之外另设 [100 个占位标记](https://huggingface.co/google-t5/t5-small/blob/main/tokenizer_config.json)（sentinel） |

<span id="72-怎么选"></span>

<span id="72-根据模型和语料选择-tokenizer"></span>

### 7.2 根据模型和目标语料选择分词器

**使用或微调已有模型时，沿用配套的分词器、特殊标记和对话模板。** 开头的例子里，GPT-2 用 ID 1842 表示 `Ġlove`。换一张词表，1842 可能指向另一个词，模型却仍然会取出原来那一行向量。对话模板（chat template）则负责把角色和消息组织成模型训练时使用的格式。

**从头训练时，用目标语料比较候选分词器。** 分别抽取日常文本、专业文档和代码，统计平均长度、最长样本的 token 数、未知字符比例，并检查解码后能否还原原文。多语言语料还应分语言统计，否则占比较小的语言即使被切得很碎，也很难从总体平均值中看出来。

以中文为例，完整的字节覆盖解决了能否编码的问题，序列长度反映的是编码效率。模型能否准确理解原文，还需要用具体的中文任务来评估。

<span id="73-一个重要的权衡"></span>

### 7.3 词表大小对参数量和计算量的影响

假设给同一篇文章换两套分词器，词表从 32,000 项扩大到 128,000 项，编码长度恰好从 2,048 个 token 降到 1,024 个。序列缩短了一半，模型的计算量也会减半吗？

**先看参数量。** 用 $V$ 表示词表大小，$d$ 表示隐藏维度。嵌入表为每个 token 分配一个 $d$ 维向量，参数量为

$$
P_{\mathrm{embed}}=Vd.
$$

固定 $d=4096$，两张嵌入表分别有 $32{,}000\times4096=131{,}072{,}000$ 和 $128{,}000\times4096=524{,}288{,}000$ 个参数。按 BF16 每个参数占 2 字节计算，仅嵌入表的权重就从 250 MiB 增至 1,000 MiB。如果输出层有独立的权重矩阵，还要再增加 $Vd$ 个参数。共享权重可以省下这部分空间，输出投影仍然要算。

**再看训练时的计算量。** 输入序列长度为 $L$ 时，查表只需读取 $Ld$ 个数。输出端如果要为每个位置计算整个词表的分数，就要把 $L\times d$ 的矩阵乘以 $d\times V$ 的权重矩阵，计算量与 $LdV$ 成正比。

对于有 $N_{\mathrm{layer}}$ 层、采用全注意力的稠密 Transformer，假设前馈网络的中间维度与 $d$ 成比例。根据[原始 Transformer 论文第 3 节](https://arxiv.org/pdf/1706.03762)中的结构，忽略常数、偏置和逐元素操作后，单条序列一次前向计算的主要开销为

$$
O\!\left(N_{\mathrm{layer}}(Ld^2+L^2d)+LdV\right).
$$

把例子中的 $L$ 减半、$V$ 扩大到 4 倍，保持层数和隐藏维度不变，各部分的变化就很清楚了。

| 计算环节 | 计算量与哪一项成正比 | 相对计算量 |
|---|---|---:|
| 每层的线性投影和前馈网络 | $Ld^2$ | $1/2$ |
| 每层的注意力打分和加权求和 | $L^2d$ | $(1/2)^2=1/4$ |
| 所有位置的输出投影 | $LdV$ | $(1/2)\times4=2$ 倍 |

序列缩短后，注意力要比较的位置对少了四分之三。但输出层每个位置要打分的候选多了，即使位置数减半，输出投影的计算量仍然翻了一倍。

**生成时还要区分每步开销和总步数。** 使用 KV Cache 后，历史位置的 key 和 value 可以复用。当前可见位置数为 $S$ 时，只需计算新位置与这 $S$ 个位置之间的注意力，每步主要运算量为 $O(N_{\mathrm{layer}}(d^2+Sd)+dV)$。每步只为一个位置计算输出，因此词表扩大到 4 倍，单步输出投影的计算量也变为 4 倍。

至于生成同一段文字需要多少步，还得看这段文字实际被切成了多少个 token。比较两套分词器的实际速度时，最好固定硬件和目标文本，测量处理完整输入、生成完整输出各需要多长时间。

---

<span id="8-总结"></span>

<span id="8-各种分词方法的训练与使用规则"></span>

<span id="8-小结训练词表和使用词表是两件事"></span>

## 8. 小结：不同分词方法如何训练词表和编码文本

| 方法或工具 | 训练时关注什么 | 使用时怎样分词 |
|---|---|---|
| Character-level | 选择需要覆盖的字符集合 | 按约定的字符单位逐个编码 |
| Word-level | 确定词表与预分词规则 | 根据词表编码单词，处理词表外的词 |
| BPE | 逐轮合并高频相邻片段 | 根据合并优先级（merge rank）应用规则 |
| WordPiece | 选择有助于提高语料似然的片段 | BERT 在当前位置优先匹配最长片段 |
| Unigram | 根据所有合法切分的边缘似然估计概率并剪枝 | 用 Viterbi 选择最优路径，或按概率采样 |
| SentencePiece | 将文本规范化与子词模型训练整合在同一工具包中 | 按所选的 BPE 或 Unigram 模型及预处理配置编码 |

### 参考资料

1. Sennrich et al. [Neural Machine Translation of Rare Words with Subword Units](https://aclanthology.org/P16-1162/), ACL 2016：BPE 子词学习
2. Wu et al. [Google's Neural Machine Translation System](https://arxiv.org/abs/1609.08144), 2016：WordPiece 的似然训练思路
3. Google [BERT tokenization.py](https://github.com/google-research/bert/blob/master/tokenization.py)：WordPiece 最长匹配和 `[UNK]` 行为
4. Hugging Face [WordPiece 教学实现](https://huggingface.co/learn/llm-course/en/chapter6/6)：明确注明训练算法是基于文献的重构
5. Kudo. [Subword Regularization](https://aclanthology.org/P18-1007/), ACL 2018：Unigram、边缘似然和多路径采样
6. Kudo & Richardson. [SentencePiece](https://aclanthology.org/D18-2012/), EMNLP 2018：不依赖外部分词的工具包
7. Google [SentencePiece 选项](https://github.com/google/sentencepiece/blob/master/doc/options.md)：字符覆盖、规范化和 byte fallback
8. OpenAI [GPT-2 编码实现](https://github.com/openai/gpt-2/blob/master/src/encoder.py)：Byte-level BPE 的基础字节映射与合并顺序
9. Andrej Karpathy 的 [minbpe 讲义](https://github.com/karpathy/minbpe/blob/master/lecture.md)提供了分词示例。图中使用 [GPT-2 词表](https://huggingface.co/openai-community/gpt2/blob/607a30d783dfa663caf39e06633721c8d4cfcd7e/tokenizer.json)实测了算式和英文单词的切分结果。
