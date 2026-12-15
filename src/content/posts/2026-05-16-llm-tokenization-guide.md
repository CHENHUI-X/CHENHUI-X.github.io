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

同一句 `I love NLP`，按空格切分只有 3 个词，GPT-2 的分词器却会把它编码成 4 个 token。要理解这种差异，可以从最简单的分词规则开始。假设分词器（Tokenizer）按空格切分文本，再从下面的词表中查出每个片段（token）对应的编号（Token ID）。

| 切出的片段（Token） | 词表编号（Token ID） | 模型里的向量（Embedding） |
|---|---:|---|
| `I` | 0 | `[0.2, -0.1]` |
| `love` | 1 | `[0.7, 0.3]` |
| `NLP` | 2 | `[-0.4, 0.8]` |

按这条规则，分词器将 `I love NLP` 编码为 `[0, 1, 2]`，模型再根据这些编号从嵌入表（Embedding）中读取向量。例如，`NLP` 对应的 ID 为 2，由于编号从 0 开始，模型会读取第 3 行的向量 `[-0.4, 0.8]`。分词器决定每个片段对应哪一行，模型则在训练中学习这一行的向量表示。

如果词表包含 $V$ 个条目，每个条目对应一个 $d$ 维向量，嵌入表的形状就是 $V\times d$。对于长度为 $L$ 的 token 序列，模型查表后得到一个 $L\times d$ 的矩阵。同一个 token 在不同句子中的初始向量相同，经过 Transformer 各层计算后，它的表示会随位置和上下文而变化。具体过程见[从数据到文本生成](/posts/2024-04-13-text-generator-with-transformer-decoder/#1-数据模型训练与生成流程)。

GPT-2 将这句话切分为 `I`、`Ġlove`、`ĠN` 和 `LP`，其中 `Ġ` 表示前面的空格。为什么分词器完整保留了 `love`，却将 `NLP` 拆成两个片段？这既取决于分词器在训练时将哪些片段收进词表，也取决于它在编码时如何选择这些片段。

---

下面以 BPE 为例，推导分词器如何从词频统计中学习合并规则，再与 WordPiece 和 Unigram 对比。第 6 节提供了可以直接运行的 Python 示例，第 7 节则进一步讨论扩大词表如何影响输入序列的长度、模型的参数量和输出层的计算量。

<span id="1-先想清楚-难点在哪"></span>

<span id="1-字符词与子词三种切分方式"></span>

## 1. 字符、词与子词的切分粒度

以 `I love machine learning` 为例，同一句话采用不同的切分粒度，得到的序列长度和表示新词的方式也不同。

<span id="11-字符级别-character-level"></span>

### 1.1 按字符切分（Character-level）

如果每个字符对应一个 token，连同 3 个空格在内，这句话一共需要 23 个 token。只要词表覆盖了组成新词的全部字符，分词器就能表示这个新词。代价是一个长单词会占用多个位置，整段文本的 token 序列也随之变长。

在多语言场景中，还需要明确如何定义一个字符。例如，字母 `é` 既可以用一个 Unicode 码点表示，也可以由字母 `e` 和一个重音符号组合而成。如果按码点切分且不做规范化，同一个字母的两种写法会分别占用一个和两个 token。

<span id="12-词级别-word-level"></span>

### 1.2 按词切分（Word-level）

按空格切分时，上面的英文句子只需要 4 个 token。不过，新词、拼写变体和专有名词很难全部收录到有限的词表中。简单的词级分词器通常用 `<UNK>` 代替词表外的词（Out-of-Vocabulary，OOV），模型也就无法从这个标记中区分原来是哪一个词。

按词切分还需要先确定词的边界。中文里相邻的词通常没有空格，如果直接套用英文示例中的规则，分词器就会把“我爱自然语言处理”整句话当成一个词。

<span id="13-子词级别-subword-level"></span>

### 1.3 按子词切分（Subword-level）

为了缩短常见词的编码长度，同时保留表示新词的能力，分词器可以将常用的文本片段收录为子词（subword）。例如，词表中即使没有完整的 `tokenization`，只要包含 `token` 和 `ization`，就可以用这两个子词表示它。子词的长度取决于训练语料和切分规则。

如果新词中包含词表没有收录的字符，有些分词器会输出 `<UNK>`，另一些则会将该字符编码为 UTF-8 字节。只要基础词表覆盖全部 256 种字节，分词器就能通过字节序列表示这个字符。

---

<span id="2-bpe-byte-pair-encoding--最常用的方案"></span>

子词的边界有时与人的直觉不同。例如，GPT-2 将 `Egg` 切分成 `E` 和 `gg` 两个 token。如果在词首加一个空格，输入字符串虽然变长了，分词器却能用一个 token 表示整个片段。

![GPT-2 将算式 1275 + 6773 = 8048 拆成八个 token。Egg 占两个 token，在前面加一个空格或把首字母改成小写后，都只占一个 token。](/images/llm-series/gpt2-token-boundaries.svg)

如图所示，数字也有类似的切分现象。GPT-2 将第一个数 `1275` 切分为 `12` 和 `75`。对于第二个数 `6773`，首位数字 `6` 与前面的空格组成一个 token，其余三位 `773` 组成另一个 token。图中下方的整数序列就是模型实际接收的 Token ID。

要解释这些边界是如何确定的，需要从 GPT-2 所采用的 BPE 算法谈起。

<span id="2-bpe合并高频的相邻片段"></span>

## 2. BPE 如何从相邻片段的出现频次中学习合并规则

BPE（Byte Pair Encoding）最初用于数据压缩。[Sennrich 等人的论文第 3 节](https://aclanthology.org/P16-1162.pdf) 将这一思路用于机器翻译中的子词学习。算法从较小的基本单位出发，反复合并语料中经常相邻出现的片段。为了便于推导，下面先用字符和词尾标记演示，再说明 GPT-2 如何将基本单位换成字节。

<span id="21-核心思路"></span>

<span id="21-bpe-的训练步骤"></span>

### 2.1 统计相邻片段并确定合并顺序

如果训练语料中出现次数最多的相邻字符对是 `(l, o)`，BPE 就将两者合并为 `lo`。每完成一次这样的合并，序列长度就减少 1。新生成的 `lo` 也会参与下一轮统计，例如它可以继续和后面的 `w` 合并为 `low`。

具体来说，每轮训练包含以下步骤。

1. 统计当前序列中每一对相邻 token 的出现次数。对于重复出现的词，按词频累加各对 token 的计数。
2. 选择出现次数最多的一对 token。如果多对 token 的次数相同，则按预先约定的规则决定优先顺序。
3. 在语料中合并选中的 token 对，确保各次合并互不重叠，并记录本轮的合并规则。
4. 根据更新后的序列重新统计频次，直至词表达到目标大小或满足其他停止条件。

训练结束后，分词器需要同时保存词表和有序的合并规则。词表记录有哪些片段，规则的先后顺序决定了编码新文本时优先合并哪些片段。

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

在每个词的末尾添加 `</w>`，可以区分独立成词的 `low` 和出现在 `lowest` 开头的 `low`。这 5 个单词共包含 10 种不同的字符，加上词尾标记，初始词表共有 11 个条目。

第一轮统计中，`(l, o)` 和 `(o, w)` 都出现在 `low` 和 `lowest` 中，因此各出现 $10+5=15$ 次。`(w, </w>)` 只出现在 `low` 和 `new` 的末尾，共出现 $10+2=12$ 次。这里约定频次相同时，优先合并按表格顺序扫描语料时最先遇到的一对，因此第一轮选择 `(l, o)`。

合并后，`low` 的序列变为 `lo w </w>`。由于 `o` 已经成为 `lo` 的一部分，原先的 `(o, w)` 不再是相邻的两个 token。重新统计后，`(lo, w)` 共出现 15 次，成为第二轮的合并对象。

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

第三轮合并体现了词尾标记的作用。独立成词的 `low` 后面紧跟 `</w>`，因此可以合并为 `low</w>`。在 `lowest` 中，`low` 后面的字符是 `e`，不满足这条规则的合并条件。

Philip Müller 和 Peter Steinbach 的 [BPE Explainer](https://philipmueller.dev/bpe-explainer/) 提供了交互式演示。训练视图展示每轮合并后相邻片段的频次变化，验证视图则展示分词器如何将学到的规则应用到新文本。对照两种视图时，应保持预分词设置一致，因为预分词划定了允许合并的范围。

<span id="23-推理时如何分词"></span>

### 2.3 编码新文本时如何应用合并规则

编码新文本时，BPE 沿用训练时确定的**合并优先级（merge rank）**。训练时越早学到的规则，编码时优先级越高。

1. 按训练时的配置进行文本规范化和预分词，确定允许合并的范围，再将每段文本拆成字符或字节。
2. 检查当前序列中的相邻 token 对，在所有适用的合并规则中选择优先级最高的一条。
3. 应用该规则并更新序列，重复上述过程，直到没有可用的合并规则。

对于第 2.2 节从字符开始训练得到的规则，按训练顺序逐条应用也会得到相同结果。第 6.4 节的代码直接从当前可用的规则中选择 rank 最小的一条，便于观察优先级如何影响分词结果。

例如，规则 `(b, c)` 的优先级高于 `(a, b)` 时，对于输入 `a b c`，分词器会优先合并位于右侧的 `b c`，得到 `a bc`。

再用第 2.2 节学到的 7 条规则切分训练语料中没有出现过的单词 `newest`。其中第 6 条和第 7 条规则可以依次合并 `n e` 和 `ne w`。

```text
n e w e s t </w>
→ ne w e s t </w>
→ new e s t </w>
```

由于 `newest` 中的字符都在基础词表中，剩余的 `e`、`s`、`t` 可以直接用单个字符表示。这样，分词器就能组合已有片段，表示训练时没有出现过的完整单词。

[GPT-2 的 Byte-level BPE](https://github.com/openai/gpt-2/blob/master/src/encoder.py) 则以字节为基本单位。它先用正则表达式划分文本，再将每段文本编码为 UTF-8 字节序列，在各段内部应用合并规则。一个字节有 8 位，词表收录全部 $2^8=256$ 种取值后，就能覆盖所有合法的 UTF-8 文本。

例如，`A` 的 UTF-8 编码只占一个字节 `41`，而 `你` 占三个字节 `E4 BD A0`（均为十六进制）。GPT-2 将前两个字节合并为一个 token，将剩余的 `A0` 编码为另一个 token。由于这两个 token 都只包含该字符的部分字节，解码时需要先拼接字节序列，再按 UTF-8 还原字符。

<span id="24-bpe-的优缺点"></span>

### 2.4 BPE 的切分效率与字符覆盖范围

BPE 可以将高频片段合并为更少的 token，但它选择合并对象的依据是出现频次，因此分词边界有时会落在词根内部。即使训练语料相同，预处理方式、基本单位和合并顺序的差异也会改变最终的切分结果。

如果采用字符级 BPE，还需要考虑基础词表对字符的覆盖范围。遇到训练时没有收录的字符时，只有配置了字节回退或其他处理机制，分词器才能继续表示这个字符。

---

<span id="3-wordpiece--bert-的选择"></span>

<span id="3-wordpiece词表学习与最长匹配"></span>

<span id="3-wordpiece训练词表分词时优先匹配最长片段"></span>

## 3. WordPiece 的词表训练与最长匹配策略

WordPiece 在 BERT 之前就已提出，后来被 BERT 采用。原始 WordPiece 的训练细节公开得较少，下面结合论文和教学实现说明词表的学习思路。编码部分则以 [Google 发布的 BERT 实现](https://github.com/google-research/bert/blob/master/tokenization.py) 为准。

<span id="31-和-bpe-的区别"></span>

### 3.1 WordPiece 与 BPE 的词表训练目标

BPE 通常优先合并出现次数最多的相邻片段。[GNMT 论文第 4.1 节](https://arxiv.org/pdf/1609.08144) 描述的 WordPiece 训练方法则以语言模型的似然为依据，倾向于选择能让训练语料获得更高概率的词表。

[Hugging Face 的教学实现](https://huggingface.co/learn/llm-course/en/chapter6/6) 根据公开资料近似还原了训练过程。它在给候选片段对打分时，除了统计两者相邻出现的次数，还考虑了每个片段自身的出现次数。

<span id="32-例子"></span>

<span id="32-相邻频率比值的计算示例"></span>

<span id="32-出现得多和经常一起出现有什么区别"></span>

### 3.2 相邻频次与单个片段的频次如何影响评分

假设训练语料中有两对候选 token，它们的出现次数如下。

- 第一对相邻出现 4 次，两个 token 各自也只出现 4 次。因此，每次出现时它们都相邻。
- 第二对相邻出现 10 次，但两个 token 各自都出现了 100 次。两者虽然相邻出现得更多，也经常与其他 token 搭配。

用 $c(x)$ 表示 token $x$ 的出现次数，$c(x,y)$ 表示相邻 token 对 $(x,y)$ 的出现次数。Hugging Face 教学实现采用的评分公式为

$$
\operatorname{score}(x,y)=\frac{c(x,y)}{c(x)c(y)}.
$$

第一对的得分为 $4/(4\times4)=0.25$，第二对的得分为 $10/(100\times100)=0.001$。如果只按相邻频次排序，第二对优先。采用上述评分后，第一对的两个 token 总是相邻出现，因此获得了更高的优先级。

统计 BERT 风格的词表条目时还要区分词首和词内位置。例如，词首的 `a` 和接在其他片段之后的 `##a` 属于不同的词表条目，需要分别计数。

<span id="33-实际使用最长匹配不重放合并规则"></span>

<span id="33-bert-如何用-wordpiece-词表分词"></span>

### 3.3 BERT 如何使用最长匹配规则切分单词

编码时，BERT 直接根据训练得到的词表，采用贪心最长匹配策略（greedy longest-match-first）切分每个预处理后的单词。

1. 从单词的当前位置开始，查找词表中能够匹配的最长片段。
2. 如果当前位置是词首，则使用普通条目，否则只考虑带 `##` 前缀的条目。
3. 匹配成功后，从下一个尚未处理的字符继续查找，已经确定的片段不再回溯。
4. 如果某个位置找不到匹配片段，原始 BERT 实现会将整个单词替换为 `[UNK]`。

例如，假设词表中含有 `un`、`##aff` 和 `##able`，在各自对应的位置上没有更长的匹配项，那么 `unaffable` 的切分结果为

```text
["un", "##aff", "##able"]
```

`##` 是词内续接标记，表示当前片段属于前一个片段所在的单词。如果词表缺少 `##able`，剩余的 `able` 也无法用更短的片段匹配，BERT 就会将整个 `unaffable` 替换为 `[UNK]`。

因此，即使 BPE 和 WordPiece 的词表包含相似的片段，也可能得到不同的切分结果。**BPE 优先应用训练时较早学到的合并规则，WordPiece 则优先选择当前位置能匹配的最长片段。**

---

<span id="4-unigram--由概率说话"></span>

<span id="4-unigram用概率评价切分结果"></span>

<span id="4-unigram给每种切分计算概率"></span>

## 4. Unigram 如何根据概率选择切分路径

<span id="41-从候选词表开始逐步删减"></span>

<span id="41-切分路径与候选词表"></span>

<span id="41-同一段文字可以怎样切分"></span>

### 4.1 同一文本的多条切分路径及其概率

同一段文本往往有多种合法的切分方式。假设词表只包含 `a`、`b`、`ab` 三个条目，概率分别为 $0.4$、$0.4$、$0.2$，三者之和为 1。

Unigram 假设一条切分路径中的各个 token 独立出现，因此路径概率等于各个 token 的概率之积。对于字符串 `ab`，有两种可能的切分方式。

- **将 `ab` 作为一个整体**，路径 `[ab]` 的概率为 $0.2$。
- **将 `a` 和 `b` 分开编码**，路径 `[a, b]` 的概率为 $0.4\times0.4=0.16$。

如果只需要输出概率最高的切分结果，分词器会选择 `[ab]`。但在训练时，语料只提供了原始字符串，通常没有标注它应当如何切分。两条路径都能生成原文，因此在估计词表中各个片段的概率时，两条路径都要考虑。

[Kudo 的 Unigram 论文第 3.2 节](https://aclanthology.org/P18-1007.pdf) 从训练语料中的字符和高频子串构建一个较大的候选词表。算法先估计各个片段的概率，再评估删除某个片段会使语料的似然下降多少，逐轮删除影响较小的候选，直到词表达到目标大小。

<span id="42-训练用边缘似然确定性分词用-viterbi"></span>

### 4.2 训练时计算边缘似然，编码时用 Viterbi 选择最优路径

设输入文本为 $X$，所有能够完整还原 $X$ 的合法切分组成集合 $\mathcal{S}(X)$。对于一条包含 $k$ 个 token 的路径 $s=(t_1,\ldots,t_k)$，用 $p(t)$ 表示词表中 token $t$ 的概率。路径 $s$ 的概率和文本 $X$ 的边缘概率分别为

$$
P(s)=\prod_{i=1}^{k}p(t_i),
\qquad
P(X)=\sum_{s\in\mathcal{S}(X)}P(s).
$$

仍以 `ab` 为例，两条路径的概率分别为 0.2 和 0.16。将它们相加，得到观测到原文的概率 $0.2+0.16=0.36$。这里对未知的切分方式求和，直接计算原始字符串的概率，这个过程称为边缘化。

对于包含 $N$ 条文本的训练集，记第 $n$ 条文本为 $X^{(n)}$。训练目标是最小化整个语料的负对数边缘似然。

$$
\mathcal{L}
=-\sum_{n=1}^{N}\log\left(
\sum_{s\in\mathcal{S}(X^{(n)})}\prod_{t\in s}p(t)
\right).
$$

计算时，先对同一条文本的所有路径概率求和，再取自然对数。这样，所有文本的联合似然就从概率的连乘转化为对数概率的求和。由于目标函数前有负号，最小化损失就等价于最大化语料的边缘似然。

式中的乘积按 token 在路径上的每次出现计算。例如同一个 token 出现两次，它的概率就要乘两次。固定候选词表后，可以使用 **soft EM** 交替估计每个 token 的期望出现次数和概率。

1. **E 步**。通过前向后向算法（forward-backward）计算各条合法路径对 token 计数的贡献，按路径的后验概率加权，得到每个 token 的期望出现次数。
2. **M 步**。将各个 token 的期望次数除以期望总次数，更新词表中的概率。实际实现还可以在此基础上加入平滑。

以训练集只包含一个样本 `ab` 为例。已知原文是 `ab`，每条路径的后验概率就等于该路径的概率除以原文的边缘概率。

在 E 步中，路径 `[ab]` 的后验概率为 $0.2/0.36=5/9$，路径 `[a, b]` 的后验概率为 $0.16/0.36=4/9$。由于 `ab` 只在第一条路径中出现一次，它的期望出现次数为 $5/9$。`a` 和 `b` 在第二条路径中各出现一次，因此两者的期望出现次数均为 $4/9$。

在 M 步中，三个条目的期望总次数为 $5/9+4/9+4/9=13/9$。用各自的期望次数除以这个总数，得到更新后的概率 $p(\text{ab})=5/13$、$p(\text{a})=p(\text{b})=4/13$。

实际训练时，算法会汇总全部文本的期望计数。经过若干轮迭代后，再根据删除候选片段造成的似然损失缩减词表。剪枝时需要保留必要的基础单位，并在词表发生变化后重新估计概率。

编码时，如果只需要一种确定的切分结果，就选择概率最高的路径。由于对数函数单调递增，最大化路径概率等价于最大化路径上各个 token 的对数概率之和。

$$
s^*=\operatorname*{argmax}_{s\in\mathcal{S}(X)}\sum_{t\in s}\log p(t).
$$

**Viterbi 算法**通过动态规划保存每个文本前缀的最优切分。沿用更新前的概率，前缀 `a` 的最优路径概率为 0.4。扩展到 `ab` 时，沿已有路径追加 `b` 的概率为 $0.4\times0.4=0.16$，直接选择整个 `ab` 的概率为 0.2。因此 Viterbi 选择 `[ab]`。

同样是这两条路径，训练时对概率求和，得到原文的边缘概率 0.36。确定性编码时取最大值，得到最优路径的概率 0.2。

:::note[选读：候选查找的计算量]
如果将词表存储在前缀树（trie）中，`a` 和 `ab` 可以共用表示 `a` 的节点。设输入长度为 $L$，词表中最长的 token 长度为 $M$，从每个起点查找候选片段最多需要遍历 $M$ 条边。假设沿边查找和更新最优分数的单次开销均为常数，则候选查找与 Viterbi 解码的总时间复杂度为 $O(LM)$。
:::

<span id="43-和-bpewordpiece-的对比"></span>

### 4.3 Unigram 与 BPE、WordPiece 的切分策略对比

BPE 根据合并优先级决定下一步合并哪些片段，WordPiece 在当前位置选择最长匹配，Unigram 则比较完整切分路径的概率。由于 Unigram 为不同路径分配了概率，训练下游模型时还可以按后验概率采样，让同一段文本在不同轮次中采用不同的切分结果。这种方法称为子词正则化（subword regularization）。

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

第 2 节的 BPE 示例从已经划分好的单词开始训练。SentencePiece 可以直接使用完整的句子，将空格也作为文本的一部分。例如，处理 `I love NLP` 时，SentencePiece 默认在句首添加一个空格，并用 `▁`（U+2581）表示空格，得到 `▁I▁love▁NLP`。如果词表包含对应的片段，一种可能的切分结果就是 `['▁I', '▁love', '▁NLP']`。

直接使用原始文本训练时，有两类配置会影响切分结果和解码后能否还原原文。

- **片段边界**。训练配置决定了一个片段是否可以跨越空格、不同文字系统（Unicode script）或数字的边界。
- **字符与空白规范化**。默认的 Unicode 规范化规则基于 NFKC，例如全角字母 `Ａ` 会转换为半角的 `A`。空白处理还可能将连续空格合并为一个空格，此时 `decode(encode(text))` 还原的是规范化后的文本。

如果需要保留原文的拼写和排版，可以在 [SentencePiece 的训练选项](https://github.com/google/sentencepiece/blob/master/doc/options.md)中核对规范化、空白处理和未知字符回退的相关配置。

<span id="52-sentencepiece-bpe-与-byte-level-bpe-不能混为一谈"></span>

<span id="52-字符子词字节回退与-byte-level-bpe"></span>

### 5.2 字节回退与以字节为基本单位的 BPE

LLaMA 1/2 使用 SentencePiece BPE，通常以字符为基础学习子词，遇到词表未收录的字符时再回退到 UTF-8 字节。LLaMA 原始论文介绍了这一[分词与字节回退机制](https://arxiv.org/pdf/2302.13971)。GPT-2 则从一开始就以字节为基本单位训练 BPE。

不同模型选择的工具和算法也有差异。[Meta 的 Llama 3 实现](https://github.com/meta-llama/llama3/blob/main/llama/tokenizer.py) 采用基于 tiktoken 的 BPE，而 [T5 的分词器](https://huggingface.co/docs/transformers/model_doc/t5#transformers.T5Tokenizer) 使用 Unigram。

在 SentencePiece 中，`character_coverage=1.0` 表示覆盖训练语料中出现的全部字符。分词器日后遇到新字符时是否回退到字节，则由 `byte_fallback` 决定。

---

<span id="6-代码-手把手看-tokenizer-怎么工作"></span>

<span id="6-tokenizer-的训练与使用示例"></span>

## 6. 用 Python 训练分词器并验证编码结果

以下示例使用 `transformers==4.57.6` 和 `tokenizers==0.22.2` 复现。第 6.1 节只依赖 `tokenizers`，第 6.2、6.3 节还需要 `transformers`，第 6.4 节的简化版 BPE 则只使用 Python 标准库。

<span id="61-用-hugging-face-tokenizers-训练一个-bpe"></span>

### 6.1 使用 Hugging Face `tokenizers` 训练字节级 BPE 分词器

下面使用三句话训练一个小型分词器。要让 BPE 从字节开始合并，除了选择 BPE 模型，还需要初始化包含全部字节的基础词表，并配置相应的预分词器和解码器。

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

虽然训练语料中没有出现过 `🙂`，但基础词表已经覆盖了它的所有 UTF-8 字节，因此分词器能够完整还原输入文本，编码结果中也没有 `<unk>`。这正是最后两个断言验证的内容。

通过 `tokenizer.get_vocab_size()` 可以查到，实际词表共有 270 项。这里的 `vocab_size=300` 是训练目标，由于 `min_frequency=2` 要求候选片段对至少出现两次，没有满足条件的片段对时，训练就会提前结束。

输出中的 `Ġ` 是空格字节映射后的符号，例如 `Ġlove` 表示前面带空格的 `love`。示例也把 `<s>` 和 `</s>` 收进了词表。若要自动在句首和句尾添加它们，还需要配置后处理规则。具体用法见 [Tokenizers 官方 Quicktour](https://huggingface.co/docs/tokenizers/python/latest/quicktour.html)。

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

英文句子被切分为 6 个 token，其中 `Tokenization` 分为 `Token` 和 `ization`，对应的 ID 分别为 30642 和 1634。中文句子包含 8 个汉字，编码后得到 19 个 token。

对于这两条输入，GPT-2 在启用 `add_special_tokens` 后的序列长度均未改变。如果分词器默认只额外添加一个 BOS（序列起始标记），启用该选项后的计数就会比正文多 1。

<span id="63-token-长度分布测量什么就解释什么"></span>

<span id="63-统计文本的-token-数量"></span>

### 6.3 比较不同文本的 token 数量与平均编码长度

沿用上一节加载的 GPT-2 Tokenizer，下面分别统计三段文本的 token 数量，并计算平均每个 token 对应多少个 Unicode 码点：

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

三段文本编码后依次包含 9、32、29 个 token。Python 的 `len(text)` 统计的是字符串中的 Unicode 码点数。中文示例共包含 16 个码点，平均每个 token 对应 $16/32=0.50$ 个码点。这个数值小于 1，原因在于一个汉字的多个 UTF-8 字节可能被分配到不同的 token 中。

如果要比较中英文表达同一内容时所需的 token 数量，可以选择一批中英对照文本，固定分词器版本、规范化方式和特殊标记设置后分别统计。如果目的是估计上下文窗口可以容纳多少实际输入，直接测量目标场景中的文章、对话或代码更有参考价值。

<span id="64-自己实现一个简化版-bpe"></span>

### 6.4 用 Python 标准库实现字符级 BPE

第 2 节用词频表推导了 7 条合并规则。下面用同一份语料实现训练和编码过程，验证代码能否得到相同的规则和 `newest` 的切分结果。

实现时需要保留 token 边界。例如，规则 `('b', 'c')` 只应该匹配两个完整且相邻的 token。如果将序列 `('ab', 'c')` 拼成字符串后再查找子串 `bc`，就会错误地合并前一个 token 中的部分字符。这里用元组存储序列，按完整的 token 对进行匹配。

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

训练时，每对相邻 token 的计数按所在单词的词频累加。编码时，分词器优先应用训练过程中较早得到的规则。同一轮合并的片段互不重叠，例如在 `a a a` 中从左向右应用 `(a, a)`，结果为 `aa a`。如果每个词都已合并为单个 token，算法就会因找不到相邻的 token 对而提前结束训练。

为了便于观察合并规则，这段代码只返回片段序列。`split()` 会丢失原文中的空白格式，`apply_bpe` 遇到词表没有收录的字符时会直接报错。完整的分词器还需要处理文本规范化、未知字符回退和 ID 分配。

对于包含 $R$ 条规则的分词器，建立合并优先级表需要 $O(R)$ 时间。假设一个单词最初含有 $T$ 个基本单位，每一轮需要扫描所有相邻片段，而每轮成功合并后，序列至少缩短一个 token。因此，处理该单词最多需要检查 $O(T^2)$ 对片段。这里将每次检查视为常数时间，实际运行还要考虑字符串哈希和拼接的开销。

---

<span id="7-tokenizer-选型指南"></span>

<span id="7-怎样选择-tokenizer-和词表大小"></span>

## 7. 分词器选型与词表大小的权衡

<span id="71-比较词表大小先统一口径"></span>

<span id="71-常见模型的词表大小与统计口径"></span>

<span id="71-常见模型有多少词条这个数字包含什么"></span>

### 7.1 比较不同模型时如何确定词表大小

比较不同模型的词表大小时，需要先明确统计对象。有些资料只统计训练得到的基础子词，有些还会计入分词器额外添加的特殊 token，而模型配置中的 `vocab_size` 通常对应嵌入表的行数。下表列出了几种常见模型的配置及其统计范围。

| 具体模型或配置 | Tokenizer | 词表大小及包含的条目 |
|---|---|---|
| `openai-community/gpt2` | Byte-level BPE | 模型 `vocab_size` 为 50,257，包含特殊 token |
| `google-bert/bert-base-uncased` | WordPiece | 这个版本的 `vocab_size` 为 30,522 |
| LLaMA 1/2 | SentencePiece BPE + byte fallback | 模型词表大小为 32,000 |
| 初代 Llama 3 | 基于 tiktoken 的 Byte-level BPE | 128,000 个基础/可合并条目，加 256 个特殊 token 槽位，共 128,256 |
| `google-t5/t5-small` | Unigram | 模型有 32,128 行，分词器在 SentencePiece 词表之外还设置了 100 个占位标记（sentinel） |

数字分别可核对 [GPT-2 配置](https://huggingface.co/openai-community/gpt2/blob/main/config.json)、[BERT 配置](https://huggingface.co/google-bert/bert-base-uncased/blob/main/config.json)、[LLaMA 配置文档](https://huggingface.co/docs/transformers/model_doc/llama#transformers.LlamaConfig)、[Llama 3 的特殊 token 定义](https://github.com/meta-llama/llama3/blob/main/llama/tokenizer.py)及 [BOS 起始 ID 测试](https://github.com/meta-llama/llama3/blob/main/llama/test_tokenizer.py)、[T5 配置](https://huggingface.co/google-t5/t5-small/blob/main/config.json)和 [T5 的 sentinel 配置](https://huggingface.co/google-t5/t5-small/blob/main/tokenizer_config.json)。

以中文为例，完整的字节覆盖可以解决字符编码问题。至于同一篇文章会被切分成多少个 token，还取决于词表和训练语料。模型能否准确理解这篇文章，则需要结合具体的中文任务评估。

<span id="72-怎么选"></span>

<span id="72-根据模型和语料选择-tokenizer"></span>

### 7.2 根据模型和目标语料选择分词器

- **使用或微调已有模型时**，应沿用配套的分词器、特殊标记和对话模板（chat template）。模型根据 Token ID 查找嵌入向量，更换词表后，同一个 ID 可能对应不同的词。对话模板则负责将角色和消息组织成模型训练时使用的格式。
- **从头训练模型时**，可以分别选取目标语言的日常文本、专业文档和代码试验不同的切分方式。除了平均序列长度，还要比较最长样本的 token 数、未知字符比例以及解码后的文本还原情况。
- **训练多语言模型时**，应按语言分别统计切分长度。如果某种语言在语料中占比较小，即使它的平均序列很长，对总体平均值的影响也可能很小。
- **评估运行效率时**，需要结合切分后的序列长度、模型参数量和实际吞吐量进行比较。扩大词表有助于缩短部分序列，同时也会增加输出层的计算量。

<span id="73-一个重要的权衡"></span>

### 7.3 词表大小对参数量和计算量的影响

假设分词器将三个经常连续出现的片段合并为一个新 token，那么每次匹配到这个组合，序列长度就能减少 2。与此同时，模型的嵌入表需要为这个新 token 增加一行。下面分别估算这两种变化对参数量和计算量的影响。

设模型的嵌入表有 $V$ 行，隐藏维度为 $d$，序列长度为 $L$，Transformer 层数为 $N_{\mathrm{layer}}$。输入嵌入表的参数量为

$$
P_{\mathrm{embed}}=Vd.
$$

在输入端，模型根据每个 token 的 ID 读取一行向量，因此长度为 $L$ 的序列共需读取 $Ld$ 个数。在输出端，模型需要为整个词表计算分数。如果输出层使用独立的权重矩阵，还需增加 $Vd$ 个参数。共享输入和输出权重可以省去这部分额外参数，但仍需要执行输出投影。

以采用全注意力的稠密 Transformer 为例，假设训练时对单条长度为 $L$ 的序列做一次前向计算，并在所有位置生成完整的词表 logits。根据[原始 Transformer 论文第 3 节](https://arxiv.org/pdf/1706.03762)中的注意力和前馈网络结构，忽略常数、偏置和逐元素操作后，主要矩阵运算的计算量为

$$
O\!\left(N_{\mathrm{layer}}(Ld^2+L^2d)+LdV\right).
$$

- $Ld^2$ 对应每层的线性投影和前馈网络（FFN），这里假设 FFN 的中间维度与 $d$ 成比例。
- $L^2d$ 对应每层全注意力中不同位置之间的交互。
- $LdV$ 对应输出层在所有位置计算完整词表分数的开销。

逐个生成 token 时，KV Cache 已经保存了历史位置的 key 和 value。若当前可见的位置数为 $S$，模型只需计算新增位置的 query 与这 $S$ 个位置之间的注意力。因此，每一步的主要运算量为 $O(N_{\mathrm{layer}}(d^2+Sd)+dV)$。

例如，固定 $d=4096$，将单张嵌入表从 32,000 行扩展到 128,000 行，参数量就会从 131,072,000 增至 524,288,000。采用 BF16 存储时，显存占用从 250 MiB 增至 1,000 MiB，每步输出投影的计算量也增加到原来的 4 倍。

因此，扩大词表后能否提高实际吞吐量，取决于序列缩短所节省的计算能否抵消输出投影的额外开销。比较候选词表时，最好使用相同的目标语料和硬件进行测试。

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
