---
title: Tokenization：文字怎样变成 token，分词器怎样训练
published: 2026-05-16
description: 介绍字符、词和子词三种切分方式，解释 BPE、WordPiece、Unigram 的训练与分词规则，以及 SentencePiece 和 Python 示例的用法。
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

## 0. 文字、Token ID 和向量是什么关系

输入 `I love NLP`，模型先拿到什么？假设我们给分词器（Tokenizer）定一条最简单的规则，遇到空格就切开，再按词表查编号。

| 切出的片段（Token） | 词表编号（Token ID） | 模型里的向量（Embedding） |
|---|---:|---|
| `I` | 0 | `[0.2, -0.1]` |
| `love` | 1 | `[0.7, 0.3]` |
| `NLP` | 2 | `[-0.4, 0.8]` |

按这张表，分词器交给模型的是 `[0, 1, 2]`。模型拿这些编号去自己的 Embedding 表里查向量。比如拿到 ID 2，就从第 3 行取出 `[-0.4, 0.8]`。分词器决定查哪一行，模型在训练中学习这一行该填哪些数。

词表有 $V$ 项，每项用 $d$ 个数表示，整张表就有 $V$ 行、$d$ 列。输入 $L$ 个 token，就查出一个 $L\times d$ 的矩阵。接下来 Transformer 会结合位置和上下文继续计算。同一个 token 在不同句子里，起初查的是同一行，算到后面就可能得到很不同的向量。具体过程见[从数据到文本生成](/posts/2024-04-13-text-generator-with-transformer-decoder/#1-数据模型训练与生成流程)。

换成 GPT-2 的分词器，同一句 `I love NLP` 却会切成 `I`、`Ġlove`、`ĠN` 和 `LP`，其中 `Ġ` 表示前面的空格。为什么 `love` 可以完整保留，`NLP` 却被拆开了？要回答这个问题，得看分词器怎样学出词表，又怎样用它切分新文本。

---

想先动手试试，可以读完第 2 节的 BPE 就去跑第 6 节的代码。第 3、4 节会用 WordPiece 和 Unigram 讲另外两种切法，第 7 节再算一算，词表大了，模型会多花多少空间和算力。

<span id="1-先想清楚-难点在哪"></span>

## 1. 字符、词与子词三种切分方式

以 `I love machine learning` 为例。

### 1.1 字符级别 (Character-level)

逐个字符切，连空格一起算，这句话要用 23 个 token。好处是词表只要收录这些字符，就能拼出用它们写成的任何新词。代价是句子会变长。

到了多语言场景，连“一个字符”怎么数都要先约定好。比如 `é` 可以写成一个 Unicode 码点，也可以写成 `e` 加一个重音符号。按码点切，读者眼中同一个字母就可能占一个或两个 token。

### 1.2 词级别 (Word-level)

如果先按空格切词，上面的句子只有 4 个 token。但新词、拼写变体、专有名词会不断出现，有限词表无法全部收录。遇到 OOV（Out-of-Vocabulary，词表外内容）时，简单的词级方案会用 `<UNK>` 代替，原词的信息就丢了。

中文里，词和词之间通常没有空格。拿“我爱自然语言处理”来说，照上面的办法切，整句话就成了一个词。

### 1.3 子词级别 (Subword-level)

有没有办法让常见词少占几个位置，又能拼出没见过的新词？可以把常用的片段收进词表，遇到生词就试着拆开。比如词表里有 `token` 和 `ization`，就能用这两块拼出 `tokenization`。这种片段叫子词（subword），长短取决于训练语料和切分规则。

要是连某个字都没见过呢？有的分词器会输出 `<UNK>`，有的会把字拆成 UTF-8 字节。只要词表里有全部 256 种字节，就能把新字也拼出来。

---

<span id="2-bpe-byte-pair-encoding--最常用的方案"></span>

看一个有点反直觉的例子。用 GPT-2 的分词器单独编码 `Egg`，会得到 `E` 和 `gg` 两块。在最前面加一个空格，字符串变长了，反倒只用一个 token 就能装下。

![GPT-2 把算式 1275 + 6773 = 8048 切成八块。Egg 占两个 token，前面加空格或改成小写后都只占一个。](/images/llm-series/gpt2-token-boundaries.svg)

再看图里的算式。第一个数 `1275` 被拆成 `12` 和 `75`，第二个数的第一位 `6` 跟前面的空格合在一起，剩下的 `773` 又是一块。模型拿到的就是下方那串整数编号。

为什么有些片段能连在一起？我们从一小段语料开始，自己训练一个词表。

## 2. BPE：合并高频的相邻片段

BPE 原本是一种压缩思路。Sennrich 等人把它用于机器翻译中的子词学习：从小单位开始，反复合并高频的相邻单位。这里先使用字符和词尾标记演示，Byte-level 变体稍后再说。参见 [BPE 论文第 3 节](https://aclanthology.org/P16-1162.pdf)。

<span id="21-核心思路"></span>

### 2.1 BPE 的训练步骤

如果语料中 `l` 后面经常紧跟 `o`，就把它们合成 `lo`，每碰到一次就能省一个位置。接着，如果 `lo` 后面经常出现 `w`，就可以再把它们合成 `low`。

训练时，每一轮都执行：

1. 统计当前 token 序列中相邻 pair 的出现次数，重复词按词频加权
2. 选择频率最高的一对，按固定规则处理并列情况
3. 在 token 边界上合并该 pair 的非重叠出现，记录合并顺序
4. 重新统计，直到满足词表大小或其他停止条件

一轮合并之后，新片段也会参与下一轮的统计。训练结束时，除了词表，还要保存合并规则和它们的先后顺序。

<span id="22-一步一步的推导-带例子"></span>

<span id="22-从词频统计到合并规则"></span>

### 2.2 用 low、newer 等单词手算一次训练

用这个小语料：

| 词 | 次数 | 初始 token 序列 |
|---|---:|---|
| low | 10 | `l o w </w>` |
| lowest | 5 | `l o w e s t </w>` |
| newer | 5 | `n e w e r </w>` |
| wider | 5 | `w i d e r </w>` |
| new | 2 | `n e w </w>` |

在这个例子里，每个词末尾都加一个 `</w>`。这样就能区分独立的 `low` 和 `lowest` 开头的 `low`。加上这个词尾标记，初始词表一共有 11 项。

第一轮中，`(l, o)` 和 `(o, w)` 都出现 $10+5=15$ 次，`(w, </w>)` 出现 $10+2=12$ 次。我们约定并列时选择扫描语料最先遇到的一对，所以先合并 `(l, o)`。

合并后，`low` 变成 `lo w </w>`。这时 `o` 已经并入 `lo`，原来的 `(o, w)` 随之消失。重新计数，`(lo, w)` 出现 15 次，下一轮就把它们合成 `low`。

沿用这个并列规则，做到词表大小 18 时，完整的 7 次合并为：

```text
1. (l, o)       → lo
2. (lo, w)      → low
3. (low, </w>)  → low</w>
4. (e, r)       → er
5. (er, </w>)   → er</w>
6. (n, e)       → ne
7. (ne, w)      → new
```

每轮新增一个条目，7 轮下来，词表从 11 项长到了 18 项。再看第三轮，`low` 后面碰到词尾标记，就能合成完整的 `low</w>`。而在 `lowest` 里，紧跟着它的是 `e`，这条规则就用不上。

也可以打开 Philip Müller 与 Peter Steinbach 的 [BPE Explainer](https://philipmueller.dev/bpe-explainer/)，在训练视图里逐轮看相邻片段的频次怎么变，再切到验证视图，看同一套规则怎样处理新文本。比较两次结果时记得用相同的预切分设置，它决定了哪些片段有机会合并。

### 2.3 推理时如何分词

分词时直接查训练留下的 **merge rank（合并优先级）**。越早学会的规则，优先级越高。

1. 沿用训练时的文本处理规则。先做规范化（比如统一字符形式），再做预分词，划出允许合并的范围，最后把每段拆成字符或字节
2. 在当前可合并的相邻 pair 中，优先选择训练时排名最靠前的规则
3. 更新序列，继续执行，直到没有可用规则

对上述从字符逐步训练出来的规则，也可以按训练顺序逐条应用，得到相同结果。第 6.4 节为了直接体现优先级，显式选择当前 rank 最小的 pair。

比如规则表里 `(b, c)` 排在 `(a, b)` 前面。遇到 `a b c` 时，虽然 `a b` 在最左边，优先合并的却是 `b c`，结果是 `a bc`。

回到第 2.2 节的 7 条规则，试着切一个没见过的新词 `newest`：

```text
n e w e s t </w>
→ ne w e s t </w>
→ new e s t </w>
```

它的字符都在基础词表中，所以即使整个词没有出现过，仍然能表示出来。

[GPT-2 的 Byte-level BPE](https://github.com/openai/gpt-2/blob/master/src/encoder.py) 把基础单位换成了字节。它先用正则划分文本，再对每段的 UTF-8 字节做合并。一个字节有 8 位，$2^8=256$ 种取值全部收进词表，就能覆盖所有合法的 UTF-8 文本。

比如 `A` 只占一个字节 `41`，而 `你` 占三个字节 `E4 BD A0`（十六进制）。GPT-2 把前两个字节合成一个 token，剩下的 `A0` 单独成一个 token。要还原出这个字，得先把两个 token 的字节接起来，再一起解码。

### 2.4 BPE 的优缺点

- 训练思路直接，能把高频片段压缩成更少的 token
- 切分由语料、预处理、基础单位和合并顺序共同决定
- 训练时优先合并高频片段，有时会把一个词根从中间切开
- 没有字节覆盖或其他回退机制的字符级 BPE，仍可能遇到未知字符

---

<span id="3-wordpiece--bert-的选择"></span>

<span id="3-wordpiece词表学习与最长匹配"></span>

## 3. WordPiece：训练词表，分词时优先匹配最长片段

WordPiece 在 BERT 之前就已提出，后来被 BERT 采用。它的词表训练和推理分词采用不同的规则：原始训练方法公开的细节有限，而推理时的分词流程可以直接核对 [Google 发布的 BERT 实现](https://github.com/google-research/bert/blob/master/tokenization.py)。

### 3.1 和 BPE 的区别

BPE 的典型训练按相邻 pair 频率合并。WordPiece 的文献描述强调语言模型似然，即选择能让训练语料获得更高概率的词表；[GNMT 论文第 4.1 节](https://arxiv.org/pdf/1609.08144)给出了这种方向。

[Hugging Face 的教学实现](https://huggingface.co/learn/llm-course/en/chapter6/6)根据公开资料近似还原了训练过程。我们借用其中的打分公式，看看一对片段“碰到的次数多”和“总是一起出现”到底差在哪儿。

<span id="32-例子"></span>

<span id="32-相邻频率比值的计算示例"></span>

### 3.2 出现得多，和经常一起出现，有什么区别

先看一个简化的统计例子：

- 一对 token 相邻出现 4 次，它们各自也都只出现 4 次，每次都在一起
- 另一对相邻出现 10 次，但两个 token 各自都出现了 100 次，说明它们也经常和别的 token 搭配

用 $c(x)$ 表示当前 token $x$ 的出现次数，$c(x,y)$ 表示相邻 pair $(x,y)$ 的次数，教学评分为：

$$
\operatorname{score}(x,y)=\frac{c(x,y)}{c(x)c(y)}.
$$

前一对得到 $4/(4\times4)=0.25$，后一对是 $10/(100\times100)=0.001$。虽然后一对出现更多，前一对在这种评分下优先。

放到 BERT 的词表里，词首的 `a` 和接在别的片段后面的 `##a` 是两个不同的条目，统计时也要分开计数。

<span id="33-实际使用最长匹配不重放合并规则"></span>

### 3.3 BERT 如何用 WordPiece 词表分词

BERT 风格 WordPiece 推理依赖**最终词表**，使用 greedy longest-match-first：

1. 对预处理后的一个词，从当前位置开始，寻找词表中最长的匹配片段
2. 词首使用普通条目，后续位置使用带 `##` 的条目
3. 选中后继续处理剩余部分，不做全局最优搜索，也不回溯
4. 如果无法完整切分，原始 BERT 实现会把这个词整体变成 `[UNK]`

假设玩具词表含有 `un`、`##aff` 和 `##able`，而没有更长的可匹配条目，则 `unaffable` 可以切成：

```text
["un", "##aff", "##able"]
```

`##` 是续接标记，告诉解码器把后面的片段接在前一个片段上。假如词表里缺了 `##able`，剩下的 `able` 也找不到其他切法，BERT 就会把整个 `unaffable` 换成 `[UNK]`。

两者的推理规则不同：**BPE 看合并优先级，WordPiece 看当前位置的最长词表匹配。** 两者即使拥有相似的片段，也可能切出不同结果。

---

<span id="4-unigram--由概率说话"></span>

<span id="4-unigram用概率评价切分结果"></span>

## 4. Unigram：给每种切分计算概率

<span id="41-从候选词表开始逐步删减"></span>

<span id="41-切分路径与候选词表"></span>

### 4.1 同一段文字可以怎样切分

同一个字符串可能有多种合法切分。假设玩具词表只有 `a`、`b`、`ab`，概率分别为 $0.4$、$0.4$、$0.2$，三者相加为 1。

字符串 `ab` 就有两条路径：

- `[ab]`：路径概率为 $0.2$
- `[a, b]`：路径概率为 $0.4\times0.4=0.16$

Unigram 假设一条路径中各 token 独立出现，以 token 概率的乘积给路径评分。最优路径是 `[ab]`，但另一条路径也能拼出这段文本，训练时不应直接忽略它。

[Kudo 的 Unigram 论文第 3.2 节](https://aclanthology.org/P18-1007.pdf)从一份较大的候选词表开始，里面有训练语料中的字符和高频子串。先估计每个片段的概率，再看去掉哪些片段对语料的似然影响最小，逐轮缩减词表。

### 4.2 训练用边缘似然，确定性分词用 Viterbi

设输入文本为 $X$，所有能完整拼回 $X$ 的合法切分组成集合 $\mathcal{S}(X)$。一条切分记为 $s=(t_1,\ldots,t_k)$，其中 $k$ 是这条路径的 token 数，$p(t)$ 是词表中 token $t$ 的概率。那么：

$$
P(s)=\prod_{i=1}^{k}p(t_i),
\qquad
P(X)=\sum_{s\in\mathcal{S}(X)}P(s).
$$

训练时能看到的是原文 `ab`，至于它是一个 token 还是两个，没人告诉我们。于是先把每条路径上各个 token 的概率连乘，再把所有能拼出原文的路径加起来，得到 $0.2+0.16=0.36$。这一步把未知的切分方式求和消掉，就叫边缘化。

对包含 $N$ 条文本的训练集，记第 $n$ 条为 $X^{(n)}$，最小化的负对数边缘似然是：

$$
\mathcal{L}
=-\sum_{n=1}^{N}\log\left(
\sum_{s\in\mathcal{S}(X^{(n)})}\prod_{t\in s}p(t)
\right).
$$

先对每条文本的所有切分求和，再取自然对数。这样整批文本的似然从连乘变成了求和。前面再加个负号，就可以用最小化损失来训练。

乘积中的 $t\in s$ 按路径上的每次出现计算，重复 token 也要重复相乘。固定词表后，基本的 **soft EM** 思路是：

1. **E 步**：用 forward-backward 动态规划，对所有合法路径按后验概率加权，得到每个 token 的期望出现次数
2. **M 步**：把这些期望次数归一化，更新 token 概率；具体实现还可能加入平滑等细节
3. 迭代后评估删词造成的似然损失，保留必要的基础单位，剪去影响较小的候选，再重新估计

仍然看 `ab`。原文已经确定，接下来要算两条路径各占多大比例，也就是它们的后验概率。

整体切成 `[ab]` 的概率是 $0.2/0.36=5/9$，拆成 `[a, b]` 的概率是 $0.16/0.36=4/9$。所以 `ab` 分到 $5/9$ 次，`a` 和 `b` 同时出现在第二条路径上，各分到 $4/9$ 次。soft EM 就是这样把一次观察分摊到不同路径上的。

把这一个样本的期望次数接着用于一次 M 步：总次数为 $5/9+4/9+4/9=13/9$，因此更新后的概率是 $p(\text{ab})=5/13$、$p(\text{a})=p(\text{b})=4/13$。这演示了“先按当前概率分摊次数，再用次数更新概率”的循环；真实训练会汇总全部文本，也要处理平滑和剪枝。

如果使用时只需要一条确定性切分，则取路径概率最大的结果：

$$
s^*=\operatorname*{argmax}_{s\in\mathcal{S}(X)}\sum_{t\in s}\log p(t).
$$

**Viterbi 动态规划**会记住每个前缀的最佳切法。用更新前的概率看，走到 `a` 时，最好的分数是 0.4。接下来有两条路抵达 `ab`。从 `a` 接一个 `b` 得到 $0.4\times0.4=0.16$，从开头直接取 `ab` 得到 0.2。所以最后选 `[ab]`。对比一下训练时算出的 0.36，区别就在于这里取两条路径的最大值，训练时把它们相加。

:::note[选读：候选查找的计算量]
把词表存成一棵前缀树（trie），`a` 和 `ab` 就能共用第一个节点。设输入长 $L$，最长的 token 长 $M$。从每个起点沿树往下找，最多走 $M$ 步。假设每走一步、更新一次最佳分数都只花常数时间，找候选和解码合起来就是 $O(LM)$。
:::

### 4.3 和 BPE/WordPiece 的对比

BPE 看合并顺序，WordPiece 看当前能匹配多长，Unigram 比较整条路径的分数。有了路径概率，还可以在训练时按概率抽取切法，让模型见到同一段文字的多种表示。这种做法叫子词正则化（subword regularization）。

---

<span id="5-sentencepiece--把一切统一起来"></span>

<span id="5-sentencepiece子词训练与文本处理工具"></span>

## 5. SentencePiece：训练和使用分词器的工具包

用 [SentencePiece](https://aclanthology.org/D18-2012/) 训练分词器时，可以选 BPE，也可以选 Unigram。除了学出词表，工具包还会保存文本规范化、空白处理和编解码规则。

<span id="51-sentencepiece-的核心思想"></span>

<span id="51-原始文本训练空格表示与规范化"></span>

### 5.1 怎样处理原始文本、空格和字符形式

第 2 节训练 BPE 时，我们先按空格把句子切成了词。SentencePiece 可以直接从整句开始训练，把空格也当成文本的一部分。比如处理 `I love NLP` 时，默认会先补一个句首空格，再用 `▁`（U+2581）标出空格的位置，得到 `▁I▁love▁NLP`。如果词表刚好有对应的片段，就能切成 `['▁I', '▁love', '▁NLP']`。

SentencePiece 虽然不依赖外部分词器，仍会按配置处理文本：

- 训练配置可以限制是否跨空格、Unicode script 或数字边界形成片段
- 默认采用基于 NFKC 的 Unicode 规范化规则。例如全角的 `Ａ` 会变成半角的 `A`，连续的空格也可能被合并。这时 `decode(encode(text))` 还原的是整理过的文本。如果要保留原文的拼写和排版，就要先检查规范化、空白处理和未知字符回退的配置

这些行为都可在 [SentencePiece 的训练选项](https://github.com/google/sentencepiece/blob/master/doc/options.md)中核对。

<span id="52-sentencepiece-bpe-与-byte-level-bpe-不能混为一谈"></span>

### 5.2 字符子词、字节回退与 Byte-level BPE

LLaMA 1/2 使用 SentencePiece BPE，并对未知字符使用 byte fallback；这种“字符子词 + 字节回退”与 GPT-2“从全部字节开始做 BPE”的设计不同。LLaMA 原始论文明确说明了 [SentencePiece 和 UTF-8 字节回退](https://arxiv.org/pdf/2302.13971)。Llama 3 则使用基于 tiktoken 的 BPE，见 [Meta 官方实现](https://github.com/meta-llama/llama3/blob/main/llama/tokenizer.py)。T5 是 Unigram 的常见应用，见 [T5 Tokenizer 文档](https://huggingface.co/docs/transformers/model_doc/t5#transformers.T5Tokenizer)。

`character_coverage=1.0` 管的是训练语料中出现过的字符。以后遇到新字符时能否拆成字节，要看另一项配置 `byte_fallback`。

---

<span id="6-代码-手把手看-tokenizer-怎么工作"></span>

## 6. Tokenizer 的训练与使用示例

第 6.1 节只用到 `tokenizers`，第 6.2、6.3 节还需要 `transformers`。下面的结果用 `transformers==4.57.6`、`tokenizers==0.22.2` 复现。第 6.4 节的手写 BPE 只用 Python 标准库。

### 6.1 用 Hugging Face `tokenizers` 训练一个 BPE

用三句话训练一个小词表。要让 BPE 从字节开始合并，除了指定算法，还要配置基础字节表、预分词器和解码器。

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

这三句话里一次也没出现过 `🙂`。最后两个断言能通过，是因为它的每个 UTF-8 字节都在基础词表里。代码里要求相邻片段至少出现两次才合并，所以虽然目标是 300 项，实际只学到了 270 项。`<s>` 和 `</s>` 已经进了词表，如果想让它们自动出现在句首和句尾，还要加后处理规则。

用 `tokenizer.get_vocab_size()` 可以查看实际的词表大小。打印出来的符号是字节映射。例如 `Ġlove` 开头的 `Ġ` 对应一个空格。完整的训练接口见 [Tokenizers 官方 Quicktour](https://huggingface.co/docs/tokenizers/python/latest/quicktour.html)。

<span id="62-查看一个真实-checkpoint-的-tokenizer"></span>

### 6.2 查看 GPT-2 的切分结果与 Token ID

这里只加载 GPT-2 的分词器，首次运行需要能访问模型仓库。代码把 `REVISION` 固定到[这次提交](https://huggingface.co/openai-community/gpt2/tree/607a30d783dfa663caf39e06633721c8d4cfcd7e)，方便复现切分结果。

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

英文这句切成 6 个 token，其中 `Tokenization` 分成 `Token` 和 `ization`，ID 分别是 30642 和 1634。中文这句只有 8 个汉字，却切出了 19 个 token。两句打开 `add_special_tokens` 后长度都没变。换成默认会加 BOS（序列起始标记）的分词器，第二个计数就会多 1。

<span id="63-token-长度分布测量什么就解释什么"></span>

### 6.3 统计文本的 Token 数量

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

运行后，三句话依次占 9、32、29 个 token。中文这句有 16 个 Unicode 码点，所以输出是 $16/32=0.50$。这是 Python 的 `len(text)` 统计的长度。一个汉字被拆成好几个 token 时，平均每个 token 对应的码点数就可能小于 1。

想知道中文和英文表达同一个意思要花多少 token，可以找一批中英对照文本，用同一版分词器、同样的规范化和特殊标记设置分别计数。要估算上下文窗口能装多少内容，直接拿自己的文章、对话或代码来测会更有用。

### 6.4 自己实现一个简化版 BPE

下面用 Python 标准库实现按词训练的字符级 BPE。合并操作始终以完整的相邻 token 为单位；分词时则按训练得到的优先级应用规则。

如果把 token 序列拼成字符串，再对它做普通的子串替换，`('b', 'c')` 这样的规则可能误改 `('ab', 'c')` 中的后半段。列表或 tuple 能保留边界，避免这个问题。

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

这段实现按重复词频加权，并在推理时复用自己训练出来的规则。相邻重复模式也采用非重叠合并，例如把 `a a a` 中的 `(a, a)` 合并为 `aa a`。

这段代码专门用来观察合并过程。`split()` 会丢掉原来的空白格式，遇到词表外的字符，`apply_bpe` 会直接报错。完整的分词器还要处理规范化、字节回退和 ID 分配。训练时如果所有词都已经各自合成一块，循环就会提前结束。

假设有 $R$ 条规则，单个词起初有 $T$ 个基本单位。建优先级表需要 $O(R)$ 时间。每轮都要扫描相邻片段，每成功合并一轮至少少一个 token，所以最多检查 $O(T^2)$ 对片段。这里按每次检查花常数时间估算，实际还要算字符串哈希和拼接的开销。

---

<span id="7-tokenizer-选型指南"></span>

## 7. 怎样选择 Tokenizer 和词表大小

<span id="71-比较词表大小先统一口径"></span>

<span id="71-常见模型的词表大小与统计口径"></span>

### 7.1 常见模型有多少词条，这个数字包含什么

不同文章里的“词表大小”可能指基础子词数、包含特殊 token 的总条目数，或模型 Embedding 的行数。它们不总是相等。

| 具体模型或配置 | Tokenizer | 词表大小及包含的条目 |
|---|---|---|
| `openai-community/gpt2` | Byte-level BPE | 模型 `vocab_size` 为 50,257，包含特殊 token |
| `google-bert/bert-base-uncased` | WordPiece | 这个版本的 `vocab_size` 为 30,522 |
| LLaMA 1/2 | SentencePiece BPE + byte fallback | 模型词表大小为 32,000 |
| 初代 Llama 3 | 基于 tiktoken 的 Byte-level BPE | 128,000 个基础/可合并条目，加 256 个特殊 token 槽位，共 128,256 |
| `google-t5/t5-small` | Unigram | 模型有 32,128 行，分词器在 SentencePiece 词表之外还设置了 100 个占位标记（sentinel） |

数字分别可核对 [GPT-2 配置](https://huggingface.co/openai-community/gpt2/blob/main/config.json)、[BERT 配置](https://huggingface.co/google-bert/bert-base-uncased/blob/main/config.json)、[LLaMA 配置文档](https://huggingface.co/docs/transformers/model_doc/llama#transformers.LlamaConfig)、[Llama 3 的特殊 token 定义](https://github.com/meta-llama/llama3/blob/main/llama/tokenizer.py)及 [BOS 起始 ID 测试](https://github.com/meta-llama/llama3/blob/main/llama/test_tokenizer.py)、[T5 配置](https://huggingface.co/google-t5/t5-small/blob/main/config.json)和 [T5 的 sentinel 配置](https://huggingface.co/google-t5/t5-small/blob/main/tokenizer_config.json)。

比较中文处理效果时，需要分别检查能否编码、切分后有多少 token，以及模型实际的中文能力。覆盖全部字节可以解决编码问题；切分效率和语言能力还取决于词表、训练语料与模型训练。

<span id="72-怎么选"></span>

### 7.2 根据模型和语料选择 Tokenizer

- **使用或微调已有模型**，沿用模型配套的分词器、特殊标记和 chat template。后者负责把角色和消息排成模型训练时见过的格式。换一张词表，同一个 ID 可能就查到了别的词的向量
- **从头训练模型**，拿目标语言、专业文本和代码分别试切。除了平均长度，也看看最长的样本占多少 token、未知字符多不多、解码后能否还原原文
- **做多语言模型**，分语言统计。总平均数很好看时，样本较少的语言仍可能被切得很碎
- **关心速度**，把切分后的长度、参数量和实际吞吐放在一起看。大词表能缩短一些序列，也会加重输出层的计算负担

<span id="73-一个重要的权衡"></span>

### 7.3 词表大小对参数量和计算量的影响

把三个常用片段合成一个 token，每遇到一次就能省下两个位置，但词表里也得多加一行。下面分别算这两笔账。用 $O(\cdot)$ 表示计算量时，只看规模增大时的主要增长项，省略常数。

令 $V$ 为模型词表行数，$d$ 为隐藏维度，$L$ 为序列长度，$N_{\mathrm{layer}}$ 为层数。输入 Embedding 的参数量是：

$$
P_{\mathrm{embed}}=Vd.
$$

输入时，每个 token 按 ID 读一行，$L$ 个位置共读出 $Ld$ 个数。输出时，模型要给整个词表打分。如果输出层用独立的权重矩阵，还要再加 $Vd$ 个参数。即使输入输出共享权重，打分这一步的计算仍然要做。

对稠密 Transformer、全注意力、单条长度 $L$ 的序列，在所有位置都计算词表 logits 的训练前向中，忽略常数、偏置和逐元素操作，主要矩阵运算量可写成下面的量级。这是按矩阵尺寸逐项计算的估计，attention 和 FFN 的结构可对照 [Transformer 原始论文第 3 节](https://arxiv.org/pdf/1706.03762)：

$$
O\!\left(N_{\mathrm{layer}}(Ld^2+L^2d)+LdV\right).
$$

- $Ld^2$：各层线性投影和 FFN，假设 FFN 中间维度与 $d$ 成比例
- $L^2d$：全注意力中的 token 间交互
- $LdV$：在所有位置生成完整词表 logits 的输出投影

逐个生成 token 时，KV Cache 已经存下了之前各位置的 key 和 value。若当前能看到 $S$ 个位置，只需拿新位置的 query 和这 $S$ 个位置做注意力计算。每步的主要运算量就变成了 $O(N_{\mathrm{layer}}(d^2+Sd)+dV)$。

例如固定 $d=4096$，单张 Embedding 表从 32,000 行增加到 128,000 行，参数量就从 131,072,000 增到 524,288,000。用 BF16 存，这张表从 250 MiB 增到 1,000 MiB。每步给词表打分的计算量也变成原来的 4 倍。多花的这部分开销，能否靠更短的序列省回来，就要看实际语料和硬件了。

---

<span id="8-总结"></span>

<span id="8-各种分词方法的训练与使用规则"></span>

## 8. 小结：训练词表和使用词表是两件事

| 方法或工具 | 训练时关注什么 | 使用时怎样分词 |
|---|---|---|
| Character-level | 选择字符集合 | 按规定的字符单位切分 |
| Word-level | 选择词和预分词规则 | 查词表，处理未知词 |
| BPE | 逐步合并高频相邻 pair | 按 merge rank 合并 |
| WordPiece | 选择能提高语料似然的片段 | BERT 从当前位置选最长匹配 |
| Unigram | 概率估计与词表剪枝，目标涉及所有切分的边缘似然 | Viterbi 选最优路径，或按概率采样 |
| SentencePiece | 集成规范化和子词模型的工具包 | 取决于选用的 BPE / Unigram 与配置 |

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
