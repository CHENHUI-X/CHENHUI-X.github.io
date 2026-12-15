---
title: 如何用困惑度（Perplexity）评估语言模型？
published: 2024-04-10
description: 从自回归语言模型的条件概率推导困惑度，结合具体算例解释交叉熵、有效标签计数、语料库加权和滑动窗口评测。
category: Deep Learning
tags:
- nlp
- perplexity
- deep learning
draft: false
---

<span id="0-前言"></span>

<span id="0-困惑度衡量什么"></span>

<span id="0-困惑度看的是模型给真实文本多大概率"></span>

## 0. 困惑度衡量的是语言模型对原文的预测能力

假设原文是 `a red fox .`。读到 `a` 时，两个模型都认为下一个词最可能是 `fox`，实际出现的却是 `red`。按准确率计算，两个模型都预测错了。但模型 A 为 `red` 分配了 27% 的概率，模型 B 只分配了 1%。

**困惑度（Perplexity，简称 PPL）衡量模型根据前文预测原文的难度。** 在相同的评测条件下，模型为原文分配的概率越高，困惑度越低。在这个例子中，两个模型对 `a`、`fox` 和句号给出的概率分别相同。仅 `red` 一处的差异，就让模型 A 和 B 在整句话上的困惑度相差一倍多，分别为 2.15 和 4.90。

下面以自回归语言模型为例，看看这两个数是怎么算出来的。BERT 这类模型预测的是被遮盖的词，需要采用不同的评测方法。

<span id="1-举个例子"></span>

<span id="1-计算一段文本的条件概率"></span>

## 1. 从单个 token 的条件概率推导文本的联合概率

语言模型每次预测的单位称为 token，可以是字、词或词的一部分。为了便于手算，假设词表只有 `a`、`the`、`red`、`fox`、`dog` 和 `.` 这 6 个 token。每次预测时，模型都会根据前文为这 6 个候选分配概率，概率之和为 1。

这里沿用参考资料 [3] 中的算例，并增加模型 B 作为对照。表中只记录每个模型为原文中实际出现的 token 分配的概率。

| 已知的前文 | 目标 token | 模型 A | 模型 B |
| --- | --- | ---: | ---: |
| 固定起始上下文 | `a` | 0.40 | 0.40 |
| `a` | `red` | **0.27** | **0.01** |
| `a red` | `fox` | 0.55 | 0.55 |
| `a red fox` | `.` | 0.79 | 0.79 |

注意第二行和第三行的衔接。虽然两个模型在第二步都预测错了，第三步仍然使用原文 `a red` 作为上下文。这样，两者预测 `fox` 时依据的是同一段前文。

下图用粉红色标出已知的前文，青绿色标出预测目标。每当预测位置向右移动，原文中刚刚参与评分的 token 就成为下一步的已知条件。

![预测下一个 token 时，粉红色部分是已知的前文，青绿色部分是模型需要预测的目标。](/images/llm-series/sourced/huggingface-ppl-full.gif)

记文本为 $W=(w_1,\ldots,w_n)$，$w_{<t}$ 表示第 $t$ 个 token 之前的原文。表中的每个数都是一个条件概率，例如模型 A 的 $q_A(\text{red}\mid\text{a})=0.27$。第一个 token 使用固定的起始上下文，记号中省略这个条件。

根据概率的链式法则，文本的联合概率等于表中同一列的所有条件概率之积：

$$
q(W)=\prod_{t=1}^{n}q(w_t\mid w_{<t}).
$$

代入两列数据，可得

$$
\begin{aligned}
q_A(W)&=0.40\times0.27\times0.55\times0.79\\
&=0.046926,\\
q_B(W)&=0.40\times0.01\times0.55\times0.79\\
&=0.001738.
\end{aligned}
$$

<span id="11-这是不是整句话生成完毕的概率"></span>

<span id="11-结束符如何影响序列概率"></span>

<span id="11-句号不等于停止生成还要看结束符"></span>

<span id="11-生成句号后模型会停下来吗"></span>

### 1.1 结束标记对序列概率的影响

这两个数值描述的是模型生成的前四个 token 恰好为 `a red fox .` 的概率。句号后面可以继续生成下一句，也可以结束生成。在词表包含结束标记 EOS 的模型中，若要求模型恰好在句号后结束，还需要乘以下一步预测 EOS 的概率：

$$
q(W,\mathrm{EOS})=q(W)\,q(\mathrm{EOS}\mid W).
$$

本文的小词表不含 EOS，因此示例只对这四个 token 评分。实际评测若将 EOS 作为目标，就要同时计入它的预测损失和目标数，分母也从 $n$ 增至 $n+1$。因长度限制被截断的文本则无须额外计入 EOS。[1]

<span id="12-为什么要按-token-数取平均"></span>

### 1.2 用几何平均消除连乘项数的影响

如果模型每一步都为目标分配 $1/2$ 的概率，连续预测 4 个 token 的联合概率为 $1/16$，预测 8 个 token 就降为 $1/256$。两段文本的联合概率相差 16 倍，模型在单个位置上的表现却完全相同。

要消除这种由长度带来的差异，可以对 $n$ 个条件概率求几何平均，也就是对联合概率开 $n$ 次方：

$$
\bar q(W)=q(W)^{1/n}.
$$

这样，上面两段文本的几何平均都等于 $1/2$。**困惑度就定义为这个几何平均值的倒数。** 回到开头的例子，两个模型预测的都是 4 个 token，因此将各自的联合概率开四次方，再取倒数即可。

| 模型 | 联合概率 | 几何平均 | 困惑度 |
| --- | ---: | ---: | ---: |
| A | 0.046926 | 0.465429 | 2.15 |
| B | 0.001738 | 0.204180 | 4.90 |

取倒数的好处是可以用等概率候选的数量来理解这个指标。如果模型在每个位置都给 6 个候选分配相同的概率，那么

$$
\operatorname{PPL}(W)=\left((1/6)^4\right)^{-1/4}=6.
$$

同理，面对 2 个或 3 个等概率候选时，困惑度分别为 2 和 3。模型 A 的困惑度为 2.15，说明它的平均预测难度介于这两种情况之间。

<span id="2-如何计算困惑度"></span>

## 2. 利用平均负对数损失计算困惑度

长文本包含成百上千个 token，直接连乘概率容易造成浮点数下溢。实际评测通常先对每个条件概率取自然对数，再将结果相加。这样既能避免大量小数相乘，也便于跨批次汇总。

以模型 A 为例，目标 `red` 的预测概率最低，对应的负对数损失 $-\ln 0.27\approx1.309$ 就是四个位置中最大的。将全部四个位置的损失相加再求平均，得到

$$
\begin{aligned}
&-\frac{\ln 0.40+\ln 0.27+\ln 0.55+\ln 0.79}{4}\\
&\quad=-\frac{\ln 0.046926}{4}\approx0.765.
\end{aligned}
$$

对这个平均损失取指数，得到的 $e^{0.765}\approx2.15$ 正好与表中的困惑度一致。

两种算法结果相同的原因，可以从定义中看出来。对 $\operatorname{PPL}(W)=q(W)^{-1/n}$ 两边取对数，代入链式法则可得

$$
\begin{aligned}
\ln\operatorname{PPL}(W)
&=-\frac1n\ln q(W)\\
&=\frac1n\sum_{t=1}^{n}\big[-\ln q(w_t\mid w_{<t})\big].
\end{aligned}
$$

右侧就是平均负对数损失，所以**先对损失求平均，最后取一次指数**。若模型始终为目标分配概率 1，平均损失为 0，困惑度达到最小值 1。若某个目标的概率为 0，负对数损失和困惑度都会变为正无穷。

<span id="21-只统计真正参与评分的目标"></span>

<span id="21-有效目标的选择与计数"></span>

<span id="21-哪些-token-计分分母就数哪些-token"></span>

### 2.1 标签移位与有效目标的计数

前面的例子对整段文本评分。在对话评测中，通常只评估回答部分，用户提问仍然要作为上下文输入模型。**哪些 token 参与计算，由移位后的有效标签决定。**

假设 `a red` 是给定的前文，我们只评估模型续写 `fox .` 的表现。用 `BOS` 表示起始上下文，输入序列就写成 `BOS a red fox .`。以下按模型内部完成标签移位、用 `-100` 忽略标签的方式演示。只提供上下文的 token 和用于补齐长度的 padding 都应在标签中标为 `-100`。[2]

| 位置 | 1 | 2 | 3 | 4 | 5 |
| --- | --- | --- | --- | --- | --- |
| 模型输入 | `BOS` | `a` | `red` | `fox` | `.` |
| 原始标签 | `-100` | `-100` | `-100` | `fox` | `.` |
| 移位后标签 | `-100` | `-100` | `fox` | `.` | — |

每个位置的输出预测下一个 token，因此第 3 个位置的输出用来预测 `fox`，第 4 个位置的输出用来预测句号。对模型 A 来说，这两项的概率分别为 0.55 和 0.79，困惑度为 $(0.55\times0.79)^{-1/2}\approx1.517$。

将参与评分的目标位置记为集合 $S$，有效目标数为 $N=|S|>0$，第 $t$ 个目标实际使用的上下文为 $c_t$，就可以把公式推广到只评估部分 token 的情况：

$$
\operatorname{PPL}
=\exp\left(-\frac1N\sum_{t\in S}\ln q(w_t\mid c_t)\right).
$$

在 PyTorch 中，`(labels[..., 1:] != -100).sum()` 会跳过没有对应预测的第一个标签，再统计其余标签中有效的个数。上表的结果是 2。若某批次的有效目标数为 0，汇总时应跳过该批次。若整份语料都没有有效目标，则困惑度无定义。

<span id="22-整个语料库如何汇总"></span>

<span id="22-语料库困惑度的加权计算"></span>

<span id="22-怎样计算整份语料的困惑度"></span>

### 2.2 从单段文本的损失汇总语料库困惑度

处理多段文本时，仍要让每个有效 token 在平均损失中占相同的权重。假设第一段只有 1 个有效目标，困惑度为 2，第二段有 3 个有效目标，困惑度为 8。根据第 2 节的推导，对每段的困惑度取自然对数就能得到该段的平均损失。

| 文本 | 有效目标数 | 平均损失 | 总损失 |
| --- | ---: | ---: | ---: |
| 第一段 | 1 | $\ln 2$ | $\ln 2$ |
| 第二段 | 3 | $\ln 8$ | $3\ln 8$ |

因此，整份语料的困惑度为

$$
\exp\left(\frac{\ln 2+3\ln 8}{4}\right)
=2^{1/4}8^{3/4}\approx5.657.
$$

直接平均两段的困惑度会得到 $(2+8)/2=5$。即使改为先对两段的平均损失求算术平均，再取指数，也只会得到 $\exp[(\ln2+\ln8)/2]=4$。此时第一段中唯一的 token 占总权重的一半，第二段中每个 token 却只占六分之一，前者的权重是后者的 3 倍。

实际评测时，每批只需记录两个数，即有效目标数 $N_j$ 和总损失 $L_j$。若模型返回的是平均损失，就先乘以 $N_j$ 还原总损失。累加所有批次的结果后，再统一计算：

$$
\begin{aligned}
\operatorname{PPL}_{\mathrm{corpus}}
&=\exp\left(\frac{\sum_jL_j}{\sum_jN_j}\right)\\
&=\prod_j\operatorname{PPL}_j^{N_j/\sum_kN_k}.
\end{aligned}
$$

<span id="3-和交叉熵的关系"></span>

## 3. 困惑度与交叉熵的关系

许多语言模型在评测时直接返回交叉熵损失。以预测 `red` 为例，按第 1 节的词表顺序，目标标签可以写成 $y_t=(0,0,1,0,0,0)$。计算交叉熵时，只有第三个候选的权重为 1，其余都为 0，所以模型 A 在这个位置上的损失就是 $-\ln0.27$。

一般地，记词表大小为 $V$，模型在第 $t$ 个位置预测的概率分布为 $q_t$，原文中目标 token 的编号为 $w_t$。将上述标签写成向量 $y_t$，单个位置的交叉熵便是

$$
H(y_t,q_t)
=-\sum_{i=1}^{V}y_{t,i}\ln q_{t,i}
=-\ln q_t(w_t).
$$

上式对 $V$ 个候选求和，得到一个目标的负对数损失。接下来只需对 $N$ 个有效目标取平均，再按第 2 节的方法取指数：

$$
\operatorname{PPL}
=\exp\left(\frac1N\sum_{t\in S}H(y_t,q_t)\right).
$$

因此，**当评测损失是按有效目标取平均的交叉熵时，可以直接对它取指数得到 PPL。** 若交叉熵使用自然对数，取 $\exp$。若使用 $\log_2$，则取 $2$ 的幂。[1]

例如，[SFT 文章](/posts/2026-06-16-llm-mem-opt-5-sft/#13-shiftpadding-mask-和-response-mask-各管什么)中的两个回答 token 和结束标记 EOS 的预测概率依次为 0.5、0.25 和 0.5。只统计两个回答 token 时，平均交叉熵约为 1.040，PPL 约为 2.828。把 EOS 也作为目标后，平均交叉熵降至约 0.924，PPL 约为 2.520。模型的预测结果完全相同，差异来自计分范围。

评估泛化能力时，应在独立测试集上计算这两个指标。关于交叉熵为何适合作为训练目标，可以参考 [KL 散度的推导](/posts/2024-04-19-kullback-leibler-divergence/#31-固定真实分布时交叉熵与-kl-的优化关系)。

<span id="31-ppl-更低准确率就一定更高吗"></span>

### 3.1 困惑度与预测准确率为何会给出不同的模型排序

开头的例子说明，两次同样错误的预测可以对应不同的损失。进一步地，即使一个模型预测正确的次数更多，它的困惑度也可能更高。

假设现在只预测两个位置，每个位置只有两个候选。只要模型为目标分配的概率超过 0.5，这次预测就算正确。下表列出了两种模型在这两个位置上为目标分配的概率。

| 模型 | 位置 1 | 位置 2 | 准确率 | 困惑度 |
| --- | ---: | ---: | ---: | ---: |
| A | 0.99 | 0.49 | 50% | 1.436 |
| B | 0.60 | 0.60 | 100% | 1.667 |

模型 A 在第二个位置给另一个候选分配了 0.51 的概率，因此只预测对了一次。但两个目标的概率乘积为 $0.99\times0.49=0.4851$，高于模型 B 的 $0.60\times0.60=0.36$。在目标数相同的情况下，联合概率越高，困惑度越低。准确率与困惑度的排序因此发生了反转。

<span id="4-比较模型前要固定什么"></span>

<span id="4-比较模型时需要统一的评测条件"></span>

<span id="4-比较模型前先统一文本分词和计分规则"></span>

## 4. 比较语言模型困惑度时需要统一的评测条件

第 2.1 节只评估最后两个 token，模型 A 的困惑度就从整句的 2.15 降至 1.517。为了区分模型能力的差异和评测方法的影响，比较两个模型时需要统一以下条件。[2]

1. **测试语料与预处理。** 两个模型使用同一份原文，采用相同的清洗方法、文档拼接方式和边界处理规则。
2. **分词方式。** 比较 token 级困惑度时应使用相同的分词器。同一个词如果被拆分成不同数量的 token，预测目标和分母都会随之改变。
3. **评分范围。** 两个模型对 EOS、提问部分和 padding 位置采用相同的计分规则。
4. **上下文范围。** 窗口长度、滑动步长以及文档之间是否重置上下文，都会影响模型预测每个 token 时能利用的信息。

以最后一项为例，当文本长度超过模型的上下文窗口时，可以将文本切分为互不重叠的片段，也可以采用滑动窗口保留部分前文。下面两张动画展示了两种方案在预测 `in` 时的区别。

![按固定长度分块评测时，每到一个新分块，模型就失去了前一块提供的上下文。](/images/llm-series/sourced/huggingface-ppl-chunked.gif)

![窗口向右滑动时，模型仍能利用粉红色区域中的前文预测青绿色区域内的 token。](/images/llm-series/sourced/huggingface-ppl-sliding.gif)

- **非重叠分块（上图）**。`in` 位于新片段的起始位置。由于前一个片段已经被截断，模型无法利用其中的内容预测 `in`。
- **滑动窗口（下图）**。新窗口保留了上一个窗口中的 `Face is a startup based`（粉红色部分），模型可以根据这段前文预测 `in`。

滑动窗口会让一部分 token 多次出现在输入中。它们第一次出现时可以作为预测目标，后续出现时只提供上下文。实现时应保留输入，像第 2.1 节那样将重复目标的标签设为 `-100`，使每个目标只参与一次损失计算。报告困惑度时，应同时注明窗口长度和滑动步长。

如果两个模型使用不同的分词器，可以在统一文本编码、预处理和文档边界的前提下，将各自的总负对数损失除以原文的字节数或字符数。这样，两个模型比较的就是同一份文本上每字节或每字符的平均损失。

<span id="reference"></span>

## 参考资料

[1] [Jurafsky 与 Martin：Speech and Language Processing，N-gram Language Models](https://web.stanford.edu/~jurafsky/slp3/3.pdf)

[2] [Hugging Face：Perplexity of fixed-length models](https://huggingface.co/docs/transformers/perplexity)

[3] [Two minutes NLP — Perplexity explained with simple probabilities（原示例来源）](https://medium.com/nlplanet/two-minutes-nlp-perplexity-explained-with-simple-probabilities-6cdc46884584)

<details class="image-credits" data-pagefind-ignore>
<summary>配图来源与许可</summary>

1. Hugging Face，[Perplexity of fixed-length models](https://huggingface.co/docs/transformers/perplexity#calculating-ppl-with-fixed-length-models)，[图像仓库许可 CC BY-NC-SA 4.0](https://huggingface.co/datasets/huggingface/documentation-images/blob/main/README.md)。[查看原尺寸动画](/images/llm-series/sourced/huggingface-ppl-full.gif)。
2. [Hugging Face，Perplexity of fixed-length models](https://huggingface.co/docs/transformers/perplexity)（[分块原图](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/ppl_chunked.gif)、[滑窗原图](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/ppl_sliding.gif)，[CC BY-NC-SA 4.0](https://huggingface.co/datasets/huggingface/documentation-images/blob/main/README.md)）。

</details>
