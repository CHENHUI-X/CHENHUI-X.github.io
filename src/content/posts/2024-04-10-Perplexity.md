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

假设原文是 `a red fox`。给定前文 `a`，两个语言模型都认为下一个词最可能是 `fox`。如果用预测准确率评价，这两次预测都算错。但对于原文中实际出现的 `red`，第一个模型给出的概率是 27%，第二个模型只给出了 1%。这部分差异在准确率里体现不出来。

语言模型每次预测的单位称为 token，可以是一个字、一个词，也可以是词的一部分。对于词表中的每个候选 token，模型都会根据前文给出一个条件概率，所有候选的概率之和为 1。

**困惑度（Perplexity，简称 PPL）取决于模型为原文中实际出现的 token 分配了多少概率。** 对这些条件概率求几何平均，再取倒数，就得到了整段文本的困惑度。在同一段文本上，模型为目标 token 分配的概率越高，困惑度就越低。

本文讨论自回归语言模型的评测。每次预测时，模型使用的上下文都来自原文。即使两个模型都没能预测出 `red`，评测下一步时，我们仍然以 `a red` 为输入，计算各自预测 `fox` 的概率。BERT 这类模型根据上下文预测被遮盖的词，评测方法有所不同。

<span id="1-举个例子"></span>

<span id="1-计算一段文本的条件概率"></span>

## 1. 从单个 token 的条件概率推导文本的联合概率

为了便于手算，假设词表中只有 `a`、`the`、`red`、`fox`、`dog` 和 `.` 这 6 个 token。待评测的文本是 `a red fox .`，三个单词和一个句号分别对应一个 token。

记文本为 $W=(w_1,\ldots,w_n)$：$n$ 是 token 总数，$w_t$ 是第 $t$ 个 token，$q$ 表示被评测模型给出的概率。竖线 $\mid$ 读作“在已知……的条件下”，例如 $q(\text{red}\mid\text{a})$ 就是已知前文 `a` 时，接着出现 `red` 的概率。

根据概率的链式法则，整段文本的联合概率等于各个 token 在给定前文时的条件概率之积。用 $\prod$ 表示连乘，可以写成

$$
q(W)=\prod_{t=1}^{n}q(w_t\mid w_{<t}).
$$

其中 $w_{<t}$ 表示第 $t$ 个 token 之前的真实文本。第一个 token 的概率可理解为在固定起始上下文下的概率，后文省略这个条件。

以开头的第一个模型为例，假设它对这段文本中四个目标 token 给出的条件概率如下表所示。

| 已知的前文 | 目标 token | 模型给出的条件概率 |
| --- | --- | --- |
| 固定起始上下文 | `a` | 0.40 |
| `a` | `red` | 0.27 |
| `a red` | `fox` | 0.55 |
| `a red fox` | `.` | 0.79 |

第二行对应开头的例子。尽管模型对 `fox` 给出的概率最高，原文在这个位置出现的是 `red`，因此参与计算的是 0.27。

下图用青绿色标出当前的预测目标，用粉红色标出模型已知的前文。随着预测位置向右移动，当前的目标 token 会成为下一次预测的上下文。

![预测下一个 token 时，粉红色部分是已知的前文，青绿色部分是模型需要预测的目标。](/images/llm-series/sourced/huggingface-ppl-full.gif)

将表中四个条件概率代入链式法则，得到模型对整段文本的联合概率：

$$
\begin{aligned}
q(W)
&=q(\text{a})\,q(\text{red}\mid\text{a})\,q(\text{fox}\mid\text{a red})\,q(\text{.}\mid\text{a red fox})\\
&=0.4\times0.27\times0.55\times0.79\\
&=0.046926.
\end{aligned}
$$

<span id="11-这是不是整句话生成完毕的概率"></span>

<span id="11-结束符如何影响序列概率"></span>

<span id="11-句号不等于停止生成还要看结束符"></span>

<span id="11-生成句号后模型会停下来吗"></span>

### 1.1 结束标记对序列概率的影响

上式中的 0.046926 表示模型生成的前四个 token 恰好是 `a red fox .` 的概率。由于句号之后还可以继续生成文本，这个概率也包含了模型继续生成下一句的情况。

如果词表中包含结束标记 EOS，要计算模型恰好在句号后结束生成的概率，还需要乘以给定这段文本时模型预测 EOS 的条件概率：

$$
q(W,\mathrm{EOS})=q(W)\,q(\mathrm{EOS}\mid W).
$$

前面的六个候选中没有 EOS。对于包含 EOS 的模型，公式中的两项都应使用该模型的概率分布来计算。若评测范围包含 EOS，累计损失时就要加上这一项，参与评分的目标数也从 $n$ 增加至 $n+1$。若文本仅因达到长度上限而被截断，则无需额外计入 EOS。[1]

<span id="12-为什么要按-token-数取平均"></span>

### 1.2 用几何平均消除连乘项数的影响

每增加一个 token，联合概率就要再乘一个不大于 1 的条件概率。因此，即使模型在各个位置的预测表现相同，长文本的联合概率通常也更低。为了比较模型在单个 token 上的平均表现，我们对这些条件概率取几何平均：

$$
\bar q(W)=q(W)^{1/n}.
$$

在这个例子中，四个 token 的条件概率的几何平均为

$$
\bar q(W)=0.046926^{1/4}\approx0.465429.
$$

按 token 数取平均消除了连乘项数不同带来的影响。不同文本本身的预测难度仍有差异，因此比较语言模型时还需要使用同一份测试集。

<span id="2-如何计算困惑度"></span>

## 2. 利用平均负对数损失计算困惑度

困惑度是上式中几何平均值的倒数。直接按定义计算时，长文本中大量小于 1 的概率相乘，结果可能小到超出浮点数的表示范围。实际评测中通常先取对数，将概率的连乘转化为对数之和，这样既能避免连乘下溢，也便于分批累计损失。

以自然对数 $\ln$ 为例，模型给目标 token 分配的概率为 $1/2$ 时，负对数损失为 $-\ln(1/2)=\ln2\approx0.693$。当概率降为 $1/4$ 时，损失增加至 $\ln4\approx1.386$。将所有目标的负对数损失相加并除以目标数，再用指数函数 $\exp(x)=e^x$ 还原，就得到困惑度：

$$
\begin{aligned}
\operatorname{PPL}(W)
&=q(W)^{-1/n}\\
&=\exp\left(-\frac1n\sum_{t=1}^{n}\ln q(w_t\mid w_{<t})\right).
\end{aligned}
$$

从第一行到第二行用到了对数的乘法性质。对第 1 节的联合概率取对数，得到 $\ln q(W)=\sum_t\ln q(w_t\mid w_{<t})$，再将对数之和除以 $n$ 并取负号，就得到了第二行中的平均负对数损失。

代入前面四个 token 的联合概率，得到 $\operatorname{PPL}(W)=0.046926^{-1/4}\approx2.148556$。

作为参照，如果模型在每个位置都对 6 个 token 均匀分配概率，那么：

$$
\operatorname{PPL}(W)=\left((1/6)^4\right)^{-1/4}=6.
$$

因此，可以用等概率候选的数量来理解困惑度。在 `a red fox .` 这个例子中，困惑度约为 2.15，它对应的平均负对数损失介于 $\ln 2$ 和 $\ln 3$ 之间，分别对应模型为 2 个和 3 个候选均匀分配概率时的损失。

当模型为每个目标 token 分配的概率都是 1 时，困惑度达到最小值 1。词表大小则只决定均匀分布下的基准值。即使词表中只有 6 项，若每个目标的概率都是 $0.01$，困惑度也会达到 100。若任一目标的概率为 0，困惑度为 $+\infty$。

<span id="21-只统计真正参与评分的目标"></span>

<span id="21-有效目标的选择与计数"></span>

<span id="21-哪些-token-计分分母就数哪些-token"></span>

### 2.1 标签移位与有效目标的计数

在对话评测中，我们通常希望衡量模型根据用户提问生成回答的能力。提问和回答都需要输入模型，但计算平均损失时可以只统计回答中的 token。这就需要区分输入序列的长度和实际参与评分的目标数。

仍以前面的文本为例，假设起始标记为 `BOS`。输入 `BOS a red fox` 时，模型在四个位置的输出依次用于预测 `a red fox .`。其中，`a` 所在位置的输出对应目标 `red`。如果只评估 `fox` 和 `.`，有效目标数为 2，困惑度为 $(0.55\times0.79)^{-1/2}\approx1.517$。

记预测结果与标签对齐后参与评分的位置集合为 $S$，有效目标数为 $N=|S|>0$。若第 $t$ 个目标对应的上下文为 $c_t$，则前面的公式可以写成

$$
\operatorname{PPL}
=\exp\left(-\frac1N\sum_{t\in S}\ln q(w_t\mid c_t)\right).
$$

如果模型在内部对标签进行移位，输入和标签就可以使用相同的序列长度。以 `BOS a red fox .` 为例，只评估最后两个目标时，将仅提供上下文的位置标记为 `-100`，五个标签依次为 `-100, -100, -100, fox, .`。批量评测时，用于补齐长度的 padding 位置也采用同样的忽略标记。[2]

由于每个位置的输出预测下一个 token，移位后第一个标签没有对应的预测结果。剩下四个标签中，只有 `fox` 和 `.` 参与评分。在 PyTorch 中，可用 `(labels[..., 1:] != -100).sum()` 统计有效目标数。若某批次的有效目标数为 0，汇总时应跳过该批次。若整份语料都没有有效目标，则困惑度无定义。

<span id="22-整个语料库如何汇总"></span>

<span id="22-语料库困惑度的加权计算"></span>

<span id="22-怎样计算整份语料的困惑度"></span>

### 2.2 从单段文本的损失汇总语料库困惑度

设第 $j$ 段文本有 $N_j>0$ 个有效目标，它们的负对数损失之和为 $L_j$。计算整个语料库的困惑度时，将各段的损失之和除以有效目标总数，再对结果取指数。这等价于按各段的有效目标数，对各段的困惑度求加权几何平均：

$$
\operatorname{PPL}_{\mathrm{corpus}}
=\exp\left(\frac{\sum_jL_j}{\sum_jN_j}\right)
=\prod_j\operatorname{PPL}_j^{N_j/\sum_kN_k}.
$$

例如，两段文本分别包含 1 个和 3 个有效目标，困惑度分别为 2 和 8。两段的总损失为 $\ln 2+3\ln 8$，除以 4 后取指数，得到 $2^{1/4}8^{3/4}\approx5.657$。如果直接计算算术平均 $(2+8)/2=5$，就会忽略两段文本在目标数量上的差异，也改变了平均损失与困惑度之间的指数关系。

<span id="3-和交叉熵的关系"></span>

## 3. 困惑度与交叉熵的关系

第 $t$ 步，模型给词表里的 $V$ 个候选分配概率，得到分布 $q_t$。把实际出现的 token 编号记作 $w_t$，再构造一个只有第 $w_t$ 项为 1、其余为 0 的标签向量 $y_t$。两者的交叉熵为：

$$
H(y_t,q_t)
=-\sum_{i=1}^{V}y_{t,i}\ln q_{t,i}
=-\ln q_t(w_t).
$$

例如，词表中只有 `a`、`b` 和 `c`，目标 token 为 `b`，因此 $y_t=(0,1,0)$。若模型给出的概率分布为 $q_t=(0.2,0.5,0.3)$，由于第一项和第三项的标签权重都为零，交叉熵就等于第二项的负对数概率 $-\ln0.5$。

将这个结果代入第 2.1 节的公式，就能得到训练损失与评测指标之间的联系。**困惑度等于所有有效目标的平均交叉熵的指数。** 计算单个位置的交叉熵时，求和范围是词表中的 $V$ 个候选。对不同位置取平均时，分母则是有效目标数 $N$。

$$
\operatorname{PPL}
=\exp\left(\frac1N\sum_{t\in S}H(y_t,q_t)\right).
$$

平均交叉熵若用自然对数计算，就用 $\exp$ 还原 PPL。若用 $\log_2$，就改成取 $2$ 的幂。两种算法的结果相同。[1]

例如两个目标的概率分别是 0.5、0.25，平均交叉熵约为 1.040，取指数后 PPL 约为 2.828。[SFT 文章](/posts/2026-06-16-llm-mem-opt-5-sft/#13-shiftpadding-mask-和-response-mask-各管什么)也用这两个概率演示了训练损失。评估模型在新文本上的表现时，应在独立测试集上重新计算平均损失和 PPL。交叉熵与 KL 的关系见 [KL 散度的推导](/posts/2024-04-19-kullback-leibler-divergence/#31-固定真实分布时交叉熵与-kl-的优化关系)。

<span id="31-ppl-更低准确率就一定更高吗"></span>

### 3.1 困惑度与预测准确率为何会给出不同的模型排序

预测准确率统计概率最高的候选与目标一致的比例。困惑度则使用模型为每个目标分配的概率，即使某个目标没有排在首位，它的预测概率仍会影响最终结果。

假设在两个位置上各有两个候选，模型 A 为目标分配的概率分别为 $0.99$ 和 $0.49$，模型 B 在两个位置分配的概率均为 $0.6$。

- A 命中 1 个位置，准确率为 50%，PPL 约为 $1.435768$
- B 命中 2 个位置，准确率为 100%，PPL 约为 $1.666667$

在第二个位置，模型 A 为目标分配的概率是 0.49，低于另一个候选的 0.51，因此这次预测计为错误。但模型 A 在第一个位置给出了 0.99 的概率，使得两个目标概率的几何平均高于模型 B。结果是模型 A 的困惑度更低，模型 B 的预测准确率更高。至于回答中的事实是否准确，还需要独立评估。

<span id="4-比较模型前要固定什么"></span>

<span id="4-比较模型时需要统一的评测条件"></span>

<span id="4-比较模型前先统一文本分词和计分规则"></span>

## 4. 比较语言模型困惑度时需要统一的评测条件

前面的推导表明，困惑度同时取决于模型的预测结果、每次预测使用的上下文以及有效目标数。要比较两个模型的预测能力，需要统一以下评测条件。[2]

1. **测试语料与预处理。** 两个模型使用同一份原文，采用相同的清洗方法、文档拼接方式和边界处理规则。
2. **分词方式。** 比较 token 级困惑度时应使用相同的分词器。同一个词如果被拆分成不同数量的 token，预测目标和分母都会随之改变。
3. **评分范围。** 两个模型对 EOS、提问部分和 padding 位置采用相同的计分规则。
4. **上下文范围。** 窗口长度、滑动步长以及文档之间是否重置上下文，都会影响模型预测每个 token 时能利用的信息。

以最后一项为例，当文本长度超过模型的上下文窗口时，可以将文本切分为互不重叠的片段，也可以采用滑动窗口保留部分前文。下面两张动画展示了两种方案在预测 `in` 时的区别。

![按固定长度分块评测时，每到一个新分块，模型就失去了前一块提供的上下文。](/images/llm-series/sourced/huggingface-ppl-chunked.gif)

![窗口向右滑动时，模型仍能利用粉红色区域中的前文预测青绿色区域内的 token。](/images/llm-series/sourced/huggingface-ppl-sliding.gif)

- **非重叠分块（上图）**。`in` 位于新片段的起始位置。由于前一个片段已经被截断，模型无法利用其中的内容预测 `in`。
- **滑动窗口（下图）**。新窗口保留了上一个窗口中的 `Face is a startup based`（粉红色部分），模型可以根据这段前文预测 `in`。

窗口之间的重叠越多，模型在分块边界附近能够利用的上下文就越长。评测时，重叠部分应保留在输入中，已经参与过评分的目标则需要在标签中屏蔽，避免重复计分。因此报告困惑度时还应注明窗口长度和滑动步长。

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
