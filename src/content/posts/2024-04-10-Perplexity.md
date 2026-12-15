---
title: 困惑度 Perplexity：怎么算，怎样比较语言模型
published: 2024-04-10
description: 从条件概率推导困惑度（Perplexity），说明它与交叉熵的关系，以及哪些 token 要计分、怎样计算整份语料的分数、怎样比较模型。
category: Deep Learning
tags:
- nlp
- perplexity
- deep learning
draft: false
---

<span id="0-前言"></span>

<span id="0-困惑度衡量什么"></span>

## 0. 困惑度看的是模型给真实文本多大概率

原文是 `a red fox`。读完 `a`，两个模型都猜下一个词是 `fox`，都错了。可是一个模型给 `red` 留了 27% 的概率，另一个只给了 1%。只看准确率，能看出这两个模型的差别吗？

**困惑度（Perplexity，简称 PPL）会把这种差别算进去。** 它看模型给原文中每个 token 分了多少概率。把这些概率取几何平均，再取倒数，就是这段文本的 PPL。模型给原文的概率越高，PPL 就越低。

token 是模型处理文本的单位，可以是字、词或更小的片段。每一步，模型都会给词表里的候选 token 分配概率，总和为 1。下面用一个只有 6 个候选的小词表，把每一步的计算列出来。

这里讨论的是自回归语言模型。评测时始终用原文作为已知条件。刚才两个模型都猜错了，下一步还是给它们看 `a red`，再看它们给 `fox` 多大的概率。BERT 这类模型通过填补被遮住的词来预测，需要另选评测方法。

<span id="1-举个例子"></span>

## 1. 计算一段文本的条件概率

假设词表只有 6 个 token：`a`、`the`、`red`、`fox`、`dog` 和 `.`。待评测文本是 `a red fox .`，恰好由 4 个 token 组成。这里每个单词刚好占一个 token，实际分词时一个词也可能被拆成几段。

记文本为 $W=(w_1,\ldots,w_n)$：$n$ 是 token 总数，$w_t$ 是第 $t$ 个 token，$q$ 表示被评测模型给出的概率。竖线 $\mid$ 读作“在已知……的条件下”，例如 $q(\text{red}\mid\text{a})$ 就是已知前文 `a` 时，接着出现 `red` 的概率。

整段文本的概率可以沿着前文一步步拆开。先算第一个 token 的概率，再乘上已知第一个 token 时第二个 token 出现的概率，依次乘到句尾。这就是概率的链式法则，用 $\prod$ 表示连乘：

$$
q(W)=\prod_{t=1}^{n}q(w_t\mid w_{<t}).
$$

其中 $w_{<t}$ 表示第 $t$ 个 token 之前的真实文本。第一个 token 的概率可理解为在固定起始上下文下的概率，后文省略这个条件。

把四步预测列成表：

| 已知的真实前文 | 这一步要计分的 token | 模型给它的概率 |
| --- | --- | --- |
| 固定起始上下文 | `a` | 0.40 |
| `a` | `red` | 0.27 |
| `a red` | `fox` | 0.55 |
| `a red fox` | `.` | 0.79 |

表中第二行就是开头的例子。虽然模型最看好 `fox`，我们计分时取的是它给 `red` 的 0.27。

动画里，青绿色标出当前要预测的词，粉红色标出已知的前文。每往右走一步，刚才的目标就成了下一步的前文。

![Hugging Face 困惑度动画：粉红色是真实前文，青绿色是当前计分目标](/images/llm-series/sourced/huggingface-ppl-full.gif)

把表中最后一列的四个概率乘起来：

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

### 1.1 生成句号后，模型会停下来吗？

算出的 0.046926 是前四个 token 恰好为 `a red fox .` 的概率。句号后面还可以再接一句。

如果模型使用 EOS 表示结束，那么“生成这段文本，然后结束”的概率应为：

$$
q(W,\mathrm{EOS})=q(W)\,q(\mathrm{EOS}\mid W).
$$

上面的六词词表里没有 EOS。换成带 EOS 的模型，就要用这个模型算出前四步的概率，再乘上它预测 EOS 的概率。若评测也给 EOS 计分，损失里就多一项，分母从 $n$ 变成 $n+1$。如果程序到了长度上限就截断，末尾没有实际的 EOS 可供计分。[1]

### 1.2 为什么要按 token 数取平均？

联合概率中连乘的项数取决于文本长度。为避免仅因句子更长就得到更小的值，可以取每个真实 token 条件概率的几何平均：

$$
\bar q(W)=q(W)^{1/n}.
$$

本例为：

$$
\bar q(W)=0.046926^{1/4}\approx0.465429.
$$

这样，两段长度不同的文本就都能用每个 token 的平均表现来描述。文本本身也有难易之分，所以比较模型时还得用同一份测试集。

## 2. 如何计算困惑度

困惑度就是上面这个几何平均值的倒数。为什么要写成对数形式？因为文本越长，一连串小于 1 的数相乘，结果就会变得非常小。取对数可以把乘法变成加法，让计算更稳定，也方便分批累计。

这里 $\ln$ 是自然对数，$\exp(x)=e^x$ 是它的逆运算。例如真实 token 概率为 $1/2$，对应的负对数是 $-\ln(1/2)=\ln2\approx0.693$；概率降到 $1/4$，代价变成 $\ln4\approx1.386$。概率越小，代价越大。用 $\sum$ 表示求和，对所有目标的负对数损失取平均，再取指数，就得到困惑度：

$$
\begin{aligned}
\operatorname{PPL}(W)
&=q(W)^{-1/n}\\
&=\exp\left(-\frac1n\sum_{t=1}^{n}\ln q(w_t\mid w_{<t})\right).
\end{aligned}
$$

两种写法之间只差一步。把第一节的连乘式取对数，就有 $\ln q(W)=\sum_t\ln q(w_t\mid w_{<t})$。

本例中，$\operatorname{PPL}(W)=0.046926^{-1/4}\approx2.148556$。

作为参照，如果模型在每个位置都对 6 个 token 均匀分配概率，那么：

$$
\operatorname{PPL}(W)=\left((1/6)^4\right)^{-1/4}=6.
$$

可以把 PPL 理解成一个等效的选择数。预测 `a red fox .` 的模型算出 2.15，说明它的平均损失介于每步均匀猜两个选项和均匀猜三个选项之间。

如果每一步都给目标 token 分配概率 1，PPL 就达到最小值 1。反过来，即便词表只有 6 项，模型也可能每次只给目标分配 $0.01$ 的概率，算出 PPL 为 100。只要有一个计分目标的概率为 0，PPL 就会变成 $+\infty$。

<span id="21-只统计真正参与评分的目标"></span>

<span id="21-有效目标的选择与计数"></span>

### 2.1 哪些 token 计分，分母就数哪些 token

评测对话模型时，我们常常只关心模型能否写出回答。提问部分照样要输入模型，但可以只给回答计分。

继续用前面的例子。输入 `BOS a red fox` 时，四个位置依次预测 `a red fox .`。BOS 提供起始上下文，`a` 所在位置的输出用来预测 `red`。如果只评 `fox` 和 `.`，分母就是 2，PPL 为 $(0.55\times0.79)^{-1/2}\approx1.517$。

令 $S$ 为**完成预测与标签对齐后，实际参与评分的位置集合**，$N=|S|>0$，其中 $|S|$ 表示集合里位置的数量。用 $c_t$ 表示第 $t$ 个目标实际使用的上下文，则：

$$
\operatorname{PPL}
=\exp\left(-\frac1N\sum_{t\in S}\ln q(w_t\mid c_t)\right).
$$

上面把输入和目标分开列了。如果模型内部负责移位，就传入完整的 `BOS a red fox .`，并在标签里把只作上下文的位置和 padding 标成 `-100`。[2] 只评最后两个目标时，五个标签依次是 `-100, -100, -100, fox, .`。

移位后，第一个标签自然被丢弃，剩下四个标签里有两个参与计分。用 PyTorch 写就是 `(labels[..., 1:] != -100).sum()`。如果结果为 0，汇总时跳过这一批。整份语料都没有有效目标时，PPL 无定义。

<span id="22-整个语料库如何汇总"></span>

<span id="22-语料库困惑度的加权计算"></span>

### 2.2 怎样计算整份语料的困惑度

第 $j$ 段文本有 $N_j>0$ 个计分目标，把它们的负对数概率加起来，记作 $L_j$。计算整份语料的 PPL 时，先累加各段的损失，再除以目标总数，最后取指数。换个写法，就是按目标数对各段 PPL 求加权几何平均：

$$
\operatorname{PPL}_{\mathrm{corpus}}
=\exp\left(\frac{\sum_jL_j}{\sum_jN_j}\right)
=\prod_j\operatorname{PPL}_j^{N_j/\sum_kN_k}.
$$

例如两段文本分别有 1 个和 3 个目标，PPL 分别为 2 和 8。总损失为 $\ln 2+3\ln 8$，除以 4 再取指数，得到 $2^{1/4}8^{3/4}\approx5.657$。直接算 $(2+8)/2=5$，既把两段看得一样重，又把几何平均换成了算术平均。

## 3. 和交叉熵的关系

第 $t$ 步，模型给词表里的 $V$ 个候选分配概率，得到分布 $q_t$。把实际出现的 token 编号记作 $w_t$，再构造一个只有第 $w_t$ 项为 1、其余为 0 的标签向量 $y_t$。两者的交叉熵为：

$$
H(y_t,q_t)
=-\sum_{i=1}^{V}y_{t,i}\ln q_{t,i}
=-\ln q_t(w_t).
$$

例如词表只有 `a`、`b`、`c`，真实答案是 `b`，则 $y_t=(0,1,0)$。如果模型给出 $q_t=(0.2,0.5,0.3)$，求和式里只有中间项留下，损失就是 $-\ln0.5$。前面一直计算的负对数概率，正是这个分类交叉熵。

所以，**PPL 是有效目标平均交叉熵的指数**。词表大小 $V$ 表示每个位置有多少个候选类别；跨 token 计算平均损失时，分母仍然是有效目标数：

$$
\operatorname{PPL}
=\exp\left(\frac1N\sum_{t\in S}H(y_t,q_t)\right).
$$

平均交叉熵若用自然对数计算，就用 $\exp$ 还原 PPL。若用 $\log_2$，就改成取 $2$ 的幂。两种算法的结果相同。[1]

例如两个目标的概率分别是 0.5、0.25，平均交叉熵约为 1.040，取指数后 PPL 约为 2.828。[SFT 文章](/posts/2026-06-16-llm-mem-opt-5-sft/#13-shiftpadding-mask-和-response-mask-各管什么)也用这两个概率演示了训练损失。想知道模型在新文本上的 PPL，就要在独立测试集上再算一次。交叉熵与 KL 的关系见 [KL 散度的推导](/posts/2024-04-19-kullback-leibler-divergence/#31-固定真实分布时交叉熵与-kl-的优化关系)。

### 3.1 PPL 更低，准确率就一定更高吗？

不一定。准确率只看概率最大的选项是否命中，PPL 则关心给真实目标分配了多少概率。

例如有两个二分类位置，模型 A 给真实目标的概率分别是 $0.99$ 和 $0.49$，模型 B 都给 $0.6$：

- A 命中 1 个位置，准确率为 50%，PPL 约为 $1.435768$
- B 命中 2 个位置，准确率为 100%，PPL 约为 $1.666667$

差别出在第二个位置。A 给真实目标的概率是 0.49，离猜对只差一点，准确率却把这次预测算作全错。PPL 会保留这 0.49，再算上第一步的 0.99，A 就占了优势。至于回答里的事实是否正确，还得另外核对。

<span id="4-比较模型前要固定什么"></span>

<span id="4-比较模型时需要统一的评测条件"></span>

## 4. 比较模型前，先统一文本、分词和计分规则

比较两个模型的 PPL 时，需要让它们使用相同的测试文本和计分规则：[2]

1. **测试文本和预处理。** 用同一份语料，统一清洗方法、文档拼接方式和边界处理。
2. **分词方式。** 直接比较 token 级 PPL 时，用同一套分词器。一个词拆成几段，会同时改变模型要预测的内容和计分次数。
3. **同一组计分目标。** 是否计 EOS、是否只评回答、是否排除 padding，都要一致
4. **同一上下文评测方案。** 上下文长度、窗口步长、是否重置文档上下文都会改变每次预测所见的信息

长文本装不进一个窗口时，可以切成互不重叠的几块，也可以让窗口每次只往前挪一小段。两种做法的区别在分块边界最明显。

留意两张动画里青绿色的目标词 `in`。

![Hugging Face 非重叠分块评测原动画：到新分块开头时，粉红色上下文重新变短或消失](/images/llm-series/sourced/huggingface-ppl-chunked.gif)

![Hugging Face 滑动窗口评测原动画：青绿色目标右移时，粉红色上下文保留最近的前文](/images/llm-series/sourced/huggingface-ppl-sliding.gif)

上图刚好从 `in` 开始新的一块，前文被截断了。下图采用滑动窗口，模型还能看到粉红色的 `Face is a startup based`。同样一个词，模型拿到的线索多了，通常也就更好猜了。

实际评测可以一次向前挪多个 token。重叠部分要留在输入里，让模型看得到前文，同时屏蔽已经计过分的目标。报告 PPL 时写清窗口长度和步长，别人才能复现这个结果。

如果模型使用不同的分词器，可以把同一份原文的总负对数损失除以原文的字节数或字符数，改为比较每字节或每字符的平均损失。记得统一文本编码、预处理和文档边界。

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
