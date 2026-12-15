---
title: 因果推断（二）：ITE、ATE、ATT 和 CATE 有什么区别
published: 2025-02-05
description: 用参加课程辅导的例子区分 ITE、ATE、ATT 和 CATE，再推导需要满足哪些假设，才能从观测成绩计算平均处理效应。
category: Causal Inference
tags:
- machine learning
- mathematics
- statistics
- causal inference
draft: false
---

<span id="0-前言"></span>

<span id="0-本篇使用的资料"></span>

## 0. 接着看不同人群的处理效应

辅导班的学生比没报班的学生平均高了 2 分。要是这批学生当初没报班，他们还能考这么高吗？

[上一篇](/posts/2024-04-26-introduction-to-causal-inference-i/#21-potential-outcomes-and-individual-treatment-effects)讲了怎么算平均处理效应。拿辅导班来说，学校想知道把辅导推广到所有人，平均能提高多少分。家长可能更关心，已经报班的学生到底提高了多少分。把“所有人”换成“已经报班的人”，答案就可能变了。

下面沿用 [A Survey on Causal Inference](https://arxiv.org/abs/2002.02770) 的符号，拿四个学生算一遍。

<span id="1-basic-of-causal-inference"></span>

<span id="1-潜在结果框架中的定义与假设"></span>

## 1. 先定义要比较谁，再看怎么计算

用 $W$ 表示学生是否参加辅导，对应上一篇里的 $T$。参加记为 1，没参加记为 0。$X$ 是辅导前的基础成绩，$Y$ 是期末考试成绩。

<span id="11-definitions"></span>

<span id="11-研究对象潜在结果与处理效应"></span>

### 1.1 从一个人的结果，到一群人的平均效应

在这个例子里，每位学生就是一个**研究单元**（unit）。我们要比较的两种**处理**（treatment）是参加辅导和不参加辅导。假如学校还开了一对一辅导，也可以把它单列为第三种处理，记作 $W=2$。下面只讨论参加和不参加两种情况。

先看学生甲。假设他参加辅导能考 70 分，不参加只能考 50 分。我们把这两个**潜在结果**分别记作 $Y_{\text{甲}}(1)=70$ 和 $Y_{\text{甲}}(0)=50$。

甲实际参加了辅导，成绩单上会写 70 分，这是**观测结果**（factual outcome），记作 $Y^F$。另外那 50 分是**反事实结果**。哪怕甲下学期不报班，再考一次试，课程和他的基础都变了，也很难用新成绩补上这 50 分。

在一致性假设下，实际接受哪种处理，就观察到哪种潜在结果。把参加和不参加两种情况合在一起，就有

$$
Y^F=WY(1)+(1-W)Y(0).
$$

把甲的 $W=1$ 代进去，右边只剩 $Y(1)$。换成没报班的学生，$W=0$，就只剩 $Y(0)$。

下面这张图用学校是否提供平板电脑来说明同一件事。横轴是学费，纵轴是考试表现，图里的 $T$ 对应这里的 $W$。

<img src="/images/llm-series/sourced/facure-anatomy2.png" alt="Facure 教材原图：左侧同一研究单元的两个潜在结果纵向配对，右侧两组未处理潜在结果的差异显示选择偏差" width="820" style="background: white;" />

看左图，同一横坐标上有一深一浅两个点。深色点是实际观测值，浅色点补出了反事实。两个点的高度差就是这个研究单元的处理效应。

再看右图，假设所有学校都不提供平板电脑，原先两组学校的平均成绩仍有差距。这就是**选择偏差**。后面算辅导班的效果时，我们也会遇到它。

做比较前还要弄清楚，手上的变量是怎么来的。比如报名前的成绩属于**处理前变量**，它可能影响学生报不报名。开班后的练习量则可能受辅导影响，属于**处理后变量**。如果辅导正是靠增加练习量帮学生提分，按练习量分组就会漏掉这部分效果。

**个体处理效应（ITE）** 问的是某个学生参加辅导能多考几分。

$$
\text{ITE}_i = Y_i(1) - Y_i(0)
$$

甲的个体效应是 $70-50=20$ 分。

**平均处理效应（ATE）** 把目标人群里的每个学生都算进去。

$$
\text{ATE} = \mathbb{E}[Y(1) - Y(0)]
$$

如果目标人群只有 $n$ 个人，ATE 就是 $\frac1n\sum_{i=1}^n[Y_i(1)-Y_i(0)]$。

**已处理人群的平均处理效应（ATT）** 只问实际报了班的学生平均提高了几分。

$$
\text{ATT} = \mathbb{E}[Y(1)\mid W=1] - \mathbb{E}[Y(0)\mid W=1]
$$

两项里都有 $W=1$。第二项问的是，这批报了班的学生如果没参加辅导，平均能考几分？

**条件平均处理效应（CATE）** 则按基础成绩等条件选人。比如只看基础较弱的学生，无论他们最后有没有报班，都算在这个组里。

$$
\text{CATE}(x) = \mathbb{E}[Y(1)\mid X=x] - \mathbb{E}[Y(0)\mid X=x]
$$

为了看清这几个量怎么变，先假设我们知道四位学生的全部潜在成绩。真实的成绩单上，每人只能看到其中一列。

| 个体 | 基础组 $X$ | 实际 $W$ | $Y(0)$ | $Y(1)$ | 个体效应 |
| --- | --- | --- | --- | --- | --- |
| 甲 | 低 | 1 | 50 | 70 | 20 |
| 乙 | 低 | 0 | 60 | 70 | 10 |
| 丙 | 高 | 1 | 80 | 84 | 4 |
| 丁 | 高 | 0 | 90 | 92 | 2 |

- 全体四个人的 ATE 是 $(20+10+4+2)/4=9$ 分。
- 报班的是甲和丙，他们的 ATT 是 $(20+4)/2=12$ 分。
- 按基础分组，低基础组的 CATE 是 $(20+10)/2=15$ 分，高基础组是 $(4+2)/2=3$ 分。这种效果随人群变化的现象叫作处理效应的异质性。

再看成绩单。报班的甲、丙平均考了 $(70+84)/2=77$ 分，没报班的乙、丁平均考了 $(60+90)/2=75$ 分。开头的 **2 分**就是这么来的。明明报班的两个人平均提高了 12 分，另外 10 分去哪儿了？

![报班组假如不报班平均考 65 分，报班后实际考 77 分。未报班组平均考 75 分。](/images/llm-series/att-selection-bias.svg)

看 $Y(0)$ 这一列。假如都不报班，甲、丙平均只能考 $(50+80)/2=65$ 分，本来就比乙、丁低 10 分。辅导让他们提高了 12 分，先追上差距，最后才多出 2 分。写成公式就是

$$
\begin{aligned}
\underbrace{77-75}_{\text{观测均值差}}
&=\underbrace{77-65}_{\text{ATT}}+\underbrace{65-75}_{\text{选择偏差}}\\
&=12-10=2.
\end{aligned}
$$

难就难在，真实数据里恰好看不见这个 65 分。下面沿用[上一篇的调整公式](/posts/2024-04-26-introduction-to-causal-inference-i/#222-conditional-exchangeability-and-unconfoundedness)，看什么条件下能用其他学生的成绩来估计它。

<span id="12-assumptions"></span>

<span id="12-识别因果效应所需的假设"></span>

### 1.2 什么条件下，观测数据能回答因果问题

**先说清“参加辅导”指什么。** 一次答疑和一学期的一对一辅导如果效果不同，混在 $W=1$ 里就很难解释算出来的结果。还要考虑同学之间会不会互相影响。比如甲把讲义分享给没报班的乙，乙的成绩也可能跟着提高。这就违反了无干扰假设。没有隐藏的处理版本、同学之间没有这种干扰，合起来叫作稳定单元处理值假设（SUTVA）。

**再看两组能不能直接比。** 如果抽签决定谁参加，大家都按抽签结果执行，是否参加辅导就与潜在成绩独立，写作 $W\perp\!\!\!\perp (Y(0),Y(1))$。这叫可忽略性（Ignorability）。

如果学生自愿报名，基础较弱的学生可能更想报班。这时可以考虑在相同基础的学生中比较，所用的假设叫条件可交换性。

$$
(Y(0),Y(1))\perp\!\!\!\perp W\mid X.
$$

也就是说，给定 $X$，报名与否和两种潜在成绩独立。回看四人表就能发现，只分高低两组还不够。同在低基础组，甲不报班只能考 50 分，乙能考 60 分。高基础组里丙和丁也差 10 分。把四人当作整个总体，两层里都存在选择偏差。

**最后看能不能找到对照。** 估计全体学生的 ATE，需要每一层的学生都有机会报班，也有机会不报班，即 $0<P(W=1\mid X=x)<1$。这叫正值性（Positivity），也叫重叠。如果低基础学生全部参加辅导，这一层就没人可供对照，想估算他们没参加时的平均成绩，还得另做假设。

<span id="13-从定义走到可计算的公式"></span>

### 1.3 用观测均值计算 ATE、ATT 和 CATE

假设现在有一所学校满足上面的条件。固定基础成绩 $x$，同一层里参加和不参加辅导的学生可以互相作对照。对 $w=0,1$ 分别有

$$
\begin{aligned}
\mathbb E[Y(w)\mid X=x]
&=\mathbb E[Y(w)\mid W=w,X=x] &&\text{（条件可交换性）}\\
&=\mathbb E[Y^F\mid W=w,X=x] &&\text{（一致性）}.
\end{aligned}
$$

把这层里实际接受处理 $w$ 的学生的平均分记作 $m_w(x)=\mathbb E[Y^F\mid W=w,X=x]$。用 $m_1(x)-m_0(x)$ 就能算出这一层的辅导效果。接下来，学校和家长关心的问题只差一套权重。

$$
\begin{aligned}
\operatorname{CATE}(x)&=m_1(x)-m_0(x),\\
\operatorname{ATE}&=\mathbb E_X[m_1(X)-m_0(X)],\\
\operatorname{ATT}&=\mathbb E_{X\mid W=1}[m_1(X)-m_0(X)].
\end{aligned}
$$

比如这所学校低、高基础组的平均效应分别是 15、3 分。全校两组人数各占一半，ATE 就是 $0.5\times15+0.5\times3=9$ 分。报班的学生里如果有 80% 属于低基础组，ATT 就变成了 $0.8\times15+0.2\times3=12.6$ 分。

和四人表对照着看，那里甲和丙恰好也是一低一高，ATT 却是 12 分。原因就在于那四个人不满足条件可交换性，组内报名者的效应和全组平均效应有差别。要用上面的加权公式，先得有理由相信组内的比较是公平的。

实际估计时，可以按层计算样本均值，或用模型估计 $m_w(x)$，再看估计误差有多大。哪怕低基础组平均提高了 15 分，同组里甲和乙各自提高了多少，仍是另一个问题。

<span id="reference"></span>

## 参考资料

1. [Yao et al., A Survey on Causal Inference](https://arxiv.org/abs/2002.02770)，定义与假设
2. [Brady Neal, Introduction to Causal Inference，第 2 章](https://www.bradyneal.com/Introduction_to_Causal_Inference-Dec17_2020-Neal.pdf)，调整公式与识别条件

<details class="image-credits" data-pagefind-ignore>
<summary>配图来源与许可</summary>

1. [Matheus Facure，Causal Inference for the Brave and True，第 1 章 Bias](https://matheusfacure.github.io/python-causality-handbook/01-Introduction-To-Causality.html#bias)，[MIT 许可](/images/llm-series/sourced/facure-LICENSE.txt)。

</details>
