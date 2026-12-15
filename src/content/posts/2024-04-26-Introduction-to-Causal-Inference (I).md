---
title: 因果推断（一）：为什么分组看和合起来看，结论会相反？
published: 2024-04-26
description: 跟着 Brady Neal 的课程，从辛普森悖论理解为什么分组会改变结论，再用潜在结果定义处理效应，推导什么时候能用观测数据计算。
category: Causal Inference
tags:
- machine learning
- mathematics
- statistics
- causal inference
draft: false
---

<span id="0-前言"></span>

<span id="0-课程与阅读准备"></span>

## 0. 从这门课开始学因果推断

我一直想学因果推断（Causal Inference），看了些推荐，也试着听了听，最后选了 [Brady Neal 的入门课](https://www.bradyneal.com/causal-inference-course)。这篇笔记从第一章里的一道题讲起。

<span id="1-第一章-motivation-why-you-might-care"></span>

<span id="1-辛普森悖论与因果问题"></span>

## 1. 为什么分组看和合起来看，结论会相反

两种治疗方案，按病情轻重分开看，都是 B 组的死亡率低。把人合在一起，A 组的死亡率反倒更低。该信哪个数字？

<span id="11-simpsons-paradox"></span>

<span id="11-辛普森悖论分组与总体比较为何得出相反结果"></span>

### 1.1 用治疗方案理解辛普森悖论

这是辛普森悖论（Simpson’s Paradox）的一个例子。假设有 2050 人接受治疗，其中 1500 人用了方案 A，另外 550 人用了比较稀缺的方案 B。表中列出各组的死亡率，括号里是死亡人数和总人数。

| 方案 | 轻症 Mild | 重症 Severe | 合计 Total |
| --- | --- | --- | --- |
| A | 15%（210/1400） | 30%（30/100） | 16%（240/1500） |
| B | 10%（5/50） | 20%（100/500） | 约 19.1%（105/550） |

这组假设数据来自 [Brady Neal 教材表 1.1](https://www.bradyneal.com/Introduction_to_Causal_Inference-Dec17_2020-Neal.pdf)。

先看重症患者占了多少。A 组只有 $100/1500$，约占 6.7%。B 组有 $500/550$，占了 90.9%。算总死亡率时，A 组的结果自然更接近轻症的 15%，B 组则更接近重症的 20%。两组用的权重差得这么远，排名就翻过来了。

那就按轻重症分开比？这得看**病情是什么时候记录的**。

**第一种情况，医生先看病情，再选方案。** 轻症患者大多用 A，重症患者更常用 B。病情本来就会影响死亡风险，现在它还影响了谁能用上 B。

![Matheus Facure 教材中的共同原因与病情、用药、生存关系图](/images/llm-series/annotated/statistics-causal-dag-annotated.webp)

图左边的 $U$ 同时影响 $X$ 和 $Y$。右边把这层关系换成了具体例子。顺着病情严重程度（severeness）出发的两根箭头，一根指向用药（medicine），另一根指向生存（survived）。直接比较两组的生存率，就把用药前的病情差异也算进去了。

假如同样病情的患者都有机会用上两种方案，而且按病情分组后已经排除了混杂，就可以先在轻症、重症组内分别比较，再按同一批人的轻重症比例算总死亡率。B 在两组里分别低 5 个和 10 个百分点，按同一套权重平均后，B 仍然更低。后面推完调整公式，我们再回来算具体差多少。

**第二种情况，患者先选方案，等到治疗时才记录病情。** 假设 A 随时能用，B 却要排队，部分患者在等待期间从轻症转成了重症。

如果想知道“现在就用 A”和“等到有 B 再用”哪种策略更好，就得把等待造成的影响也算进去。这时按治疗当天的病情分组，会把“选 B → 等待 → 病情恶化 → 死亡风险增加”这条路径挡住。假如两种策略是随机分配的，大家都按分配执行，直接比较总死亡率就能估计策略的总效应。这组数据里，A 组低了约 3.1 个百分点。

所以读这张表时，先问清时间顺序。病情既可能影响最初的选择，也可能是选择带来的结果。这两种情况需要的比较方法恰好相反。

<span id="12-correlation-does-not-imply-causation"></span>

### 1.2 相关性不足以证明因果关系

教材还举了个有点荒唐的例子。有些年份，尼古拉斯·凯奇出演的电影越多，泳池溺亡人数也越多。两条曲线走得很像，可要是让凯奇少拍一部电影，泳池里就会少出一次事故吗？

还有一种相关性更容易让人信服。有人发现，晚上回家穿着鞋就睡的人，第二天更容易头痛。既然如此，睡前帮他脱了鞋，第二天就能好点吗？

想想他为什么没脱鞋。也许是喝多了，回家倒头就睡，第二天又因为宿醉头痛。在这个解释里，饮酒同时影响了穿鞋睡觉和头痛，是两者的**混杂变量（confounder）**。由这条路径产生的关联，叫作混杂关联（confounding association）。如果想知道脱鞋有没有用，至少得把饮酒的影响考虑进去。

<span id="2-第二章-potential-outcomes"></span>

## 2. 潜在结果与处理效应

“帮他脱了鞋会怎样”这个问题里，其实藏着一次比较。我们想知道的是，同一个人在两种情况下，第二天会有什么不同。

<span id="21-potential-outcomes-and-individual-treatment-effects"></span>

### 2.1 同一个人的两种潜在结果

换成教材里的例子。一个人最近心情不好，养了只狗，过了一段时间心情好了。是养狗起了作用，还是过了这段时间，他本来就会好起来？

<span id="211--potential-outcomes"></span>

#### 2.1.1 潜在结果的定义

用 $T$ 表示是否养狗，养狗记为 1，不养记为 0。约定一个时间点，比如一个月后，用 $Y$ 记录他当时的心情，高兴记为 1，不高兴记为 0。

现在设想两种可能。$Y(1)$ 是他养狗一个月后的心情，$Y(0)$ 是他没养狗、同样过了一个月后的心情。这两个值叫作**潜在结果**。在一致性假设下，他实际选择哪一种，我们就观察到对应的结果，写成 $Y=Y(T)$。

<span id="212--individual-treatment-effects"></span>

#### 2.1.2 个体处理效应

对第 $i$ 个人，把两种潜在结果相减，就得到了他的个体处理效应 $\tau_i=Y_i(1)-Y_i(0)$。

如果他养狗才会高兴，效应就是 $1-0=1$。如果他一个月后无论如何都会高兴，效应就是 $1-1=0$。这两种情况下，我们看到的都是他养了狗，心情也好了。

难处在于，同一个人只能经历其中一种情况。我们永远少了另一个结果，这就是**因果推断的基本问题（Fundamental Problem of Causal Inference）**。

<span id="22--average-treatment-effects"></span>

<span id="22-平均处理效应"></span>

### 2.2 一群人平均受到了多大影响

一个人的效应算不出来，换成一群人呢？把目标人群中每个人的效应取平均，就得到平均处理效应（ATE）。下面用 $\mathbb E$ 表示求平均。

$$
\tau \triangleq \mathbb{E}[Y(1)-Y(0)] = \mathbb{E}[Y(1)]-\mathbb{E}[Y(0)]
$$

最后一步用了期望的线性性质。这样一来，只要分别知道“所有人都养狗”和“所有人都不养狗”时的平均结果，就能算出 ATE。看看 [Brady Neal 教材表 2.1](https://www.bradyneal.com/Introduction_to_Causal_Inference-Dec17_2020-Neal.pdf) 里的六个人，问号是我们没法观察到的结果。

| 个体 $i$ | 实际处理 $T$ | 观测 $Y$ | $Y(1)$ | $Y(0)$ | $Y(1)-Y(0)$ |
| --- | --- | --- | --- | --- | --- |
| 1 | 0 | 0 | ? | 0 | ? |
| 2 | 1 | 1 | 1 | ? | ? |
| 3 | 1 | 0 | 0 | ? | ? |
| 4 | 0 | 0 | ? | 0 | ? |
| 5 | 0 | 1 | ? | 1 | ? |
| 6 | 1 | 1 | 1 | ? | ? |

只看 $Y$ 这一列，养狗的三人中有两人高兴，没养狗的三人中有一人高兴。两组均值相差 $2/3-1/3=1/3$。

但要算 $\mathbb E[Y(1)]$，还得知道第 1、4、5 个人养狗后会怎样。假如本来就喜欢狗的人更愿意养狗，用养狗那组三个人的结果去推测另外三人，可能就把效果估高了。

<span id="221-ignorability-and-exchangeability"></span>

#### 2.2.1 可忽略性与可交换性

如果用抽签决定谁养狗，且每个人都照做，喜欢狗和不喜欢狗的人就都有同样的机会进入两组。这样的设计支持一个关键假设，处理分配 $T$ 与两种潜在结果独立。教材把它叫作**可忽略性（Ignorability）**或**可交换性（Exchangeability）**。

$$
(Y(1),Y(0)) \perp\!\!\!\perp T
$$

举个例子，$\mathbb E[Y(1)\mid T=1]$ 表示只在实际养狗的人中求 $Y(1)$ 的平均值。独立性意味着，限定在这群人里，$Y(1)$ 的总体分布和原来一样。对 $Y(0)$ 也可以这么做。

只要两组都有机会出现，即 $0<P(T=1)<1$，再结合一致性假设，就能把公式改写成两组观测均值之差。

$$
\begin{aligned}
\mathbb E[Y(1)-Y(0)]
&=\mathbb E[Y(1)]-\mathbb E[Y(0)]\\
&=\mathbb E[Y(1)\mid T=1]-\mathbb E[Y(0)\mid T=0] &&\text{（可交换性）}\\
&=\mathbb E[Y\mid T=1]-\mathbb E[Y\mid T=0] &&\text{（一致性）}
\end{aligned}
$$

在这些假设下，观测数据的总体分布就能唯一确定 ATE。这就是**可识别性**（Identifiability）。

实际抽签时，有可能碰巧把几个特别喜欢狗的人分到同一组。所以即使按上面的设计做实验，六个人算出来的 $1/3$ 也只是一次估计，换批人可能会变。

<span id="222-conditional-exchangeability-and-unconfoundedness"></span>

#### 2.2.2 条件可交换性与无混杂假设

回到开头的治疗方案。医生会根据病情选择方案，直接拿 A、B 两组比，重症患者在两组里占的比例差太多了。我们可以退一步，问问病情相同的人能不能互相比。

用 $X$ 记录治疗前的病情，$T=1$ 表示 B，$T=0$ 表示 A，$Y=1$ 表示死亡。如果在同一病情下，方案选择与两种潜在结果独立，就满足了**条件可交换性**，也叫**无混杂假设（Unconfoundedness）**。

$$
(Y(1),Y(0)) \perp\!\!\!\perp T \mid X
$$

比如医生还会根据年龄选方案，而年龄也影响死亡风险，那只分轻重症可能还不够。选哪些变量放进 $X$，得先弄清楚医生当时怎么做决定。

下面假设 $X$ 已经足够，每层都有机会用上 A 和 B（正值性），每个人实际接受的治疗和定义一致，而且一个人的治疗不会影响另一个人的结果（无干扰）。在每一层里，沿用上一节的推导。

$$
\begin{aligned}
\mathbb E[Y(1)-Y(0)\mid X]
&=\mathbb E[Y(1)\mid X]-\mathbb E[Y(0)\mid X]\\
&=\mathbb E[Y(1)\mid T=1,X]-\mathbb E[Y(0)\mid T=0,X]\\
&=\mathbb E[Y\mid T=1,X]-\mathbb E[Y\mid T=0,X].
\end{aligned}
$$

现在得到了每一层的平均效应。再用全期望公式，按目标人群中各层所占的比例求平均，就得到教材里的**调整公式**（定理 2.1）。

$$
\begin{aligned}
\operatorname{ATE}
&=\mathbb E_X\!\left[\mathbb E[Y(1)-Y(0)\mid X]\right]\\
&=\mathbb E_X\!\left[\mathbb E[Y\mid T=1,X]-\mathbb E[Y\mid T=0,X]\right].
\end{aligned}
$$

像轻症、重症这样能一层层列出来的情况，可以直接写成加权求和。

$$
\operatorname{ATE}=\sum_x P(X=x)
\left(\mathbb E[Y\mid T=1,X=x]-\mathbb E[Y\mid T=0,X=x]\right).
$$

现在就能算出第一种情况下两种方案相差多少。把表中 2050 人作为目标人群，其中轻症 $1400+50=1450$ 人，重症 $100+500=600$ 人。两层的死亡率差都按 B 减 A 来算。

$$
\begin{aligned}
\widehat{\operatorname{ATE}}
&=\frac{1450}{2050}(0.10-0.15)+\frac{600}{2050}(0.20-0.30)\\
&\approx -0.0646.
\end{aligned}
$$

按这批人的轻重症比例，估计采用 B 的死亡率比采用 A 低约 **6.46 个百分点**。和开头直接比总死亡率的结果相反，差别就在权重。现在两种方案用的是同一批人的病情构成。

最后再看教材里的这张图。

<img src="/images/llm-series/sourced/neal-identification-original.png" alt="Brady Neal 教材原图：因果目标量经过识别成为统计目标量，再经过估计得到数值" width="900" />

图里第一步是**识别**（Identification）。我们根据病情与方案选择的关系，推导出可以用哪些观测量来算 ATE。第二步是**估计**（Estimation）。把表里的例数和死亡率代进去，才有了刚才的 6.46 个百分点。

如果关心的不只是整个目标人群，而是「已经接受处理的人」或「某一类背景的人」，可以接着读[因果推断（二）：ITE、ATE、ATT 和 CATE](/posts/2025-02-05-introduction-to-causal-inference-ii/#11-研究对象潜在结果与处理效应)。第二篇沿用潜在结果框架，用课程辅导的例子比较各个指标对应的人群。

<span id="reference"></span>

## 参考资料

1. [Brady Neal, Introduction to Causal Inference，第 1–2 章](https://www.bradyneal.com/Introduction_to_Causal_Inference-Dec17_2020-Neal.pdf)

<details class="image-credits" data-pagefind-ignore>
<summary>配图来源与许可</summary>

1. [Matheus Facure, Causal Inference for the Brave and True，第 4 章](https://matheusfacure.github.io/python-causality-handbook/04-Graphical-Causal-Models.html)，[MIT 许可](/images/llm-series/sourced/facure-LICENSE.txt)。此版本添加中文辅助标注，[查看原始图片](/images/llm-series/sourced/facure-medicine-dag.svg)。
2. [Brady Neal，Introduction to Causal Inference，Figure 2.5](https://www.bradyneal.com/Introduction_to_Causal_Inference-Dec17_2020-Neal.pdf#page=24)。

</details>
