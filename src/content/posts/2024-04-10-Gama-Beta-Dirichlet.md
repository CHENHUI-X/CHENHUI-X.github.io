---
title: Gamma、Beta 和 Dirichlet 分布怎么理解
published: 2024-04-10
description: 从成功次数和未知成功率的区别出发，推导 Beta、Dirichlet 分布如何更新后验，再看它们与 Gamma 分布的关系。
category: Mathematics
tags:
- machine learning
- mathematics
- reinforcement learning
draft: false
---

<span id="0-前言"></span>

<span id="0-分布描述的是次数还是概率"></span>

## 0. 成功了几次，成功率又是多少

一枚硬币抛了 3 次，出了 2 次正面。再抛一次，正面朝上的概率是多少？

如果事先知道硬币是公平的，每次又独立抛掷，那下一次出正面的概率还是 $1/2$。可要是连硬币偏不偏都不知道，这 3 次结果就能帮我们估计它的正面概率。该直接用 $2/3$ 吗？如果一开始觉得 0 到 1 之间的成功率都一样可能，用贝叶斯方法算出来的答案是 $3/5$。

这里有两个问题。**给定成功率，算会成功几次**，用二项分布。**看到成功次数，反过来估计成功率**，可以用 Beta 分布。换成掷骰子，要同时考虑多个面的概率，就会用到多项分布和 Dirichlet 分布。

先从这几种分布的公式里经常出现的 Gamma 函数讲起。它能帮我们算出一条曲线下面的总面积。把曲线的高度除以这个面积，总面积就变成 1，这一步叫归一化。以后要算随机变量落在某个区间的概率，求这段区间里密度曲线下的面积就行了。

<span id="1-gamma-function"></span>

## 1. Gamma 函数

对任意 $\alpha>0$，Gamma 函数的值是下面这个积分，其中 $t$ 是积分变量。

$$
\Gamma(\alpha)=\int_0^\infty t^{\alpha-1}e^{-t}\,dt.
$$

为什么概率公式里的阶乘经常能改写成 Gamma 函数？对 $\Gamma(\alpha+1)$ 做一次分部积分，令 $u=t^\alpha$、$dv=e^{-t}dt$，得到

$$
\Gamma(\alpha+1)
=\left[-t^\alpha e^{-t}\right]_0^\infty
+\alpha\int_0^\infty t^{\alpha-1}e^{-t}\,dt
=\alpha\Gamma(\alpha).
$$

两端的边界项都为 0。又因为 $\Gamma(1)=\int_0^\infty e^{-t}dt=1$，往回递推就有 $\Gamma(4)=3\times2\times1=6$。一般地，对正整数 $n$，有 $\Gamma(n)=(n-1)!$。

<span id="2-gamma-distribution"></span>

## 2. Gamma 分布

把 Gamma 函数等式两边同时除以 $\Gamma(\alpha)$，得到归一化等式：

$$
1=\int_0^\infty\frac{t^{\alpha-1}e^{-t}}{\Gamma(\alpha)}\,dt.
$$

把被积函数作为概率密度，就得到速率为 1 的 Gamma 分布：

$$
f_T(t)=\frac{t^{\alpha-1}e^{-t}}{\Gamma(\alpha)},\qquad t>0,\quad\alpha>0.
$$

要调整这个分布的取值尺度，可以作变量替换 $t=\beta x$，其中 $\beta>0$。积分变量也随之变化，因此需要同时代入 $dt=\beta\,dx$：

$$
f_X(x)=\frac{(\beta x)^{\alpha-1}e^{-\beta x}}{\Gamma(\alpha)}\cdot\beta
=\frac{\beta^\alpha}{\Gamma(\alpha)}x^{\alpha-1}e^{-\beta x},\qquad x>0.
$$

这里最容易漏掉的是从 $dt$ 里带出的 $\beta$。横轴从 $t$ 换成 $x=t/\beta$，小区间的宽度变成原来的 $1/\beta$，密度就得乘上 $\beta$，才能让这段区间的概率保持不变。

$\alpha$ 是形状参数，$\beta$ 是速率参数。固定 $\alpha$，速率翻倍，均值就减半。一般地，均值是 $\alpha/\beta$，方差是 $\alpha/\beta^2$。[SciPy](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.gamma.html) 用尺度参数，调用时要写成 `scale=1/beta`。

![Gamma 分布理论密度与随机样本的直方图](/images/llm-series/sourced/gamma-official.png)

图中 $\alpha=1.99$、$\beta=1$。红线和黑线是用 SciPy 两种写法算出的同一条密度曲线。浅蓝色的柱子来自 1000 个随机样本，可以看出大多数取值集中在左侧，右侧拖着一条长尾。

<span id="3-binomial-distribution"></span>

## 3. 二项分布

回到开头的硬币。把正面叫作成功，假设每次抛出正面的概率都是 $p$，各次结果相互独立。抛 $n$ 次，正面出现的次数 $K$ 就服从二项分布。

$$
P(K=k\mid p)=\binom{n}{k}p^k(1-p)^{n-k},\qquad k=0,\ldots,n.
$$

$\binom{n}{k}=n!/[k!(n-k)!]$ 算的是哪 $k$ 次出现正面。比如抛 3 次恰好出现 2 次正面，可能的顺序有正正反、正反正、反正正。每种顺序的概率都是 $p^2(1-p)$，加起来就是 $3p^2(1-p)$。

<span id="4-binomial-distribution-的另一个理解"></span>

## 4. 用小球位置理解二项分布

在一条长为 1 的线段上随机放一个红球和 $n$ 个白球，各个位置独立、均匀地取自 $[0,1]$。如果红球落在 $p$ 处，每个白球落在它左边的概率就是 $p$。记左边的白球数为 $K$，给定红球位置，还是熟悉的二项分布。

$$
P(K=k\mid p)=\binom nk p^k(1-p)^{n-k},\qquad k=0,\ldots,n.
$$

现在把红球的位置也算进来。红球的坐标 $p$ 服从均匀分布，相当于给未知成功率选了一个密度为 1 的均匀先验。把各个位置下的概率按先验密度加权，就得到

$$
P(K=k)=\int_0^1 P(K=k\mid p)\underbrace{1}_{p\text{ 的密度}}\,dp.
$$

这个积分可以靠排队算出来。把所有球从左到右排成一列。因为每个球的位置都是独立、均匀抽取的，重合的概率为 0，红球排在 $n+1$ 个位置中的哪一个都一样可能。红球左边恰好有 $k$ 个白球，就等于红球排在第 $k+1$ 位。于是

$$
P(K=k)=\binom nk\int_0^1p^k(1-p)^{n-k}\,dp=\frac1{n+1}.
$$

<span id="5-beta-function"></span>

## 5. Beta 函数

前面红球的 $n+1$ 个排序位置等可能，因此 $P(K=k)=1/(n+1)$。除以组合数得到 $\int_0^1p^k(1-p)^{n-k}dp=k!(n-k)!/(n+1)!$。

在上式中，令 $k = \alpha - 1$、$n - k = \beta - 1$，则 $n = \alpha + \beta - 2$。把积分变量换为 $t$，在正整数参数下得到：

$$
\int_0^1t^{\alpha-1}(1-t)^{\beta-1}\,dt
=\frac{(\alpha-1)!(\beta-1)!}{(\alpha+\beta-1)!}.
$$

小球计数给出了正整数情形。对于任意正实数 $\alpha,\beta$，有下面的 [Beta 积分恒等式](https://dlmf.nist.gov/5.12.E1)。

$$
B(\alpha,\beta)=\int_0^1 t^{\alpha-1}(1-t)^{\beta-1}dt
=\frac{\Gamma(\alpha)\Gamma(\beta)}{\Gamma(\alpha+\beta)}.
$$

这里的 $B(\alpha,\beta)$ 就是 Beta 函数。接下来 $\alpha$ 和 $\beta$ 都是形状参数，前面 Gamma 分布里的 $\beta$ 则表示速率。

<span id="6-beta-distribution"></span>

<span id="6-beta-分布与共轭先验"></span>

## 6. 用 Beta 分布更新未知成功率

用刚才的积分把 $p^{\alpha-1}(1-p)^{\beta-1}$ 归一化，就得到了 Beta 分布的密度。

$$
f(p)=\frac{p^{\alpha-1}(1-p)^{\beta-1}}{B(\alpha,\beta)},\qquad 0<p<1.
$$

当 $\alpha=\beta=1$ 时，这条曲线的高度处处为 1，正好是红球的均匀分布。一般情况下，Beta 分布的均值为 $\alpha/(\alpha+\beta)$。

现在反过来想。抛硬币之前，我们对 $p$ 的判断用先验分布 $\mathrm{Beta}(\alpha_0,\beta_0)$ 表示。抛了 $n$ 次，看到 $k$ 次正面，就可以比较不同的 $p$ 产生这份结果的可能性。这时固定 $k$ 和 $n$，把二项分布的公式看作 $p$ 的函数，就得到了似然。

按贝叶斯公式，先验密度和似然相乘，再归一化，就得到看完数据后的分布，也就是后验。先把与 $p$ 无关的常数略去，用 $\propto$ 表示成正比。

$$
f(p\mid k,n)\propto
\underbrace{p^{\alpha_0-1}(1-p)^{\beta_0-1}}_{\text{先验}}
\underbrace{p^k(1-p)^{n-k}}_{\text{似然}}
=p^{\alpha_0+k-1}(1-p)^{\beta_0+n-k-1}.
$$

把指数一合并，后验还是 Beta 分布，参数变成了 $(\alpha_0+k,\beta_0+n-k)$。**正面出现几次，就给第一个参数加几。反面出现几次，就给第二个参数加几。** 先验和后验属于同一个分布族，这叫[共轭](https://stats.stackexchange.com/questions/58564/help-me-understand-bayesian-prior-and-posterior-distributions/58792#58792)。单次试验的 Bernoulli 分布，以及描述等到首次成功、等到指定次数成功的几何分布和负二项分布，也可以用 Beta 做成功率的共轭先验。

开头那枚硬币的先验是 $\mathrm{Beta}(1,1)$。抛出两正一反后，后验变成了 $\mathrm{Beta}(3,2)$。给定 $p$ 时，下一次抛出正面的概率就是 $p$。现在还不知道 $p$，就按后验分布对它取平均。

$$
P(\text{下一次正面}\mid K=2,n=3)
=\mathbb E[p\mid K=2,n=3]
=\frac{1+2}{1+1+3}=\frac35.
$$

这个 $3/5$ 介于先验均值 $1/2$ 和样本频率 $2/3$ 之间。先验两个参数之和是 2，观测次数是 3，所以两者在平均值里的权重是 $2:3$。抛的次数越多，样本频率的分量就越重。

![Beta 先验、缩放后的二项似然和 Beta 后验](/images/llm-series/sourced/beta-conjugacy-bayesrules-original.png)

图里换了一组数。黄色先验是 $\mathrm{Beta}(45,55)$，均值为 0.45。选举民调中，50 人里有 30 人支持这位候选人，样本比例是 0.6。蓝色曲线是把似然缩放到总面积为 1 后画出来的。将它和黄色曲线相乘再归一化，得到绿色的后验 $\mathrm{Beta}(45+30,55+20)=\mathrm{Beta}(75,75)$。后验均值是 0.5，比起样本比例，它更靠近权重较大的先验均值。

<span id="7-multinomial-distribution"></span>

## 7. 多项分布

把硬币换成骰子，每次会出现六种结果中的一种。一般地，假设每次试验都恰好落在 $K$ 个类别中的一个，各类概率组成向量 $p=(p_1,\ldots,p_K)$，满足 $\sum_i p_i=1$。

独立试验 $n$ 次，记每个类别出现的次数为 $X_i$。多项分布描述这组计数，记作 $X\mid p\sim\operatorname{Multinomial}(n,p)$。给定一组非负整数 $x_i$，只要 $\sum_i x_i=n$，就有

$$
P(X_1=x_1,\ldots,X_K=x_K\mid p)
=\frac{n!}{\prod_i x_i!}\prod_i p_i^{x_i}
=\frac{\Gamma(n+1)}{\prod_i\Gamma(x_i+1)}\prod_i p_i^{x_i}.
$$

这里 $\prod$ 表示把各类别对应的项相乘。第二个等号只用了 $\Gamma(r+1)=r!$。下一节会解释阶乘系数为什么出现。

<span id="8-multinomial-distribution的另一种理解"></span>

<span id="8-多项分布的计数系数"></span>

## 8. 多项分布为什么要乘阶乘系数

想象有三个箱子 A、B、C。每个球独立地落入其中一个箱子，概率依次为 0.5、0.3、0.2。投 3 个球，最后的计数是 $(2,1,0)$，投球顺序可能是 AAB、ABA 或 BAA。这三种顺序各有 $0.5^2\times0.3$ 的概率，合起来就是 $3\times0.5^2\times0.3=0.225$。

一般地，给 $n$ 次投球排顺序，一共有 $n!$ 种排法。但落在同一个箱子里的 $x_i$ 个球互换顺序，看到的类别序列完全一样。所以要为每个箱子除以一个 $x_i!$，最后剩下的不同序列数就是 $n!/(x_1!\cdots x_K!)$。

<span id="9-dirichlet-distribution"></span>

<span id="9-dirichlet-分布与后验更新"></span>

## 9. 用 Dirichlet 分布更新多个类别的概率

刚才我们知道球落进每个箱子的概率。现在只看得到各箱里的球数，想反推概率向量 $p$，就可以像前面估计硬币的正面概率那样，先给 $p$ 选一个先验。

Dirichlet 分布给每一类配一个参数 $\alpha_i>0$，记作 $\boldsymbol\alpha=(\alpha_1,\ldots,\alpha_K)$。在所有 $p_i>0$ 且 $\sum_i p_i=1$ 的位置上，密度为

$$
f(p)=\frac{1}{B(\boldsymbol\alpha)}\prod_{i=1}^Kp_i^{\alpha_i-1},\qquad
B(\boldsymbol\alpha)=\frac{\prod_i\Gamma(\alpha_i)}{\Gamma(\sum_i\alpha_i)}.
$$

这里 $B(\boldsymbol\alpha)$ 是多元 Beta 函数，负责归一化。所有满足 $p_i\ge0$、$\sum_i p_i=1$ 的向量组成一个概率单纯形。三分类时，只要知道 $p_1$ 和 $p_2$，就能算出 $p_3=1-p_1-p_2$，所以用一个三角形就能画出全部可能的取值。一般地，积分时只需要 $K-1$ 个自由坐标，详见 [SciPy 定义](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.dirichlet.html)。

![三分类 Dirichlet 样本在概率三角形中的位置](/images/llm-series/sourced/dirichlet-berkeley.png)

图里每个蓝点都是从 $\mathrm{Dirichlet}(1,5,1)$ 抽出的一组概率 $(p_1,p_2,p_3)$。三个顶点各对应一类概率为 1。第二个参数最大，所以蓝点大多聚在右下角，也就是 $p_2$ 较大的地方。

把观察到的各类计数记作 $m=(m_1,\ldots,m_K)$，总数为 $n=\sum_i m_i$。这时多项分布给出的似然是

$$
P(X=m\mid p)=\frac{n!}{\prod_i m_i!}\prod_i p_i^{m_i}.
$$

和抛硬币时一样，把它乘上先验密度，再除以观察到这组计数的概率，就能得到后验。

$$
f(p\mid X=m)=\frac{P(X=m\mid p)f(p)}{P(X=m)}.
$$

分母要把所有可能的 $p$ 都考虑进去。把似然和先验相乘，$p_i$ 的指数从 $\alpha_i-1$ 变成了 $\alpha_i+m_i-1$。在概率单纯形 $\mathcal S$ 上对这部分积分，恰好得到 $B(\boldsymbol\alpha+m)$。因此

$$
P(X=m)=\int_{\mathcal S}P(X=m\mid p)f(p)\,\mathrm dp
=\frac{n!}{\prod_i m_i!}\frac{B(\boldsymbol\alpha+m)}{B(\boldsymbol\alpha)}.
$$

这里 $\boldsymbol\alpha+m$ 表示把每一类的计数加到对应参数上。代回贝叶斯公式，阶乘系数和 $B(\boldsymbol\alpha)$ 都约掉了。

$$
f(p\mid X=m)
=\frac{P(X=m\mid p)f(p)}{P(X=m)}
=\frac{1}{B(\boldsymbol\alpha+m)}\prod_i p_i^{\alpha_i+m_i-1}.
$$

这正是一个新的 Dirichlet 密度。

$$
p\mid X=m\sim\operatorname{Dirichlet}(\alpha_1+m_1,\ldots,\alpha_K+m_K).
$$

拿三个箱子的例子来说，如果从 $\mathrm{Dirichlet}(1,1,1)$ 出发，观察到 $(2,1,0)$ 后，后验就是 $\mathrm{Dirichlet}(3,2,1)$。第 $i$ 类的均值是该类参数除以参数总和，所以再投一个球，落进 A、B、C 的概率依次是 $3/6,2/6,1/6$。虽然前三个球都没进 C，后验预测仍然给 C 留下了 $1/6$ 的机会。

<span id="10-三种分布的直接联系"></span>

<span id="10-gammabeta-与-dirichlet-分布的直接联系"></span>

## 10. 从 Gamma 采样得到 Dirichlet 和 Beta

要生成一组总和为 1 的概率，可以先独立抽取 $K$ 个正数，再各自除以它们的总和。只要这些正数来自速率相同的 Gamma 分布，结果就服从 Dirichlet 分布。

$$
Y_i\sim\mathrm{Gamma}(\alpha_i,\text{rate}=\beta),\qquad
p_i=\frac{Y_i}{\sum_jY_j}
\quad\Longrightarrow\quad
p\sim\mathrm{Dirichlet}(\boldsymbol\alpha).
$$

共同的尺度在分子、分母中抵消了，所以取 $\beta=1$ 就行。具体实现可以看 [NumPy 的采样说明](https://numpy.org/doc/stable/reference/random/generated/numpy.random.Generator.dirichlet.html)。

只用两个箱子时，$p_2=1-p_1$。代入 Dirichlet 密度就得到 $p_1^{\alpha_1-1}(1-p_1)^{\alpha_2-1}/B(\alpha_1,\alpha_2)$。也就是说，$Y_1/(Y_1+Y_2)$ 恰好服从 $\mathrm{Beta}(\alpha_1,\alpha_2)$。这又回到了开头的硬币。

如果面对的是几台老虎机，每台机器都有各自的成功率，几台机器甚至可能同时有很高的成功率。这时可以给每台机器单独建一个 Beta 模型。怎么从这些模型里抽样、决定下一轮试哪一台，见[用 Thompson Sampling 选择老虎机](/posts/2024-04-11-sampling-method/)。

<span id="reference"></span>

## 参考资料

[1] [https://zhuanlan.zhihu.com/p/37976562](https://zhuanlan.zhihu.com/p/37976562)

[2] [https://zhuanlan.zhihu.com/p/69606875](https://zhuanlan.zhihu.com/p/69606875)

[3] [https://readmedium.com/en/https:/towardsdatascience.com/dirichlet-distribution-the-underlying-intuition-and-python-implementation-59af3c5d3ca2](https://readmedium.com/en/https:/towardsdatascience.com/dirichlet-distribution-the-underlying-intuition-and-python-implementation-59af3c5d3ca2)

<details class="image-credits" data-pagefind-ignore>
<summary>配图来源与许可</summary>

1. [SciPy Gamma 示例](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.gamma.html)，SciPy Developers，[BSD 许可](/images/llm-series/sourced/scipy-license.txt)。
2. [《Bayes Rules!》第 3 章](https://www.bayesrulesbook.com/chapter-3.html)，Alicia A. Johnson、Miles Q. Ott、Mine Dogucu，[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)。[原图链接](https://www.bayesrulesbook.com/bookdown_files/figure-html/post-election-ch3-1.png)。
3. [UC Berkeley Stat 238，Lab 5](https://stat238.berkeley.edu/spring-2026/lab05/)，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。

</details>
