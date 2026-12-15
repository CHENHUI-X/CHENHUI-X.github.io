---
title: 从抛硬币到多分类：理解 Gamma、Beta 与 Dirichlet 分布
published: 2024-04-10
description: 从硬币正面概率的估计出发，推导 Beta 与 Dirichlet 分布的后验更新公式，并说明如何通过 Gamma 分布生成这两种分布的样本。
category: Mathematics
tags:
- machine learning
- mathematics
- reinforcement learning
draft: false
---

<span id="0-前言"></span>

<span id="0-分布描述的是次数还是概率"></span>

<span id="0-成功了几次成功率又是多少"></span>

## 0. 从观测到的成功次数估计成功概率

一枚硬币抛了 3 次，出现 2 次正面、1 次反面。下一次抛掷时，正面朝上的概率是多少？

如果已知硬币是公平的，且各次抛掷相互独立，答案就是 $1/2$。但如果这枚硬币的正面概率 $p$ 未知，我们就需要根据观测结果估计它。

- 直接用样本频率估计，得到 $2/3$。
- 如果观测前认为 $p$ 在 0 到 1 之间均匀分布，采用贝叶斯方法预测下一次的结果，得到 $(2+1)/(3+2)=3/5$。

两个结果的差别在于，第二种方法还考虑了观测前对 $p$ 的判断，也就是先验分布。它给正面和反面各增加了 1 的权重。随着抛掷次数增加，这两份权重对结果的影响会逐渐减小。

要理解分子和分母为什么分别加 1 和 2，关键是区分两个方向的计算。

| 已知条件 | 希望估计的量 | 抛硬币时使用的分布 | 推广到多个类别 |
| --- | --- | --- | --- |
| 各种结果的概率 | 每种结果出现的次数 | 二项分布 | 多项分布 |
| 每种结果出现的次数与先验分布 | 各种结果的概率 | Beta 分布 | Dirichlet 分布 |

这两行看似相反的计算，都用到了 Gamma 函数。它既能表示计数时出现的阶乘，也能帮助我们将关于未知概率的函数归一化，得到概率密度。

<span id="1-gamma-function"></span>

<span id="1-gamma-函数"></span>

## 1. Gamma 函数与阶乘的关系

在排列组合中，$3!=3\times2\times1=6$。Gamma 函数也能给出这个结果，只是需要将输入设为 4，即 $\Gamma(4)=3!$。要理解为什么输入相差 1，可以从 Gamma 函数的定义出发。对于 $\alpha>0$，有

$$
\Gamma(\alpha)=\int_0^\infty t^{\alpha-1}e^{-t}\,dt.
$$

为了找出相邻两个函数值之间的关系，对 $\Gamma(\alpha+1)$ 做分部积分。取 $u=t^\alpha$、$dv=e^{-t}dt$，则

$$
\begin{aligned}
\Gamma(\alpha+1)
&=\left[-t^\alpha e^{-t}\right]_0^\infty\\
&\quad+\alpha\int_0^\infty t^{\alpha-1}e^{-t}\,dt\\
&=\alpha\Gamma(\alpha).
\end{aligned}
$$

由于 $\alpha>0$，边界项在 0 和无穷大处都趋于 0，剩下的积分就是 $\Gamma(\alpha)$。因此，每将参数增加 1，函数值就乘以原来的参数 $\alpha$。从 $\Gamma(1)=\int_0^\infty e^{-t}dt=1$ 开始递推，得到

$$
\begin{aligned}
\Gamma(4)&=3\Gamma(3)=3\times2\Gamma(2)\\
&=3\times2\times1\Gamma(1)=6.
\end{aligned}
$$

一般地，正整数 $n$ 满足 $\Gamma(n)=(n-1)!$。后面把阶乘改写为 Gamma 函数时，常用的是等价写法 $n!=\Gamma(n+1)$。

<span id="2-gamma-distribution"></span>

<span id="2-gamma-分布"></span>

## 2. 从 Gamma 函数推导 Gamma 分布的概率密度

一条非负曲线要成为概率密度，曲线下的总面积必须等于 1。上一节已经算出，当 $\alpha=4$ 时，曲线 $t^3e^{-t}$ 在正半轴上与横轴围成的面积为 6。把每个位置的函数值都除以 6，保持曲线的相对形状不变，总面积就变成了 1。这一步称为归一化。

推广到任意 $\alpha>0$，将 $t^{\alpha-1}e^{-t}$ 除以它的积分 $\Gamma(\alpha)$，得到

$$
1=\int_0^\infty\frac{t^{\alpha-1}e^{-t}}{\Gamma(\alpha)}\,dt.
$$

令随机变量 $T$ 的密度等于归一化后的被积函数，它就服从速率为 1 的 Gamma 分布。

$$
f_T(t)=\frac{t^{\alpha-1}e^{-t}}{\Gamma(\alpha)},\qquad t>0,\quad\alpha>0.
$$

接下来调整分布的尺度。例如，将每个样本值减半，原来处于 $[2,4]$ 内的样本就落在 $[1,2]$ 内。区间宽度减半，区间内的概率却保持不变，因此密度需要相应地增大到原来的两倍。

一般地，令 $X=T/\beta$，其中 $\beta>0$。由于 $x=t/\beta$，在积分中作变量替换时，除了代入 $t=\beta x$，还需要代入 $dt=\beta\,dx$。对于 $x>0$，有

$$
\begin{aligned}
f_X(x)&=\frac{(\beta x)^{\alpha-1}e^{-\beta x}}{\Gamma(\alpha)}\cdot\beta\\
&=\frac{\beta^\alpha}{\Gamma(\alpha)}x^{\alpha-1}e^{-\beta x}.
\end{aligned}
$$

原来的幂次项贡献 $\beta^{\alpha-1}$，区间宽度的变化又引入一个 $\beta$，两者相乘就得到 $\beta^\alpha$。

在这个公式中，$\alpha$ 是形状参数，$\beta$ 是速率参数。均值为 $\alpha/\beta$，方差为 $\alpha/\beta^2$。仍取 $\alpha=4$，如果将速率从 1 调到 2，均值就从 4 降至 2，方差从 4 降至 1。[SciPy](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.gamma.html) 使用尺度参数 `scale=1/beta`，因此这两种情况应分别传入 1 和 0.5。

![Gamma 分布理论密度与随机样本的直方图](/images/llm-series/sourced/gamma-official.png)

图中采用 SciPy 示例的参数 $\alpha=1.99$、$\beta=1$。红线和黑线是同一条理论密度曲线，分别用 SciPy 的两种写法计算。浅蓝色直方图来自 1000 个随机样本，大部分样本集中在左侧，右侧有一条较长的尾部。

<span id="3-binomial-distribution"></span>

<span id="3-二项分布"></span>

## 3. 二项分布如何描述独立试验中的成功次数

回到开头的硬币。先假设每次正面朝上的概率 $p$ 已知，各次抛掷相互独立。抛掷 3 次，恰好出现 2 次正面的顺序有三种，即正正反、正反正、反正正。每一种顺序的概率都是 $p^2(1-p)$，所以总概率为 $3p^2(1-p)$。

若将正面朝上记为成功，独立抛掷 $n$ 次，恰好成功 $k$ 次的顺序就有 $\binom{n}{k}=n!/[k!(n-k)!]$ 种。成功次数 $K$ 服从二项分布，对于 $k=0,\ldots,n$，有

$$
P(K=k\mid p)=\binom{n}{k}p^k(1-p)^{n-k}.
$$

对于一枚公平硬币，代入 $n=3$、$k=2$、$p=1/2$，得到 $P(K=2\mid p=1/2)=3\times(1/2)^2\times(1/2)=3/8$。这里的 $3/8$ 是三次抛掷中恰好出现两次正面的概率，单次抛掷出现正面的概率仍是 $1/2$。

<span id="4-binomial-distribution-的另一个理解"></span>

<span id="4-用小球位置理解二项分布"></span>

## 4. 成功概率服从均匀分布时，成功次数如何分布

现在只改变一个条件。我们从 $[0,1]$ 上的均匀分布中抽取一次 $p$，随后三次抛掷都使用这个 $p$。此时恰好出现两次正面的概率会从 $3/8$ 变为 $1/4$。这个结果可以通过小球的位置直观地推导出来。

在一条长度为 1 的线段上随机放置一个红球和三个白球，各球的位置独立且均匀分布。将红球的位置记为 $p$，白球落在红球左侧就算一次成功。由于红球左侧线段的长度为 $p$，每个白球成功的条件概率正好是 $p$。

从左到右排列四个球，红球排在四个位置上的概率相同。恰好有两个白球在红球左侧，等价于红球排在第三位，所以概率为 $1/4$。

将白球数从 3 推广到 $n$，给定红球的位置 $p$ 后，左侧白球数 $K$ 仍服从二项分布。对于 $k=0,\ldots,n$，有

$$
P(K=k\mid p)=\binom{n}{k}p^k(1-p)^{n-k}.
$$

如果红球位置未知，就需要对所有可能的位置取平均。这里 $p$ 服从均匀分布，密度恒为 1，因此

$$
P(K=k)=\int_0^1 P(K=k\mid p)\underbrace{1}_{p\text{ 的密度}}\,dp.
$$

另一方面，红球在 $n+1$ 个位置上的概率相等。红球左侧恰好有 $k$ 个白球，等价于红球排在第 $k+1$ 位。将积分和排序这两种计算方式结合起来，得到

$$
\begin{aligned}
P(K=k)&=\binom nk\int_0^1p^k(1-p)^{n-k}\,dp\\
&=\frac1{n+1}.
\end{aligned}
$$

<span id="5-beta-function"></span>

<span id="5-beta-函数"></span>

## 5. 从二项分布的积分推导 Beta 函数

这个结果还能帮我们计算一类积分。仍取 $n=3$、$k=2$，根据上一节的结论，$3\int_0^1p^2(1-p)\,dp=1/4$，因此曲线 $p^2(1-p)$ 下的面积为 $1/12$。这意味着，只要将这条曲线乘以 12，就能得到一个关于 $p$ 的概率密度。

一般地，将 $P(K=k)=1/(n+1)$ 除以对应的组合数，得到

$$
\begin{aligned}
\int_0^1p^k(1-p)^{n-k}\,dp
&=\frac{1}{(n+1)\binom nk}\\
&=\frac{k!(n-k)!}{(n+1)!}.
\end{aligned}
$$

为了与 Gamma 函数的参数形式保持一致，令 $k=\alpha-1$、$n-k=\beta-1$，于是 $n=\alpha+\beta-2$。将积分变量改记为 $t$，对正整数 $\alpha,\beta$ 有

$$
\int_0^1t^{\alpha-1}(1-t)^{\beta-1}\,dt
=\frac{(\alpha-1)!(\beta-1)!}{(\alpha+\beta-1)!}.
$$

利用 $\Gamma(n)=(n-1)!$，可以将右侧的阶乘改写成 Gamma 函数。这个关系还可以推广到任意正实数 $\alpha,\beta$，即 [Beta 积分恒等式](https://dlmf.nist.gov/5.12.E1)。

$$
\begin{aligned}
B(\alpha,\beta)&=\int_0^1t^{\alpha-1}(1-t)^{\beta-1}\,dt\\
&=\frac{\Gamma(\alpha)\Gamma(\beta)}{\Gamma(\alpha+\beta)}.
\end{aligned}
$$

上述积分定义了 Beta 函数 $B(\alpha,\beta)$。例如，$B(3,2)=\Gamma(3)\Gamma(2)/\Gamma(5)=2!\times1!/4!=1/12$，与本节开头的计算一致。这里的 $\alpha,\beta$ 都是形状参数，第 2 节 Gamma 分布中的 $\beta$ 则表示速率。

<span id="6-beta-distribution"></span>

<span id="6-beta-分布与共轭先验"></span>

<span id="6-用-beta-分布更新未知成功率"></span>

## 6. 如何根据观测结果更新成功概率的 Beta 分布

将 $p^{\alpha-1}(1-p)^{\beta-1}$ 除以曲线下的总面积 $B(\alpha,\beta)$，得到的就是 Beta 分布的密度。

$$
f(p)=\frac{p^{\alpha-1}(1-p)^{\beta-1}}{B(\alpha,\beta)},\qquad 0<p<1.
$$

Beta 分布的均值为 $\alpha/(\alpha+\beta)$。当 $\alpha=\beta=1$ 时，密度恒为 1，正是红球位置所服从的均匀分布。

现在固定观测结果，即 3 次抛掷出现 2 次正面。二项分布中的 $3p^2(1-p)$ 就变成了关于未知参数 $p$ 的函数，称为似然函数。它描述的是在不同的 $p$ 下，出现同一组观测结果的可能性。

根据贝叶斯公式，将似然与先验密度相乘，再归一化，就得到后验密度。对于均匀先验，先验密度恒为 1，所以乘积仍为 $3p^2(1-p)$。第 4 节已经算出它的积分为 $1/4$，于是

$$
\begin{aligned}
f(p\mid K=2,n=3)&=\frac{3p^2(1-p)}{1/4}\\
&=12p^2(1-p).
\end{aligned}
$$

将它与上面的 Beta 密度对照，$p$ 的指数为 $2=3-1$，$1-p$ 的指数为 $1=2-1$，所以后验分布为 $\mathrm{Beta}(3,2)$。

如果先验改为 $\mathrm{Beta}(\alpha_0,\beta_0)$，观测结果改为 $n$ 次中出现 $k$ 次正面，同样只需观察两个指数如何变化。用 $\propto$ 表示成正比，省略与 $p$ 无关的系数后，有

$$
\begin{aligned}
&f(p\mid k,n)\\
&\propto
\underbrace{p^{\alpha_0-1}(1-p)^{\beta_0-1}}_{\text{先验}}
\underbrace{p^k(1-p)^{n-k}}_{\text{似然}}\\
&=p^{\alpha_0+k-1}(1-p)^{\beta_0+n-k-1}.
\end{aligned}
$$

合并指数后，后验仍服从 Beta 分布，其参数为 $(\alpha_0+k,\beta_0+n-k)$。也就是说，**第一个参数增加正面出现的次数，第二个参数增加反面出现的次数。** 对于给定的似然函数，如果先验和后验属于同一个分布族，就称这种先验为[共轭先验](https://stats.stackexchange.com/questions/58564/help-me-understand-bayesian-prior-and-posterior-distributions/58792#58792)。Beta 分布也可以作为 Bernoulli 分布、几何分布和负二项分布中成功概率的共轭先验。

有了后验分布，就能预测下一次抛掷的结果。给定 $p$，下一次抛出正面的概率就是 $p$。当 $p$ 未知时，需要按后验分布对它取平均。代入刚才由均匀先验 $\mathrm{Beta}(1,1)$ 更新得到的 $\mathrm{Beta}(3,2)$，可得

$$
\begin{aligned}
&P(\text{下一次正面}\mid K=2,n=3)\\
&=\mathbb E[p\mid K=2,n=3]\\
&=\frac{1+2}{1+1+3}=\frac35.
\end{aligned}
$$

如果保持正面出现的频率为 $2/3$，只改变抛掷次数，先验对结果的影响会更加直观。

| 观测结果 | 后验分布 | 下一次出现正面的预测概率 |
| --- | --- | --- |
| 尚未抛掷 | $\mathrm{Beta}(1,1)$ | $1/2=0.5$ |
| 3 次中有 2 次正面 | $\mathrm{Beta}(3,2)$ | $3/5=0.6$ |
| 30 次中有 20 次正面 | $\mathrm{Beta}(21,11)$ | $21/32=0.65625$ |

例如，$3/5$ 可以写成 $[2\times(1/2)+3\times(2/3)]/(2+3)$，即先验均值与样本频率的加权平均。先验均值 $1/2$ 的权重固定为 2，样本频率 $2/3$ 的权重则等于抛掷次数。因此，抛掷次数越多，预测概率就越接近样本频率。

![Beta 先验、缩放后的二项似然和 Beta 后验](/images/llm-series/sourced/beta-conjugacy-bayesrules-original.png)

上图用选举民调展示同样的加权关系。横轴 $\pi$ 是候选人的支持率。黄色曲线表示先验分布 $\mathrm{Beta}(45,55)$，均值为 0.45。50 位受访者中有 30 人支持这位候选人，样本支持率为 0.6。为了方便比较，蓝色的似然曲线已缩放至总面积为 1。

将黄色曲线和蓝色曲线逐点相乘并归一化，就得到绿色的后验分布 $\mathrm{Beta}(45+30,55+20)=\mathrm{Beta}(75,75)$。先验权重为 $45+55=100$，正好是本次样本量的两倍。因此，后验均值为 $(100\times0.45+50\times0.6)/150=0.5$，更接近先验均值。

<span id="7-multinomial-distribution"></span>

<span id="7-多项分布"></span>

## 7. 从二项分布推广到多项分布

抛硬币时，只要记录正面出现的次数，就能推算出反面出现的次数。如果每次把一个球投入 A、B、C 三个箱子中的一个，只记录 A 箱中的球数，就无法区分其余的球落入了 B 箱还是 C 箱。这时需要同时描述三个箱子中球数的分布。

设每次投球相互独立，落入三个箱子的概率依次为 0.5、0.3、0.2。独立投球 3 次后，我们想计算三个箱子中的球数恰好为 $(2,1,0)$ 的概率。

把箱子的数量推广到 $K$ 个，各箱的概率组成向量 $p=(p_1,\ldots,p_K)$，其中 $\sum_i p_i=1$。投 $n$ 个球，记第 $i$ 个箱子中的球数为 $X_i$，则计数向量服从多项分布 $X\mid p\sim\operatorname{Multinomial}(n,p)$。对于满足 $\sum_i x_i=n$ 的非负整数 $x_1,\ldots,x_K$，有

$$
\begin{aligned}
&P(X_1=x_1,\ldots,X_K=x_K\mid p)\\
&=\frac{n!}{\prod_i x_i!}\prod_i p_i^{x_i}\\
&=\frac{\Gamma(n+1)}{\prod_i\Gamma(x_i+1)}\prod_i p_i^{x_i}.
\end{aligned}
$$

其中，$\prod$ 表示对各类别的相应项求积，第二个等号利用了 $\Gamma(r+1)=r!$。代入三个箱子的概率与计数，就能把上式拆成两个直观的部分。

$$
\begin{aligned}
&P\bigl(X=(2,1,0)\mid p\bigr)\\
&=\underbrace{\frac{3!}{2!\,1!\,0!}}_{\text{顺序数}}
\underbrace{0.5^2\times0.3\times0.2^0}_{\text{每种顺序的概率}}\\
&=3\times0.075=0.225.
\end{aligned}
$$

<span id="8-multinomial-distribution的另一种理解"></span>

<span id="8-多项分布的计数系数"></span>

<span id="8-多项分布为什么要乘阶乘系数"></span>

## 8. 多项分布中的阶乘系数是如何得到的

计数 $(2,1,0)$ 对应 AAB、ABA、BAA 三种投球顺序。为了理解为什么系数是 3，可以暂时将落入 A 箱的两个球区分为 $A_1$ 和 $A_2$。这时共有 $3!=6$ 种排列方式，但 $A_1A_2B$ 和 $A_2A_1B$ 对应的箱子序列都是 AAB。其他两种顺序也各被重复计算了一次，所以实际只有 $3!/2!=3$ 种。

同理，落入第 $i$ 个箱子的 $x_i$ 个球互换位置，不会改变记录下来的类别序列。因此，总排列数 $n!$ 要依次除以每个箱子内部的排列数 $x_i!$，最终得到 $n!/(x_1!\cdots x_K!)$。

<span id="9-dirichlet-distribution"></span>

<span id="9-dirichlet-分布与后验更新"></span>

<span id="9-用-dirichlet-分布更新多个类别的概率"></span>

## 9. 使用 Dirichlet 分布估计多个类别的概率

现在假设我们只知道三个箱子中的球数为 $(2,1,0)$，不知道每个球落入各箱的概率。与抛硬币时一样，可以为未知概率选取一个先验，再根据观测到的次数更新参数。

由于 $p_1+p_2+p_3=1$，知道其中两个概率，就能算出第三个。Dirichlet 分布用一组参数描述整个概率向量，保留了这个约束。其更新方式与 Beta 分布相同，**每个类别的后验参数都等于先验参数加上该类的观测次数**。

例如，采用先验 $\mathrm{Dirichlet}(1,1,1)$，观测到 $(2,1,0)$ 后，得到后验 $\mathrm{Dirichlet}(3,2,1)$。将每个后验参数除以参数总和 $3+2+1=6$，便得到该类概率的后验均值，也就是下一次投球落入该箱的预测概率。

| 箱子 | 先验参数 | 本次观测的球数 | 后验参数 | 下一次落入该箱的概率 |
| --- | --- | --- | --- | --- |
| A | 1 | 2 | 3 | $3/6$ |
| B | 1 | 1 | 2 | $2/6$ |
| C | 1 | 0 | 1 | $1/6$ |

即使前三个球都没有落入 C 箱，它对应的先验参数 1 仍保留在后验中，因此下一次落入 C 箱的预测概率为 $1/6$。

下面从密度公式推导这个更新规则。设 $K$ 个类别的形状参数为 $\boldsymbol\alpha=(\alpha_1,\ldots,\alpha_K)$，每个 $\alpha_i>0$。在 $p_i>0$ 且 $\sum_i p_i=1$ 的范围内，Dirichlet 分布的密度为

$$
\begin{aligned}
f(p)&=\frac{1}{B(\boldsymbol\alpha)}\prod_{i=1}^Kp_i^{\alpha_i-1},\\
B(\boldsymbol\alpha)&=\frac{\prod_i\Gamma(\alpha_i)}{\Gamma(\sum_i\alpha_i)}.
\end{aligned}
$$

这里的多元 Beta 函数 $B(\boldsymbol\alpha)$ 是归一化常数。所有满足 $p_i\ge0$、$\sum_i p_i=1$ 的向量构成一个概率单纯形 $\mathcal S$。计算积分时，由于最后一个概率可以由其余概率确定，只需对 $K-1$ 个自由坐标积分，详见 [SciPy 定义](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.dirichlet.html)。

![三分类 Dirichlet 样本在概率三角形中的位置](/images/llm-series/sourced/dirichlet-berkeley.png)

三分类时，这个单纯形就是上图中的三角形。每个蓝点表示一整组概率 $(p_1,p_2,p_3)$，三个顶点分别对应某一类概率为 1 的情形。图中使用的是 $\mathrm{Dirichlet}(1,5,1)$，第二类概率的均值为 $5/7$，所以样本主要集中在右下角的顶点 $p_2=1$ 附近。

要从先验得到后验，先将观测到的次数记作 $m=(m_1,\ldots,m_K)$，其中 $n=\sum_i m_i$。固定这组计数后，多项分布给出的似然函数为

$$
P(X=m\mid p)=\frac{n!}{\prod_i m_i!}\prod_i p_i^{m_i}.
$$

将似然乘以先验密度，再除以这组观测结果出现的概率，得到贝叶斯公式。

$$
f(p\mid X=m)=\frac{P(X=m\mid p)f(p)}{P(X=m)}.
$$

在分子中，先验为第 $i$ 类提供因子 $p_i^{\alpha_i-1}$，似然提供因子 $p_i^{m_i}$，相乘后得到 $p_i^{\alpha_i+m_i-1}$。这一步已经解释了观测次数为什么直接加到对应的参数上。

剩下的分母负责归一化。对所有可能的 $p$ 积分时，与 $p$ 无关的系数可以提出积分号。其余各项的积分恰好是多元 Beta 函数 $B(\boldsymbol\alpha+m)$，因此

$$
\begin{aligned}
P(X=m)&=\int_{\mathcal S}P(X=m\mid p)f(p)\,\mathrm dp\\
&=\frac{n!}{\prod_i m_i!}\frac{B(\boldsymbol\alpha+m)}{B(\boldsymbol\alpha)}.
\end{aligned}
$$

代回贝叶斯公式，分子和分母中的阶乘系数与 $B(\boldsymbol\alpha)$ 相互抵消，得到

$$
\begin{aligned}
f(p\mid X=m)&=\frac{P(X=m\mid p)f(p)}{P(X=m)}\\
&=\frac{1}{B(\boldsymbol\alpha+m)}\prod_i p_i^{\alpha_i+m_i-1}.
\end{aligned}
$$

这正是 Dirichlet 分布的密度。后验参数向量为 $\boldsymbol\alpha+m=(\alpha_1+m_1,\ldots,\alpha_K+m_K)$，因此

$$
p\mid X=m\sim\operatorname{Dirichlet}(\boldsymbol\alpha+m).
$$

<span id="10-三种分布的直接联系"></span>

<span id="10-gammabeta-与-dirichlet-分布的直接联系"></span>

<span id="10-从-gamma-采样得到-dirichlet-和-beta"></span>

## 10. 如何从 Gamma 分布生成 Dirichlet 和 Beta 分布的样本

上一节计算了下一次投球落入各箱的预测概率。如果想进一步了解三个概率各自的波动范围，可以从后验分布 $\mathrm{Dirichlet}(3,2,1)$ 中反复抽取概率向量。

一种直接的做法是分别从形状参数为 3、2、1 且速率相同的 Gamma 分布中独立抽取一个样本，再将每个样本除以三者之和。推广到 $K$ 类，有

$$
\begin{gathered}
Y_i\sim\mathrm{Gamma}(\alpha_i,\text{rate}=\beta),\\
p_i=\frac{Y_i}{\sum_jY_j}
\quad\Longrightarrow\quad
p\sim\mathrm{Dirichlet}(\boldsymbol\alpha).
\end{gathered}
$$

假设某次抽到的三个数为 4、3、1，归一化后得到 $(4/8,3/8,1/8)$。根据第 2 节的变量替换，将三个 Gamma 分布的速率都提高一倍，可以通过把这组样本同时缩小一半来实现。此时 $(2,1.5,0.5)$ 除以总和 4，仍然得到相同的概率向量。共同的尺度因子会在分子和分母中抵消，因此实际采样时可以直接取 $\beta=1$。具体实现可参考 [NumPy 的采样说明](https://numpy.org/doc/stable/reference/random/generated/numpy.random.Generator.dirichlet.html)。

当类别数为 2 时，$p_2=1-p_1$。代入 Dirichlet 密度公式，得到 $p_1^{\alpha_1-1}(1-p_1)^{\alpha_2-1}/B(\alpha_1,\alpha_2)$，这正是 Beta 分布的密度。要从开头那枚硬币的后验 $\mathrm{Beta}(3,2)$ 中采样，只需独立抽取形状参数为 3 和 2、速率相同的两个 Gamma 样本 $Y_1,Y_2$，再计算 $Y_1/(Y_1+Y_2)$。

对于同一枚硬币，正反两面的概率之和为 1。如果换成多台老虎机，每台机器都有各自的成功率，机器之间没有这样的约束，就可以分别用 Beta 分布建模。具体如何从这些后验分布中采样并据此决定下一轮选择哪台机器，见[用 Thompson Sampling 选择老虎机](/posts/2024-04-11-sampling-method/)。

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
