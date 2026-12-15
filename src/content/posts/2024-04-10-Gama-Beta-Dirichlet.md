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

一枚硬币连续抛掷 3 次，其中 2 次正面朝上。下一次抛掷时，正面朝上的概率是多少？

如果已知硬币是公平的，每次抛掷又相互独立，那么前 3 次的结果不会影响下一次抛掷，答案仍然是 $1/2$。但如果我们事先不知道这枚硬币是否均匀，就需要根据已有的观测结果估计正面概率。最直接的估计是正面出现的频率 $2/3$。如果采用贝叶斯方法，并假设观测前正面概率在 0 到 1 之间均匀分布，那么下一次出现正面的预测概率为 $3/5$。

要理解这两个估计值的差异，需要区分**成功次数**和**成功概率**。给定成功概率，可以用二项分布计算成功次数的分布。反过来，给定观测到的成功次数，可以用 Beta 分布描述我们对未知成功概率的判断。当一次试验有多个可能的结果时，这两个问题就分别对应多项分布和 Dirichlet 分布。

这几种分布的公式中都能见到 Gamma 函数。它一方面与计算排列组合时用到的阶乘有关，另一方面又能帮助我们求出概率密度的归一化常数。下面从这两点出发，再回到硬币的例子。

<span id="1-gamma-function"></span>

<span id="1-gamma-函数"></span>

## 1. Gamma 函数与阶乘的关系

对于任意 $\alpha>0$，Gamma 函数定义为以下积分，其中 $t$ 是积分变量。

$$
\Gamma(\alpha)=\int_0^\infty t^{\alpha-1}e^{-t}\,dt.
$$

Gamma 函数与阶乘之间的联系，可以从它的递推关系推导出来。对 $\Gamma(\alpha+1)$ 做分部积分，令 $u=t^\alpha$、$dv=e^{-t}dt$，可得

$$
\Gamma(\alpha+1)
=\left[-t^\alpha e^{-t}\right]_0^\infty
+\alpha\int_0^\infty t^{\alpha-1}e^{-t}\,dt
=\alpha\Gamma(\alpha).
$$

由于 $\alpha>0$，$t$ 趋近于 0 或无穷大时，边界项都趋于 0，因此 $\Gamma(\alpha+1)=\alpha\Gamma(\alpha)$。再由 $\Gamma(1)=\int_0^\infty e^{-t}dt=1$，可以依次求出各个正整数对应的函数值。例如，$\Gamma(4)=3\times2\times1=6$。一般地，对任意正整数 $n$，都有 $\Gamma(n)=(n-1)!$。

<span id="2-gamma-distribution"></span>

<span id="2-gamma-分布"></span>

## 2. 从 Gamma 函数推导 Gamma 分布的概率密度

对于连续型随机变量，落在某个区间内的概率等于密度曲线在该区间下方的面积。因此，要将一条非负曲线转化为概率密度，关键是让曲线下的总面积等于 1。

以上一节的被积函数 $t^{\alpha-1}e^{-t}$ 为例，它在正半轴上的积分恰好等于 $\Gamma(\alpha)$。将函数值除以这个积分，就完成了归一化。

$$
1=\int_0^\infty\frac{t^{\alpha-1}e^{-t}}{\Gamma(\alpha)}\,dt.
$$

归一化后的被积函数就是速率参数为 1 的 Gamma 分布的概率密度。

$$
f_T(t)=\frac{t^{\alpha-1}e^{-t}}{\Gamma(\alpha)},\qquad t>0,\quad\alpha>0.
$$

为了调整随机变量的取值尺度，令 $X=T/\beta$，其中 $\beta>0$。在上面的积分中作变量替换 $t=\beta x$，同时代入 $dt=\beta\,dx$，便得到 $X$ 的概率密度。

$$
f_X(x)=\frac{(\beta x)^{\alpha-1}e^{-\beta x}}{\Gamma(\alpha)}\cdot\beta
=\frac{\beta^\alpha}{\Gamma(\alpha)}x^{\alpha-1}e^{-\beta x},\qquad x>0.
$$

这里容易忽略的是微分项 $dt$ 引入的因子 $\beta$。由 $x=t/\beta$ 可知，横轴上对应区间的宽度变成原来的 $1/\beta$。为了保持区间内的概率不变，密度需要相应地乘以 $\beta$，这也解释了最终公式中 $\beta^\alpha$ 的来源。

在这个公式中，$\alpha$ 是形状参数，$\beta$ 是速率参数，分布的均值为 $\alpha/\beta$，方差为 $\alpha/\beta^2$。例如，保持 $\alpha$ 不变，将速率提高一倍，均值就会减半。[SciPy](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.gamma.html) 使用的是速率的倒数，即尺度参数，因此调用时应设置 `scale=1/beta`。

![Gamma 分布理论密度与随机样本的直方图](/images/llm-series/sourced/gamma-official.png)

如图所示，当 $\alpha=1.99$、$\beta=1$ 时，Gamma 分布的密度曲线呈右偏形态，大部分样本集中在取值较小的区域。图中红线和黑线分别由 SciPy 的两种调用方式得到，两条理论密度曲线重合。浅蓝色直方图则由 1000 个随机抽取的样本绘制而成。

<span id="3-binomial-distribution"></span>

<span id="3-二项分布"></span>

## 3. 二项分布如何描述独立试验中的成功次数

回到抛硬币的例子。我们将正面朝上记为一次成功，假设各次抛掷相互独立，且每次出现正面的概率都为 $p$。那么，独立抛掷 $n$ 次后，正面出现的次数 $K$ 服从二项分布。

$$
P(K=k\mid p)=\binom{n}{k}p^k(1-p)^{n-k},\qquad k=0,\ldots,n.
$$

其中，组合数 $\binom{n}{k}=n!/[k!(n-k)!]$ 表示从 $n$ 次抛掷中选出 $k$ 次出现正面，共有多少种不同的选择。例如，抛掷 3 次恰好出现 2 次正面，对应正正反、正反正、反正正三种顺序。每种顺序出现的概率都是 $p^2(1-p)$，因此总概率为 $3p^2(1-p)$。

<span id="4-binomial-distribution-的另一个理解"></span>

<span id="4-用小球位置理解二项分布"></span>

## 4. 成功概率服从均匀分布时，成功次数如何分布

上一节将成功概率 $p$ 视为已知常数。如果 $p$ 本身服从均匀分布，成功次数的分布会发生什么变化？我们可以通过小球在一条线段上的相对位置来理解。

在长度为 1 的线段上随机放置一个红球和 $n$ 个白球，各球的位置相互独立，且都服从 $[0,1]$ 上的均匀分布。给定红球的位置 $p$，每个白球落在红球左侧的概率就等于左侧线段的长度 $p$。因此，红球左侧的白球数 $K$ 在给定 $p$ 的条件下服从二项分布。

$$
P(K=k\mid p)=\binom nk p^k(1-p)^{n-k},\qquad k=0,\ldots,n.
$$

由于红球的位置也是随机的，这个实验相当于给未知成功概率 $p$ 选取了一个密度为 1 的均匀先验。要计算红球左侧恰好有 $k$ 个白球的概率，需要将不同位置下的条件概率按先验密度加权积分。

$$
P(K=k)=\int_0^1 P(K=k\mid p)\underbrace{1}_{p\text{ 的密度}}\,dp.
$$

这个积分可以借助小球的排列顺序直接求出。由于所有球的位置独立且服从同一连续分布，任意两个球重合的概率为 0，红球出现在 $n+1$ 个排序位置上的概率也相同。从左向右计数，红球左侧恰好有 $k$ 个白球，等价于红球排在第 $k+1$ 位。因此，对于任意 $k=0,\ldots,n$，都有

$$
P(K=k)=\binom nk\int_0^1p^k(1-p)^{n-k}\,dp=\frac1{n+1}.
$$

<span id="5-beta-function"></span>

<span id="5-beta-函数"></span>

## 5. 从二项分布的积分推导 Beta 函数

当成功概率服从均匀分布时，成功次数的 $n+1$ 种可能取值也等概率出现，即 $P(K=k)=1/(n+1)$。将上式两边同时除以组合数，便得到 $\int_0^1p^k(1-p)^{n-k}dp=k!(n-k)!/(n+1)!$。

令 $k = \alpha - 1$、$n - k = \beta - 1$，则 $n = \alpha + \beta - 2$。将积分变量改记为 $t$，对正整数 $\alpha,\beta$ 有

$$
\int_0^1t^{\alpha-1}(1-t)^{\beta-1}\,dt
=\frac{(\alpha-1)!(\beta-1)!}{(\alpha+\beta-1)!}.
$$

利用 $\Gamma(n)=(n-1)!$，可以将右侧的阶乘改写成 Gamma 函数。这个关系还可以推广到任意正实数 $\alpha,\beta$，即 [Beta 积分恒等式](https://dlmf.nist.gov/5.12.E1)。

$$
B(\alpha,\beta)=\int_0^1 t^{\alpha-1}(1-t)^{\beta-1}dt
=\frac{\Gamma(\alpha)\Gamma(\beta)}{\Gamma(\alpha+\beta)}.
$$

上述积分定义了 Beta 函数 $B(\alpha,\beta)$。与第 2 节中用作速率参数的 $\beta$ 不同，接下来 Beta 分布中的 $\alpha$ 和 $\beta$ 都是形状参数。

<span id="6-beta-distribution"></span>

<span id="6-beta-分布与共轭先验"></span>

<span id="6-用-beta-分布更新未知成功率"></span>

## 6. 如何根据观测结果更新成功概率的 Beta 分布

将 $p^{\alpha-1}(1-p)^{\beta-1}$ 除以它在区间 $(0,1)$ 上的积分 $B(\alpha,\beta)$，就得到 Beta 分布的概率密度。

$$
f(p)=\frac{p^{\alpha-1}(1-p)^{\beta-1}}{B(\alpha,\beta)},\qquad 0<p<1.
$$

Beta 分布的均值为 $\alpha/(\alpha+\beta)$。特别地，当 $\alpha=\beta=1$ 时，密度在整个区间内恒为 1，这正是第 4 节中红球位置所服从的均匀分布。

现在可以用 Beta 分布来估计硬币正面朝上的概率了。假设抛掷前，我们用先验分布 $\mathrm{Beta}(\alpha_0,\beta_0)$ 描述对 $p$ 的判断。抛掷 $n$ 次后，观测到 $k$ 次正面。此时观测结果已经确定，二项分布公式中的 $n$ 和 $k$ 也随之固定。将这个公式视为 $p$ 的函数，就得到似然函数，它反映了不同的 $p$ 产生这一观测结果的可能性。

根据贝叶斯公式，将先验密度与似然函数相乘，再对乘积归一化，便得到观测数据后 $p$ 的分布，即后验分布。为了看清后验密度的形式，下面暂时省略与 $p$ 无关的常数，用 $\propto$ 表示正比关系。

$$
f(p\mid k,n)\propto
\underbrace{p^{\alpha_0-1}(1-p)^{\beta_0-1}}_{\text{先验}}
\underbrace{p^k(1-p)^{n-k}}_{\text{似然}}
=p^{\alpha_0+k-1}(1-p)^{\beta_0+n-k-1}.
$$

合并同底数的幂后，可以看出后验仍然服从 Beta 分布，参数为 $(\alpha_0+k,\beta_0+n-k)$。也就是说，**两个先验参数分别加上观测到的正面次数和反面次数，就得到对应的后验参数。**

对于给定的似然函数，如果先验和后验属于同一个分布族，就称该先验为[共轭先验](https://stats.stackexchange.com/questions/58564/help-me-understand-bayesian-prior-and-posterior-distributions/58792#58792)。除二项分布外，在 Bernoulli 分布、几何分布和负二项分布中，也可以用 Beta 分布作为成功概率的共轭先验。

回到开头的问题。取均匀先验 $\mathrm{Beta}(1,1)$，观测到 2 次正面、1 次反面后，后验为 $\mathrm{Beta}(3,2)$。给定 $p$ 时，下一次出现正面的条件概率就是 $p$。由于 $p$ 未知，我们需要按它的后验分布对这个条件概率取平均。

$$
P(\text{下一次正面}\mid K=2,n=3)
=\mathbb E[p\mid K=2,n=3]
=\frac{1+2}{1+1+3}=\frac35.
$$

预测概率 $3/5$ 介于先验均值 $1/2$ 和样本频率 $2/3$ 之间。把上一式的分子写成 $2\times(1/2)+3\times(2/3)$，就能看出这个结果是两者的加权平均。先验参数之和为 2，观测次数为 3，因此权重比为 $2:3$。随着抛掷次数增加，样本频率在预测结果中所占的权重也会提高。

![Beta 先验、缩放后的二项似然和 Beta 后验](/images/llm-series/sourced/beta-conjugacy-bayesrules-original.png)

上图以选举民调为例，展示了先验分布如何随观测结果更新。横轴 $\pi$ 表示候选人的支持率。黄色曲线对应先验分布 $\mathrm{Beta}(45,55)$，先验均值为 0.45。50 位受访者中有 30 人支持这位候选人，样本支持率为 0.6。为了便于比较，图中将似然函数缩放至曲线下的面积为 1，得到蓝色曲线。

将黄色曲线和蓝色曲线在各点的函数值相乘，再归一化，就得到绿色曲线对应的后验分布 $\mathrm{Beta}(45+30,55+20)=\mathrm{Beta}(75,75)$。由于先验参数之和为 100，是调查样本量的两倍，后验均值 0.5 更接近先验均值 0.45。

<span id="7-multinomial-distribution"></span>

<span id="7-多项分布"></span>

## 7. 从二项分布推广到多项分布

抛硬币时，每次试验只有正面和反面两种结果。换成掷一枚六面骰子，每次试验就有六种可能的结果。要同时描述各个点数出现的次数，可以将二项分布推广到多项分布。

从这里开始，用 $K$ 表示类别数。假设每次试验的结果都恰好属于其中一个类别，各类别的概率组成向量 $p=(p_1,\ldots,p_K)$，满足 $\sum_i p_i=1$。独立重复试验 $n$ 次，记第 $i$ 类出现的次数为 $X_i$，则计数向量服从多项分布，记作 $X\mid p\sim\operatorname{Multinomial}(n,p)$。对于满足 $\sum_i x_i=n$ 的非负整数 $x_1,\ldots,x_K$，各类别出现次数的联合概率为

$$
P(X_1=x_1,\ldots,X_K=x_K\mid p)
=\frac{n!}{\prod_i x_i!}\prod_i p_i^{x_i}
=\frac{\Gamma(n+1)}{\prod_i\Gamma(x_i+1)}\prod_i p_i^{x_i}.
$$

其中，$\prod$ 表示对所有类别的相应项求积，第二个等号利用了 $\Gamma(r+1)=r!$。与二项分布中的组合数类似，乘积前面的阶乘系数也有明确的计数含义。

<span id="8-multinomial-distribution的另一种理解"></span>

<span id="8-多项分布的计数系数"></span>

<span id="8-多项分布为什么要乘阶乘系数"></span>

## 8. 多项分布中的阶乘系数是如何得到的

假设每次投球时，球落入 A、B、C 三个箱子的概率分别为 0.5、0.3、0.2，各次投球相互独立。投 3 个球后，如果三个箱子中的球数依次为 $(2,1,0)$，那么按投球顺序记录的结果可能是 AAB、ABA 或 BAA。每种顺序出现的概率都为 $0.5^2\times0.3$，因此观测到这组计数的概率为 $3\times0.5^2\times0.3=0.225$。

一般地，若给 $n$ 个球分别编号，共有 $n!$ 种排列方式。对于落入第 $i$ 个箱子的 $x_i$ 个球，无论怎样交换它们的位置，记录下来的箱子序列都不会改变。这 $x_i$ 个球有 $x_i!$ 种排列方式，因此计数时要将总排列数除以 $x_i!$。对所有箱子都做同样的处理，就得到多项分布中的系数 $n!/(x_1!\cdots x_K!)$。

<span id="9-dirichlet-distribution"></span>

<span id="9-dirichlet-分布与后验更新"></span>

<span id="9-用-dirichlet-分布更新多个类别的概率"></span>

## 9. 使用 Dirichlet 分布估计多个类别的概率

前面根据已知的投球概率计算了各箱中球数的联合分布。如果只观测到各个箱子中的球数，希望反过来估计概率向量 $p$，就需要为这组概率选择一个联合先验。

由于所有类别的概率之和为 1，各个概率之间存在约束。Dirichlet 分布恰好能描述满足这一约束的概率向量。设第 $i$ 类的形状参数为 $\alpha_i>0$，所有参数组成向量 $\boldsymbol\alpha=(\alpha_1,\ldots,\alpha_K)$。在 $p_i>0$ 且 $\sum_i p_i=1$ 的范围内，Dirichlet 分布的密度为

$$
f(p)=\frac{1}{B(\boldsymbol\alpha)}\prod_{i=1}^Kp_i^{\alpha_i-1},\qquad
B(\boldsymbol\alpha)=\frac{\prod_i\Gamma(\alpha_i)}{\Gamma(\sum_i\alpha_i)}.
$$

其中，多元 Beta 函数 $B(\boldsymbol\alpha)$ 是归一化常数。所有满足 $p_i\ge0$、$\sum_i p_i=1$ 的向量构成一个概率单纯形。以三分类为例，确定 $p_1$ 和 $p_2$ 后，第三个概率就由 $p_3=1-p_1-p_2$ 唯一确定。因此，所有可能的概率向量都可以表示为平面上一个三角形内的点。推广到 $K$ 个类别，计算密度的积分时只需要 $K-1$ 个自由坐标，详见 [SciPy 定义](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.dirichlet.html)。

![三分类 Dirichlet 样本在概率三角形中的位置](/images/llm-series/sourced/dirichlet-berkeley.png)

上图中，每个蓝点代表从 $\mathrm{Dirichlet}(1,5,1)$ 中抽取的一组概率 $(p_1,p_2,p_3)$。三角形的三个顶点分别对应某一类的概率为 1、其余两类的概率为 0。由于第二个形状参数大于另外两个参数，样本更多地集中在右下角，即 $p_2$ 较大的区域。

接下来推导观测结果如何改变这个分布。设各类别的观测次数为 $m=(m_1,\ldots,m_K)$，总次数为 $n=\sum_i m_i$。根据多项分布，给定这组计数后，关于 $p$ 的似然函数为

$$
P(X=m\mid p)=\frac{n!}{\prod_i m_i!}\prod_i p_i^{m_i}.
$$

与估计硬币正面概率时一样，根据贝叶斯公式，概率向量的后验密度为

$$
f(p\mid X=m)=\frac{P(X=m\mid p)f(p)}{P(X=m)}.
$$

分母 $P(X=m)$ 是在给定先验下观测到计数向量 $m$ 的概率。计算时，需要将似然函数与先验密度相乘，再对所有可能的 $p$ 积分。相乘后，每个 $p_i$ 的指数从 $\alpha_i-1$ 变为 $\alpha_i+m_i-1$。根据多元 Beta 函数的定义，在概率单纯形 $\mathcal S$ 上对这些幂的乘积积分，结果正好为 $B(\boldsymbol\alpha+m)$。因此

$$
P(X=m)=\int_{\mathcal S}P(X=m\mid p)f(p)\,\mathrm dp
=\frac{n!}{\prod_i m_i!}\frac{B(\boldsymbol\alpha+m)}{B(\boldsymbol\alpha)}.
$$

其中，$\boldsymbol\alpha+m$ 表示将各类别的观测次数分别加到对应的先验参数上。将上式代回贝叶斯公式，分子和分母中相同的阶乘系数与 $B(\boldsymbol\alpha)$ 相互抵消，得到

$$
f(p\mid X=m)
=\frac{P(X=m\mid p)f(p)}{P(X=m)}
=\frac{1}{B(\boldsymbol\alpha+m)}\prod_i p_i^{\alpha_i+m_i-1}.
$$

将这个结果与 Dirichlet 分布的密度公式对照，可以看出后验仍服从 Dirichlet 分布，且每个形状参数的增量就是对应类别的观测次数。

$$
p\mid X=m\sim\operatorname{Dirichlet}(\alpha_1+m_1,\ldots,\alpha_K+m_K).
$$

仍以上面的三个箱子为例。假设先验为 $\mathrm{Dirichlet}(1,1,1)$，观测到计数 $(2,1,0)$ 后，后验变为 $\mathrm{Dirichlet}(3,2,1)$。在 Dirichlet 分布中，第 $i$ 类概率的均值等于对应的形状参数除以所有形状参数之和。因此，下一个球落入 A、B、C 三个箱子的预测概率分别为 $3/6,2/6,1/6$。其中，C 箱的观测次数为 0，所以后验参数等于先验参数 1，预测概率仍有 $1/6$。

<span id="10-三种分布的直接联系"></span>

<span id="10-gammabeta-与-dirichlet-分布的直接联系"></span>

<span id="10-从-gamma-采样得到-dirichlet-和-beta"></span>

## 10. 如何从 Gamma 分布生成 Dirichlet 和 Beta 分布的样本

Gamma 分布与另外两种分布的联系还体现在采样方法上。要生成一个服从 Dirichlet 分布的概率向量，可以分别从 $K$ 个速率相同、形状参数为 $\alpha_i$ 的 Gamma 分布中独立抽样，再将每个样本除以所有样本之和。

$$
Y_i\sim\mathrm{Gamma}(\alpha_i,\text{rate}=\beta),\qquad
p_i=\frac{Y_i}{\sum_jY_j}
\quad\Longrightarrow\quad
p\sim\mathrm{Dirichlet}(\boldsymbol\alpha).
$$

在这个比值中，分子与分母包含相同的尺度因子，两者可以约去，因此实际采样时可以直接取 $\beta=1$。具体实现可参考 [NumPy 的采样说明](https://numpy.org/doc/stable/reference/random/generated/numpy.random.Generator.dirichlet.html)。

当类别数为 2 时，$p_2=1-p_1$。将它代入 Dirichlet 密度公式，得到 $p_1^{\alpha_1-1}(1-p_1)^{\alpha_2-1}/B(\alpha_1,\alpha_2)$，这恰好是 Beta 分布的密度。因此，$Y_1/(Y_1+Y_2)$ 服从 $\mathrm{Beta}(\alpha_1,\alpha_2)$。对于开头的硬币，确定正面概率后，反面概率也随之确定，因此只需用一个 Beta 分布描述正面概率。

如果要估计的是多台老虎机各自的成功率，情况就有所不同。不同机器的成功率之和不受上述约束，每台机器又都只有成功和失败两种结果，因此可以分别用 Beta 分布建模。[用 Thompson Sampling 选择老虎机](/posts/2024-04-11-sampling-method/)介绍如何从这些后验分布中采样，并据此决定下一轮选择哪台机器。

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
