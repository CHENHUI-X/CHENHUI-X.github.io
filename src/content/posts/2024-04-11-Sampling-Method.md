---
title: 怎么从概率分布中采样：逆变换、拒绝采样和 Thompson Sampling
published: 2024-04-11
description: 用逆变换和拒绝采样生成指定分布的样本，推导它们为什么有效，再用 Thompson Sampling 说明采样怎样帮助选择动作。
category: Mathematics
tags:
- machine learning
- mathematics
- statistical
draft: false
---

<span id="0-前言"></span>

<span id="0-采样与蒙特卡洛估计"></span>

## 0. 知道分布后，怎样生成样本

假设手里只有一个 `random()`，每次都在 0 到 1 之间均匀取一个数。怎么用它模拟等车时间，或者让三个选项分别以 20%、50%、30% 的概率被抽中？

这类问题可以拆成两步。先生成服从目标分布的样本，再拿样本估计你关心的量。比如用指数分布模拟等待时间，想知道平均要等多久，就把抽到的时间取平均。想知道等车至少 10 分钟的概率，就数数有多少次等了 10 分钟或更久，再除以总次数。

把等待时间记作 $X$，要统计的量记作 $h(X)$。第一个问题里 $h(x)=x$，第二个问题里 $h(x)=\mathbf1\{x\ge10\}$。从目标分布独立抽取 $X_1,\ldots,X_n$，用 $\frac1n\sum_i h(X_i)$ 估计 $\mathbb E[h(X)]$，这就是蒙特卡洛估计（Monte Carlo）。

先看一个每轮只抽几个数就能做决策的例子，再看怎么用逆变换和拒绝采样生成随机数。语言模型如何用 Temperature、Top-K、Top-P 选下一个 token，另见 [LLM Decoding](/posts/2026-05-16-llm-decoding-strategies/)。

<span id="1-一个动机betabernoulli-thompson-sampling"></span>

## 1. 用 Thompson Sampling 选择老虎机

面前有 $K$ 台老虎机，每轮只能选一台。一直选眼下胜率最高的，可能错过一台还没试几次的好机器。可要是每台都轮流试，又会把不少机会花在表现差的机器上。Thompson Sampling 怎么取舍？

假设第 $i$ 台机器的成功概率 $p_i$ 固定但未知。给定各台机器的成功率，每次尝试相互独立，成功得到奖励 1，失败得到 0。我们给每台机器单独设一个 Beta 先验，各台机器的先验相互独立。

$$
p_i\sim\operatorname{Beta}(\alpha_i,\beta_i),\qquad \alpha_i,\beta_i>0.
$$

两台机器完全可以都有 80% 的成功率，所以这里每台机器各有一对参数 $(\alpha_i,\beta_i)$。成功一次就给这台机器的 $\alpha_i$ 加 1，失败一次就给 $\beta_i$ 加 1。更新后的 Beta 分布就是它当前的后验。推导见 [Gamma、Beta 与 Dirichlet 分布，第 6 节](/posts/2024-04-10-gama-beta-dirichlet/#6-beta-distribution)。

每轮分三步。

1. 从每台机器当前的后验里抽一个候选成功率 $\tilde p_i\sim\operatorname{Beta}(\alpha_i,\beta_i)$。
2. 选中候选成功率最高的机器 $a=\operatorname*{argmax}_i\tilde p_i$，实际试一次。
3. 根据这台机器返回的奖励 $r$ 更新它的参数。

$$
\alpha_a\leftarrow\alpha_a+r,\qquad
\beta_a\leftarrow\beta_a+(1-r).
$$

比如两台机器的后验分别是 $\operatorname{Beta}(2,5)$ 和 $\operatorname{Beta}(4,3)$。按后验均值看，第一台只有 $2/7$，第二台有 $4/7$。如果按均值选，这一轮会选第二台。

但这一轮恰好抽到了 0.8 和 0.55，于是第一台得到了尝试的机会。假如实际奖励为 1，它的后验就更新成 $\operatorname{Beta}(3,5)$。第二台没试，后验仍是 $\operatorname{Beta}(4,3)$。下一轮重新抽数。随着尝试次数增加，后验逐渐集中，抽到的成功率也会更接近各自的均值。[Thompson Sampling 教程，第 3 章](https://arxiv.org/html/1707.02038v3)

下面的函数执行一轮决策。`alpha` 和 `beta` 分别保存各台机器当前的两个参数，`pull` 负责实际尝试。

```python
import random


def thompson_step(alpha, beta, pull, rng):
    # pull(a) 实际尝试第 a 台机器，并返回 0 或 1
    if not alpha or len(alpha) != len(beta):
        raise ValueError("alpha and beta must have the same nonzero length")
    if any(a <= 0 or b <= 0 for a, b in zip(alpha, beta)):
        raise ValueError("Beta parameters must be positive")
    samples = [rng.betavariate(a, b) for a, b in zip(alpha, beta)]
    arm = max(range(len(samples)), key=samples.__getitem__)
    reward = pull(arm)
    if reward not in (0, 1):
        raise ValueError("Bernoulli reward must be 0 or 1")
    alpha[arm] += reward
    beta[arm] += 1 - reward
    return arm, reward
```

上面的代码把抽样交给了 `betavariate`。如果手头只有均匀随机数，又想从别的分布里抽样，该怎么办？

<span id="2-inverse-transform-sampling"></span>

## 2. 逆变换采样

<span id="21-cdf-与-probability-integral-transform"></span>

<span id="21-累积分布函数与概率积分变换"></span>

### 2.1 用累积分布函数把样本变成均匀随机数

累积分布函数（CDF）$F(x)=P(X\le x)$ 告诉我们，随机变量取值不超过 $x$ 的概率有多大。比如用等待时间的分布来算，$F(5)=0.7$ 就表示有七成的机会能在 5 分钟内等到车。

把每次实际等到的时间 $X$ 换成它在分布中的位置 $F(X)$，会发生什么？**只要 $F$ 连续，$F(X)$ 就服从均匀分布 $U(0,1)$。** 这叫概率积分变换（Probability Integral Transform）。先看 $F$ 在 $0<F(x)<1$ 的范围内严格递增的情形。对任意 $0<u<1$，有

$$
P(F(X)\le u)=P(X\le F^{-1}(u))=F(F^{-1}(u))=u.
$$

连续的 CDF 即使有一段是平的，结论仍然成立。因为这一段的累计概率没变，样本落进去的概率为 0。离散分布就不同了，比如一枚公平硬币的结果 $X$ 只能是 0 或 1，$F(X)$ 也只能是 $1/2$ 或 1。

<span id="22-用广义逆同时处理连续和离散分布"></span>

### 2.2 用分位数函数生成样本

采样时把方向倒过来。先均匀抽一个 $0$ 和 $1$ 之间的数 $u$，再沿横轴从左往右找，看累计概率第一次达到或超过 $u$ 是在哪个位置。这样即使 CDF 有跳跃或平坦区间，也能确定一个取值。

这个位置叫作分位数，写成函数就是 CDF 的广义逆。

$$
Q(u)=\inf\{x\in\mathbb R:F(x)\ge u\},\qquad 0<u<1.
$$

$\inf$ 表示下确界，也就是这里说的最左端。CDF 单调不减且右连续，所以“最早在 $x$ 或之前达到 $u$”和“到 $x$ 时累计概率至少为 $u$”是同一件事。令 $U\sim U(0,1)$，就有

$$
P(Q(U)\le x)=P(U\le F(x))=F(x).
$$

这说明 $X=Q(U)$ 的累积分布函数恰好是 $F$，连续和离散分布都适用。如果 $F$ 有普通反函数，就直接用 $Q=F^{-1}$。证明详见 [Devroye，Non-Uniform Random Variate Generation，第 II 章](https://luc.devroye.org/chapter_two.pdf)。

例如，离散变量取值为 $0,1,2$，对应概率为 $0.2,0.5,0.3$：

$$
Q(u)=\begin{cases}
0,&0<u\le0.2,\\
1,&0.2<u\le0.7,\\
2,&0.7<u<1.
\end{cases}
$$

三个区间的长度恰好就是三个选项的概率。抽到 0.65，就返回 1。抽到 0.8，就返回 2。

<span id="23-连续例子指数分布"></span>

![均匀随机数经过正态分布的逆累积分布函数，逐渐形成钟形直方图](/images/llm-series/sourced/inverse-transform-davidjessop-original.gif)

动画里用的是正态分布。左侧的直方图记录均匀随机数 $U$。从纵轴上的 $u$ 水平移动到蓝色的 CDF 曲线，再向下读出 $x$，就得到了一个样本。曲线中间最陡，同样宽的一段 $u$ 在这里对应的 $x$ 范围最窄，所以样本也最密。随着样本数 $N$ 增加，下方的直方图逐渐呈现出钟形。

### 2.3 指数分布的采样实现

回到等车的例子。假设等待时间以分钟计，服从速率为 $\rho>0$ 的指数分布。对 $x\ge0$，有 $F(x)=1-e^{-\rho x}$。令 $U=1-e^{-\rho X}$，解出等待时间就得到

$$
X=-\frac{\log(1-U)}{\rho}.
$$

下面取 $\rho=2$，理论平均等待时间是 $1/\rho=0.5$ 分钟。Python 的 `random()` 输出位于 $[0,1)$，所以 $1-U$ 始终大于 0。用 `log1p(-u)` 计算 $\log(1-u)$，在 $u$ 很小时能少损失一些精度。

```python
import math
import random


def sample_exponential(rate, rng):
    if not math.isfinite(rate) or rate <= 0:
        raise ValueError("rate must be positive and finite")
    return -math.log1p(-rng.random()) / rate


rng = random.Random(2024)
samples = [sample_exponential(2.0, rng) for _ in range(30000)]
print(sum(samples) / len(samples))  # 应接近理论均值 1 / 2
```

指数分布的好处是手算就能解出反函数。碰上分位数函数很难算的分布，也可以换个思路，先从容易采样的分布里抽一批候选，再按一定概率筛选。

<span id="3-rejection-sampling"></span>

## 3. 拒绝采样

<span id="31-已归一化的目标密度"></span>

<span id="31-接受概率的构造与证明"></span>

### 3.1 按什么概率接受候选样本

设目标密度为 $f$，挑一个容易采样的密度 $g$ 来生成候选，称为提议密度（proposal density）。找一个有限的正数 $c$，让放大后的曲线 $cg$ 在整个取值范围内都盖住 $f$。这条曲线叫作包络，满足

$$
f(y)\le c g(y)
$$

只要有一段区域 $f>0$ 而 $g=0$，无论放大多少倍，这一段都不会有候选出现。所以挑提议分布时，尤其要留意两端的尾部。

每轮独立抽一个候选 $Y\sim g$ 和一个均匀随机数 $U\sim U(0,1)$。如果满足

$$
U\le\frac{f(Y)}{c g(Y)},
$$

就保留 $Y$，否则重新抽。因为 $P(U\le a)=a$（$0\le a\le1$），上式右边就是给定这个候选时的接受概率。

为什么按这个比例筛选？把接受事件记作 $A$，任取一个区间 $B$，候选落在其中且被接受的概率是

$$
P(Y\in B,A)=\int_{B\cap\{g>0\}} g(y)\frac{f(y)}{c g(y)}\,dy
=\frac1c\int_B f(y)\,dy.
$$

令 $B=\mathbb R$ 得 $P(A)=1/c$，所以：

$$
P(Y\in B\mid A)=\int_B f(y)\,dy.
$$

提议密度 $g$ 和接受概率里的 $1/g$ 抵消，最后留下的样本就服从目标分布。

![拒绝采样中覆盖目标密度的包络曲线](/images/llm-series/sourced/rejection-envelope-author.png)

图里的黑线是标准正态密度 $f$，蓝色虚线是放大后的柯西密度 $cg$。在同一个横坐标上，用黑线的高度除以蓝线的高度，就是接受概率。两条曲线快要贴到一起时，候选几乎都会留下来。到了两端，黑线比蓝线低得多，候选大多会被丢掉。

<span id="32-不知道归一化常数也能采样"></span>

### 3.2 目标密度未归一化时的拒绝采样

假设只知道非负函数 $h$，目标密度为：

$$
f(y)=\frac{h(y)}Z,\qquad 0<Z=\int h(y)\,dy<\infty.
$$

若能够找到已知的有限常数 $M$，满足 $h(y)\le M g(y)$，则接受概率可以直接写成：

$$
a(y)=\frac{h(y)}{M g(y)}.
$$

程序只需计算右边的比值。按上一节的做法，把候选密度乘以接受概率再积分，就能算出整体接受率和留下来的样本密度。

$$
P(A)=\frac ZM,\qquad
p(y\mid A)=\frac{g(y)a(y)}{Z/M}=\frac{h(y)}Z.
$$

$Z$ 在接受概率里消掉了，仍然会影响抽样效率。包络下的总面积为 $M$，真正能留下的面积只有 $Z$。比值 $Z/M$ 越小，抽一个样本就越费劲。[UC Berkeley Data 102：Rejection Sampling](https://data102.org/fa21/assets/slides/lecture8.pdf)

举个可以手算的例子。在 $[0,1]$ 上取 $h(y)=y$，区间外取 0。用均匀分布生成候选，取 $M=1$，每个候选的接受概率就等于它本身的值 $y$。比如抽到 0.8，就有八成的机会留下来。

直线 $h(y)=y$ 下方的三角形面积是 $Z=1/2$，所以总体接受率是 $1/2$。归一化后的密度在 $[0,1]$ 上为 $2y$，对应的均值为 $\int_0^1 y\cdot 2y\,dy=2/3$。下面的代码可以同时检验这两个数。

```python
import random


def sample_linear_density(n, rng):
    if not isinstance(n, int) or n <= 0:
        raise ValueError("n must be a positive integer")
    samples, proposals = [], 0
    while len(samples) < n:
        y = rng.random()
        u = rng.random()
        proposals += 1
        if u < y:
            samples.append(y)
    return samples, n / proposals


samples, acceptance = sample_linear_density(30000, random.Random(2024))
print(sum(samples) / len(samples))  # 接近 2 / 3
print(acceptance)                  # 接近 1 / 2
```

<span id="4-后验分布与下一步"></span>

<span id="4-后验采样与-metropolishastings-方法"></span>

## 4. 后验分布不好采样时怎么办

开头的老虎机例子里，后验恰好是 Beta 分布，更新两个参数，调用一次 `betavariate` 就能抽样。换个模型，可能连后验的归一化常数都难算。

设未知参数是 $\theta$，观测数据是 $\mathcal D$。先验密度 $p(\theta)$ 乘以似然 $p(\mathcal D\mid\theta)$，再除以它们乘积的积分，就得到后验密度。

$$
p(\theta\mid\mathcal D)=
\frac{p(\mathcal D\mid\theta)p(\theta)}
{\int p(\mathcal D\mid v)p(v)\,dv}.
$$

分母里的 $v$ 遍历所有可能的参数值。只要能算分子，拒绝采样就有机会绕过这个积分，可是找到一条足够贴合的包络也很难。

另一种办法是从当前位置出发，每次提出一个新位置，按一定概率决定要不要移过去。如果把转移规则设计好，让这条链的平稳分布恰好等于目标分布，就可以用它来采样。这就是马尔可夫链蒙特卡洛（MCMC）的思路。以 Metropolis–Hastings 为例，记分子为 $h(\theta)$，从 $h(\theta)>0$ 的位置出发，按提议分布 $q(\cdot\mid\theta)$ 抽出候选 $\theta'$，接受概率为

$$
\min\left(1,
\frac{h(\theta')q(\theta\mid\theta')}
{h(\theta)q(\theta'\mid\theta)}\right),\qquad
h(\theta)=p(\mathcal D\mid\theta)p(\theta).
$$

分母里的 $q(\theta'\mid\theta)$ 是从当前位置走向候选的提议密度，分子里的 $q(\theta\mid\theta')$ 则对应反方向。提议分布对称时，两项就能约掉。这时如果候选位置的 $h$ 是当前位置的两倍，就一定接受。如果只有一半，就有一半的机会接受。后验密度里那个难算的归一化常数也在比值中抵消了。

这里有个和拒绝采样很容易弄混的地方。**Metropolis–Hastings 拒绝候选时，要把当前位置再记一次。** 所以输出序列里会出现连续重复的值。实际估计期望时，还得检查链是否收敛，以及样本之间的相关性有多强。原理见 [Hastings, 1970](https://doi.org/10.1093/biomet/57.1.97)。

可以打开 Chi Feng 的 [MCMC Interactive Gallery](https://chi-feng.github.io/mcmc-demo/)，选择 Random Walk Metropolis Hastings，试着调一调步长。步长太小，提议容易被接受，但走很久还在原地附近转。步长太大，候选又常被拒绝，链就会在同一个位置停上好几轮。

<span id="reference"></span>

## 参考资料

1. [Russo et al., A Tutorial on Thompson Sampling](https://arxiv.org/abs/1707.02038)，第 3 章的 Beta–Bernoulli 模型
2. [Luc Devroye, Non-Uniform Random Variate Generation](https://luc.devroye.org/rnbookindex.html)，第 II、III 章的逆变换与拒绝采样
3. [Jacob Steinhardt, Data 102 Lecture 8](https://data102.org/fa21/assets/slides/lecture8.pdf)，未归一化目标与 MCMC 的衔接
4. [Hastings, Monte Carlo Sampling Methods Using Markov Chains and Their Applications](https://doi.org/10.1093/biomet/57.1.97)，Metropolis–Hastings 的原始文献

<details class="image-credits" data-pagefind-ignore>
<summary>配图来源与许可</summary>

1. Davidjessop，[Wikimedia Commons 文件页](https://commons.wikimedia.org/wiki/File:Inverse_Transform_Sampling_Example.gif)，[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)，[原动画链接](https://upload.wikimedia.org/wikipedia/commons/c/cc/Inverse_Transform_Sampling_Example.gif)。
2. [Niels Richard Hansen、Johan Larsson，《Computational Statistics with R》，图 6.1](https://cswr.nrhstat.org/reject-samp#fig:rejection-envelope-illustration)。

</details>
