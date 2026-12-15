---
title: 从概率分布中采样：逆变换、拒绝采样与后验采样
published: 2024-04-11
description: 从 Thompson Sampling 的决策过程出发，推导逆变换和拒绝采样的原理，用 Python 验证采样结果，再介绍如何用 Metropolis–Hastings 从后验分布中采样。
category: Mathematics
tags:
- machine learning
- mathematics
- statistical
draft: false
---

<span id="0-前言"></span>

<span id="0-采样与蒙特卡洛估计"></span>

<span id="0-知道分布后怎样生成样本"></span>

## 0. 从生成随机样本到蒙特卡洛估计

Python 的 `random()` 可以在 $0$ 到 $1$ 之间生成均匀分布的随机数。实际应用中，我们往往需要的是另一种分布。例如，模拟等车时间时，可以假设等待时间服从指数分布。如果要从三个选项中随机选择一个，又可能希望它们分别以 20%、50%、30% 的概率被选中。采样要解决的问题，就是如何利用已有的随机数生成器，生成服从指定分布的样本。

有了样本，就可以估计一些我们关心的统计量。以等车为例，将等待时间记为 $X$，单位为分钟。要估计平均等待时间，可以对多次模拟得到的等待时间取平均。要估计至少等待 10 分钟的概率，则可以统计等待时间达到或超过 10 分钟的次数，再除以模拟总次数。

这两种计算都可以写成求平均值的形式。设 $h(X)$ 为需要统计的量，估计平均等待时间时取 $h(x)=x$，估计至少等待 10 分钟的概率时取 $h(x)=\mathbf1\{x\ge10\}$。从目标分布独立抽取 $X_1,\ldots,X_n$，用样本平均值 $\frac1n\sum_i h(X_i)$ 估计 $\mathbb E[h(X)]$，就是蒙特卡洛估计（Monte Carlo）。

除了估计期望，采样还可以直接参与决策。下面从多臂老虎机问题出发，介绍 Thompson Sampling 如何利用采样选择动作，再讨论逆变换和拒绝采样为什么能生成服从目标分布的样本。语言模型如何利用 Temperature、Top-K 和 Top-P 选择下一个 token，可参阅 [LLM Decoding](/posts/2026-05-16-llm-decoding-strategies/)。

<span id="1-一个动机betabernoulli-thompson-sampling"></span>

<span id="1-用-thompson-sampling-选择老虎机"></span>

## 1. Thompson Sampling 如何在探索与利用之间取舍

假设有 $K$ 台老虎机，每轮只能选择一台。若每次都选择当前估计成功率最高的机器，我们可能会错过一台实际成功率很高、却在最初几次尝试中恰好失败的机器。反过来，如果始终轮流尝试所有机器，即使已经积累了足够的观测数据，也会继续在成功率较低的机器上消耗机会。

Thompson Sampling 的思路是保留对成功率的不确定性，并让这种不确定性影响每一轮的选择。假设第 $i$ 台机器的成功概率 $p_i$ 固定但未知。给定各台机器的成功率，每次尝试的结果相互独立，成功时奖励为 1，失败时奖励为 0。我们为各台机器的成功率分别指定相互独立的 Beta 先验。

$$
p_i\sim\operatorname{Beta}(\alpha_i,\beta_i),\qquad \alpha_i,\beta_i>0.
$$

不同机器的成功率可以同时达到 80%，它们的总和无需等于 1。在这个模型中，我们为每台机器分别维护一对参数 $(\alpha_i,\beta_i)$。每观测到一次成功，就将该机器的 $\alpha_i$ 增加 1，每观测到一次失败，就将 $\beta_i$ 增加 1。更新后的 Beta 分布就是该机器成功率的后验分布，推导见 [Gamma、Beta 与 Dirichlet 分布，第 6 节](/posts/2024-04-10-gama-beta-dirichlet/#6-beta-distribution)。

有了各台机器的后验分布，Thompson Sampling 在每轮决策中执行以下三个步骤。

1. **采样**。从每台机器当前的后验分布中独立抽取一个候选成功率 $\tilde p_i\sim\operatorname{Beta}(\alpha_i,\beta_i)$。
2. **选择动作**。选择候选成功率最高的机器 $a=\operatorname*{argmax}_i\tilde p_i$，在这台机器上进行一次尝试。
3. **更新后验**。根据实际获得的奖励 $r$，更新本轮所选机器的两个参数，其余机器的参数保持不变。

$$
\alpha_a\leftarrow\alpha_a+r,\qquad
\beta_a\leftarrow\beta_a+(1-r).
$$

例如，两台机器的后验分布分别为 $\operatorname{Beta}(2,5)$ 和 $\operatorname{Beta}(4,3)$，对应的后验均值分别为 $2/7$ 和 $4/7$。如果只比较后验均值，本轮会选择第二台机器。但假设本轮从两个后验分布中分别抽到了 0.8 和 0.55，Thompson Sampling 就会选择第一台机器。若实际奖励为 1，第一台机器的后验分布更新为 $\operatorname{Beta}(3,5)$，第二台仍为 $\operatorname{Beta}(4,3)$。

下一轮决策时，算法会从更新后的分布重新采样。某台机器的观测次数较少时，后验分布通常比较分散，即使后验均值偏低，它也有机会在采样时得到较高的候选成功率。随着观测次数增加，后验分布逐渐集中，采样结果也更接近后验均值。关于这种探索机制，可以参考 [Thompson Sampling 教程第 3 章](https://arxiv.org/html/1707.02038v3)。

下面的 Python 函数实现了一轮决策。`alpha` 和 `beta` 分别保存各台机器当前的两个形状参数，`pull(arm)` 返回所选机器的实际奖励。函数根据这个奖励直接更新对应的参数。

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

这段实现直接调用 `betavariate` 从 Beta 分布中采样。对于没有现成采样函数的分布，如果知道它的累积分布函数，就可以尝试从均匀随机数出发，构造相应的采样过程。

<span id="2-inverse-transform-sampling"></span>

<span id="2-逆变换采样"></span>

## 2. 逆变换采样如何将均匀随机数转换为目标样本

<span id="21-cdf-与-probability-integral-transform"></span>

<span id="21-累积分布函数与概率积分变换"></span>

<span id="21-用累积分布函数把样本变成均匀随机数"></span>

### 2.1 概率积分变换与均匀分布

累积分布函数（CDF）$F(x)=P(X\le x)$ 表示随机变量 $X$ 取值不超过 $x$ 的概率。以等待时间为例，假设 $F(5)=0.7$，那么在 5 分钟内等到车的概率就是 70%。

将每次观测到的等待时间 $X$ 代入累积分布函数，会得到一个新的随机变量 $F(X)$。**只要 $F$ 连续，$F(X)$ 就服从均匀分布 $U(0,1)$。** 这个结论称为概率积分变换（Probability Integral Transform）。

先考虑 $F$ 在 $0<F(x)<1$ 的范围内严格递增的情形。此时，对于任意 $0<u<1$，都能找到唯一的 $F^{-1}(u)$。由于 $F$ 严格递增，$F(X)\le u$ 等价于 $X\le F^{-1}(u)$，因此

$$
P(F(X)\le u)=P(X\le F^{-1}(u))=F(F^{-1}(u))=u.
$$

这正是均匀分布的累积分布函数。即使连续的 $F$ 存在平坦区间，由于该区间内的累计概率没有增加，样本落入其中的概率为 0，上述结论仍然成立。对于离散分布，情况则有所不同。例如，用 0 和 1 表示一枚公平硬币的两种结果，$F(X)$ 就只能取 $1/2$ 和 1 这两个值。

<span id="22-用广义逆同时处理连续和离散分布"></span>

<span id="22-用分位数函数生成样本"></span>

### 2.2 使用分位数函数对连续和离散分布采样

概率积分变换将原始样本映射为均匀随机数。采样时，我们希望沿相反的方向，从均匀随机数 $u$ 出发，找到与之对应的样本值 $x$。

直接求解 $F(x)=u$ 会遇到两个问题。累积分布函数存在跳跃时，某些 $u$ 可能没有对应的 $x$。曲线存在平坦区间时，同一个 $u$ 又可能对应多个 $x$。为了统一处理这两种情况，我们取累计概率首次达到或超过 $u$ 的位置。这个位置称为 $u$ 分位数，对应的分位数函数就是 CDF 的广义逆。

$$
Q(u)=\inf\{x\in\mathbb R:F(x)\ge u\},\qquad 0<u<1.
$$

其中，$\inf$ 表示下确界。由于累积分布函数单调不减且右连续，$Q(u)\le x$ 当且仅当 $u\le F(x)$。也就是说，如果分位数位于 $x$ 或它的左侧，那么到达 $x$ 时，累计概率就已经达到或超过了 $u$。令 $U\sim U(0,1)$，可得

$$
P(Q(U)\le x)=P(U\le F(x))=F(x).
$$

因此，$X=Q(U)$ 的累积分布函数恰好是目标分布的 $F$。这个采样方法既适用于连续分布，也适用于离散分布。当 $F$ 存在普通反函数时，$Q=F^{-1}$。更完整的证明见 [Devroye，Non-Uniform Random Variate Generation，第 II 章](https://luc.devroye.org/chapter_two.pdf)。

回到开头的三个选项。将它们依次编号为 $0,1,2$，对应的概率为 $0.2,0.5,0.3$，则累计概率依次为 0.2、0.7 和 1。根据分位数的定义，可以将单位区间划分为三段。

$$
Q(u)=\begin{cases}
0,&0<u\le0.2,\\
1,&0.2<u\le0.7,\\
2,&0.7<u<1.
\end{cases}
$$

由于 $U$ 服从均匀分布，落入每个区间的概率就等于该区间的长度，恰好与对应选项的概率相等。例如，$u=0.65$ 时，采样结果为 1，$u=0.8$ 时，采样结果为 2。

<span id="23-连续例子指数分布"></span>

![均匀随机数经过正态分布的逆累积分布函数，逐渐形成钟形直方图](/images/llm-series/sourced/inverse-transform-davidjessop-original.gif)

上面的动画展示了对连续分布采样的过程，目标分布为正态分布。左侧直方图记录输入的均匀随机数 $U$。从纵轴上的 $u$ 水平向右找到蓝色累积分布曲线，再由交点向下投影到横轴，得到的 $x$ 就是本次采样结果。

正态分布的累积分布曲线在中间区域最陡。因此，纵轴上相同宽度的概率区间映射到横轴后，在中间区域对应的取值范围更窄，单位长度内的样本也更密集。随着样本数 $N$ 增加，下方直方图逐渐呈现出正态分布的钟形轮廓。

<span id="23-指数分布的采样实现"></span>

### 2.3 用 Python 实现指数分布的逆变换采样

以开头的等车场景为例，假设等待时间 $X$ 以分钟为单位，服从速率为 $\rho>0$ 的指数分布。当 $x\ge0$ 时，累积分布函数为 $F(x)=1-e^{-\rho x}$。令 $U=1-e^{-\rho X}$，移项后对等式两边取自然对数，解出 $X$ 即可得到采样公式。

$$
X=-\frac{\log(1-U)}{\rho}.
$$

下面取 $\rho=2$，对应的理论平均等待时间为 $1/\rho=0.5$ 分钟。Python 的 `random()` 返回值位于 $[0,1)$，因此 $1-U$ 始终大于 0。实现中使用 `log1p(-u)` 计算 $\log(1-u)$，以减小 $u$ 很小时直接计算差值造成的精度损失。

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

指数分布的累积分布函数有显式的反函数，因此每生成一个均匀随机数，就能直接得到一个等待时间样本。如果目标分布的分位数函数难以计算，可以先从另一种容易采样的分布中生成候选样本，再根据目标密度进行筛选。

<span id="3-rejection-sampling"></span>

<span id="3-拒绝采样"></span>

## 3. 拒绝采样如何利用提议分布生成目标样本

<span id="31-已归一化的目标密度"></span>

<span id="31-接受概率的构造与证明"></span>

<span id="31-按什么概率接受候选样本"></span>

### 3.1 接受概率的构造与推导

设目标分布的概率密度为 $f$。我们选择一个容易采样的分布来生成候选样本，将它的密度 $g$ 称为提议密度（proposal density）。接下来需要找到一个有限的正数 $c$，使放大后的曲线 $cg$ 在整个取值范围内都不低于 $f$。这条曲线称为包络，满足

$$
f(y)\le c g(y)
$$

这个条件要求提议分布覆盖目标分布可能取值的全部区域。如果某个区间内 $f>0$ 而 $g=0$，那么无论如何调整 $c$，都无法在该区间生成候选样本。选择提议分布时尤其需要比较两种分布的尾部，确保同一个有限常数 $c$ 在尾部也能满足上述不等式。

每轮从提议分布中抽取一个候选样本 $Y\sim g$，再独立生成一个均匀随机数 $U\sim U(0,1)$。若两者满足

$$
U\le\frac{f(Y)}{c g(Y)},
$$

就接受候选样本 $Y$，否则重新采样。由于包络条件保证右侧比值在 0 和 1 之间，而均匀随机数满足 $P(U\le a)=a$（$0\le a\le1$），所以右侧的比值就是给定候选样本时的接受概率。

要验证这套筛选规则是否有效，需要计算样本被接受后的条件分布。记接受事件为 $A$，对于任意区间 $B$，候选样本落在该区间且被接受的联合概率为

$$
P(Y\in B,A)=\int_{B\cap\{g>0\}} g(y)\frac{f(y)}{c g(y)}\,dy
=\frac1c\int_B f(y)\,dy.
$$

令 $B=\mathbb R$，利用目标密度的积分等于 1，可得整体接受率 $P(A)=1/c$。将上面的联合概率除以这个接受率，得到

$$
P(Y\in B\mid A)=\int_B f(y)\,dy.
$$

这说明被接受的样本服从目标分布。推导中，接受概率中的因子 $1/g$ 恰好抵消了生成候选样本时引入的提议密度 $g$，剩余的常数因子 $1/c$ 则在计算条件概率时被约去。

![拒绝采样中覆盖目标密度的包络曲线](/images/llm-series/sourced/rejection-envelope-author.png)

如图所示，黑色实线为标准正态分布的目标密度 $f$，蓝色虚线为放大后的柯西密度 $cg$。在给定的横坐标处，两条曲线的高度之比 $f(y)/(cg(y))$ 就是候选样本的接受概率。两条曲线越接近，接受概率越高。在两端的尾部，目标密度远低于包络，大部分落入这一区域的候选样本都会被拒绝。

<span id="32-不知道归一化常数也能采样"></span>

<span id="32-目标密度未归一化时的拒绝采样"></span>

### 3.2 归一化常数未知时如何计算接受概率

在贝叶斯推断中，我们经常能计算一个与目标密度成正比的非负函数 $h$，却难以求出它的积分。将这个积分记为归一化常数 $Z$，则目标密度可写为

$$
f(y)=\frac{h(y)}Z,\qquad 0<Z=\int h(y)\,dy<\infty.
$$

只要能确定一个有限常数 $M$，使 $h(y)\le M g(y)$，就可以同时将目标曲线和包络除以 $Z$。计算两者之比时，分子与分母中的 $Z$ 相互抵消，因此接受概率为

$$
a(y)=\frac{h(y)}{M g(y)}.
$$

实际采样时只需要计算这个比值。沿用上一节的推导，对候选密度和接受概率的乘积积分，可以得到整体接受率，进而求出样本被接受后的条件密度。

$$
P(A)=\frac ZM,\qquad
p(y\mid A)=\frac{g(y)a(y)}{Z/M}=\frac{h(y)}Z.
$$

虽然计算接受概率时无需知道 $Z$ 的值，但采样效率仍然取决于目标曲线下的面积 $Z$ 与包络下的面积 $M$ 之比。$Z/M$ 越小，平均每获得一个有效样本需要生成的候选样本就越多。相关推导也可参考 [UC Berkeley Data 102：Rejection Sampling](https://data102.org/fa21/assets/slides/lecture8.pdf)。

例如，取 $h(y)=y$（$0\le y\le1$），区间外取 0。选择 $[0,1]$ 上的均匀分布作为提议分布，取 $M=1$，此时区间内的提议密度为 1，因此候选样本 $y$ 的接受概率恰好等于 $y$。如果候选值为 0.8，那么它被接受的概率就是 80%。

直线 $h(y)=y$ 与横轴在单位区间内围成的三角形面积为 $Z=1/2$，因此整体接受率为 $1/2$。归一化后，目标密度在 $[0,1]$ 上为 $2y$，理论均值为 $\int_0^1 y\cdot 2y\,dy=2/3$。下面的代码通过保留 30000 个被接受的样本，分别验证样本均值和整体接受率。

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

<span id="4-后验分布不好采样时怎么办"></span>

## 4. 使用 Metropolis–Hastings 方法从后验分布中采样

在前面的多臂老虎机问题中，成功率的后验仍然服从 Beta 分布。更新两个形状参数后，直接调用 `betavariate` 就能完成采样。对于更复杂的模型，后验可能不再属于熟悉的分布族，甚至连归一化常数都难以计算。

设未知参数为 $\theta$，观测数据为 $\mathcal D$。根据贝叶斯公式，先验密度 $p(\theta)$ 与似然函数 $p(\mathcal D\mid\theta)$ 的乘积经过归一化后，就得到后验密度。

$$
p(\theta\mid\mathcal D)=
\frac{p(\mathcal D\mid\theta)p(\theta)}
{\int p(\mathcal D\mid v)p(v)\,dv}.
$$

分母中的 $v$ 是积分变量，积分范围覆盖整个参数空间。上一节的拒绝采样可以避免直接计算该积分，但仍需要为分子对应的函数找到合适的包络。如果包络与目标曲线相差太大，接受率就会很低。

马尔可夫链蒙特卡洛（MCMC）提供了另一种思路。我们根据当前参数值生成候选值，再以一定概率接受它。通过设计转移规则，使这条马尔可夫链的平稳分布等于目标后验分布，就可以利用链上的样本估计后验期望。

以 Metropolis–Hastings 方法为例，记贝叶斯公式中的分子为 $h(\theta)$。从满足 $h(\theta)>0$ 的当前状态 $\theta$ 出发，按提议分布 $q(\cdot\mid\theta)$ 抽取候选状态 $\theta'$，其接受概率为

$$
\min\left(1,
\frac{h(\theta')q(\theta\mid\theta')}
{h(\theta)q(\theta'\mid\theta)}\right),\qquad
h(\theta)=p(\mathcal D\mid\theta)p(\theta).
$$

分母中的 $q(\theta'\mid\theta)$ 表示从当前状态 $\theta$ 提出候选状态 $\theta'$ 的提议密度，分子中的 $q(\theta\mid\theta')$ 对应反向提议。由于两个状态的后验密度具有相同的归一化常数，计算密度比时该常数会相互抵消，因此可以直接使用 $h$ 计算。

当提议分布对称时，正向与反向的提议密度相等，两项也可以约去。此时，若候选状态的 $h$ 值是当前状态的两倍，算法一定会接受候选状态。若候选状态的 $h$ 值只有当前状态的一半，接受概率就是 50%。

这里最容易与拒绝采样混淆的是如何处理被拒绝的候选样本。拒绝采样会丢弃该候选样本，重新生成一个独立的候选样本。**Metropolis–Hastings 拒绝候选状态时，马尔可夫链仍停留在当前状态，因此本轮也要记录当前状态。** 这就是输出序列中会出现连续重复值的原因。具体原理见 [Hastings, 1970](https://doi.org/10.1093/biomet/57.1.97)。

在 Chi Feng 的 [MCMC Interactive Gallery](https://chi-feng.github.io/mcmc-demo/) 中选择 Random Walk Metropolis Hastings，可以观察提议步长对采样过程的影响。步长过小时，候选状态容易被接受，但相邻样本过于接近，链需要很多次迭代才能探索更大的区域。步长过大时，候选状态又容易被拒绝，导致链连续多轮停留在同一位置。因此，使用链上的样本估计期望时，除了接受率，还要检查链的收敛情况和样本之间的相关性。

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
