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

假设我们要模拟乘客在车站的等待时间，既想知道平均要等多久，也想估计等车至少 1 分钟的概率。只要能生成一组符合等待时间分布的样本，这两个问题就都可以通过求平均值来回答。

例如，某次模拟得到的等待时间为 0.2、0.4、0.6、1.2 分钟。

- **平均等待时间**。对四个样本直接取平均，得到 $(0.2+0.4+0.6+1.2)/4=0.6$ 分钟。
- **至少等待 1 分钟的概率**。将达到 1 分钟的样本记为 1，其余记为 0，再对这些数取平均，得到 $(0+0+0+1)/4=25\%$。

记等待时间为 $X$，对样本进行的变换为 $h$。第一个问题取 $h(x)=x$，第二个问题取 $h(x)=\mathbf1\{x\ge1\}$。从目标分布独立抽取 $n$ 个样本 $X_1,\ldots,X_n$，用样本平均值估计期望，就是蒙特卡洛估计（Monte Carlo）。

$$
\mathbb E[h(X)]\approx\frac1n\sum_{i=1}^n h(X_i).
$$

实际模拟中，Python 的 `random()` 生成的是均匀随机数，等待时间却可能服从指数分布。如何从容易生成的随机数出发，得到服从目标分布的样本，正是逆变换和拒绝采样要解决的问题。第 2 节会用 30000 个样本重新估计上面两个量。

在此之前，先介绍一种直接用采样结果做决策的方法。语言模型如何利用 Temperature、Top-K 和 Top-P 选择下一个 token，则可参阅 [LLM Decoding](/posts/2026-05-16-llm-decoding-strategies/)。

<span id="1-一个动机betabernoulli-thompson-sampling"></span>

<span id="1-用-thompson-sampling-选择老虎机"></span>

## 1. Thompson Sampling 如何在探索与利用之间取舍

假设两台老虎机各尝试了 5 次，第一台成功 1 次，第二台成功 3 次。仅凭这几次尝试，很难确定哪一台的真实成功率更高。如果接下来每轮都选择当前估计成功率较高的机器，那么第一台机器可能很久都得不到尝试的机会。

Thompson Sampling 的做法是，**为每台机器保留一个成功率的概率分布，每轮从各自的分布中抽取一个值，再选择抽样值最大的机器。** 这样，当前估计成功率较低、但不确定性较大的机器也有机会被选中。

设有 $K$ 台机器，第 $i$ 台的成功概率 $p_i$ 固定但未知。给定各台机器的成功率，各次尝试相互独立，成功时奖励为 1，失败时奖励为 0。每台机器都有自己的成功率，因此可以分别指定相互独立的 Beta 先验。

$$
p_i\sim\operatorname{Beta}(\alpha_i,\beta_i),\qquad \alpha_i,\beta_i>0.
$$

每台机器只需维护两个参数 $(\alpha_i,\beta_i)$。当这台机器成功时，$\alpha_i$ 增加 1，失败时，$\beta_i$ 增加 1。更新后的 Beta 分布就是该机器成功率的后验分布，推导见 [Gamma、Beta 与 Dirichlet 分布，第 6 节](/posts/2024-04-10-gama-beta-dirichlet/#6-beta-distribution)。

假设上面两台机器的先验都是 $\operatorname{Beta}(1,1)$。下表对比了后验均值与某一轮的采样结果。

| 机器 | 成功次数 | 失败次数 | 当前后验 | 后验均值 | 本轮抽样值 |
| --- | --- | --- | --- | --- | --- |
| A | 1 | 4 | $\operatorname{Beta}(2,5)$ | $2/7\approx0.286$ | 0.542 |
| B | 3 | 2 | $\operatorname{Beta}(4,3)$ | $4/7\approx0.571$ | 0.433 |

如果只比较后验均值，这一轮会选择 B。Thompson Sampling 比较的是最后一列，因此本轮选择 A。假设 A 本次尝试成功，它的后验就从 $\operatorname{Beta}(2,5)$ 更新为 $\operatorname{Beta}(3,5)$。B 本轮没有新的观测，后验保持不变。

将这一过程写成公式，每轮独立抽取 $\tilde p_i\sim\operatorname{Beta}(\alpha_i,\beta_i)$，选择 $a=\operatorname*{argmax}_i\tilde p_i$。获得实际奖励 $r$ 后，只更新第 $a$ 台机器的两个参数。

$$
\alpha_a\leftarrow\alpha_a+r,\qquad
\beta_a\leftarrow\beta_a+(1-r).
$$

下一轮会重新采样。随着同一台机器的观测次数增加，后验分布逐渐集中，抽样值也更接近后验均值。因此算法在数据较少时保留了探索机会，数据较多时则倾向于选择已有证据支持的机器。具体原理可参考 [Thompson Sampling 教程第 3 章](https://arxiv.org/html/1707.02038v3)。

下面的 Python 函数实现一轮决策。列表 `alpha` 和 `beta` 分别保存各台机器的两个参数，`pull(arm)` 返回所选机器的实际奖励。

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

要复现表格中的这一轮决策，可以使用下面的调用。这里的 `lambda arm: 1` 用来模拟本次尝试成功，随机数生成器只负责抽取候选成功率。

```python
alpha, beta = [2, 4], [5, 3]
arm, reward = thompson_step(alpha, beta, lambda arm: 1, random.Random(0))
print(arm, reward)  # 0 1
print(alpha, beta)  # [3, 4] [5, 3]
```

这里的 `betavariate` 已经实现了 Beta 分布的采样。对于没有现成采样函数的分布，可以尝试从累积分布函数入手。

<span id="2-inverse-transform-sampling"></span>

<span id="2-逆变换采样"></span>

## 2. 逆变换采样如何将均匀随机数转换为目标样本

<span id="21-cdf-与-probability-integral-transform"></span>

<span id="21-累积分布函数与概率积分变换"></span>

<span id="21-用累积分布函数把样本变成均匀随机数"></span>

### 2.1 概率积分变换与均匀分布

累积分布函数（CDF）$F(x)=P(X\le x)$ 表示等待时间不超过 $x$ 的概率。假设某条线路有 70% 的乘客能在 5 分钟内等到车，那么 $F(5)=0.7$。

对于连续且严格递增的累积分布函数，等待时间不超过 5 分钟的乘客，也恰好是满足 $F(X)\le0.7$ 的乘客。因此，$F(X)$ 落在 $[0,0.7]$ 内的概率就是 0.7。

将 0.7 换成任意 $0<u<1$，对应的等待时间就是 $F^{-1}(u)$。于是

$$
\begin{aligned}
P(F(X)\le u)&=P(X\le F^{-1}(u))\\
&=F(F^{-1}(u))=u.
\end{aligned}
$$

这正是均匀分布的累积分布函数。**如果 $F$ 连续，将样本 $X$ 代入自身的累积分布函数，得到的 $F(X)$ 就服从均匀分布 $U(0,1)$。** 这个结论称为概率积分变换（Probability Integral Transform）。即使 $F$ 存在平坦区间，由于样本落在其中的概率为 0，结论仍然成立。

离散分布不具备这一性质。例如，用 0 和 1 表示一枚公平硬币的两种结果，$F(X)$ 就只能取 $1/2$ 和 1 这两个值。不过，沿相反方向从均匀分布生成样本时，连续和离散分布可以用同一种方法处理。

<span id="22-用广义逆同时处理连续和离散分布"></span>

<span id="22-用分位数函数生成样本"></span>

### 2.2 使用分位数函数对连续和离散分布采样

假设要从 $0,1,2$ 三个选项中随机选择一个，希望对应的概率分别为 $0.2,0.5,0.3$。将单位区间按这三个概率划分，再生成一个均匀随机数 $u$，根据它落在哪一段决定返回哪个选项。

$$
Q(u)=\begin{cases}
0,&0<u\le0.2,\\
1,&0.2<u\le0.7,\\
2,&0.7<u<1.
\end{cases}
$$

每个区间的长度就是对应选项被选中的概率。例如，$u=0.65$ 时返回 1，$u=0.8$ 时返回 2。这里的分界点 0.2、0.7 和 1 恰好是三个选项的累计概率。

注意，虽然 $F(0)=0.2$、$F(1)=0.7$，没有任何 $x$ 满足 $F(x)=0.65$，我们仍能确定采样结果为 1。因为我们需要的是**累计概率第一次达到或超过 0.65 的位置**。这个位置称为分位数，分位数函数 $Q$ 就是 CDF 的广义逆。对于 $0<u<1$，定义

$$
Q(u)=\inf\{x\in\mathbb R:F(x)\ge u\}.
$$

其中，$\inf$ 表示下确界。由于 $F$ 单调不减且右连续，$Q(u)\le x$ 等价于 $u\le F(x)$。在三个选项的例子中，采样结果不超过 1，恰好对应均匀随机数不超过 0.7。

令 $U\sim U(0,1)$，可以直接验证生成的样本 $Q(U)$ 服从目标分布。

$$
P(Q(U)\le x)=P(U\le F(x))=F(x).
$$

当 $F$ 存在普通反函数时，直接使用 $Q=F^{-1}$ 即可。完整证明见 [Devroye，Non-Uniform Random Variate Generation，第 II 章](https://luc.devroye.org/chapter_two.pdf)。

<span id="23-连续例子指数分布"></span>

![均匀随机数经过正态分布的逆累积分布函数，逐渐形成钟形直方图](/images/llm-series/sourced/inverse-transform-davidjessop-original.gif)

动画展示了如何用同样的方法生成正态分布样本。左侧直方图记录输入的均匀随机数 $U$。从纵轴上的 $u$ 水平向右找到蓝色累积分布曲线，再由交点向下投影到横轴，就得到一个样本 $x$。

累积分布曲线在中间最陡。同样宽的概率区间映射到横轴后，在中间对应的取值范围更窄，因此单位长度内的样本更多。随着样本数 $N$ 增加，下方的直方图逐渐呈现出正态分布的钟形轮廓。

<span id="23-指数分布的采样实现"></span>

### 2.3 用 Python 实现指数分布的逆变换采样

回到开头的等车问题。这次假设等待时间 $X$ 以分钟计，服从速率为 $\rho>0$ 的指数分布。对 $x\ge0$，有 $F(x)=1-e^{-\rho x}$。令 $U=1-e^{-\rho X}$，则 $1-U=e^{-\rho X}$，两边取自然对数，得到

$$
X=-\frac{\log(1-U)}{\rho}.
$$

取 $\rho=2$，如果生成的均匀随机数为 0.8，模拟出的等待时间就是 $-\log(0.2)/2\approx0.805$ 分钟。

Python 的 `random()` 返回值位于 $[0,1)$，所以 $1-U$ 始终大于 0。实现时使用 `log1p(-u)` 计算 $\log(1-u)$，以减少 $u$ 很小时直接相减造成的精度损失。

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

对同一批样本再计算一次指示函数的平均值，就能同时验证开头的两个估计量。

```python
print(sum(x >= 1 for x in samples) / len(samples))
```

| 统计量 | 理论值 | 上述代码生成的 30000 个样本 |
| --- | --- | --- |
| 平均等待时间 | $1/\rho=0.5$ 分钟 | 约 0.505 分钟 |
| 至少等待 1 分钟的概率 | $1-F(1)=e^{-2}\approx13.53\%$ | $4175/30000\approx13.92\%$ |

对于指数分布，求解反函数只需一次对数运算。如果目标分布的分位数函数很难计算，而密度函数比较容易计算，就可以换用拒绝采样。

<span id="3-rejection-sampling"></span>

<span id="3-拒绝采样"></span>

## 3. 拒绝采样如何利用提议分布生成目标样本

<span id="31-已归一化的目标密度"></span>

<span id="31-接受概率的构造与证明"></span>

<span id="31-按什么概率接受候选样本"></span>

### 3.1 接受概率的构造与推导

假设我们想在 $[0,1]$ 上生成密度为 $f(y)=2y$ 的样本。目标密度随 $y$ 线性增加，例如在 0.8 处的密度是 0.2 处的 4 倍。均匀采样时，如果两个位置附近的等宽小区间出现同样多的候选样本，就需要让 0.8 附近的候选样本比 0.2 附近的候选样本更容易被接受。

一种简单的规则是从均匀分布中抽取候选值 $y$，再以概率 $y$ 接受它。这样，0.8 处的接受概率为 80%，恰好是 0.2 处的 4 倍。下面推导为什么这条规则对整个区间都成立。

设目标密度为 $f$，用于生成候选样本的密度为 $g$，称为提议密度。选择一个有限的正数 $c$，使放大后的曲线 $cg$ 在整个取值范围内都不低于目标密度。这条曲线称为包络，满足

$$
f(y)\le c g(y)
$$

在这个例子中，区间内的提议密度 $g(y)=1$，而目标密度的最大值为 2，因此取 $c=2$ 即可。此时，两条曲线的高度之比为 $f(y)/(cg(y))=2y/2=y$，恰好就是前面的接受概率。

一般地，每轮独立抽取候选样本 $Y\sim g$ 和均匀随机数 $U\sim U(0,1)$。若

$$
U\le\frac{f(Y)}{c g(Y)},
$$

就接受 $Y$，否则重新抽样。包络条件保证右侧的比值在 0 到 1 之间，所以可以直接将它作为接受概率。

现在考察任意区间 $B$。用 $A$ 表示接受事件，候选样本落在 $B$ 内且被接受的概率，等于将提议密度乘以对应的接受概率后在 $B$ 上积分。

$$
\begin{aligned}
P(Y\in B,A)&=\int_{B\cap\{g>0\}}g(y)\frac{f(y)}{c g(y)}\,dy\\
&=\frac1c\int_B f(y)\,dy.
\end{aligned}
$$

令 $B=\mathbb R$，利用目标密度的积分等于 1，可得整体接受率 $P(A)=1/c$。将上面的联合概率除以这个接受率，得到

$$
P(Y\in B\mid A)=\int_B f(y)\,dy.
$$

这说明被接受的样本确实服从目标分布。在上面的例子中，$c=2$，因此平均每生成两个均匀分布的候选样本，就能接受一个。

![拒绝采样中覆盖目标密度的包络曲线](/images/llm-series/sourced/rejection-envelope-author.png)

上图展示了另一组目标密度与包络。黑色实线是标准正态密度 $f$，蓝色虚线是放大后的柯西密度 $cg$。两条曲线几乎重合时，高度之比接近 1，候选样本通常会被接受。在两端的尾部，黑线远低于蓝线，大部分候选样本都会被拒绝。

选择提议分布时，包络必须覆盖目标分布的整个取值范围。尤其是尾部，如果有一段区域满足 $f>0$ 而 $g=0$，那么无论怎样调整 $c$，都无法在这个区域生成候选样本。

<span id="32-不知道归一化常数也能采样"></span>

<span id="32-目标密度未归一化时的拒绝采样"></span>

### 3.2 归一化常数未知时如何计算接受概率

仍以区间 $[0,1]$ 上的线性密度为例。上一节使用目标密度 $2y$ 和高度为 2 的包络，接受概率为 $2y/2=y$。如果将这两条曲线的高度同时减半，改用函数 $h(y)=y$ 和高度为 1 的包络，接受概率依然是 $y$。

这意味着，**只要能用一个容易采样的提议分布为未归一化的目标函数构造包络，就能进行拒绝采样。** 这一点在贝叶斯推断中很有用，因为我们往往能计算未归一化的后验函数 $h$，却难以求出它的积分 $Z$。设

$$
\begin{aligned}
Z&=\int h(y)\,dy,\quad 0<Z<\infty,\\
f(y)&=\frac{h(y)}Z.
\end{aligned}
$$

若找到有限常数 $M$，使 $h(y)\le M g(y)$，则将目标曲线与包络都除以 $Z$ 后，两者的高度之比为

$$
a(y)=\frac{h(y)/Z}{M g(y)/Z}=\frac{h(y)}{M g(y)}.
$$

因此，程序在决定是否接受候选样本时无需计算 $Z$。对提议密度与接受概率的乘积积分，可以进一步得到整体接受率和样本被接受后的条件密度。

$$
\begin{aligned}
P(A)&=\frac ZM,\\
p(y\mid A)&=\frac{g(y)a(y)}{Z/M}=\frac{h(y)}Z.
\end{aligned}
$$

这里的 $Z/M$ 就是目标曲线下的面积与包络下的面积之比。比值越小，平均每获得一个有效样本需要生成的候选样本就越多。相关推导可参考 [UC Berkeley Data 102：Rejection Sampling](https://data102.org/fa21/assets/slides/lecture8.pdf)。

对于 $h(y)=y$（区间外为 0），取 $M=1$，直线下方的三角形面积为 $Z=1/2$。因此整体接受率为 $1/2$，归一化后的密度为 $2y$，均值为 $\int_0^1 y\cdot 2y\,dy=2/3$。下面验证这两个结果。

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

这次运行共生成 59859 个候选样本，接受其中的 30000 个，接受率约为 50.12%。被接受样本的均值约为 0.668，与理论值 $2/3$ 接近。

<span id="4-后验分布与下一步"></span>

<span id="4-后验采样与-metropolishastings-方法"></span>

<span id="4-后验分布不好采样时怎么办"></span>

## 4. 使用 Metropolis–Hastings 方法从后验分布中采样

前面的老虎机例子中，成功率的后验服从 Beta 分布，更新形状参数后，调用 `betavariate` 即可抽样。对于更复杂的模型，后验可能没有现成的采样函数。

设未知参数为 $\theta$，观测数据为 $\mathcal D$。根据贝叶斯公式，后验密度为

$$
p(\theta\mid\mathcal D)=
\frac{p(\mathcal D\mid\theta)p(\theta)}
{\int p(\mathcal D\mid v)p(v)\,dv}.
$$

分子是似然与先验密度的乘积，记为 $h(\theta)=p(\mathcal D\mid\theta)p(\theta)$。分母是对整个参数空间的积分，其中 $v$ 为积分变量。拒绝采样可以绕过这个积分，却仍需为 $h$ 找到合适的包络。

如果包络很难构造，可以从当前参数值出发，提出一个候选值，通过比较两个位置的密度决定是否更新参数。这样反复进行，就形成了一条马尔可夫链。马尔可夫链蒙特卡洛（MCMC）的关键是设计更新规则，使这条链的平稳分布恰好等于目标后验分布。

以 Metropolis–Hastings 方法为例。设当前状态为 $\theta$，满足 $h(\theta)>0$，从提议分布 $q(\cdot\mid\theta)$ 中抽取候选状态 $\theta'$，接受概率为

$$
\min\left(1,
\frac{h(\theta')q(\theta\mid\theta')}
{h(\theta)q(\theta'\mid\theta)}\right).
$$

式中的 $q(\theta'\mid\theta)$ 表示从当前状态提出候选状态的密度，$q(\theta\mid\theta')$ 则对应反向提议。当提议分布对称时，这两项相互抵消。两个状态的后验密度又具有相同的归一化常数，因此此时只需比较 $h(\theta')$ 与 $h(\theta)$。

例如，设当前状态的 $h$ 值为 4。若候选状态的 $h$ 值为 8，接受概率是 $\min(1,8/4)=1$。若候选状态的 $h$ 值为 2，接受概率就是 $\min(1,2/4)=0.5$。

需要特别注意的是，**Metropolis–Hastings 拒绝候选状态时，仍要记录当前状态。** 假设链从 A 出发，第一次接受 B，第二次拒绝 C，第三次接受 D，那么这三轮记录的样本依次为 B、B、D。若只记录成功移动的状态，就会丢失链在 B 停留的时间，改变样本中各状态出现的比例。具体原理见 [Hastings, 1970](https://doi.org/10.1093/biomet/57.1.97)。

可以在 Chi Feng 的 [MCMC Interactive Gallery](https://chi-feng.github.io/mcmc-demo/) 中选择 Random Walk Metropolis Hastings，观察步长对采样的影响。步长过小时，候选状态容易被接受，但相邻样本过于接近。步长过大时，候选状态又常被拒绝，链会连续多轮停留在同一个位置。因此，用链上的样本估计期望时，除了接受率，还要检查链的收敛情况和样本之间的相关性。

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
