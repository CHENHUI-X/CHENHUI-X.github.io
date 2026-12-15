---
title: KL 散度与交叉熵有什么关系？以高斯分布为例推导计算公式
published: 2024-04-19
description: 用一个概率预测的例子解释 KL 散度的方向和非负性，推导它与交叉熵、互信息的关系，并计算两个多元高斯分布之间的 KL 散度。
category: Deep Learning
tags:
- machine learning
- mathematics
- statistics
- deep learning
draft: false
---

<span id="0-前言"></span>

<span id="0-用额外预测损失理解-kl-散度"></span>

<span id="0-用错分布会多付出多少预测损失"></span>

## 0. 预测分布偏离真实分布时，平均损失会增加多少？

假设某个事件发生的概率是 10%，模型却预测为 20%。如果事件恰好发生，模型给实际结果分配的概率比真实概率还高。按负对数损失计算，这一次模型反而表现得更好。

问题在于，模型把事件发生的概率从 10% 提高到 20%，也就把事件不发生的概率从 90% 降到了 80%。要判断这个改动对整体预测的影响，得把两种结果都考虑进去。

设真实分布为 $P=(0.1,0.9)$，模型预测的分布为 $Q=(0.2,0.8)$。观察到结果 $x$ 时，两种预测的损失分别为 $-\ln P(x)$ 和 $-\ln Q(x)$。用后者减去前者，就得到模型相对于真实分布多出的损失。

| 观测结果 | 真实概率 | 模型预测概率 | 损失变化 |
| --- | ---: | ---: | ---: |
| 事件发生 | 0.1 | 0.2 | $\ln(0.1/0.2)\approx-0.6931$ |
| 事件未发生 | 0.9 | 0.8 | $\ln(0.9/0.8)\approx+0.1178$ |

事件发生时，损失减少了约 0.6931。事件未发生时，损失只增加了约 0.1178，但这种情况出现的频率是前者的 9 倍。按照真实概率加权后，平均损失增加了

$$
0.1\ln\frac{0.1}{0.2}+0.9\ln\frac{0.9}{0.8}
\approx 0.03669.
$$

**这个平均增量就是 KL 散度 $D_{\mathrm{KL}}(P\|Q)$。** 它回答的是，当数据来自 $P$ 时，用 $Q$ 代替 $P$ 进行预测，平均要多承担多少负对数损失。

本文使用自然对数 $\ln$，单位为 nat。若改用 $\log_2$，单位则为 bit。

<span id="1-定义"></span>

## 1. 离散分布与连续分布的 KL 散度

<span id="11-离散版本与零概率"></span>

<span id="11-离散分布的定义与零概率处理"></span>

<span id="11-离散分布怎么算概率为零怎么办"></span>

### 1.1 离散分布中的零概率项

将上例推广到任意离散样本空间 $\mathcal X$。每种结果对应的损失变化都可以写成 $-\ln Q(x)+\ln P(x)=\ln[P(x)/Q(x)]$。按 $P(x)$ 加权求和，就得到 KL 散度的定义：

$$
\begin{aligned}
D_{\mathrm{KL}}(P\|Q)
&=\sum_{x\in\mathcal X}P(x)\ln\frac{P(x)}{Q(x)}\\
&=\mathbb E_{X\sim P}\left[\ln\frac{P(X)}{Q(X)}\right].
\end{aligned}
$$

这里的权重来自真实分布 $P$，因此分子或分母出现零概率时，处理方式也不同。[1]

- 若 $P(x)=0$，结果 $x$ 不会出现，对平均损失的贡献为 0。计算时可以直接跳过这一项，即使 $Q(x)$ 也等于 0。
- 若 $P(x)>0$ 而 $Q(x)=0$，模型认为一个可能发生的结果绝不可能发生。该结果对应的损失为正无穷，因此 $D_{\mathrm{KL}}(P\|Q)=+\infty$。

例如，取 $P=(1,0)$、$Q=(1/2,1/2)$。按 $P$ 求期望时，只有第一项参与计算，得到 $D_{\mathrm{KL}}(P\|Q)=\ln 2$。交换两个分布后，第二种结果有一半的概率发生，预测分布却给它分配了零概率，于是 $D_{\mathrm{KL}}(Q\|P)=+\infty$。

在有限样本空间中，只要 $P(x)>0$ 时都有 $Q(x)>0$，KL 散度就是有限的。如果样本空间无限，还要检查级数是否收敛。

<span id="12-连续版本与绝对连续"></span>

<span id="12-连续分布的定义与绝对连续条件"></span>

<span id="12-连续分布怎么计算-kl"></span>

### 1.2 连续分布中的密度比与绝对连续性

如果 $P$ 和 $Q$ 在同一空间上分别具有概率密度 $p$ 和 $q$，就可以用密度比代替离散情形下的概率比，并用积分代替求和：

$$
D_{\mathrm{KL}}(P\|Q)
=\int p(x)\ln\frac{p(x)}{q(x)}\,dx.
$$

连续情形下，判断零概率要考虑一个集合上的概率。单独改变密度 $q$ 在某个点的取值，不会影响积分。若某个区间在 $P$ 下有正概率，在 $Q$ 下的概率却为零，KL 散度就会变成正无穷。

把区间推广到任意可测集合 $A$，就得到 KL 散度有限的一个必要条件：只要 $Q(A)=0$，就有 $P(A)=0$。这称为 **$P$ 对 $Q$ 绝对连续**，记为 $P\ll Q$。和无穷级数一样，积分本身也需要收敛。

<span id="2-它为什么不是距离"></span>

<span id="2-非负性不对称性与三角不等式"></span>

<span id="2-kl-为什么非负却不能当作距离"></span>

## 2. KL 散度的非负性与距离的区别

<span id="21-非负性与取零的条件"></span>

<span id="21-为什么-kl-不小于零"></span>

### 2.1 非负性与取等条件

开头的例子里，两种结果对损失的影响一正一负，合起来却是正值。这是 KL 散度的一般性质。**在真实分布下求平均，直接使用真实分布预测，负对数损失最小。**

$$
\begin{aligned}
D_{\mathrm{KL}}(P\|Q)&\ge0,\\
D_{\mathrm{KL}}(P\|Q)&=0\iff P=Q.
\end{aligned}
$$

对于离散分布，$P=Q$ 意味着两者给每种结果分配的概率都相同。对于有密度的连续分布，只需 $p=q$ 几乎处处成立，即使密度在零测集上取值不同，它们仍定义同一个分布。[1]

以有限离散分布为例，记 $S=\{x:P(x)>0\}$。若 $S$ 中有某个结果的 $Q(x)$ 为零，KL 散度就是正无穷。下面只需考虑 $S$ 中所有 $Q(x)$ 都大于零的情况。

证明中有一个很有用的变换。将 $\ln[P(x)/Q(x)]$ 改写为 $-\ln[Q(x)/P(x)]$，就能利用 $-\ln$ 的严格凸性。根据 Jensen 不等式，先计算负对数再求平均，结果至少和先求平均再取负对数一样大：

$$
\begin{aligned}
D_{\mathrm{KL}}(P\|Q)
&=\sum_{x\in S}P(x)\left[-\ln\frac{Q(x)}{P(x)}\right]\\
&\ge-\ln\left(\sum_{x\in S}P(x)\frac{Q(x)}{P(x)}\right)\\
&=-\ln\left(\sum_{x\in S}Q(x)\right)\ge0.
\end{aligned}
$$

第二行中，权重 $P(x)$ 恰好与分母抵消，于是对数里的量变成了 $Q$ 在集合 $S$ 上的总概率。这个概率最多为 1，取负对数后自然不小于 0。

要让 KL 散度等于 0，上面两处不等式必须同时取等号。第一处要求 $Q(x)/P(x)$ 在 $S$ 上为常数，第二处要求 $Q$ 在 $S$ 上的概率之和为 1。由于 $P$ 在 $S$ 上的概率之和也为 1，这个常数只能是 1。因此两个分布在 $S$ 内完全相同，在 $S$ 外的概率都为零。

<span id="22-不对称"></span>

### 2.2 交换两个分布如何影响 KL 散度

KL 散度虽然非负，交换两个分布后却可能得到不同的数值。仍以开头的 $P=(0.1,0.9)$ 和 $Q=(0.2,0.8)$ 为例。交换分布时，每项损失差的符号会改变，求平均时使用的权重也要从 $P$ 换成 $Q$：

$$
\begin{aligned}
D_{\mathrm{KL}}(P\|Q)
&=0.1\ln\frac{0.1}{0.2}+0.9\ln\frac{0.9}{0.8}\\
&\approx0.036690,\\
D_{\mathrm{KL}}(Q\|P)
&=0.2\ln\frac{0.2}{0.1}+0.8\ln\frac{0.8}{0.9}\\
&\approx0.044403.
\end{aligned}
$$

第一个结果表示事件实际发生率为 10% 时，模型预测为 20% 所增加的平均损失。第二个结果表示实际发生率为 20% 时，模型预测为 10% 所增加的平均损失。两次预测与真实值都相差 10 个百分点，但对应的 KL 散度分别约为 0.03669 和 0.04440 nat。

<span id="23-不满足三角不等式"></span>

### 2.3 KL 散度不满足三角不等式

除了对称性，距离还必须满足三角不等式。沿用前面的 $P,Q$，再取 $R=(0.3,0.7)$，比较直接从 10% 偏离到 30% 和分两次各偏离 10 个百分点的结果：

$$
\begin{aligned}
&D_{\mathrm{KL}}(P\|R)\approx0.116322,\\
&D_{\mathrm{KL}}(P\|Q)+D_{\mathrm{KL}}(Q\|R)\\
&\quad\approx0.036690+0.025732\\
&\quad\approx0.062422.
\end{aligned}
$$

由于 $0.116322>0.062422$，上述结果违反了三角不等式。因此，KL 散度可以衡量两个分布之间的差异，却不具备数学意义上距离的全部性质。

<span id="3-与熵交叉熵和互信息的关系"></span>

## 3. KL 散度与熵、交叉熵和互信息的关系

<span id="31-固定真实分布时为什么用交叉熵训练"></span>

<span id="31-固定真实分布时交叉熵与-kl-的优化关系"></span>

### 3.1 为什么可以用交叉熵代替 KL 散度训练模型

回到开头的概率预测问题。这一次，我们分别计算两种预测的平均损失，再比较它们的差值。数据始终来自 $P$，只有预测时使用的分布不同。

| 预测使用的分布 | 平均负对数损失 | 名称 |
| --- | --- | --- |
| 真实分布 $P$ | $-0.1\ln 0.1-0.9\ln 0.9\approx0.32508$ | 熵 $H(P)$ |
| 模型分布 $Q$ | $-0.1\ln 0.2-0.9\ln 0.8\approx0.36177$ | 交叉熵 $H(P,Q)$ |

用交叉熵减去熵，就得到 $0.36177-0.32508=0.03669$，与开头先求损失差再取平均的结果一致。对于一般的离散分布，熵和交叉熵分别定义为

$$
\begin{aligned}
H(P)&=-\sum_xP(x)\ln P(x),\\
H(P,Q)&=-\sum_xP(x)\ln Q(x).
\end{aligned}
$$

只要这两个量有限，展开 KL 散度中的对数比就能看出两种算法为何等价：

$$
\begin{aligned}
D_{\mathrm{KL}}(P\|Q)
&=\sum_xP(x)\ln P(x)\\
&\quad-\sum_xP(x)\ln Q(x)\\
&=H(P,Q)-H(P).
\end{aligned}
$$

**当真实分布 $P$ 固定时，交叉熵与 KL 散度只相差一个常数 $H(P)$。** 如果模型参数的变化使交叉熵降低了 0.01 nat，$D_{\mathrm{KL}}(P\|Q)$ 也会随之降低 0.01 nat。两者对模型参数的梯度相同。

这对训练很有用。我们通常只有从 $P$ 抽取的样本 $x_1,\ldots,x_n$，很难直接计算 $H(P)$。但交叉熵可以用样本平均损失 $-\frac1n\sum_i\ln Q(x_i)$ 估计。对于分类任务，模型根据输入 $x_i$ 预测标签 $y_i$，只需计算每条样本的 $-\ln Q(y_i\mid x_i)$，再对样本求平均。

若 $P$ 本身也随待优化的参数变化，就需要保留 $H(P)$ 这一项。连续分布下也有相同的分解，只需将熵换成微分熵，并确保相减的两项均为有限值。

:::note
如果想先理解熵为什么采用负对数，可以看我在 B 站的[介绍视频](https://www.bilibili.com/video/BV1kg411u7RP)。语言模型中的交叉熵与困惑度，可接着阅读 [Perplexity](/posts/2024-04-10-perplexity/)。
:::

<span id="32-互信息是特定两个分布之间的-kl"></span>

### 3.2 用 KL 散度表示互信息

假设 $X$ 是一枚公平硬币的投掷结果，正面记为 1，反面记为 0。现在用两种方式生成 $Y$：

- 直接令 $Y=X$。知道 $X$ 后，就能完全确定 $Y$。
- 另投一枚独立的公平硬币，将结果记作 $Y$。此时知道 $X$ 对预测 $Y$ 没有帮助。

两种情况下，单独观察 $X$ 或 $Y$，得到 0 和 1 的概率都各为一半。区别在于它们的**联合分布**。

| 生成方式 | $(0,0)$ | $(0,1)$ | $(1,0)$ | $(1,1)$ |
| --- | ---: | ---: | ---: | ---: |
| $Y=X$ | 1/2 | 0 | 0 | 1/2 |
| 两次投掷相互独立 | 1/4 | 1/4 | 1/4 | 1/4 |

如果忽略两个变量的依赖关系，仅保留各自的边缘分布，就会用 $P_XP_Y$ 预测联合结果。真实联合分布 $P_{XY}$ 与这个独立模型之间的 KL 散度，就是互信息 $I(X;Y)$。[1]

对于有限离散变量，两个边缘概率分别为 $p(x)=\sum_y p(x,y)$ 和 $p(y)=\sum_x p(x,y)$。在联合概率为正的项中，利用 $p(x,y)=p(x)p(y\mid x)$ 约去 $p(x)$，得到

$$
\begin{aligned}
I(X;Y)
&=D_{\mathrm{KL}}(P_{XY}\|P_XP_Y)\\
&=\sum_{x,y}p(x,y)\ln\frac{p(x,y)}{p(x)p(y)}\\
&=\sum_{x,y}p(x,y)\ln\frac{p(y\mid x)}{p(y)}\\
&=H(Y)-H(Y\mid X).
\end{aligned}
$$

最后一步将对数比展开为 $-\ln p(y)-[-\ln p(y\mid x)]$，前一项是只用 $Y$ 的边缘分布预测时的损失，后一项是已知 $X$ 后的预测损失。对联合分布求期望，两项分别得到熵 $H(Y)$ 和条件熵 $H(Y\mid X)$。因此，**互信息就是知道 $X$ 后，预测 $Y$ 平均能减少的损失。**

![两个圆的重叠部分表示互信息，联合熵等于两侧的条件熵与互信息之和](/images/llm-series/statistics-mutual-information-annotated.svg)

右圆表示 $H(Y)$，绿色区域③是已知 $X$ 后仍然存在的不确定性 $H(Y\mid X)$。两者相减，得到橙色区域②表示的互信息。同样，从左圆中减去蓝色区域①表示的 $H(X\mid Y)$，也会得到相同的互信息。图中括号④表示联合熵 $H(X,Y)$，重叠部分只计算一次。

用表中第一行计算互信息。令 $Y=X$ 时，仅有 $(0,0)$ 和 $(1,1)$ 两种组合的联合概率大于零，实际概率均为 $1/2$，独立模型给出的概率均为 $1/4$，所以

$$
I(X;Y)=\tfrac12\ln\frac{1/2}{1/4}+\tfrac12\ln\frac{1/2}{1/4}=\ln2.
$$

这恰好等于 1 bit。原本 $Y$ 有两个等概率的取值，已知 $X$ 后只剩一个可能的取值。若改用表中第二行，真实联合分布与独立模型完全相同，互信息就等于 0。根据 KL 散度的取等条件，反过来也成立：

$$
\begin{aligned}
I(X;Y)=0
&\iff P_{XY}=P_XP_Y\\
&\iff X\text{ 与 }Y\text{ 独立}.
\end{aligned}
$$

<span id="4-两个多元高斯分布之间的-kl"></span>

## 4. 多元高斯分布之间的 KL 散度

对于一维高斯分布，可以从两方面理解预测损失为什么增加。模型估计的均值可能偏离真实中心，也可能把数据分布估计得过于集中或过于分散。

设 $P=\mathcal N(\mu_p,\sigma_p^2)$、$Q=\mathcal N(\mu_q,\sigma_q^2)$，其中 $\sigma_p^2,\sigma_q^2>0$。这两部分误差在 KL 散度的公式中可以分开计算：

$$
\begin{aligned}
D_{\mathrm{KL}}(P\|Q)
&=\underbrace{\frac12\left(
\ln\frac{\sigma_q^2}{\sigma_p^2}-1
+\frac{\sigma_p^2}{\sigma_q^2}\right)}_{\text{方差差异}}\\
&\quad+\underbrace{\frac{(\mu_p-\mu_q)^2}{2\sigma_q^2}}_{\text{均值偏移}}.
\end{aligned}
$$

如果两者的方差都等于 1，第一项恰好为零。此时均值相差 1，KL 散度为 $1/2$。当均值差增至 2 时，KL 散度也增至 2，是原来的 4 倍。

<span id="41-从密度展开"></span>

![两条高斯密度曲线及计算 KL 时需要积分的函数](/images/llm-series/sourced/kl-gaussian-mundhenk-original.png)

- **上排**展示了积分的含义。左图蓝线是 $p(x)$，紫线是 $q(x)$。蓝线高于紫线时，右图的被积函数 $p(x)\ln[p(x)/q(x)]$ 为正，反之为负。横轴上方的面积减去下方的面积，就得到 KL 散度。
- **下排**固定了蓝色曲线对应的分布 $P$，并在方差相同的情况下逐渐增大 $Q$ 的均值。两条密度曲线的中心相距越远，右图中的积分值就越大。

接下来把这个结论推广到多维。推导的关键仍是区分两部分差异，只是现在要用协方差矩阵描述数据在不同方向上的离散程度。

### 4.1 展开高斯分布的对数密度

设两个 $k$ 维高斯分布为

$$
P=\mathcal N(\boldsymbol\mu_p,\Sigma_p),
\qquad
Q=\mathcal N(\boldsymbol\mu_q,\Sigma_q).
$$

其中，$\boldsymbol\mu_p,\boldsymbol\mu_q$ 为均值列向量，$\Sigma_p,\Sigma_q$ 为对称正定的协方差矩阵。正定性保证了矩阵可逆且行列式为正。

一维高斯密度的指数中有一项 $(x-\mu)^2/\sigma^2$，表示偏离均值的程度。推广到多维后，这一项变为二次型 $(\mathbf x-\boldsymbol\mu)^T\Sigma^{-1}(\mathbf x-\boldsymbol\mu)$。上标 $T$ 表示转置，$\Sigma^{-1}$ 是逆矩阵，$|\Sigma|$ 是行列式。将 $P$ 对应的二次型记为 $r_p(\mathbf x)$，密度公式就可以简写为

$$
\begin{aligned}
r_p(\mathbf x)&=(\mathbf x-\boldsymbol\mu_p)^T\Sigma_p^{-1}(\mathbf x-\boldsymbol\mu_p),\\
p(\mathbf x)
&=\frac{\exp[-r_p(\mathbf x)/2]}{(2\pi)^{k/2}|\Sigma_p|^{1/2}}.
\end{aligned}
$$

将上式中的均值和协方差替换为 $Q$ 的参数，就得到相应的二次型 $r_q(\mathbf x)$ 和密度 $q(\mathbf x)$。对两个密度分别取对数后相减，公共项 $-\frac{k}{2}\ln(2\pi)$ 恰好抵消。再对 $\mathbf X\sim P$ 求期望，就得到

$$
\begin{aligned}
D_{\mathrm{KL}}(P\|Q)
&=\frac12\ln\frac{|\Sigma_q|}{|\Sigma_p|}\\
&\quad-\frac12\mathbb E_P[r_p(\mathbf X)]\\
&\quad+\frac12\mathbb E_P[r_q(\mathbf X)].
\end{aligned}
$$

这里最容易出错的是最后一项。虽然它使用了 $Q$ 的均值和协方差，**两项期望中的随机变量 $\mathbf X$ 都来自 $P$**。因此，$\mathbf X-\boldsymbol\mu_p$ 的均值为零，而 $\mathbf X-\boldsymbol\mu_q$ 的均值是 $\boldsymbol\mu_p-\boldsymbol\mu_q$。

<span id="42-怎样计算二次型的期望"></span>

### 4.2 利用均值与协方差计算二次型的期望

先回忆一维情形。若 $X$ 的均值为 $\mu_p$、方差为 $\sigma_p^2$，它相对于任意固定点 $a$ 的平均平方偏差为

$$
\mathbb E_P[(X-a)^2]=\sigma_p^2+(\mu_p-a)^2.
$$

第一项反映数据本身的波动，第二项来自参照点与真实均值之间的偏移。多维情形下也可以这样拆分。

设 $A$ 为固定的 $k\times k$ 矩阵，$\mathbf a$ 为固定向量。记 $\mathbf z=\mathbf X-\boldsymbol\mu_p$、$\boldsymbol\delta=\boldsymbol\mu_p-\mathbf a$，则 $\mathbf X-\mathbf a=\mathbf z+\boldsymbol\delta$。展开二次型时，两个交叉项都只含一次 $\mathbf z$，而 $\mathbb E_P[\mathbf z]=0$，因此它们的期望为零：

$$
\begin{aligned}
&\mathbb E_P[(\mathbf X-\mathbf a)^TA(\mathbf X-\mathbf a)]\\
&\quad=\mathbb E_P[\mathbf z^TA\mathbf z]
+\boldsymbol\delta^TA\boldsymbol\delta.
\end{aligned}
$$

右侧第二项已经是常数。要计算第一项，可以利用协方差的定义 $\mathbb E_P[\mathbf z\mathbf z^T]=\Sigma_p$。为此，需要将 $\mathbf z^TA\mathbf z$ 改写成包含 $\mathbf z\mathbf z^T$ 的形式。

记 $\operatorname{tr}$ 为矩阵的迹，即对角线元素之和。将 $\mathbf z^TA\mathbf z$ 与 $\operatorname{tr}(A\mathbf z\mathbf z^T)$ 分别展开，两者都等于 $\sum_{i,j}A_{ij}z_i z_j$。于是

$$
\begin{aligned}
\mathbb E_P[\mathbf z^TA\mathbf z]
&=\operatorname{tr}\big(A\,\mathbb E_P[\mathbf z\mathbf z^T]\big)\\
&=\operatorname{tr}(A\Sigma_p).
\end{aligned}
$$

这一步只用到了均值和协方差的定义，对其他具有有限二阶矩的分布也成立。现在回到第 4.1 节的两个二次型，分别代入 $A=\Sigma_p^{-1},\mathbf a=\boldsymbol\mu_p$ 和 $A=\Sigma_q^{-1},\mathbf a=\boldsymbol\mu_q$，得到

$$
\begin{aligned}
\mathbb E_P[r_p(\mathbf X)]&=k,\\
\mathbb E_P[r_q(\mathbf X)]&=\operatorname{tr}(\Sigma_q^{-1}\Sigma_p)\\
&\quad+(\boldsymbol\mu_p-\boldsymbol\mu_q)^T\Sigma_q^{-1}(\boldsymbol\mu_p-\boldsymbol\mu_q).
\end{aligned}
$$

第一个二次型的参照点就是 $\boldsymbol\mu_p$，偏移项为零，剩下的 $\operatorname{tr}(\Sigma_p^{-1}\Sigma_p)=\operatorname{tr}(I_k)=k$。第二个二次型以 $\boldsymbol\mu_q$ 为参照点，因此保留了均值差对应的那一项。

<span id="43-最终公式与检查"></span>

<span id="43-高斯-kl-的通式与数值例子"></span>

<span id="43-合并结果代入一个例子"></span>

### 4.3 多元高斯分布的 KL 散度公式与数值计算

将两个二次型的期望代回第 4.1 节的展开式，得到多元高斯分布的 KL 散度公式。[2]

$$
\boxed{
\begin{aligned}
&D_{\mathrm{KL}}(P\|Q)\\
&=\frac12\Bigl[\ln\frac{|\Sigma_q|}{|\Sigma_p|}-k
+\operatorname{tr}(\Sigma_q^{-1}\Sigma_p)\\
&\qquad+(\boldsymbol\mu_p-\boldsymbol\mu_q)^T\Sigma_q^{-1}(\boldsymbol\mu_p-\boldsymbol\mu_q)\Bigr].
\end{aligned}
}
$$

这个结果和一维公式有相同的结构。方括号内的前三项只与协方差有关，最后一项衡量均值偏移。当 $\Sigma_p=\Sigma_q=\Sigma$ 时，两个行列式的比值为 1，矩阵乘积的迹为 $k$。前三项抵消后，KL 散度就简化为 $\tfrac12(\boldsymbol\mu_p-\boldsymbol\mu_q)^T\Sigma^{-1}(\boldsymbol\mu_p-\boldsymbol\mu_q)$。若均值也相同，结果恰好为 0。

另一种常见情形是以标准高斯分布 $Q=\mathcal N(\mathbf0,I_k)$ 为参照。单位矩阵的行列式为 1，逆矩阵仍为自身，代入通式可得

$$
\begin{aligned}
&D_{\mathrm{KL}}(P\|Q)\\
&\quad=\frac12\left[\boldsymbol\mu_p^T\boldsymbol\mu_p
+\operatorname{tr}(\Sigma_p)-k-\ln|\Sigma_p|\right].
\end{aligned}
$$

例如，取一维分布 $P=\mathcal N(1,4)$、$Q=\mathcal N(0,1)$，第二个参数表示方差。此时 $k=1$，均值平方为 1，协方差矩阵的迹和行列式均为 4，于是

$$
\begin{aligned}
D_{\mathrm{KL}}(P\|Q)
&=\frac12(1+4-1-\ln4)\\
&\approx1.306853.
\end{aligned}
$$

用第 4 节开头的一维公式也可以验证这个结果。方差差异贡献 $\tfrac12(4-1-\ln4)\approx0.806853$，均值偏移贡献 $\tfrac12(1-0)^2=0.5$，两者之和同样约为 1.306853。

<span id="44-二次型期望不是高斯熵"></span>

<span id="44-由二次型期望计算高斯微分熵"></span>

<span id="44-顺便算出高斯分布的微分熵"></span>

### 4.4 由二次型的期望推导高斯分布的微分熵

回到第 3.1 节的关系，KL 散度等于交叉熵减去熵。若只想计算 $P$ 自身的微分熵，就无需引入另一个分布 $Q$。对第 4.1 节的密度取负对数，归一化系数对应的部分是常数，而二次型的期望已经在第 4.2 节算出，等于 $k$。于是高斯分布的微分熵可以写成下式。[1]

$$
\begin{aligned}
h(P)
&=-\mathbb E_P[\ln p(\mathbf X)]\\
&=\frac{k}{2}\ln(2\pi)+\frac12\ln|\Sigma_p|+\frac{k}{2}\\
&=\frac12\ln\left((2\pi e)^k|\Sigma_p|\right).
\end{aligned}
$$

高斯分布的微分熵只取决于协方差，与均值无关。将分布整体平移时，数据的离散程度没有改变，所以微分熵保持不变。但如果只平移 $P$，仍然用原来的 $Q$ 做预测，两个分布之间的均值差就可能改变，预测损失也会随之变化。

微分熵还会随坐标单位改变，取值也可能为负。对两个分布同时进行相同的单位换算时，密度比中的换算因子会相互抵消，因此 KL 散度保持不变。

<span id="reference"></span>

## 参考资料

[1] [John Duchi：Lecture Notes on Statistics and Information Theory，第 2 章](https://stanford.edu/class/stats311/lecture-notes.pdf)

[2] [Zhang 等：On the Properties of Kullback-Leibler Divergence Between Multivariate Gaussian Distributions](https://arxiv.org/abs/2102.05485)

[3] [原高斯推导参考：KL Divergence between 2 Gaussian Distributions](https://mr-easy.github.io/2020-04-16-kl-divergence-between-2-gaussian-distributions/)

<details class="image-credits" data-pagefind-ignore>
<summary>配图来源与许可</summary>

1. 条件熵与互信息的关系示意图由本站绘制。相关教材为[《Dive into Deep Learning》Information Theory](https://d2l.ai/chapter_appendix-mathematics-for-deep-learning/information-theory.html)，Aston Zhang、Zachary C. Lipton、Mu Li、Alexander J. Smola，[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)。另见[教材原图](/images/llm-series/sourced/mutual-information-d2l.svg)。
2. T. Nathan Mundhenk，博士论文附录 C，经作者上传 [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:KL-Gauss-Example.png)，采用 [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/)，[原图链接](https://upload.wikimedia.org/wikipedia/commons/a/a8/KL-Gauss-Example.png)。

</details>
