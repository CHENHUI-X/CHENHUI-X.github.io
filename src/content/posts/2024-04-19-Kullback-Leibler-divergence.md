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

假设某个事件发生的概率是 10%，模型却预测为 20%。如果事件恰好发生，模型为这个结果分配的概率比真实概率高，负对数损失反而更小。可是在另外 90% 的情况下，事件并未发生，模型为这一结果分配的概率只有 80%，低于真实的 90%，损失就会增加。

评价模型时，我们更关心长期平均的结果。设真实分布为 $P$，模型预测的分布为 $Q$。对于一次观测 $x$，按真实分布预测的损失为 $-\ln P(x)$，按模型分布预测的损失为 $-\ln Q(x)$。两者相减，得到模型相对于真实分布增加的损失 $\ln[P(x)/Q(x)]$。

**按真实分布 $P$ 对这个差值求平均，得到的就是 KL 散度 $D_{\mathrm{KL}}(P\|Q)$。** 这里分布的顺序很重要。交换 $P$ 和 $Q$ 后，除了损失差值的符号会改变，计算平均值时的权重也会从 $P$ 变为 $Q$。第 2 节将用上面的例子具体计算这两个值。

本文使用自然对数 $\ln$，信息量的单位为 nat。若改用 $\log_2$，单位则为 bit，两种结果相差一个固定的换算系数。

<span id="1-定义"></span>

## 1. 离散分布与连续分布的 KL 散度

<span id="11-离散版本与零概率"></span>

<span id="11-离散分布的定义与零概率处理"></span>

<span id="11-离散分布怎么算概率为零怎么办"></span>

### 1.1 离散分布中的零概率项

设 $P$ 和 $Q$ 定义在同一个离散样本空间 $\mathcal X$ 上。将每种结果对应的损失差值乘以它在 $P$ 下出现的概率，再对所有结果求和，即可得到

$$
\begin{aligned}
D_{\mathrm{KL}}(P\|Q)
&=\sum_{x\in\mathcal X}P(x)\ln\frac{P(x)}{Q(x)}\\
&=\mathbb E_{X\sim P}\left[\ln\frac{P(X)}{Q(X)}\right].
\end{aligned}
$$

第二行用期望 $\mathbb E_{X\sim P}$ 表示第一行的加权平均。计算时有两类零概率项需要分别处理。[1]

- 若 $P(x)=0$，结果 $x$ 在真实分布下不会出现，因此这一项按约定取 0，即使 $P(x)=Q(x)=0$ 也一样。实际计算时只需对 $P(x)>0$ 的结果求和。
- 若 $P(x)>0$ 但 $Q(x)=0$，模型将一个可能发生的结果视为绝不可能。一旦观察到这个结果，负对数损失就为正无穷，因此 $D_{\mathrm{KL}}(P\|Q)=+\infty$。

由此可见，要使 KL 散度有限，所有满足 $P(x)>0$ 的结果都必须满足 $Q(x)>0$。在有限样本空间中，这已经是充分条件。在无限样本空间中，即使每个求和项都有限，整个级数仍可能发散。

例如，设 $P=(1,0)$、$Q=(1/2,1/2)$。按 $P$ 求期望时，只有第一项参与计算，因此 $D_{\mathrm{KL}}(P\|Q)=\ln2$。如果交换两个分布，第二种结果有一半的概率发生，预测分布却为它分配了零概率，于是 $D_{\mathrm{KL}}(Q\|P)=+\infty$。

<span id="12-连续版本与绝对连续"></span>

<span id="12-连续分布的定义与绝对连续条件"></span>

<span id="12-连续分布怎么计算-kl"></span>

### 1.2 连续分布中的密度比与绝对连续性

如果 $P$ 和 $Q$ 在同一空间上分别具有概率密度 $p$ 和 $q$，就可以用密度比代替离散情形下的概率比，并用积分代替求和：

$$
D_{\mathrm{KL}}(P\|Q)
=\int p(x)\ln\frac{p(x)}{q(x)}\,dx.
$$

这里要区分密度和概率。将密度 $q$ 在某一个点的取值改为零，并不会改变积分结果。但如果 $P$ 在某个区间上有正概率，而 $Q$ 在这个区间上的概率为零，那么 KL 散度就为 $+\infty$。

更一般地，KL 散度有限的必要条件是，对于任意可测集合 $A$，只要 $Q(A)=0$，就有 $P(A)=0$。这个条件称为 **$P$ 对 $Q$ 绝对连续**，记作 $P\ll Q$。满足这个条件之后，还需要检查积分是否收敛。

<span id="2-它为什么不是距离"></span>

<span id="2-非负性不对称性与三角不等式"></span>

<span id="2-kl-为什么非负却不能当作距离"></span>

## 2. KL 散度的非负性与距离的区别

<span id="21-非负性与取零的条件"></span>

<span id="21-为什么-kl-不小于零"></span>

### 2.1 非负性与取等条件

开头的例子中，模型在某次观测上的损失可能低于按真实分布预测的损失。但只要按真实分布求平均，模型的损失就至少与真实分布下的损失一样大。也就是说，

$$
D_{\mathrm{KL}}(P\|Q)\ge0,
\qquad
D_{\mathrm{KL}}(P\|Q)=0\iff P=Q.
$$

对于离散分布，$P=Q$ 意味着两者给每种结果分配的概率都相同。对于有密度的连续分布，只需 $p=q$ 几乎处处成立，即使密度在零测集上取值不同，它们仍定义同一个分布。[1]

以有限离散分布为例，令 $S=\{x:P(x)>0\}$，并假设 $Q(x)>0$ 对所有 $x\in S$ 成立。证明的关键是将对数比写成 $-\ln [Q(x)/P(x)]$。由于 $-\ln$ 是严格凸函数，根据 Jensen 不等式，对函数值求加权平均，结果不小于先求加权平均再计算函数值：

$$
\begin{aligned}
D_{\mathrm{KL}}(P\|Q)
&=\sum_{x\in S}P(x)\left[-\ln\frac{Q(x)}{P(x)}\right]\\
&\ge-\ln\left(\sum_{x\in S}P(x)\frac{Q(x)}{P(x)}\right)\\
&=-\ln\left(\sum_{x\in S}Q(x)\right)\ge0.
\end{aligned}
$$

最后一步利用了 $\sum_{x\in S}Q(x)\le1$。若 $S$ 中存在某个 $x$ 使得 $Q(x)=0$，根据第 1 节的定义，KL 散度为 $+\infty$，非负性同样成立。

KL 散度等于 0 时，两处不等式必须同时取等号。第一处要求比值 $Q(x)/P(x)$ 在 $S$ 上为常数，第二处要求 $\sum_{x\in S}Q(x)=1$。由于 $P$ 在 $S$ 上的概率之和也是 1，这个常数只能是 1，且 $Q$ 在 $S$ 外的概率为零，所以 $P=Q$。反过来，将 $P=Q$ 代入定义就能得到 KL 散度为 0。

<span id="22-不对称"></span>

### 2.2 交换两个分布如何影响 KL 散度

回到开头的例子，事件发生和未发生的真实概率为 $P=(0.1,0.9)$，模型预测的概率为 $Q=(0.2,0.8)$。分别按两个方向计算 KL 散度：

$$
\begin{aligned}
D_{\mathrm{KL}}(P\|Q)
&=0.1\ln\frac{0.1}{0.2}+0.9\ln\frac{0.9}{0.8}\approx0.036690,\\
D_{\mathrm{KL}}(Q\|P)
&=0.2\ln\frac{0.2}{0.1}+0.8\ln\frac{0.8}{0.9}\approx0.044403.
\end{aligned}
$$

按真实分布 $P$ 加权时，第一项为负，第二项为正。由于事件未发生的概率更高，第二项增加的损失超过了第一项减少的损失，平均每次预测的损失增加约 $0.03669$ nat。交换两个分布后，平均损失的增量变为约 $0.04440$ nat。这就说明 KL 散度一般不具有对称性。

<span id="23-不满足三角不等式"></span>

### 2.3 KL 散度不满足三角不等式

如果 KL 散度是一种距离，那么 $P$ 与 $R$ 之间的距离应当小于或等于 $P$ 与 $Q$、$Q$ 与 $R$ 之间的距离之和。沿用上面的 $P,Q$，再取 $R=(0.3,0.7)$，可以算出

$$
\begin{aligned}
D_{\mathrm{KL}}(P\|R)&\approx0.116322,\\
D_{\mathrm{KL}}(P\|Q)+D_{\mathrm{KL}}(Q\|R)
&\approx0.036690+0.025732\\
&\approx0.062422.
\end{aligned}
$$

这里 $0.116322$ 大于 $0.062422$，恰好与三角不等式要求的方向相反。因此，虽然 KL 散度能衡量两个分布的差异，却不具备数学上距离的全部性质。

<span id="3-与熵交叉熵和互信息的关系"></span>

## 3. KL 散度与熵、交叉熵和互信息的关系

<span id="31-固定真实分布时为什么用交叉熵训练"></span>

<span id="31-固定真实分布时交叉熵与-kl-的优化关系"></span>

### 3.1 为什么可以用交叉熵代替 KL 散度训练模型

对于离散分布，按照真实分布 $P$ 预测时的平均负对数损失称为熵 $H(P)$。如果数据仍来自 $P$，但改用 $Q$ 预测，平均损失就是交叉熵 $H(P,Q)$：

$$
H(P)=-\sum_xP(x)\ln P(x),
\qquad
H(P,Q)=-\sum_xP(x)\ln Q(x).
$$

当这两项都有限时，展开 KL 散度中的对数比即可得到

$$
\begin{aligned}
D_{\mathrm{KL}}(P\|Q)
&=\sum_xP(x)\ln P(x)-\sum_xP(x)\ln Q(x)\\
&=H(P,Q)-H(P).
\end{aligned}
$$

训练时，数据分布 $P$ 固定，只有预测分布 $Q$ 随模型参数变化。由于 $H(P)$ 是常数，最小化交叉熵与最小化 $D_{\mathrm{KL}}(P\|Q)$ 等价。

这个等价关系的实际价值在于，我们通常只有从 $P$ 中抽取的样本 $x_1,\ldots,x_n$，并不知道完整的真实分布。此时可以直接用样本平均损失 $-\frac1n\sum_i\ln Q(x_i)$ 估计交叉熵，无需求出 $H(P)$。在分类任务中，模型根据输入 $x_i$ 预测标签 $y_i$，单条样本的损失就写成 $-\ln Q(y_i\mid x_i)$。

如果 $P$ 也随待优化的参数变化，推导时就需要保留 $H(P)$。对于连续分布，可以用微分熵作同样的推导，前提是相减的两项都有有限值。

:::note
如果想先理解熵为什么采用负对数，可以看我在 B 站的[介绍视频](https://www.bilibili.com/video/BV1kg411u7RP)。语言模型中的交叉熵与困惑度，可接着阅读 [Perplexity](/posts/2024-04-10-perplexity/)。
:::

<span id="32-互信息是特定两个分布之间的-kl"></span>

### 3.2 用 KL 散度表示互信息

互信息衡量已知 $X$ 后，$Y$ 的不确定性平均减少了多少。为了单独考察两个变量的依赖关系，可以保留它们各自的边缘分布，同时假设它们相互独立。这样得到的联合分布是 $P_XP_Y$，实际联合分布 $P_{XY}$ 相对于它的 KL 散度就是互信息。[1]

在有限离散情形下，先把联合概率 $p(x,y)$ 分别按行、按列求和，得到边缘概率 $p(x)=\sum_y p(x,y)$ 和 $p(y)=\sum_x p(x,y)$。下面只对 $p(x,y)>0$ 的组合求和，利用 $p(x,y)=p(x)p(y\mid x)$ 约去 $p(x)$：

$$
\begin{aligned}
I(X;Y)
&=D_{\mathrm{KL}}(P_{XY}\|P_XP_Y)\\
&=\sum_{x,y}p(x,y)\ln\frac{p(x,y)}{p(x)p(y)}\\
&=\sum_{x,y}p(x,y)\ln\frac{p(y\mid x)}{p(y)}\\
&=H(Y)-H(Y\mid X).
\end{aligned}
$$

![两个圆的重叠部分表示互信息，联合熵等于两侧的条件熵与互信息之和](/images/llm-series/statistics-mutual-information-annotated.svg)

右圆表示 $Y$ 的熵 $H(Y)$，其中绿色区域③表示已知 $X$ 后，$Y$ 仍然具有的不确定性。对每个给定的 $x$ 计算条件分布 $p(y\mid x)$ 的熵，再按 $p(x)$ 加权平均，就得到这部分对应的条件熵 $H(Y\mid X)$。从 $H(Y)$ 中减去它，剩下的橙色重叠区域②就表示互信息 $I(X;Y)$。

同理，从左圆表示的 $H(X)$ 中减去蓝色区域①对应的条件熵 $H(X\mid Y)$，得到的也是 $I(X;Y)$。联合熵 $H(X,Y)$ 对应图中括号④所涵盖的全部区域，因此将①、②、③相加即可，重叠的互信息只计算一次。

根据 KL 散度等于零的条件，互信息还可以用来判断两个变量是否独立：

$$
I(X;Y)=0
\iff P_{XY}=P_XP_Y
\iff X\text{ 与 }Y\text{ 独立}.
$$

例如，令 $X$ 等概率取 0 或 1，并令 $Y=X$。在实际联合分布下，只有 $(0,0)$ 和 $(1,1)$ 两种可能的结果，概率各为 $1/2$。在边缘分布保持不变、两个变量相互独立的假设下，四种组合的概率均为 $1/4$。代入公式可得

$$
I(X;Y)=\tfrac12\ln\frac{1/2}{1/4}+\tfrac12\ln\frac{1/2}{1/4}=\ln2.
$$

在已知 $X$ 之前，$Y$ 有两个等概率的取值。已知 $X$ 之后，$Y$ 的取值也随之确定，因此不确定性减少了 $\ln2$ nat，即 1 bit。作为对照，如果 $X$ 和 $Y$ 分别表示两枚独立公平硬币的投掷结果，观察 $X$ 不会改变 $Y$ 的概率分布，此时互信息为 0。

<span id="4-两个多元高斯分布之间的-kl"></span>

## 4. 多元高斯分布之间的 KL 散度

对于高斯分布，均值决定分布的中心位置，协方差决定各个方向上的离散程度。我们可以分别计算这两部分差异对 KL 散度的贡献。设两个高斯分布为

$$
P=\mathcal N(\boldsymbol\mu_p,\Sigma_p),
\qquad
Q=\mathcal N(\boldsymbol\mu_q,\Sigma_q),
$$

其中 $\boldsymbol\mu_p,\boldsymbol\mu_q\in\mathbb R^k$ 是均值列向量，$k$ 是维数。这里取对称正定的协方差矩阵 $\Sigma_p,\Sigma_q\in\mathbb R^{k\times k}$，这样两个矩阵都可逆，行列式也都为正。

在推导多维公式之前，先考虑一维情形。设两个高斯分布的方差分别为 $\sigma_p^2,\sigma_q^2>0$，它们的 KL 散度为

$$
D_{\mathrm{KL}}(P\|Q)=\frac12\left[
\ln\frac{\sigma_q^2}{\sigma_p^2}-1
+\frac{\sigma_p^2}{\sigma_q^2}
+\frac{(\mu_p-\mu_q)^2}{\sigma_q^2}\right].
$$

方括号中的前三项反映方差的差异，最后一项则衡量均值之差相对于第二个分布方差的大小。

<span id="41-从密度展开"></span>

![两条高斯密度曲线及计算 KL 时需要积分的函数](/images/llm-series/sourced/kl-gaussian-mundhenk-original.png)

左上图中的蓝线和紫线分别表示 $p(x)$ 和 $q(x)$，右上图画出了被积函数 $p(x)\ln[p(x)/q(x)]$。当蓝线高于紫线时，被积函数为正。当两条密度曲线相交时，被积函数恰好为零。因此，右上图横轴上方的面积减去下方的面积，就等于两个分布的 KL 散度。

下排图固定了蓝色曲线对应的分布 $P$，逐渐增大分布 $Q$ 的均值。由于两个分布的方差都等于 $\sigma^2$，一维公式中的前三项恰好抵消，KL 散度简化为 $(\mu_p-\mu_q)^2/(2\sigma^2)$。这就解释了为什么两条曲线的中心相距越远，右图中的积分值就越大。等方差也是一个特殊情形，此时交换两个分布不会改变结果。

### 4.1 展开高斯分布的对数密度

这里 $|\Sigma|$ 表示行列式，$\Sigma^{-1}$ 表示逆矩阵，上标 $T$ 表示转置。多维公式中经常出现的二次型 $(\mathbf x-\boldsymbol\mu)^T\Sigma^{-1}(\mathbf x-\boldsymbol\mu)$，在一维时就是熟悉的 $(x-\mu)^2/\sigma^2$。

$P$ 的密度为：

$$
p(\mathbf x)
=\frac{1}{(2\pi)^{k/2}|\Sigma_p|^{1/2}}
\exp\left[-\frac12(\mathbf x-\boldsymbol\mu_p)^T\Sigma_p^{-1}(\mathbf x-\boldsymbol\mu_p)\right].
$$

将上式中的均值和协方差替换为 $Q$ 的参数，就得到 $q(\mathbf x)$。对两个密度分别取对数后相减，公共项 $-\frac{k}{2}\ln(2\pi)$ 恰好抵消。再对 $\mathbf X\sim P$ 求期望，就得到

$$
\begin{aligned}
D_{\mathrm{KL}}(P\|Q)
={}&\frac12\ln\frac{|\Sigma_q|}{|\Sigma_p|}\\
&-\frac12\mathbb E_P\left[(\mathbf X-\boldsymbol\mu_p)^T\Sigma_p^{-1}(\mathbf X-\boldsymbol\mu_p)\right]\\
&+\frac12\mathbb E_P\left[(\mathbf X-\boldsymbol\mu_q)^T\Sigma_q^{-1}(\mathbf X-\boldsymbol\mu_q)\right].
\end{aligned}
$$

这里的两个二次型都按 $P$ 求期望。最后一项虽然使用了 $Q$ 的均值和协方差，但随机变量 $\mathbf X$ 仍来自 $P$。这个区别正是下一步推导中出现均值差的原因。

<span id="42-怎样计算二次型的期望"></span>

### 4.2 利用均值与协方差计算二次型的期望

上面两个二次型具有相同的结构，可以放在一起推导。设 $A$ 是固定的 $k\times k$ 矩阵，$\mathbf a$ 是固定向量。令 $\boldsymbol\delta=\boldsymbol\mu_p-\mathbf a$，则 $\mathbf X-\mathbf a$ 可以分解为随机偏差 $\mathbf X-\boldsymbol\mu_p$ 与固定偏移量 $\boldsymbol\delta$ 之和。

将这个分解代入二次型并展开。由于 $\mathbb E_P[\mathbf X-\boldsymbol\mu_p]=0$，两个交叉项的期望都为 0，最终只需计算随机偏差和固定偏移量各自对应的二次型：

$$
\mathbb E_P\left[(\mathbf X-\mathbf a)^TA(\mathbf X-\mathbf a)\right]
=\operatorname{tr}(A\Sigma_p)
+(\boldsymbol\mu_p-\mathbf a)^TA(\boldsymbol\mu_p-\mathbf a).
$$

其中 $\operatorname{tr}$ 表示矩阵对角线元素之和。协方差项的推导是：

$$
\begin{aligned}
\mathbb E_P\left[(\mathbf X-\boldsymbol\mu_p)^TA(\mathbf X-\boldsymbol\mu_p)\right]
&=\operatorname{tr}\left(A\,\mathbb E_P[(\mathbf X-\boldsymbol\mu_p)(\mathbf X-\boldsymbol\mu_p)^T]\right)\\
&=\operatorname{tr}(A\Sigma_p).
\end{aligned}
$$

令 $z=\mathbf X-\boldsymbol\mu_p$。第一步使用了恒等式 $z^TAz=\operatorname{tr}(Azz^T)$，因为两边展开后都是 $\sum_{i,j}A_{ij}z_i z_j$。第二步利用期望的线性性质和协方差的定义 $\mathbb E[zz^T]=\Sigma_p$，将随机矩阵的期望替换为协方差矩阵。

这个恒等式只需要均值和协方差存在，不依赖高斯假设。分别代入 $A=\Sigma_p^{-1},\mathbf a=\boldsymbol\mu_p$ 和 $A=\Sigma_q^{-1},\mathbf a=\boldsymbol\mu_q$，得到：

$$
\begin{aligned}
\mathbb E_P[(\mathbf X-\boldsymbol\mu_p)^T\Sigma_p^{-1}(\mathbf X-\boldsymbol\mu_p)]&=k,\\
\mathbb E_P[(\mathbf X-\boldsymbol\mu_q)^T\Sigma_q^{-1}(\mathbf X-\boldsymbol\mu_q)]
&=\operatorname{tr}(\Sigma_q^{-1}\Sigma_p)
+(\boldsymbol\mu_p-\boldsymbol\mu_q)^T\Sigma_q^{-1}(\boldsymbol\mu_p-\boldsymbol\mu_q).
\end{aligned}
$$

第一个二次型中，均值的偏移量为零，协方差项则为单位矩阵 $\Sigma_p^{-1}\Sigma_p=I_k$ 的迹。由于 $I_k$ 的对角线上有 $k$ 个 1，这一项的期望就是 $k$。

<span id="43-最终公式与检查"></span>

<span id="43-高斯-kl-的通式与数值例子"></span>

<span id="43-合并结果代入一个例子"></span>

### 4.3 多元高斯分布的 KL 散度公式与数值计算

将两个二次型的期望代回第 4.1 节的展开式，得到多元高斯分布的 KL 散度公式。[2]

$$
\boxed{
\begin{aligned}
D_{\mathrm{KL}}(P\|Q)=\frac12\Bigl[&\ln\frac{|\Sigma_q|}{|\Sigma_p|}-k
+\operatorname{tr}(\Sigma_q^{-1}\Sigma_p)\\
&+(\boldsymbol\mu_p-\boldsymbol\mu_q)^T\Sigma_q^{-1}(\boldsymbol\mu_p-\boldsymbol\mu_q)\Bigr].
\end{aligned}
}
$$

通过以下几种特殊情形，可以检验公式是否符合前面的结论。

- 当 $P=Q$ 时，两个行列式的比值为 1，矩阵乘积的迹为 $k$，均值差为 0，因此 KL 散度为 0。
- 当 $\Sigma_p=\Sigma_q=\Sigma$ 时，KL 散度简化为 $\tfrac12(\boldsymbol\mu_p-\boldsymbol\mu_q)^T\Sigma^{-1}(\boldsymbol\mu_p-\boldsymbol\mu_q)$，与一维等方差的结果一致。
- 当 $Q=\mathcal N(\mathbf0,I_k)$ 时，单位矩阵的行列式为 1，逆矩阵仍为自身，因此公式简化为

$$
D_{\mathrm{KL}}(P\|Q)
=\frac12\left[\boldsymbol\mu_p^T\boldsymbol\mu_p
+\operatorname{tr}(\Sigma_p)-k-\ln|\Sigma_p|\right].
$$

例如 $P=\mathcal N(1,4)$、$Q=\mathcal N(0,1)$，第二个参数表示方差：

$$
D_{\mathrm{KL}}(P\|Q)
=\frac12(1+4-1-\ln4)
\approx1.306853.
$$

<span id="44-二次型期望不是高斯熵"></span>

<span id="44-由二次型期望计算高斯微分熵"></span>

<span id="44-顺便算出高斯分布的微分熵"></span>

### 4.4 由二次型的期望推导高斯分布的微分熵

第 4.2 节的结果还可以用来计算高斯分布的微分熵。根据第 4.1 节的密度公式，$-\ln p(\mathbf X)$ 由归一化系数的负对数和二次型的一半组成。后者的期望已经求出，为 $k/2$，由此就能计算高斯分布的微分熵。[1]

$$
\begin{aligned}
h(P)
&=-\mathbb E_P[\ln p(\mathbf X)]\\
&=\frac{k}{2}\ln(2\pi)+\frac12\ln|\Sigma_p|+\frac{k}{2}\\
&=\frac12\ln\left((2\pi e)^k|\Sigma_p|\right).
\end{aligned}
$$

从公式中的 $\ln|\Sigma_p|$ 可以看到，微分熵会随坐标单位改变，取值也可能为负。若对两个分布同时进行相同的单位换算，密度比中的换算因子会相互抵消，因此 KL 散度保持不变。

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
