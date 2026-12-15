---
title: KL 散度是什么，怎么计算
published: 2024-04-19
description: 用多付出的预测损失理解 KL 散度，再推导它为什么非负、如何联系交叉熵和互信息，以及高斯分布的 KL 怎么算。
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

## 0. 用错分布，会多付出多少预测损失

假设一个事件发生的概率是 10%，模型却报了 20%。事件发生时，模型给的概率更高，按负对数算，损失反而更小。可在另外 90% 的时候，模型只给了“没发生”80% 的概率，每次都要多付出一点损失。把两种情况放在一起算，最后多付出了多少？

设真实分布为 $P$，模型给出的分布为 $Q$。观察到结果 $x$ 时，两种预测的损失分别是 $-\ln P(x)$ 和 $-\ln Q(x)$，模型多付出的部分就是 $\ln[P(x)/Q(x)]$。**按真实分布 $P$ 对这部分差额求平均，得到的就是 KL 散度 $D_{\mathrm{KL}}(P\|Q)$。**

交换两个分布，求平均时的权重也跟着从 $P$ 换成了 $Q$。第 2 节会用这组概率算算两个方向差多少。

本文统一使用自然对数 $\ln$，单位是 nat；改用 $\log_2$ 时单位为 bit，数值相差一个固定比例。

## 1. 定义

<span id="11-离散版本与零概率"></span>

<span id="11-离散分布的定义与零概率处理"></span>

### 1.1 离散分布怎么算，概率为零怎么办

设 $P$ 和 $Q$ 定义在同一个离散样本空间 $\mathcal X$ 上：

$$
\begin{aligned}
D_{\mathrm{KL}}(P\|Q)
&=\sum_{x\in\mathcal X}P(x)\ln\frac{P(x)}{Q(x)}\\
&=\mathbb E_{X\sim P}\left[\ln\frac{P(X)}{Q(X)}\right].
\end{aligned}
$$

$\mathbb E_{X\sim P}$ 表示按分布 $P$ 加权平均；在离散情形下，就是前一行按各个 $P(x)$ 加权的求和。

定义中的零概率项按以下规则处理：[1]

- 若 $P(x)=0$，这一项按约定取 0，包括 $P(x)=Q(x)=0$ 的情况；可以直接只对 $P(x)>0$ 的位置求和
- 若 $P(x)>0$ 但 $Q(x)=0$，则 $D_{\mathrm{KL}}(P\|Q)=+\infty$：真实可能发生的结果，被预测模型判定为绝不可能

因此，KL 要有有限值，$Q$ 就必须覆盖 $P$ 中所有概率为正的位置。对于有限样本空间，这个条件已经足够；对于无限样本空间，即使这些位置的 $Q(x)$ 都大于 0，求和仍可能发散。

例如，$P=(1,0)$、$Q=(1/2,1/2)$ 时，$D_{\mathrm{KL}}(P\|Q)=\ln2$，但反过来的 KL 是 $+\infty$。方向不仅影响大小，还可能影响是否有限。

<span id="12-连续版本与绝对连续"></span>

<span id="12-连续分布的定义与绝对连续条件"></span>

### 1.2 连续分布怎么计算 KL

如果 $P$ 和 $Q$ 在同一空间中分别有概率密度 $p$ 和 $q$，把求和换成积分就得到：

$$
D_{\mathrm{KL}}(P\|Q)
=\int p(x)\ln\frac{p(x)}{q(x)}\,dx.
$$

连续分布里要看一段范围内积累的概率。比如 $P$ 在某个区间上有正概率，$Q$ 在整个区间上都给零概率，KL 就会变成 $+\infty$。如果只把 $q$ 在某一个点的值改为零，积分则保持不变。

写得更一般一些，KL 有限要求对任意可测集合 $A$，只要 $Q(A)=0$，就有 $P(A)=0$。这叫作 **$P$ 对 $Q$ 绝对连续**，记作 $P\ll Q$。满足这个条件后，还要看积分是否收敛。

<span id="2-它为什么不是距离"></span>

<span id="2-非负性不对称性与三角不等式"></span>

## 2. KL 为什么非负，却不能当作距离

<span id="21-非负性与取零的条件"></span>

### 2.1 为什么 KL 不小于零

KL 满足：

$$
D_{\mathrm{KL}}(P\|Q)\ge0,
\qquad
D_{\mathrm{KL}}(P\|Q)=0\iff P=Q.
$$

离散情形的 $P=Q$ 表示每个位置的概率都相同；密度形式中表示 $p=q$ 几乎处处，即允许在零测集上不同，但它们仍定义同一个概率分布。[1]

可以先把 Jensen 不等式理解为：对凸函数，“先算函数再加权平均”不小于“先加权平均再算函数”。下面在有限离散空间上证明。令 $S=\{x:P(x)>0\}$；先假设 $Q(x)>0$ 对所有 $x\in S$ 成立。由于 $-\ln$ 是严格凸函数，使用 Jensen 不等式：

$$
\begin{aligned}
D_{\mathrm{KL}}(P\|Q)
&=\sum_{x\in S}P(x)\left[-\ln\frac{Q(x)}{P(x)}\right]\\
&\ge-\ln\left(\sum_{x\in S}P(x)\frac{Q(x)}{P(x)}\right)\\
&=-\ln\left(\sum_{x\in S}Q(x)\right)\ge0.
\end{aligned}
$$

最后一步用到了 $\sum_{x\in S}Q(x)\le1$。如果 $S$ 中某个位置的 $Q(x)$ 为零，第 1 节已经算出这时 KL 为 $+\infty$。

若最后等于 0，上述两个不等式必须同时取等号：第一步要求 $Q(x)/P(x)$ 在 $S$ 上为常数，第二步要求 $\sum_{x\in S}Q(x)=1$。两者合起来得到常数为 1，且 $Q$ 在 $S$ 外没有概率质量，所以 $P=Q$。反过来，把 $P=Q$ 代入定义自然得到 0。

### 2.2 不对称

回到开头的例子，$P=(0.1,0.9)$、$Q=(0.2,0.8)$。先按真实概率加权，再交换两个分布：

$$
\begin{aligned}
D_{\mathrm{KL}}(P\|Q)
&=0.1\ln\frac{0.1}{0.2}+0.9\ln\frac{0.9}{0.8}\approx0.036690,\\
D_{\mathrm{KL}}(Q\|P)
&=0.2\ln\frac{0.2}{0.1}+0.8\ln\frac{0.8}{0.9}\approx0.044403.
\end{aligned}
$$

第一个方向上，事件发生时省下的损失，抵不过它没发生时多付出的损失。平均每次多付出约 $0.03669$ nat。交换方向后变成约 $0.04440$ nat，KL 的不对称性就体现在这里。

### 2.3 不满足三角不等式

仍取上面的 $P,Q$，再令 $R=(0.3,0.7)$。直接计算可得：

$$
\begin{aligned}
D_{\mathrm{KL}}(P\|R)&\approx0.116322,\\
D_{\mathrm{KL}}(P\|Q)+D_{\mathrm{KL}}(Q\|R)
&\approx0.036690+0.025732\\
&\approx0.062422.
\end{aligned}
$$

从 $P$ 直接算到 $R$ 得到 $0.116322$，经过 $Q$ 分两段加起来却只有 $0.062422$。这违反了距离应满足的三角不等式。

## 3. 与熵、交叉熵和互信息的关系

<span id="31-固定真实分布时为什么用交叉熵训练"></span>

### 3.1 固定真实分布时，交叉熵与 KL 的优化关系

对离散分布，熵和交叉熵分别为：

$$
H(P)=-\sum_xP(x)\ln P(x),
\qquad
H(P,Q)=-\sum_xP(x)\ln Q(x).
$$

在这些量有限时，展开定义得到：

$$
\begin{aligned}
D_{\mathrm{KL}}(P\|Q)
&=\sum_xP(x)\ln P(x)-\sum_xP(x)\ln Q(x)\\
&=H(P,Q)-H(P).
\end{aligned}
$$

训练时，数据分布 $P$ 固定，能调整的是模型 $Q$。上式里的 $H(P)$ 是常数，所以最小化交叉熵和最小化 $D_{\mathrm{KL}}(P\|Q)$ 会选出相同的解。

实际拿到的是样本 $x_1,\ldots,x_n$，我们用它们的平均损失 $-\frac1n\sum_i\ln Q(x_i)$ 估计交叉熵。做分类时，模型根据输入 $x_i$ 预测标签，单条样本的损失就写成 $-\ln Q(y_i\mid x_i)$。

如果 $P$ 也随参数变化，就要保留 $H(P)$ 这一项。连续分布用微分熵做同样的推导，前提仍是各项有限，这样相减才有意义。

:::note
如果想先理解熵为什么采用负对数，可以看我在 B 站的[介绍视频](https://www.bilibili.com/video/BV1kg411u7RP)。语言模型中的交叉熵与困惑度，可接着阅读 [Perplexity](/posts/2024-04-10-perplexity/)。
:::

<span id="32-互信息是特定两个分布之间的-kl"></span>

### 3.2 用 KL 散度表示互信息

互信息衡量知道 $X$ 后，$Y$ 的不确定性平均减少了多少。它可以写成实际联合分布 $P_{XY}$ 与边缘分布乘积 $P_XP_Y$ 之间的 KL。后一个分布保留 $X$、$Y$ 各自的分布，但让两者相互独立。[1]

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

![离散熵、条件熵和互信息的关系](/images/llm-series/annotated/statistics-mutual-information-annotated.webp)

从右圆 $H(Y)$ 看起。知道 $X$ 后，$Y$ 还剩多少不确定性？对每个 $x$ 算出 $Y$ 的条件熵，再按 $p(x)$ 求平均，得到右侧的③ $H(Y\mid X)$。从整个右圆减去这一块，剩下的重叠部分②就是互信息。

反过来读左圆也一样，①是知道 $Y$ 后还剩下的 $H(X\mid Y)$，重叠部分仍是同一个 $I(X;Y)$。两个圆合起来是④联合熵 $H(X,Y)$，重叠部分只算一次。

把 KL 取零的条件用在这里，就得到：

$$
I(X;Y)=0
\iff P_{XY}=P_XP_Y
\iff X\text{ 与 }Y\text{ 独立}.
$$

举个例子，令 $X$ 等概率取 0、1，每次都让 $Y=X$。实际只会出现 $(0,0)$ 和 $(1,1)$，各占一半。若保留两个变量各自的分布，让它们独立，四种组合就各占四分之一。代入公式得

$$
I(X;Y)=\tfrac12\ln\frac{1/2}{1/4}+\tfrac12\ln\frac{1/2}{1/4}=\ln2.
$$

原来猜 $Y$ 还要二选一，知道 $X$ 就能确定 $Y$。这正好省下 $\ln2$ nat，也就是 1 bit。若改成两枚各自独立的公平硬币，知道其中一枚的结果对预测另一枚毫无帮助，互信息就变成了 0。

## 4. 两个多元高斯分布之间的 KL

两个高斯分布可以差在中心位置，也可以差在各个方向上伸展的幅度。前者看均值，后者看协方差。设这两个分布为

$$
P=\mathcal N(\boldsymbol\mu_p,\Sigma_p),
\qquad
Q=\mathcal N(\boldsymbol\mu_q,\Sigma_q),
$$

其中 $\boldsymbol\mu_p,\boldsymbol\mu_q\in\mathbb R^k$ 是均值列向量，$k$ 是维数。这里取对称正定的协方差矩阵 $\Sigma_p,\Sigma_q\in\mathbb R^{k\times k}$，这样两个矩阵都可逆，行列式也都为正。

若矩阵记号不熟，可以先看一维版本，其中 $\sigma_p^2,\sigma_q^2>0$ 是方差：

$$
D_{\mathrm{KL}}(P\|Q)=\frac12\left[
\ln\frac{\sigma_q^2}{\sigma_p^2}-1
+\frac{\sigma_p^2}{\sigma_q^2}
+\frac{(\mu_p-\mu_q)^2}{\sigma_q^2}\right].
$$

最后一项衡量均值偏移，前几项衡量分布宽度的差异。下面的矩阵推导就是把这个式子推广到多个变量。

<span id="41-从密度展开"></span>

![两条高斯密度曲线及计算 KL 时需要积分的函数](/images/llm-series/sourced/kl-gaussian-mundhenk-original.png)

左上图的蓝线是 $p(x)$，紫线是 $q(x)$。蓝线高于紫线的地方，$p(x)\ln[p(x)/q(x)]$ 为正，右上图的曲线就在横轴上方。两条密度曲线相交时，右边的曲线也恰好穿过零点。把右图横轴上方的面积减去下方的面积，就得到了 KL。

下排把蓝线固定，依次把另一条曲线的中心向右移。两边的方差相同，代入一维公式，前三项正好抵消，只剩下 $(\mu_p-\mu_q)^2/(2\sigma^2)$。均值相差越远，右图的积分就越大。这个例子里交换两个均值，结果也一样。

### 4.1 展开高斯分布的对数密度

这里 $|\Sigma|$ 表示行列式，$\Sigma^{-1}$ 表示逆矩阵，上标 $T$ 表示转置。多维公式中经常出现的二次型 $(\mathbf x-\boldsymbol\mu)^T\Sigma^{-1}(\mathbf x-\boldsymbol\mu)$，在一维时就是熟悉的 $(x-\mu)^2/\sigma^2$。

$P$ 的密度为：

$$
p(\mathbf x)
=\frac{1}{(2\pi)^{k/2}|\Sigma_p|^{1/2}}
\exp\left[-\frac12(\mathbf x-\boldsymbol\mu_p)^T\Sigma_p^{-1}(\mathbf x-\boldsymbol\mu_p)\right].
$$

把两个对数密度相减，再对 $\mathbf X\sim P$ 求期望：

$$
\begin{aligned}
D_{\mathrm{KL}}(P\|Q)
={}&\frac12\ln\frac{|\Sigma_q|}{|\Sigma_p|}\\
&-\frac12\mathbb E_P\left[(\mathbf X-\boldsymbol\mu_p)^T\Sigma_p^{-1}(\mathbf X-\boldsymbol\mu_p)\right]\\
&+\frac12\mathbb E_P\left[(\mathbf X-\boldsymbol\mu_q)^T\Sigma_q^{-1}(\mathbf X-\boldsymbol\mu_q)\right].
\end{aligned}
$$

这两个二次型都按 $P$ 求期望，因为 KL 定义中的观测来自 $P$，最后一项也沿用这个分布。

### 4.2 怎样计算二次型的期望？

先考虑一个更通用的式子。设 $A$ 是固定的 $k\times k$ 矩阵，$\mathbf a$ 是固定向量。令 $\boldsymbol\delta=\boldsymbol\mu_p-\mathbf a$，把 $\mathbf X-\mathbf a$ 拆成 $(\mathbf X-\boldsymbol\mu_p)+\boldsymbol\delta$。

因为 $\mathbb E_P[\mathbf X-\boldsymbol\mu_p]=0$，展开后二次型的交叉项期望为 0，剩下：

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

中间一步使用了 $z^TAz=\operatorname{tr}(Azz^T)$：两边展开后都是 $\sum_{i,j}A_{ij}z_i z_j$。再把期望移进各矩阵元素，$\mathbb E[zz^T]=\Sigma_p$，就得到最后一行。

这个恒等式只需要均值和协方差存在，不依赖高斯假设。分别代入 $A=\Sigma_p^{-1},\mathbf a=\boldsymbol\mu_p$ 和 $A=\Sigma_q^{-1},\mathbf a=\boldsymbol\mu_q$，得到：

$$
\begin{aligned}
\mathbb E_P[(\mathbf X-\boldsymbol\mu_p)^T\Sigma_p^{-1}(\mathbf X-\boldsymbol\mu_p)]&=k,\\
\mathbb E_P[(\mathbf X-\boldsymbol\mu_q)^T\Sigma_q^{-1}(\mathbf X-\boldsymbol\mu_q)]
&=\operatorname{tr}(\Sigma_q^{-1}\Sigma_p)
+(\boldsymbol\mu_p-\boldsymbol\mu_q)^T\Sigma_q^{-1}(\boldsymbol\mu_p-\boldsymbol\mu_q).
\end{aligned}
$$

第一项为什么是 $k$？因为 $\Sigma_p^{-1}\Sigma_p=I_k$，$I_k$ 是对角线上有 $k$ 个 1 的单位矩阵，所以其迹为 $k$。

<span id="43-最终公式与检查"></span>

<span id="43-高斯-kl-的通式与数值例子"></span>

### 4.3 合并结果，代入一个例子

合并上述各项：[2]

$$
\boxed{
\begin{aligned}
D_{\mathrm{KL}}(P\|Q)=\frac12\Bigl[&\ln\frac{|\Sigma_q|}{|\Sigma_p|}-k
+\operatorname{tr}(\Sigma_q^{-1}\Sigma_p)\\
&+(\boldsymbol\mu_p-\boldsymbol\mu_q)^T\Sigma_q^{-1}(\boldsymbol\mu_p-\boldsymbol\mu_q)\Bigr].
\end{aligned}
}
$$

先代入几种简单情况，检查这个公式：

- 当 $P=Q$，行列式比为 1，迹为 $k$，均值差为 0，所以 KL 为 0
- 当 $\Sigma_p=\Sigma_q=\Sigma$，只剩 $\tfrac12(\boldsymbol\mu_p-\boldsymbol\mu_q)^T\Sigma^{-1}(\boldsymbol\mu_p-\boldsymbol\mu_q)$
- 当 $Q=\mathcal N(\mathbf0,I_k)$，公式简化为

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

### 4.4 顺便算出高斯分布的微分熵

顺着第 4.1 节的密度公式，把 $-\ln p(\mathbf X)$ 拆成两部分。指数中的二次型取期望后贡献 $k/2$，另外一部分来自密度前面的归一化系数。相加就得到微分熵：[1]

$$
\begin{aligned}
h(P)
&=-\mathbb E_P[\ln p(\mathbf X)]\\
&=\frac{k}{2}\ln(2\pi)+\frac12\ln|\Sigma_p|+\frac{k}{2}\\
&=\frac12\ln\left((2\pi e)^k|\Sigma_p|\right).
\end{aligned}
$$

微分熵可能为负，也会随坐标单位改变。如果同时给两个分布换单位，密度比里的换算因子会约掉，KL 散度保持不变。

<span id="reference"></span>

## 参考资料

[1] [John Duchi：Lecture Notes on Statistics and Information Theory，第 2 章](https://stanford.edu/class/stats311/lecture-notes.pdf)

[2] [Zhang 等：On the Properties of Kullback-Leibler Divergence Between Multivariate Gaussian Distributions](https://arxiv.org/abs/2102.05485)

[3] [原高斯推导参考：KL Divergence between 2 Gaussian Distributions](https://mr-easy.github.io/2020-04-16-kl-divergence-between-2-gaussian-distributions/)

<details class="image-credits" data-pagefind-ignore>
<summary>配图来源与许可</summary>

1. [《Dive into Deep Learning》Information Theory](https://d2l.ai/chapter_appendix-mathematics-for-deep-learning/information-theory.html)，Aston Zhang、Zachary C. Lipton、Mu Li、Alexander J. Smola，[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)。中文标注版沿用 [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)，[查看原始图片](/images/llm-series/sourced/mutual-information-d2l.svg)。
2. T. Nathan Mundhenk，博士论文附录 C，经作者上传 [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:KL-Gauss-Example.png)，采用 [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/)，[原图链接](https://upload.wikimedia.org/wikipedia/commons/a/a8/KL-Gauss-Example.png)。

</details>
