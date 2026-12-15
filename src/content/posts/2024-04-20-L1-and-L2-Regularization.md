---
title: 为什么 L1 正则化比 L2 更容易得到稀疏解？
published: 2024-04-20
description: 通过参数约束、梯度更新和贝叶斯先验解释 L1 与 L2 正则化，再用次梯度、软阈值解和几何图说明 L1 如何产生稀疏解。
category: Machine Learning
tags:
- machine learning
- mathematics
- statistics
draft: false
---

<span id="0-前言"></span>

<span id="0-正则化如何改变训练目标"></span>

<span id="0-为什么要给参数加惩罚"></span>

## 0. 为什么要在训练损失中加入正则项？

假设两个线性模型使用相同的输入特征。第一个模型的训练损失略低，但拟合数据时需要很大的回归系数。第二个模型用小得多的系数就能达到相近的预测效果。如果只比较训练损失，我们总会选择第一个模型，即使它可能只是更好地拟合了训练集中的噪声。

正则化将参数的大小也纳入优化目标。L1 对各个参数的绝对值求和，L2 对各个参数的平方求和。两种惩罚都会限制参数的大小，但对最优解的影响不同。**L2 通常会缩小回归系数，L1 则更容易让部分系数恰好等于零。**

<span id="1-公式与系数约定"></span>

<span id="1-l1-和-l2-的惩罚项怎么写"></span>

## 1. L1 与 L2 正则项如何改变优化目标

设模型有 $d$ 个参数，组成向量 $w\in\mathbb R^d$。以 $n$ 个训练样本的平均损失作为数据损失 $L(w)$，则

$$
L(w)=\frac1n\sum_{i=1}^n\ell(f(w,x_i),y_i).
$$

其中，$(x_i,y_i)$ 是第 $i$ 个样本的输入和标签，$f(w,x_i)$ 是模型的预测结果，$\ell$ 衡量预测值与标签之间的差异。例如，在线性回归中，可以取 $f(w,x_i)=w^\top x_i$，并使用平方损失 $\ell=\frac12(f-y_i)^2$。

在数据损失的基础上分别加入 L1 和 L2 正则项，得到以下两个优化目标，其中 $\lambda\ge0$ 控制正则化强度：

$$
J_{\mathrm{L1}}(w)=L(w)+\lambda\|w\|_1,
\qquad
J_{\mathrm{L2}}(w)=L(w)+\lambda\|w\|_2^2.
$$

其中 $\|w\|_1=\sum_j|w_j|$，$\|w\|_2^2=\sum_jw_j^2$。L2 正则项使用的是**范数的平方**。也有资料把它写成 $(\lambda_2/2)\|w\|_2^2$，这样梯度是 $\lambda_2w$；与本文等价时需要 $\lambda_2=2\lambda$。

数据损失取总和还是平均值也会影响系数。把平均损失换成 $n$ 个样本的总损失时，正则项的系数也要乘 $n$，才能保持两者的相对权重。

回到开头的两个模型。假设它们的平均损失分别为 $0.10$ 和 $0.15$，参数向量的平方范数分别为 $10$ 和 $1$。取 $\lambda=0.01$ 时，第一个模型的目标值为 $0.10+0.01\times10=0.20$，第二个模型的目标值为 $0.15+0.01\times1=0.16$。第二个模型虽然多了 0.05 的数据损失，却减少了 0.09 的正则化惩罚，因此总损失更低。实际训练中，可以根据验证集上的预测表现选择 $\lambda$。

比较系数大小还有一个前提，即输入特征的尺度可比。例如，将长度单位从米改成厘米，为了保持预测结果不变，线性模型中对应的系数要缩小到原来的 $1/100$，正则项也随之改变。因此，训练前通常会对特征进行标准化，所需的均值和方差从训练集估计。截距是否参与正则化可以单独设置，下文的 $w$ 只包含参与正则化的参数。

<span id="2-为什么限制参数可能有帮助"></span>

<span id="2-参数大小与模型对输入的敏感度"></span>

## 2. 参数大小如何影响模型对输入扰动的敏感度

如果模型过度拟合训练数据中的噪声，分类边界可能变得十分曲折，输入的微小变化也可能引起预测结果的大幅波动。要解释限制权重为何有助于缓解这种现象，需要先分析权重与模型局部变化率之间的关系。

<span id="21-taylor-展开能说明什么"></span>

<span id="21-taylor-展开的条件与局限"></span>

<span id="21-参数小函数就一定更平滑吗"></span>

### 2.1 从泰勒展开分析输入扰动对预测值的影响

固定参数 $w$，考虑单变量输入 $x$。若 $f(w,\cdot)$ 在 $a$ 附近三次连续可微，则在 $a$ 处作二阶泰勒展开可得

$$
f(w,x)=f(w,a)+\partial_x f(w,a)(x-a)
+\frac{\partial_x^2f(w,a)}2(x-a)^2+R_3(x).
$$

如果连接 $a$ 与 $x$ 的区间上满足 $|\partial_x^3f(w,\xi)|\le M$，则：

$$
|R_3(x)|\le\frac M6|x-a|^3.
$$

一阶导数表示函数在 $a$ 处的斜率，二阶导数描述斜率的变化率。上式给出了输入 $x$ 在 $a$ 附近变化时，预测值如何随之变化。要进一步判断缩小权重能否降低这种敏感度，还需要分析这些导数如何依赖于 $w$。对于 ReLU 这样的激活函数，由于折点处不可导，上述展开只适用于避开折点的区间。

在线性模型 $f(w,x)=w^\top x$ 中，Cauchy–Schwarz 不等式给出：

$$
|f(w,x)-f(w,x')|\le\|w\|_2\|x-x'\|_2.
$$

因此，当输入的变化量 $\|x-x'\|_2$ 不超过 $\delta$ 时，预测值的变化量就不会超过 $\|w\|_2\delta$。在线性模型中，限制权重的 L2 范数可以直接降低这个上界。对于多层网络，还需要考虑各层的组合方式以及归一化操作对输入扰动的影响。

<span id="3-正则化的三种理解"></span>

## 3. 从参数约束、梯度更新和贝叶斯先验理解正则化

<span id="31-给权重加约束什么时候与惩罚形式对应"></span>

<span id="31-参数约束与惩罚项的对应条件"></span>

<span id="31-限制参数大小和给参数加惩罚一样吗"></span>

### 3.1 参数约束与正则化惩罚在什么条件下等价？

记 $R(w)=\|w\|_1$ 或 $R(w)=\|w\|_2^2$。约束问题是：

$$
\min_w L(w)\quad\text{subject to}\quad R(w)\le C,\qquad C\ge0.
$$

约束形式只考虑满足 $R(w)\le C$ 的参数，惩罚形式则允许用更大的参数换取更小的数据损失。要让两种形式得到同一个最优解，关键是找到与约束上限 $C$ 对应的惩罚系数 $\lambda$。

对应的拉格朗日函数（Lagrangian）为：

$$
\mathcal L(w,\lambda)=L(w)+\lambda(R(w)-C),\qquad\lambda\ge0.
$$

固定 $\lambda$ 后，$-\lambda C$ 与 $w$ 无关，去掉这一项就得到了第 1 节的惩罚目标 $L(w)+\lambda R(w)$。因此，寻找合适的惩罚系数，可以转化为寻找约束问题的最优拉格朗日乘子。

以可微的凸函数 $L:\mathbb R^d\to\mathbb R$ 和上述凸函数 $R$ 为例，若约束问题存在最优解并满足 Slater 条件，即存在 $\bar w$ 使 $R(\bar w)<C$，则最优解可以与非负乘子 $\lambda^*$ 配对，满足 KKT 条件：

$$
\begin{aligned}
R(w^*)&\le C &&\text{（可行性）},\\
\lambda^*&\ge0 &&\text{（乘子符号）},\\
\lambda^*(R(w^*)-C)&=0 &&\text{（互补松弛）},\\
0&\in\nabla L(w^*)+\lambda^*\partial R(w^*)
&&\text{（驻点条件）}.
\end{aligned}
$$

其中，互补松弛条件揭示了 $C$ 和 $\lambda^*$ 的关系。如果最优解严格位于约束区域内部，即 $R(w^*)<C$，则 $\lambda^*=0$。如果 $\lambda^*>0$，最优解一定位于边界 $R(w^*)=C$ 上。驻点条件则要求数据损失的梯度与正则项的某个次梯度恰好抵消。

这里 $\partial R$ 是次梯度集合，允许处理 L1 在零点不可导的情况。满足上面的凸性和约束条件时，可以用 KKT 条件判断全局最优解。换成一般的非凸问题，即使满足 KKT 条件，也未必是全局最优。[Boyd and Vandenberghe，Convex Optimization，第 5 章](https://www.stanford.edu/~boyd/cvxbook/bv_cvxbook.pdf)

反过来，若已知惩罚问题的全局最优解 $w_\lambda$，取 $C=R(w_\lambda)$ 即可得到对应的约束问题。假设约束范围内存在数据损失更小的解，由于它的正则项也不会更大，总目标值就会低于 $w_\lambda$ 对应的目标值，这与全局最优的假设矛盾。这个方向的推导无需假设损失函数具有凸性。

由约束问题寻找惩罚系数时，严格可行点的条件就很重要。例如，在约束 $w^2\le0$ 下最小化 $(w-1)^2$，唯一可行解是 0，且不存在严格可行点。对应的惩罚目标 $(w-1)^2+\lambda w^2$ 的最优解为 $1/(1+\lambda)$。随着 $\lambda$ 增大，最优解趋近于 0，但任何有限的 $\lambda\ge0$ 都无法使它恰好等于 0。

<span id="32-让权重衰减先限定优化器"></span>

<span id="32-普通-sgd-中的-l2-与权重衰减"></span>

### 3.2 普通 SGD 中 L2 正则化与权重衰减的等价关系

设 $w_t$ 为第 $t$ 次更新前的参数，$\eta_t>0$ 为本次更新的学习率。对第 1 节中的 L2 目标求导，除了数据损失的梯度 $\nabla L(w_t)$，还会得到正则项的梯度 $2\lambda w_t$。将两项代入梯度下降的更新公式，整理可得

$$
\begin{aligned}
w_{t+1}
&=w_t-\eta_t\bigl(\nabla L(w_t)+2\lambda w_t\bigr)\\
&=(1-2\eta_t\lambda)w_t-\eta_t\nabla L(w_t).
\end{aligned}
$$

当 $0<2\eta_t\lambda<1$ 时，第一项将旧权重乘以一个小于 1 的正数，这就是权重衰减。第二项是数据梯度带来的更新，可能使参数的绝对值增大。对于普通 SGD，只需将上式中的 $\nabla L$ 换成当前小批量样本的平均梯度。

当优化器引入动量或自适应缩放后，L2 正则项的梯度也会参与历史状态的计算，更新结果通常会与直接衰减权重有所不同。具体推导见 [Weight Decay 与 L2 Regularization](/posts/2024-04-20-weight-decay-and-l2-regularization/)。

<span id="33-参数先验mle-与-map-的区别"></span>

<span id="33-从贝叶斯先验看-l1-和-l2"></span>

### 3.3 L1 与 L2 正则化分别对应哪种参数先验？

对于固定数据 $\mathcal D$，贝叶斯公式为：

$$
p(w\mid\mathcal D)=\frac{p(\mathcal D\mid w)p(w)}{p(\mathcal D)}.
$$

最大似然估计（MLE）寻找使似然 $p(\mathcal D\mid w)$ 最大的参数。最大后验估计（MAP）还考虑了参数的先验分布 $p(w)$，目标是最大化后验密度。对后验密度取负对数，并省略与 $w$ 无关的分母项，便得到

$$
\hat w_{\mathrm{MAP}}=
\operatorname*{argmin}_w\left[-\log p(\mathcal D\mid w)-\log p(w)\right].
$$

这样，原本相乘的似然与先验就变成了两个相加的损失项，形式上与第 1 节的正则化目标一致。

在监督学习里，固定输入 $X=(x_1,\ldots,x_n)$，记标签为 $Y=(y_1,\ldots,y_n)$。给定 $X,w$ 后，如果标签相互独立，并且每个标签只依赖对应输入和参数，条件似然就能写成 $p(Y\mid X,w)=\prod_i p(y_i\mid x_i,w)$。取负对数得到逐样本损失之和。剩下的 $-\log p(w)$ 就是正则项，它的形式由先验决定。

若各坐标独立服从零均值 Gaussian 先验 $w_j\sim\mathcal N(0,\sigma^2)$，则：

$$
p(w_j)=\frac1{\sqrt{2\pi}\sigma}
\exp\left(-\frac{w_j^2}{2\sigma^2}\right),\qquad
-\log p(w)=\frac{\|w\|_2^2}{2\sigma^2}+\text{constant}.
$$

若各坐标独立服从 Laplace 先验 $w_j\sim\operatorname{Laplace}(0,b)$，则：

$$
p(w_j)=\frac1{2b}\exp\left(-\frac{|w_j|}{b}\right),\qquad
-\log p(w)=\frac{\|w\|_1}{b}+\text{constant}.
$$

由此可见，当 $L$ 是总负对数似然时，高斯先验对应系数为 $\lambda=1/(2\sigma^2)$ 的 L2 正则项，拉普拉斯先验对应系数为 $\lambda=1/b$ 的 L1 正则项。若使用第 1 节中的平均损失，整个 MAP 目标应同时除以 $n$，因此两个正则化系数也要分别除以 $n$。

<span id="4-为什么-l1-更容易产生零系数"></span>

## 4. L1 正则化为什么更容易产生稀疏解？

<span id="41-密度形状先把尺度写清楚"></span>

<span id="41-laplace-与-gaussian-的密度形状"></span>

<span id="41-先比较-laplace-和-gaussian-的形状"></span>

### 4.1 拉普拉斯分布与高斯分布在零点附近的差异

拉普拉斯分布的密度曲线在零点有一个尖角，高斯分布的密度曲线在零点则是平滑的。两者在零点处的密度大小还取决于各自的尺度参数。以下表为例，分别计算两种分布在 0、1.5 和 3 处的概率密度。

| 分布 | 密度 $p(w)$ | $p(0)$ | $p(1.5)$ | $p(3)$ |
| --- | --- | --- | --- | --- |
| $\operatorname{Laplace}(0,b=1.5)$ | $\frac13e^{-\lvert w\rvert/1.5}$ | $1/3\approx0.333333$ | $e^{-1}/3\approx0.122626$ | $e^{-2}/3\approx0.045112$ |
| $\mathcal N(0,\sigma^2=2.25)$ | $\frac1{1.5\sqrt{2\pi}}e^{-w^2/4.5}$ | $0.265962$ | $0.161314$ | $0.035994$ |

表中两个尺度参数都是 1.5，含义却不同。Gaussian 的标准差是 $\sigma=1.5$，方差为 $2.25$。Laplace 的尺度是 $b=1.5$，方差为 $2b^2=4.5$。具体定义可对照 [SciPy Laplace 文档](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.laplace.html) 与 [SciPy Normal 文档](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.norm.html)。

要解释 L1 正则化为什么容易产生零系数，关键在于密度曲线在零点附近的形状。对拉普拉斯密度取负对数后，零点处的尖峰对应绝对值函数的尖角，这使得正则项在零点两侧有不同的斜率。

<span id="42-l1-在零点的次梯度"></span>

### 4.2 绝对值函数在零点的次梯度与最优性条件

绝对值函数在零点处的左导数为 −1，右导数为 1，因此普通导数不存在。对于凸函数，可以考虑经过函数图像上某一点、且始终位于图像下方或与之相切的直线。这些直线的斜率就是该点的次梯度。对于绝对值函数，零点处所有符合条件的斜率组成区间 $[-1,1]$：

$$
\partial|w_j|=\begin{cases}
\{1\},&w_j>0,\\
[-1,1],&w_j=0,\\
\{-1\},&w_j<0.
\end{cases}
$$

因此，对可微凸损失，L1 目标的最优性条件是：

$$
0\in\nabla L(w^*)+\lambda\partial\|w^*\|_1.
$$

假设最优解的第 $j$ 个系数为 0。只要 $|\partial_jL(w^*)|\le\lambda$，L1 正则项在该坐标上的次梯度集合 $[-\lambda,\lambda]$ 中就存在一个值，可以恰好抵消数据梯度。相比之下，L2 正则项的梯度 $2\lambda w_j$ 在零点恒为 0，只有数据梯度也为 0 时，这个坐标才满足最优性条件。

上述条件描述的是最优解的性质。若采用普通次梯度法迭代，单次更新可能直接跨过零点，使参数在零点两侧波动。

<span id="43-可以手算的-soft-thresholding"></span>

### 4.3 平方损失下的软阈值解

考虑最简单的平方损失：

$$
\min_w\frac12\|w-z\|_2^2+\lambda\|w\|_1.
$$

其中 $z$ 是固定的目标向量。去掉正则项时，最优解为 $w=z$。加入 L1 正则项后，目标函数仍然可以按坐标分解，因此只需分别最小化每个坐标对应的 $\frac12(w_j-z_j)^2+\lambda|w_j|$。

- 若 $w_j>0$，导数为 $w_j-z_j+\lambda$，置零得 $w_j=z_j-\lambda$，它只有在 $z_j>\lambda$ 时才符合正号假设。
- 若 $w_j<0$，导数为 $w_j-z_j-\lambda$，置零得 $w_j=z_j+\lambda$，要求 $z_j<-\lambda$。
- 若 $|z_j|\le\lambda$，则在 $w_j=0$ 处，数据梯度 $-z_j$ 可以被 L1 正则项的次梯度抵消，因此最优解为 $w_j=0$。

合并这三种情况，得到软阈值（Soft Thresholding）解：

$$
w_j^*=\operatorname{sign}(z_j)\max(|z_j|-\lambda,0).
$$

取 $z=(3,-0.4,0.2)$、$\lambda=0.5$，得到 $w^*=(2.5,0,0)$。而在同一个平方损失上加入本文定义的 L2 项，解为：

$$
w^*=\frac{z}{1+2\lambda}=(1.5,-0.2,0.1).
$$

对于 L2 正则化，每个坐标对应的导数为 $w_j-z_j+2\lambda w_j$，令其为零就得到 $(1+2\lambda)w_j=z_j$。对比两个解可以发现，L2 将所有坐标按相同比例缩小。L1 则将各坐标的绝对值减去固定的 $\lambda$，绝对值不超过 $\lambda$ 的坐标直接取零。

在线性回归的平方损失上加入 L1 正则项，就得到了 LASSO。上述例子之所以能通过一次软阈值运算求解，是因为目标函数可以按坐标分解。一般的线性回归中，多个系数共同影响同一个预测值，往往需要迭代求解。[Ryan Tibshirani：Subgradients and Soft Thresholding](https://www.stat.cmu.edu/~ryantibs/convexopt-F13/lectures/06-sgs.pdf)

<span id="44-几何性质"></span>

<span id="44-l1-与-l2-约束的几何形状"></span>

<span id="44-从几何图看-l1-为什么容易得到零系数"></span>

### 4.4 从约束区域的几何形状理解稀疏性

![L1、L2 和弹性网络三种惩罚项取值为 1 时对应的等值线。](/images/llm-series/sourced/sklearn-penalties.png)

图中的横轴和纵轴分别代表两个回归系数。三条曲线围成的区域分别对应正则化惩罚不超过 1 的参数集合。L1 的约束区域是深蓝色菱形，L2 的约束区域是青色圆盘，橙色曲线则对应结合两种惩罚的 elastic-net。菱形的四个顶点都位于坐标轴上，因此只要最优解位于其中一个顶点，就有一个系数恰好为零。

要确定最优解的位置，还需要结合数据损失的等高线。下图中的椭圆以无约束的最小二乘解为中心，椭圆越小，对应的损失越低。

![损失函数的椭圆等高线分别与 L2 约束的圆和 L1 约束的菱形相切。](/images/llm-series/sourced/lasso-ridge-astroml-original.png)

图中的无约束解位于可行区域之外。从这个解出发，随着损失值增大，椭圆逐渐向外扩展。等高线与约束区域首次接触的位置，就是满足约束条件的最小损失点。

- **岭回归（左图）**。损失等高线与 L2 约束区域的圆弧相切，两个系数都不为零。
- **LASSO（右图）**。损失等高线与 L1 约束区域在纵轴上的顶点相接，因此横轴对应的系数 $\theta_1$ 恰好为 0。

在三维空间中，L1 的约束区域变成八面体，在更高维空间中称为交叉多胞体（cross-polytope）。解落在棱上或顶点时，多个坐标都可能为零。L2 的边界则始终是光滑的球面，约束 $\|w\|_2^2\le C$ 对应的半径为 $\sqrt C$。

利用这一性质，可以通过 LASSO 筛选特征。如果两个特征高度相关，模型可能只保留其中一个特征的非零系数。此时，样本或正则化强度的变化都可能影响最终选中的特征。

<span id="reference"></span>

## 参考资料

1. [Boyd and Vandenberghe, Convex Optimization](https://www.stanford.edu/~boyd/cvxbook/bv_cvxbook.pdf)，第 5 章的强对偶、Slater 条件与 KKT
2. [Ryan Tibshirani, Subgradients](https://www.stat.cmu.edu/~ryantibs/convexopt-F13/lectures/06-sgs.pdf)，零点次梯度与 Soft Thresholding
3. [SciPy：Laplace](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.laplace.html) 与 [Normal](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.norm.html)，密度及尺度参数
4. [Loshchilov and Hutter, Decoupled Weight Decay Regularization](https://arxiv.org/abs/1711.05101)，L2 与 Weight Decay 的区别

<details class="image-credits" data-pagefind-ignore>
<summary>配图来源与许可</summary>

1. [scikit-learn 官方 SGD: Penalties 示例](https://scikit-learn.org/stable/auto_examples/linear_model/plot_sgd_penalties.html)，The scikit-learn developers，[BSD-3-Clause 许可](/images/llm-series/sourced/sklearn-LICENSE.txt)。
2. [astroML，Ridge and Lasso: Geometric Interpretation](https://www.astroml.org/book_figures/chapter8/fig_lasso_ridge.html)，Jake VanderPlas，教材图 8.3，作者示例标注 [BSD 许可](/images/llm-series/sourced/astroml-LICENSE.txt)。[原图链接](https://www.astroml.org/_images/fig_lasso_ridge_1.png)。

</details>
