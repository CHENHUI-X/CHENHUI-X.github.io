---
title: L1 和 L2 正则化有什么区别
published: 2024-04-20
description: 看 L1 和 L2 怎样惩罚参数、改变梯度更新，再用软阈值、次梯度和几何图解释 L1 为什么容易把系数变成零。
category: Machine Learning
tags:
- machine learning
- mathematics
- statistics
draft: false
---

<span id="0-前言"></span>

<span id="0-正则化如何改变训练目标"></span>

## 0. 为什么要给参数加惩罚

有两个模型，一个在训练集上错得更少，另一个用小得多的参数就能做到差不多的效果。训练时怎么在两者之间做选择？

L1 和 L2 正则化都给大参数加了一笔代价。L1 把参数的绝对值加起来，L2 把参数的平方加起来。看起来只差一个平方，结果却很不同。**L2 往往把系数一起缩小，L1 则容易把其中几个直接压到零。** 先用两个模型算一笔账，再看这个差异是怎么来的。

<span id="1-公式与系数约定"></span>

## 1. L1 和 L2 的惩罚项怎么写

设模型参数 $w\in\mathbb R^d$，数据损失为 $L(w)$。例如：

$$
L(w)=\frac1n\sum_{i=1}^n\ell(f(w,x_i),y_i).
$$

$n$ 是训练样本数，$(x_i,y_i)$ 是第 $i$ 个输入及标签，$f(w,x_i)$ 是预测，$\ell$ 计算这条预测的损失，$L$ 是所有样本的平均损失。$d$ 是参数个数，下标 $i$ 表示样本编号，下标 $j$ 表示参数编号。例如线性回归可取 $f(w,x_i)=w^\top x_i$、$\ell=\frac12(f-y_i)^2$。

本文使用如下约定，且始终令 $\lambda\ge0$：

$$
J_{\mathrm{L1}}(w)=L(w)+\lambda\|w\|_1,
\qquad
J_{\mathrm{L2}}(w)=L(w)+\lambda\|w\|_2^2.
$$

其中 $\|w\|_1=\sum_j|w_j|$，$\|w\|_2^2=\sum_jw_j^2$。L2 正则项使用的是**范数的平方**。也有资料把它写成 $(\lambda_2/2)\|w\|_2^2$，这样梯度是 $\lambda_2w$；与本文等价时需要 $\lambda_2=2\lambda$。

数据损失取总和还是平均值也会影响系数。把平均损失换成 $n$ 个样本的总损失时，正则项的系数也要乘 $n$，才能保持两者的相对权重。

回到开头的两个模型。假设它们的平均损失分别为 $0.10$ 和 $0.15$，参数的平方范数分别为 $10$ 和 $1$。取 $\lambda=0.01$，第一个模型的目标值为 $0.10+0.01\times10=0.20$，第二个只有 $0.15+0.01\times1=0.16$。加上 L2 后，第二个模型胜出。至于选多大的 $\lambda$ 对新数据最有利，可以用验证集来挑。

参数大小依赖输入单位。例如把“米”改成“厘米”，保持同一预测所需的线性系数会缩小到原来的 $1/100$，受到的惩罚也变了。因此常先统一特征尺度；标准化所需的均值和方差只能从训练集估计。截距是否惩罚也应单独约定，以下 $w$ 只包括选定要惩罚的参数。

<span id="2-为什么限制参数可能有帮助"></span>

## 2. 参数大小与模型对输入的敏感度

训练数据里有噪声，模型可能为了拟合几个偶然的偏差，把分类边界拧得很曲折。限制权重能不能让预测稳定一点？这取决于权重怎样影响模型对输入变化的反应。

<span id="21-taylor-展开能说明什么"></span>

<span id="21-taylor-展开的条件与局限"></span>

### 2.1 参数小，函数就一定更平滑吗

先固定参数 $w$，只考虑单变量输入 $x$。若 $f(w,\cdot)$ 在 $a$ 附近三次连续可微，则有有限阶展开：

$$
f(w,x)=f(w,a)+\partial_x f(w,a)(x-a)
+\frac{\partial_x^2f(w,a)}2(x-a)^2+R_3(x).
$$

如果连接 $a$ 与 $x$ 的区间上满足 $|\partial_x^3f(w,\xi)|\le M$，则：

$$
|R_3(x)|\le\frac M6|x-a|^3.
$$

一阶导数控制局部斜率，二阶导数描述斜率变化有多快。这个展开只告诉我们输入 $x$ 变一点，输出会怎么变。想知道缩小权重有什么用，还要把导数和 $w$ 联系起来。遇到 ReLU 这样的激活函数，还要注意它在折点处没有导数。

在线性模型 $f(w,x)=w^\top x$ 中，Cauchy–Schwarz 不等式给出：

$$
|f(w,x)-f(w,x')|\le\|w\|_2\|x-x'\|_2.
$$

也就是说，输入最多变化 $\delta$ 时，预测值最多变化 $\|w\|_2\delta$。缩小权重会直接降低这个上界。换成多层网络，输入的变化要一层层传下去，还要考虑各层的组合方式和归一化操作。

## 3. 正则化的三种理解

<span id="31-给权重加约束什么时候与惩罚形式对应"></span>

<span id="31-参数约束与惩罚项的对应条件"></span>

### 3.1 限制参数大小，和给参数加惩罚一样吗

记 $R(w)=\|w\|_1$ 或 $R(w)=\|w\|_2^2$。约束问题是：

$$
\min_w L(w)\quad\text{subject to}\quad R(w)\le C,\qquad C\ge0.
$$

约束形式给参数划定了范围，超出 $C$ 的解一律排除。惩罚形式则允许参数继续增大，只要数据损失降得足够多，能抵过新增的惩罚。怎样选 $C$ 和 $\lambda$，才能让两种做法选出同一个解？

对应的拉格朗日函数（Lagrangian）为：

$$
\mathcal L(w,\lambda)=L(w)+\lambda(R(w)-C),\qquad\lambda\ge0.
$$

固定 $\lambda$ 后，$-\lambda C$ 是常数，去掉它就得到了惩罚目标 $L(w)+\lambda R(w)$。还剩一个问题，哪个 $\lambda$ 能让最优解恰好符合原来的约束？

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

互补松弛把 $C$ 和 $\lambda^*$ 联系起来。如果 $R(w^*)<C$，还有余量，乘子就只能是 0。如果 $\lambda^*>0$，解一定落在边界 $R(w^*)=C$ 上。驻点条件则要求数据损失的梯度与正则项的某个次梯度恰好抵消。

这里 $\partial R$ 是次梯度集合，允许处理 L1 在零点不可导的情况。满足上面的凸性和约束条件时，可以用 KKT 条件判断全局最优解。换成一般的非凸问题，即使满足 KKT 条件，也未必是全局最优。[Boyd and Vandenberghe，Convex Optimization，第 5 章](https://www.stanford.edu/~boyd/cvxbook/bv_cvxbook.pdf)

反过来，已经知道惩罚问题的全局最优解 $w_\lambda$，就可以直接取 $C=R(w_\lambda)$。假如约束范围内还有数据损失更小的解，它的惩罚也不会更大，合起来就比 $w_\lambda$ 更好，和全局最优矛盾。这个方向连凸性都用不上。

从约束找乘子就没这么简单。比如最小化 $(w-1)^2$，约束是 $w^2\le0$。可行解只有 0，没有严格可行点。惩罚目标 $(w-1)^2+\lambda w^2$ 的最优解是 $1/(1+\lambda)$，有限的 $\lambda\ge0$ 无论取多大，都只能让解靠近 0。

<span id="32-让权重衰减先限定优化器"></span>

### 3.2 普通 SGD 中的 L2 与权重衰减

这里 $t$ 表示第几次参数更新，$w_t$ 是本次更新前的参数，$\eta_t>0$ 是本次学习率；$\nabla L(w_t)$ 是各参数偏导数组成的梯度。普通梯度下降从旧参数中减去“学习率 × 梯度”，下面只是把正则项的梯度也加进去。

对本文的 L2 目标做普通梯度下降：

$$
\begin{aligned}
w_{t+1}
&=w_t-\eta_t\bigl(\nabla L(w_t)+2\lambda w_t\bigr)\\
&=(1-2\eta_t\lambda)w_t-\eta_t\nabla L(w_t).
\end{aligned}
$$

当 $0<2\eta_t\lambda<1$ 时，第一项把旧权重按比例缩小。第二项来自数据梯度，它可能又把权重推大。做 SGD 时，把上式里的 $\nabla L$ 换成当前小批量的梯度即可。

这个代数等价适用于不带 momentum、没有自适应缩放的普通 SGD。将 L2 梯度加入 momentum 或 Adam 的状态，与独立衰减权重一般不同，详见 [Weight Decay 与 L2 Regularization](/posts/2024-04-20-weight-decay-and-l2-regularization/)。

<span id="33-参数先验mle-与-map-的区别"></span>

### 3.3 从贝叶斯先验看 L1 和 L2

对于固定数据 $\mathcal D$，贝叶斯公式为：

$$
p(w\mid\mathcal D)=\frac{p(\mathcal D\mid w)p(w)}{p(\mathcal D)}.
$$

MLE 只最大化似然 $p(\mathcal D\mid w)$；MAP 则最大化后验密度，等价于：

$$
\hat w_{\mathrm{MAP}}=
\operatorname*{argmin}_w\left[-\log p(\mathcal D\mid w)-\log p(w)\right].
$$

似然衡量参数 $w$ 对观测数据的解释能力，先验描述看到数据之前对参数的偏好。后验把两者结合起来。取负对数时，乘积变成加法，最大化变成最小化。分母 $p(\mathcal D)$ 与 $w$ 无关，优化时可以去掉。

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

当 $L$ 是**总**负对数似然时，L2 对应 $\lambda=1/(2\sigma^2)$，L1 对应 $\lambda=1/b$。若改用第 1 节的平均损失，就把整个 MAP 目标除以 $n$，两个系数也跟着除以 $n$。

## 4. 为什么 L1 更容易产生零系数

<span id="41-密度形状先把尺度写清楚"></span>

<span id="41-laplace-与-gaussian-的密度形状"></span>

### 4.1 先比较 Laplace 和 Gaussian 的形状

Laplace 在零点有尖角，Gaussian 在零点平滑；但“哪个峰更高”还取决于尺度。下面固定两种分布的尺度，比较它们在几个位置的密度。

| 分布 | 密度 $p(w)$ | $p(0)$ | $p(1.5)$ | $p(3)$ |
| --- | --- | --- | --- | --- |
| $\operatorname{Laplace}(0,b=1.5)$ | $\frac13e^{-\lvert w\rvert/1.5}$ | $1/3\approx0.333333$ | $e^{-1}/3\approx0.122626$ | $e^{-2}/3\approx0.045112$ |
| $\mathcal N(0,\sigma^2=2.25)$ | $\frac1{1.5\sqrt{2\pi}}e^{-w^2/4.5}$ | $0.265962$ | $0.161314$ | $0.035994$ |

表中两个尺度参数都是 1.5，含义却不同。Gaussian 的标准差是 $\sigma=1.5$，方差为 $2.25$。Laplace 的尺度是 $b=1.5$，方差为 $2b^2=4.5$。具体定义可对照 [SciPy Laplace 文档](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.laplace.html) 与 [SciPy Normal 文档](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.norm.html)。

L1 为什么容易得到零系数？关键在于这个尖角。取负对数后，Laplace 密度的尖峰变成绝对值函数的尖底。

### 4.2 L1 在零点的次梯度

绝对值函数在零点左右的斜率分别为 −1 和 1，没有唯一普通导数。对于凸函数，次梯度允许用一组“从下方支撑函数图像的直线斜率”代替单一导数；在这个尖角处，这组斜率恰好是区间 $[-1,1]$。因此：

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

假设第 $j$ 个系数为 0。只要 $|\partial_jL(w^*)|\le\lambda$，L1 就能从 $[-\lambda,\lambda]$ 里选出一个值，刚好抵消数据梯度。换成 L2，$2\lambda w_j$ 在零点也等于 0，只有数据梯度本身就为 0，这个坐标才满足最优性条件。

这里讨论的是最优解。用普通次梯度法迭代时，参数可能一步跨过零点，在两侧来回跳动。

<span id="43-可以手算的-soft-thresholding"></span>

### 4.3 平方损失下的软阈值解

考虑最简单的平方损失：

$$
\min_w\frac12\|w-z\|_2^2+\lambda\|w\|_1.
$$

固定目标向量 $z$。去掉惩罚时，最优解就是 $w=z$。加上 L1 后，各个坐标仍然可以分开算，每一维要最小化的都是 $\frac12(w_j-z_j)^2+\lambda|w_j|$。

- 若 $w_j>0$，导数为 $w_j-z_j+\lambda$，置零得 $w_j=z_j-\lambda$，它只有在 $z_j>\lambda$ 时才符合正号假设。
- 若 $w_j<0$，导数为 $w_j-z_j-\lambda$，置零得 $w_j=z_j+\lambda$，要求 $z_j<-\lambda$。
- 剩下 $|z_j|\le\lambda$ 时，零点左右的斜率允许在这里达到最小值，取 $w_j=0$。

合并这三种情况，得到软阈值（Soft Thresholding）解：

$$
w_j^*=\operatorname{sign}(z_j)\max(|z_j|-\lambda,0).
$$

取 $z=(3,-0.4,0.2)$、$\lambda=0.5$，得到 $w^*=(2.5,0,0)$。而在同一个平方损失上加入本文定义的 L2 项，解为：

$$
w^*=\frac{z}{1+2\lambda}=(1.5,-0.2,0.1).
$$

L2 的结果也可直接验算：每个坐标的导数为 $w_j-z_j+2\lambda w_j$，置零后得到 $(1+2\lambda)w_j=z_j$。L1 的“减去固定门槛”与 L2 的“按比例缩小”，在这个简单问题里便能看得很清楚。

线性回归的平方损失加上 L1 惩罚就是 LASSO。上面能直接做一次软阈值，是因为每个坐标都能单独求解。一般的线性回归里，多个系数共同影响同一个预测值，往往需要迭代求解。[Ryan Tibshirani：Subgradients and Soft Thresholding](https://www.stat.cmu.edu/~ryantibs/convexopt-F13/lectures/06-sgs.pdf)

<span id="44-几何性质"></span>

<span id="44-l1-与-l2-约束的几何形状"></span>

### 4.4 从几何图看 L1 为什么容易得到零系数

![L1、L2 与 elastic-net 惩罚等于 1 的轮廓](/images/llm-series/sourced/sklearn-penalties.png)

横轴和纵轴各代表一个系数。三条线分别围出惩罚值不超过 1 的区域。深蓝色菱形对应 L1，青色圆对应 L2，橙色的 elastic-net 把两种惩罚混在了一起。注意菱形的四个尖角都在坐标轴上，只要解落在其中一个尖角，就有一个系数恰好为零。

把损失函数的等高线也画出来，就能看到解落在哪里。

![损失椭圆分别与 L2 圆形、L1 菱形约束相接](/images/llm-series/sourced/lasso-ridge-astroml-original.png)

图中每个椭圆的中心都是未加约束的最小二乘解，越靠近中心，损失越小。想象从中心开始把椭圆一点点撑大，第一次碰到约束区域的地方就是最优解。左图的 ridge（L2）碰到圆弧，两个系数都非零。右图的 lasso（L1）碰到竖轴上的尖角，横轴对应的系数 $\theta_1$ 就是 0。

在三维里，L1 的约束区域变成八面体，更高维时叫作交叉多胞体（cross-polytope）。解落在棱上或顶点时，多个坐标都可能为零。L2 的边界则始终是光滑的球面，约束 $\|w\|_2^2\le C$ 对应的半径为 $\sqrt C$。

这也是 LASSO 可以用来筛选特征的原因。两个特征如果高度相关，模型可能只留下其中一个。换一批数据或者换个正则强度，留下的就可能是另一个。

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
