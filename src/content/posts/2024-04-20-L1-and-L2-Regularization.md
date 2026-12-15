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

在线性回归中，模型可能通过增大某些特征的系数，让预测结果更接近训练数据，甚至拟合其中的噪声。正则化在训练损失中加入一项惩罚，让模型在降低预测误差的同时也要控制系数的大小。

如果一个特征的系数从 $0.2$ 降到 $0.1$，它对预测结果的影响减半。如果系数恰好降到 0，模型的预测就完全不再依赖这个特征。当许多系数都等于 0 时，我们就得到了一个**稀疏解**。

L1 和 L2 正则化的区别在系数接近零时最明显。L2 的惩罚项是平方函数，系数越接近零，惩罚项的斜率也越接近零。L1 用的是绝对值函数，即使系数已经很小，只要还没到零，惩罚项的斜率大小就保持不变。

以第 4 节的平方损失为例，未加正则化时，三个系数的最优值分别是 $3$、$-0.4$ 和 $0.2$。按下文的定义取正则化系数 $\lambda=0.5$，两种方法得到的结果如下。

| 优化目标 | 第一个系数 | 第二个系数 | 第三个系数 |
| --- | ---: | ---: | ---: |
| 仅最小化平方损失 | 3 | −0.4 | 0.2 |
| 加入 L2 正则项 | 1.5 | −0.2 | 0.1 |
| 加入 L1 正则项 | 2.5 | 0 | 0 |

有意思的是，L1 对第一个系数的压缩幅度反而更小，却让后两个系数恰好等于零。要解释这种差别，需要考察数据损失和正则项如何共同决定最优解。

<span id="1-公式与系数约定"></span>

<span id="1-l1-和-l2-的惩罚项怎么写"></span>

## 1. L1 与 L2 正则项如何改变优化目标

设 $d$ 个参数组成向量 $w\in\mathbb R^d$，用 $n$ 个训练样本的平均损失衡量预测误差，记为

$$
L(w)=\frac1n\sum_{i=1}^n\ell(f(w,x_i),y_i).
$$

其中，$(x_i,y_i)$ 是第 $i$ 个样本的输入和标签，$f(w,x_i)$ 是模型的预测值，$\ell$ 衡量预测值与标签的差异。在线性回归中，可以取 $f(w,x_i)=w^\top x_i$，并使用平方损失 $\ell=\frac12(f-y_i)^2$。

L1 将各个系数的绝对值相加，得到 $\|w\|_1=\sum_j|w_j|$。L2 将各个系数的平方相加，得到 $\|w\|_2^2=\sum_jw_j^2$。用 $\lambda\ge0$ 控制惩罚强度，两个优化目标分别为

$$
\begin{aligned}
J_{\mathrm{L1}}(w)&=L(w)+\lambda\|w\|_1,\\
J_{\mathrm{L2}}(w)&=L(w)+\lambda\|w\|_2^2.
\end{aligned}
$$

以 L2 为例，假设两个线性模型使用相同的输入特征。模型 A 的平均损失较低，但参数向量的平方范数是模型 B 的 10 倍。取 $\lambda=0.01$，两者的优化目标值如下。

| 模型 | 数据损失 $L(w)$ | L2 惩罚 $\lambda\lVert w\rVert_2^2$ | 总目标值 |
| --- | ---: | ---: | ---: |
| A | $0.10$ | $0.01\times10=0.10$ | $0.20$ |
| B | $0.15$ | $0.01\times1=0.01$ | $0.16$ |

选择 B 会多付出 $0.05$ 的数据损失，却能减少 $0.09$ 的正则化惩罚，因此 B 的总目标值更低。至于哪种惩罚强度更有利于预测新样本，可以在验证集上比较不同 $\lambda$ 的效果。

**比较系数大小时，特征的单位也会影响结果。** 例如，把长度单位从米改成厘米，输入的数值就会扩大 100 倍。为了保持预测值不变，对应的回归系数只需原来的 $1/100$，其 L2 惩罚就会降到原来的 $1/10000$。因此，训练前通常按训练集估计的均值和标准差对特征做标准化。下文的 $w$ 只包含参与正则化的参数，截距是否计入可以单独设置。

比较不同资料中的 $\lambda$ 时，还需统一两处约定。本文的 L2 项使用**范数的平方**，如果写成 $(\lambda_2/2)\|w\|_2^2$，对应的系数就是 $\lambda_2=2\lambda$。如果将数据损失从平均值改为 $n$ 个样本的总和，正则化系数也应乘以 $n$，这样两项的相对权重才保持不变。

<span id="2-为什么限制参数可能有帮助"></span>

<span id="2-参数大小与模型对输入的敏感度"></span>

## 2. 参数大小如何影响模型对输入扰动的敏感度

模型 B 的权重范数较小，这会怎样影响它对输入变化的敏感度？在线性模型 $f(w,x)=w^\top x$ 中，同一组参数对两个输入的预测之差为 $w^\top(x-x')$。由 Cauchy–Schwarz 不等式可得

$$
|f(w,x)-f(w,x')|\le\|w\|_2\|x-x'\|_2.
$$

假设输入的变化量 $\|x-x'\|_2$ 不超过 $\delta=0.1$。模型 A 的平方范数是 10，因此预测值最多变化 $\sqrt{10}\times0.1\approx0.316$。模型 B 的平方范数是 1，预测值最多变化 $1\times0.1=0.1$。

这就是在线性模型中限制权重范数的直观意义。对同样大小的输入扰动，较小的 $\|w\|_2$ 可以降低预测变化量的上界 $\|w\|_2\delta$。

<span id="21-taylor-展开能说明什么"></span>

<span id="21-taylor-展开的条件与局限"></span>

<span id="21-参数小函数就一定更平滑吗"></span>

### 2.1 从泰勒展开分析输入扰动对预测值的影响

线性模型的斜率由权重直接决定。对于非线性模型，斜率还会随输入位置变化，因此需要在某个输入附近分析预测值的变化。

为简化推导，固定参数 $w$，只考虑单变量输入 $x$。若 $f(w,\cdot)$ 在 $a$ 附近三次连续可微，将它在 $a$ 处作二阶泰勒展开。记 $h=x-a$，则

$$
\begin{aligned}
f(w,x)&=f(w,a)+\partial_x f(w,a)h\\
&\quad+\frac{\partial_x^2 f(w,a)}2 h^2+R_3(x).
\end{aligned}
$$

其中，一阶导数表示函数在 $a$ 处的斜率，二阶导数描述斜率的变化率。如果在 $a$ 与 $x$ 之间，三阶导数的绝对值满足 $|\partial_x^3f(w,\xi)|\le M$，余项就满足

$$
|R_3(x)|\le\frac M6|x-a|^3.
$$

当 $x$ 逐渐接近 $a$ 时，余项的上界随距离的三次方缩小。若一阶导数不为零，预测值的变化主要由 $\partial_x f(w,a)(x-a)$ 决定。对于多层网络，还要分析各层权重和归一化操作如何共同影响这一导数。遇到 ReLU 的折点时，由于该点不可导，需要在折点两侧分别分析。

<span id="3-正则化的三种理解"></span>

## 3. 从参数约束、梯度更新和贝叶斯先验理解正则化

<span id="31-给权重加约束什么时候与惩罚形式对应"></span>

<span id="31-参数约束与惩罚项的对应条件"></span>

<span id="31-限制参数大小和给参数加惩罚一样吗"></span>

### 3.1 参数约束与正则化惩罚在什么条件下等价？

在第 1 节中，我们用 $\lambda$ 调节数据损失和正则项的相对权重。另一种思路是直接规定参数大小的上限 $C\ge0$，再在允许的范围内寻找数据损失最小的参数。记 $R(w)=\|w\|_1$ 或 $R(w)=\|w\|_2^2$，约束问题可以写成

$$
\min_{w:\,R(w)\le C} L(w).
$$

**从惩罚系数确定约束上限**比较直接。假设 $w_\lambda$ 已经使 $L(w)+\lambda R(w)$ 取得全局最小值，取 $C=R(w_\lambda)$ 即可。如果约束范围内还能找到数据损失更小的参数，它的正则项也不会更大，两个部分相加必然比原来的最优值更小，产生矛盾。这个方向无需假设损失函数具有凸性。

**从约束上限确定惩罚系数**则需要额外条件。先引入乘子 $\lambda\ge0$，写出约束问题的拉格朗日函数

$$
\mathcal L(w,\lambda)=L(w)+\lambda(R(w)-C).
$$

固定 $\lambda$ 后，$-\lambda C$ 与参数 $w$ 无关，去掉它就得到熟悉的惩罚目标 $L(w)+\lambda R(w)$。问题在于，怎样找到一个乘子，使这个目标也在约束问题的最优解处取得最小值？

设 $L:\mathbb R^d\to\mathbb R$ 是可微凸函数。上面两种 $R$ 都是凸函数。如果约束问题有最优解，且存在严格可行点 $\bar w$ 满足 $R(\bar w)<C$（Slater 条件），就能为最优解 $w^*$ 找到一个非负乘子 $\lambda^*$，使二者满足 KKT 条件

$$
\begin{gathered}
R(w^*)\le C,\qquad \lambda^*\ge0,\\
\lambda^*(R(w^*)-C)=0,\\
0\in\nabla L(w^*)+\lambda^*\partial R(w^*).
\end{gathered}
$$

前两项分别是原问题的可行性条件和乘子的符号条件，后两项解释了为什么可以用 $\lambda^*$ 作为正则化系数。

- **互补松弛**说明约束是否真正限制了参数。如果 $R(w^*)<C$，约束还有余量，$\lambda^*$ 必须为 0。反过来，若 $\lambda^*>0$，解一定位于边界 $R(w^*)=C$ 上。
- **驻点条件**要求数据损失的梯度与正则项的某个次梯度恰好抵消。$\partial R$ 表示次梯度集合，用它可以处理 L1 在零点不可导的情况，第 4 节会具体解释。

在上述凸性条件下，最后一行确保 $w^*$ 也是惩罚目标 $L(w)+\lambda^*R(w)$ 的全局最优解。对于非凸问题，满足 KKT 条件仍可能只得到局部最优点或其他驻点。相关推导见 [Boyd and Vandenberghe，Convex Optimization，第 5 章](https://www.stanford.edu/~boyd/cvxbook/bv_cvxbook.pdf)。

严格可行点的作用可以用一个反例说明。在约束 $w^2\le0$ 下最小化 $(w-1)^2$，唯一可行解是 0，也就不存在满足 $w^2<0$ 的点。对应的惩罚目标 $(w-1)^2+\lambda w^2$ 的最优解为 $1/(1+\lambda)$。无论取多大的有限系数 $\lambda\ge0$，这个解都只能接近零，无法达到约束问题要求的零。

<span id="32-让权重衰减先限定优化器"></span>

<span id="32-普通-sgd-中的-l2-与权重衰减"></span>

### 3.2 普通 SGD 中 L2 正则化与权重衰减的等价关系

从优化器的角度看，正则项改变了每一步更新参数的方式。设 $w_t$ 为第 $t$ 次更新前的参数，$\eta_t>0$ 为学习率。对第 1 节的 L2 目标求导，数据损失贡献 $\nabla L(w_t)$，正则项贡献 $2\lambda w_t$。将两项代入梯度下降公式，合并包含旧权重的两项，得到

$$
\begin{aligned}
w_{t+1}
&=w_t-\eta_t\bigl(\nabla L(w_t)+2\lambda w_t\bigr)\\
&=(1-2\eta_t\lambda)w_t-\eta_t\nabla L(w_t).
\end{aligned}
$$

当 $0<2\eta_t\lambda<1$ 时，第一项将所有旧权重按同一比例缩小，这就是权重衰减。第二项是数据梯度带来的更新，它可能抵消这部分衰减，甚至使参数的绝对值增大。对于不带动量的普通 SGD，将 $\nabla L$ 换成当前小批次的平均梯度，上式仍然成立。

引入动量或自适应缩放后，优化器会将 L2 正则项的梯度计入历史状态，此时直接衰减权重和在损失中加入 L2 通常会产生不同结果。两种方法的逐步比较见[为什么 AdamW 的权重衰减与 L2 正则化效果不同？](/posts/2024-04-20-weight-decay-and-l2-regularization/)。

<span id="33-参数先验mle-与-map-的区别"></span>

<span id="33-从贝叶斯先验看-l1-和-l2"></span>

### 3.3 L1 与 L2 正则化分别对应哪种参数先验？

正则化也可以理解为给参数加入先验。例如，我们认为系数更可能集中在零附近，就可以选择以零为中心的先验分布 $p(w)$。给定数据 $\mathcal D$，根据贝叶斯公式，参数的后验密度为

$$
p(w\mid\mathcal D)=\frac{p(\mathcal D\mid w)p(w)}{p(\mathcal D)}.
$$

最大似然估计（MLE）选择使似然 $p(\mathcal D\mid w)$ 最大的参数，最大后验估计（MAP）选择使后验密度最大的参数。由于分母 $p(\mathcal D)$ 与 $w$ 无关，对后验密度取负对数并略去常数，就能把 MAP 写成一个最小化问题

$$
\begin{aligned}
&\hat w_{\mathrm{MAP}}=\operatorname*{argmax}_w p(w\mid\mathcal D)\\
&=\operatorname*{argmin}_w\bigl[-\log p(\mathcal D\!\mid\!w)-\log p(w)\bigr].
\end{aligned}
$$

方括号中的两项分别对应数据损失和正则项。在监督学习中，固定输入 $X=(x_1,\ldots,x_n)$，记标签为 $Y=(y_1,\ldots,y_n)$。如果给定 $X,w$ 后各标签相互独立，并且每个标签只依赖对应输入和参数，就有 $p(Y\mid X,w)=\prod_i p(y_i\mid x_i,w)$。对这个乘积取负对数，便得到各个样本的损失之和。

剩下的 $-\log p(w)$ 决定了正则化的形式。对比下面两种先验，可以直接从指数中的平方和绝对值看出差别。

若各个系数独立服从零均值高斯先验 $w_j\sim\mathcal N(0,\sigma^2)$，则负对数先验包含各系数的平方和，对应 L2 正则化。

$$
\begin{gathered}
p(w_j)=\frac1{\sqrt{2\pi}\sigma}
\exp\left(-\frac{w_j^2}{2\sigma^2}\right),\\
-\log p(w)=\frac{\|w\|_2^2}{2\sigma^2}+\text{constant}.
\end{gathered}
$$

若各个系数独立服从拉普拉斯先验 $w_j\sim\operatorname{Laplace}(0,b)$，则负对数先验包含各系数的绝对值之和，对应 L1 正则化。

$$
\begin{gathered}
p(w_j)=\frac1{2b}\exp\left(-\frac{|w_j|}{b}\right),\\
-\log p(w)=\frac{\|w\|_1}{b}+\text{constant}.
\end{gathered}
$$

当数据损失采用总负对数似然时，两个公式中的系数就是各自的正则化强度。换用第 1 节的平均损失，需要将整个 MAP 目标除以样本数 $n$。

| 先验分布 | 对应的正则项 | 数据损失取总和 | 数据损失取平均值 |
| --- | --- | --- | --- |
| 高斯分布 | L2 | $\lambda=1/(2\sigma^2)$ | $\lambda=1/(2n\sigma^2)$ |
| 拉普拉斯分布 | L1 | $\lambda=1/b$ | $\lambda=1/(nb)$ |

<span id="4-为什么-l1-更容易产生零系数"></span>

## 4. L1 正则化为什么更容易产生稀疏解？

<span id="41-密度形状先把尺度写清楚"></span>

<span id="41-laplace-与-gaussian-的密度形状"></span>

<span id="41-先比较-laplace-和-gaussian-的形状"></span>

### 4.1 拉普拉斯分布与高斯分布在零点附近的差异

两种先验都以零为中心，为什么只有 L1 在开头的例子里产生了零系数？先比较两条密度曲线。下表取拉普拉斯分布的尺度 $b=1.5$，高斯分布的标准差 $\sigma=1.5$，列出两者在 0、1.5 和 3 处的概率密度。

| 分布 | 密度 $p(w)$ | $p(0)$ | $p(1.5)$ | $p(3)$ |
| --- | --- | --- | --- | --- |
| $\operatorname{Laplace}(0,b=1.5)$ | $\frac13e^{-\lvert w\rvert/1.5}$ | $1/3\approx0.333333$ | $e^{-1}/3\approx0.122626$ | $e^{-2}/3\approx0.045112$ |
| $\mathcal N(0,\sigma^2=2.25)$ | $\frac1{1.5\sqrt{2\pi}}e^{-w^2/4.5}$ | $0.265962$ | $0.161314$ | $0.035994$ |

表中拉普拉斯分布在零点的密度更高，但峰值的高低会随尺度改变。虽然这里 $b$ 和 $\sigma$ 都取 1.5，拉普拉斯分布的方差为 $2b^2=4.5$，高斯分布的方差却是 $\sigma^2=2.25$。参数定义见 [SciPy Laplace 文档](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.laplace.html)与 [SciPy Normal 文档](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.norm.html)。

真正影响最优解的是**零点两侧的斜率**。高斯密度曲线在零点平滑，取负对数后得到平方函数，其导数在零点为 0。拉普拉斯密度曲线在零点有一个尖角，取负对数后得到绝对值函数，零点两侧的斜率不同。这就给了正则项抵消数据梯度的余地。

<span id="42-l1-在零点的次梯度"></span>

### 4.2 绝对值函数在零点的次梯度与最优性条件

沿用开头的平方损失和 $\lambda=0.5$，固定其他系数，只改变第二个系数。当它取零时，数据损失对它的导数为 $0.4$。加入 L1 正则项后，零点左侧的导数趋近于 $0.4-0.5=-0.1$，右侧的导数趋近于 $0.4+0.5=0.9$。从左向右经过零点，目标函数先减小再增大，因此将这个系数设为零恰好能取得最小值。

描述这种最优解可以用到**次梯度**。对一维凸函数，在曲线上选定一点，作一条经过该点且始终不高于曲线的直线，这条直线的斜率就是该点的一个次梯度。绝对值函数在零点的左导数为 $-1$，右导数为 $1$，介于两者之间的任意斜率都满足要求。因此

$$
\partial|w_j|=\begin{cases}
\{1\},&w_j>0,\\
[-1,1],&w_j=0,\\
\{-1\},&w_j<0.
\end{cases}
$$

对于可微凸损失 $L$，如果数据梯度能被 L1 正则项的某个次梯度抵消，目标函数就达到了最小值。写成向量形式，最优性条件为

$$
0\in\nabla L(w^*)+\lambda\partial\|w^*\|_1.
$$

固定其他坐标，考察第 $j$ 个系数能否在零点满足最优性条件。

| 正则项 | 在 $w_j=0$ 处能提供的斜率 | 数据损失需要满足的条件 |
| --- | --- | --- |
| L1 | 区间 $[-\lambda,\lambda]$ 内的任意次梯度 | $\lvert\partial_jL(w^*)\rvert\le\lambda$ |
| L2 | 导数为 $2\lambda w_j=0$ | $\partial_jL(w^*)=0$ |

因此，**L1 允许零点处的数据梯度在一个区间内变化，L2 则要求它恰好为零**。这就是 L1 更容易产生稀疏解的原因。

实际求解时，普通次梯度法可能一步跨过零点，使系数在零点两侧波动。下面的平方损失例子可以直接求出精确的零系数。

<span id="43-可以手算的-soft-thresholding"></span>

### 4.3 平方损失下的软阈值解

现在回到开头的三个系数。设 $z$ 为不加正则项时的目标向量，数据损失衡量 $w$ 与 $z$ 的平方距离。加入 L1 正则项后，优化目标为

$$
\min_w\frac12\|w-z\|_2^2+\lambda\|w\|_1.
$$

去掉正则项时，最优解为 $w=z$。加入正则项后，每个坐标仍然可以独立求解。只考虑第 $j$ 个坐标，目标函数是 $\frac12(w_j-z_j)^2+\lambda|w_j|$，数据损失的导数为 $w_j-z_j$。按照 $w_j$ 的符号分三种情况讨论。

- 当 **$w_j>0$** 时，令导数 $w_j-z_j+\lambda=0$，得到 $w_j=z_j-\lambda$，要求 $z_j>\lambda$。
- 当 **$w_j<0$** 时，令导数 $w_j-z_j-\lambda=0$，得到 $w_j=z_j+\lambda$，要求 $z_j<-\lambda$。
- 当 **$|z_j|\le\lambda$** 时，$w_j=0$ 处的数据梯度为 $-z_j$，恰好落在正则项能够抵消的范围内，因此 $w_j=0$ 为最优解。

三种情况可以合并为一个公式。先将原系数的绝对值减去 $\lambda$，结果小于零时取零，再恢复原来的符号，这就是软阈值（Soft Thresholding）解。

$$
w_j^*=\operatorname{sign}(z_j)\max(|z_j|-\lambda,0).
$$

取 $z=(3,-0.4,0.2)$、$\lambda=0.5$。第一个坐标从 3 减到 2.5，另外两个坐标的绝对值都不超过 0.5，因此 $w^*=(2.5,0,0)$。其中第二个坐标在零点的数据梯度正是上一节用到的 $0.4$，即 $0-(-0.4)$。

保持数据损失和 $\lambda$ 不变，改用 L2 正则项。此时每个坐标的导数为 $w_j-z_j+2\lambda w_j$，令其为零可得 $(1+2\lambda)w_j=z_j$，因此

$$
w^*=\frac{z}{1+2\lambda}=(1.5,-0.2,0.1).
$$

对于这个平方损失，L2 将所有坐标按同一比例缩小，L1 则为每个坐标设置了同一个绝对值阈值。前者把 3 减半，后者只减去 0.5，却让两个较小的系数都变成了零。

在线性回归的平方损失中加入 L1 正则项，就得到了 LASSO。上述例子可以一次求解，关键在于每个坐标的损失只取决于它自身。一般线性回归中的多个系数共同决定同一个预测值，往往需要迭代求解。关于软阈值推导，可参考 [Ryan Tibshirani 的讲义](https://www.stat.cmu.edu/~ryantibs/convexopt-F13/lectures/06-sgs.pdf)。

<span id="44-几何性质"></span>

<span id="44-l1-与-l2-约束的几何形状"></span>

<span id="44-从几何图看-l1-为什么容易得到零系数"></span>

### 4.4 从约束区域的几何形状理解稀疏性

第 3 节把正则化写成了对参数大小的约束。如果模型只有两个回归系数，就可以将它们分别作为横轴和纵轴，直接画出所有满足约束的参数组合。

![L1、L2 和弹性网络三种惩罚项取值为 1 时对应的等值线。](/images/llm-series/sourced/sklearn-penalties.png)

图中三条曲线分别对应惩罚值为 1 的边界，曲线内部是惩罚值小于 1 的区域。L1 对两个系数的绝对值之和设限，得到深蓝色菱形。L2 对两个系数的平方和设限，得到青色圆盘。橙色曲线对应同时使用两种惩罚的弹性网络（elastic-net）。

菱形的四个顶点都位于坐标轴上，在这些位置必有一个系数为零。要理解为什么最优解容易落在顶点上，还需结合下图中数据损失的椭圆等高线。

![损失函数的椭圆等高线分别与 L2 约束的圆和 L1 约束的菱形相切。](/images/llm-series/sourced/lasso-ridge-astroml-original.png)

椭圆中心是无约束的最小二乘解。图中这个解位于约束区域之外，因而无法直接选用。随着允许的数据损失逐渐增大，椭圆从中心向外扩展，首次接触约束区域的点就是满足约束时损失最小的解。

- **岭回归**（左图）的约束边界是光滑的圆。图中椭圆与圆弧相切，切点的两个系数均非零。要让切点恰好位于纵轴上，椭圆在该处的切线必须是水平的。
- **LASSO**（右图）的约束边界在纵轴上有一个尖角。即使椭圆在接触点的切线略有倾斜，也可能首先接触同一个顶点。此时横轴对应的系数 $\theta_1$ 恰好等于零。

尖角允许一系列不同的切线斜率，这与第 4.2 节中零点处的次梯度区间是同一性质的两种表现。在三维空间中，L1 的约束区域是八面体，在更高维空间中称为交叉多胞体（cross-polytope）。最优解落在棱或顶点上时，可能有多个坐标为零。L2 约束 $\|w\|_2^2\le C$ 的边界则是半径为 $\sqrt C$ 的球面。

实际做特征筛选时，LASSO 的零系数直接指出了当前模型没有使用哪些特征。如果两个特征高度相关，保留其中一个就可能达到相近的预测效果。此时，调整正则化强度或更换训练样本，都可能改变最终保留的特征。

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
