---
title: RoPE 如何将相对位置信息引入注意力计算？
published: 2026-05-16
description: 从自注意力的置换等变性出发，推导 RoPE 如何通过旋转 query 和 key 表示相对位置，分析多种旋转频率对点积的影响，并用 PyTorch 实现旋转和 KV Cache 的位置编号。
category: Deep Learning
tags:
- llm
- transformer
- position encoding
- rope
- deep learning
draft: false
---

<span id="0-前言位置到底影响什么"></span>

<span id="0-自注意力为什么需要位置信息"></span>

## 0. 自注意力如何区分词序

“我喜欢你”和“你喜欢我”由相同的三个词组成，主语和宾语却正好相反。对“喜欢”这个词来说，除了知道它和“我”“你”有关，还需要知道这两个词分别出现在它的前面还是后面。

在自注意力机制中，每个位置的查询向量（query）与各个可见位置的键向量（key）做点积，模型根据匹配分数分配注意力权重，再对相应的值向量（value）加权求和。例如，某个注意力头只有两个可见位置，权重分别为 0.7 和 0.3，那么该注意力头的输出就是 $0.7\mathbf v_0+0.3\mathbf v_1$。

如果匹配分数完全由词的内容决定，交换“我”和“你”的位置会怎样影响“喜欢”对应的输出？我们可以从 [Transformer Decoder](/posts/2024-04-13-text-generator-with-transformer-decoder/) 中的自注意力计算入手，具体分析这个问题。

下文采用列向量，上标 $\mathsf T$ 表示转置。两个向量的点积 $\mathbf q^{\mathsf T}\mathbf k$ 等于对应坐标的乘积之和。例如，$(1,2)$ 与 $(3,4)$ 的点积为 $1\times3+2\times4=11$。

设序列中的位置从 0 开始编号。对于单个注意力头，模型分别用训练得到的投影矩阵 $W_Q$ 和 $W_K$，将位置 $m$ 和 $n$ 的隐藏状态 $\mathbf{x}_m,\mathbf{x}_n$ 映射为 query 和 key。省略偏置项后，这两个向量可以写成

$$
\mathbf{q}_m=W_Q\mathbf{x}_m,\qquad
\mathbf{k}_n=W_K\mathbf{x}_n,\qquad
W_Q,W_K\in\mathbb{R}^{d\times d_{\text{model}}}.
$$

其中，$d_{\text{model}}$ 是隐藏状态的维度，$d$ 是单个注意力头中 query 和 key 的维度。随着网络层数加深，隐藏状态还会包含前面各层提取的上下文信息。为了分析位置编码在当前层的作用，下文固定编码前的两个向量，分别简记为 $\mathbf q,\mathbf k$。

对于长度为 $S$ 的序列，将所有位置的 query 和 key 分别按行排列，得到形状为 $S\times d$ 的矩阵 $Q$ 和 $K$。将 $Q$ 与 $K$ 的转置相乘，得到的 $QK^{\mathsf T}$ 是一个 $S\times S$ 的分数矩阵，其中第 $m$ 行、第 $n$ 列的元素就是位置 $m$ 的 query 与位置 $n$ 的 key 的点积。

模型将点积除以 $\sqrt d$，根据掩码（mask）排除不可见的位置，再逐行应用 softmax，就得到了每个 query 分配给各个位置的注意力权重。

回到“我喜欢你”的例子。假设三个词彼此可见，模型没有使用位置编码或位置偏置，并且关闭了 dropout。交换“我”和“你”的输入向量后，“喜欢”对这两个词的注意力权重也随之交换。由于对应的 value 同时交换，每个词对加权和的贡献保持不变，因此“喜欢”所在位置的输出完全相同。

对于整个序列，如果按某种顺序重新排列输入，自注意力的输出也会按照相同的顺序重新排列。这一性质称为**置换等变性**（permutation equivariance）。设 $P$ 是置换矩阵，$F$ 表示上述自注意力运算，则有

$$
F(PX)=PF(X).
$$

在采用因果掩码的 Decoder 中，每个位置只能访问当前及之前的 token。“喜欢”在第一句话中能访问“我”，在第二句话中则能访问“你”。由于交换词序改变了可见范围，上述置换等变性通常不再成立。

因果掩码规定了哪些位置可以参与计算。对于同样可见的两个词，模型还需要区分它们与当前位置的距离。旋转位置编码（Rotary Position Embedding，RoPE）通过旋转 query 和 key，使两者的点积随相对位置而变化。

<span id="1-设定目标保留内容让位置以差值出现"></span>

<span id="1-query-与-key-内积中的相对位置条件"></span>

<span id="1-希望位置差怎样影响-q-和-k-的点积"></span>

## 1. 相对位置编码对点积的要求

例如，位置 100 的 query 与位置 97 的 key 相距 3 个位置。如果将两者同时向后平移 10 个位置，它们的编号分别变为 110 和 107，位置差仍为 3。在内容向量固定的情况下，我们希望平移前后的匹配分数保持一致。

设 $f_q$ 和 $f_k$ 分别表示对 query 和 key 进行位置编码的函数，用尖括号表示点积。上述要求可以写成

$$
\left\langle f_q(\mathbf{q},m),f_k(\mathbf{k},n)\right\rangle
=g(\mathbf{q},\mathbf{k},m-n).
$$

右侧函数 $g$ 的三个输入分别是 $\mathbf q$、$\mathbf k$ 和位置差 $m-n$。因此，两个绝对位置对点积的影响可以归结为它们的差值。对于位置差相同的两组 token，匹配分数仍取决于各自的内容向量。

[RoFormer 论文第 3.1—3.2 节](https://arxiv.org/html/2104.09864v5#S3.SS1) 利用了平面旋转的一个性质来满足这一要求。当两个向量同时旋转相同的角度时，它们之间的夹角和各自的长度都保持不变，因此点积也保持不变。

<span id="2-从二维旋转开始"></span>

<span id="2-二维旋转的几何与代数表示"></span>

<span id="2-先看二维向量怎样旋转"></span>

## 2. 二维旋转如何表示相对位置

设从 query 到 key 的有向夹角以逆时针为正方向。将位置 $m$ 的 query 逆时针旋转 $m\theta$，将位置 $n$ 的 key 逆时针旋转 $n\theta$，两者的夹角就会在原来的基础上增加 $(n-m)\theta$。如果两个位置同时平移相同的距离，两个向量就会额外旋转相同的角度，相对夹角仍保持不变。

这里的 $\theta$ 是角频率，表示位置编号每增加 1，向量旋转多少弧度。由于一整圈对应 $2\pi$ 弧度，当 $\theta=\pi/2$ 时，位置 0、1、2 对应的旋转角度分别为 0、90、180 度。

同一个旋转过程可以用复数乘法或实数矩阵乘法表示。复数形式便于解释位置差从何而来，矩阵形式则更容易与后面的代码对应起来。

<span id="21-两个坐标也可以写成一个复数"></span>

<span id="21-用复数表示二维向量与点积"></span>

### 2.1 二维向量的复数表示与点积计算

将二维向量的两个坐标分别作为实部和虚部，就可以用一个复数表示该向量。

$$
\mathbf{q}=\begin{pmatrix}q_0\\q_1\end{pmatrix},\quad
\mathbf{k}=\begin{pmatrix}k_0\\k_1\end{pmatrix},\quad
\widetilde q=q_0+\mathrm{i}q_1,\quad
\widetilde k=k_0+\mathrm{i}k_1.
$$

其中，$\mathrm i$ 是虚数单位，满足 $\mathrm i^2=-1$。为了用复数乘法表示点积，我们将 $\widetilde k$ 的虚部变号，得到它的共轭复数 $\overline{\widetilde k}$。将 $\widetilde q$ 与这个共轭复数相乘，乘积的实部恰好等于两个原始向量的点积。

$$
\begin{aligned}
\widetilde q\,\overline{\widetilde k}
&=(q_0k_0+q_1k_1)+\mathrm{i}(q_1k_0-q_0k_1),\\
\mathbf{q}^{\mathsf T}\mathbf{k}
&=\operatorname{Re}\!\left[\widetilde q\,\overline{\widetilde k}\right].
\end{aligned}
$$

<span id="22-用位置乘上一个固定的角速度"></span>

<span id="22-由位置和频率确定旋转角度"></span>

<span id="22-位置乘以频率就是旋转角度"></span>

### 2.2 根据位置编号和角频率计算旋转角度

将复数乘以 $e^{\mathrm i\phi}$，相当于将对应的二维向量逆时针旋转 $\phi$。因此，位置 $m$ 的 query 和位置 $n$ 的 key 经过旋转后，可以分别表示为

$$
\widetilde q_m=\widetilde q\,e^{\mathrm{i}m\theta},\qquad
\widetilde k_n=\widetilde k\,e^{\mathrm{i}n\theta}.
$$

同一对坐标在 query 和 key 中使用相同的角频率 $\theta$。对旋转后的 key 取共轭时，旋转因子中的角度由 $n\theta$ 变为 $-n\theta$。两个旋转因子相乘，指数相加，得到的角度就是 $(m-n)\theta$。

$$
\operatorname{Re}\!\left[\widetilde q_m\overline{\widetilde k_n}\right]
=\operatorname{Re}\!\left[\widetilde q\,\overline{\widetilde k}\,
e^{\mathrm{i}(m-n)\theta}\right].
$$

这样，两个位置编号在点积中只以 $m-n$ 的形式出现。同时，由于旋转因子 $e^{\mathrm{i}m\theta}$ 的模为 1，旋转前后的向量长度保持不变。

<span id="23-回到实数矩阵"></span>

### 2.3 二维旋转矩阵的推导

推导旋转矩阵时，可以先考察两个单位基向量的变化。将 $(1,0)$ 逆时针旋转 $\phi$ 后，向量的终点位于单位圆上的 $(\cos\phi,\sin\phi)$。另一个基向量 $(0,1)$ 比它多转了四分之一圈，因此经过相同的旋转后，其终点位于 $(-\sin\phi,\cos\phi)$。

向量 $(q_0,q_1)$ 可以表示为两个基向量的线性组合。旋转后的向量也可以用相同的系数 $q_0,q_1$ 对旋转后的基向量进行线性组合。将这两个新的基向量按列排列，就得到旋转矩阵 $R(\phi)$。

也可以用欧拉公式 $e^{\mathrm{i}\phi}=\cos\phi+\mathrm{i}\sin\phi$ 展开第 2.2 节的复数乘法，分别计算实部和虚部，得到相同的结果。

$$
R(\phi)=
\begin{pmatrix}
\cos\phi&-\sin\phi\\
\sin\phi&\cos\phi
\end{pmatrix},\qquad
R(m\theta)\mathbf{q}=
\begin{pmatrix}
q_0\cos(m\theta)-q_1\sin(m\theta)\\
q_0\sin(m\theta)+q_1\cos(m\theta)
\end{pmatrix}.
$$

例如，将 $\mathbf{q}=(1,2)^{\mathsf T}$ 逆时针旋转 $\pi/2$ 后，得到 $(-2,1)^{\mathsf T}$。两个向量的长度均为 $\sqrt5$。

<span id="3-验证相对位置正负号和长度"></span>

<span id="3-相对位置恒等式与旋转性质"></span>

<span id="3-证明点积中的位置只剩下差值"></span>

## 3. 旋转后点积的相对位置恒等式

二维旋转矩阵有两条常用性质。第一，旋转矩阵的转置等于它的逆矩阵，对应于沿相反方向旋转相同的角度。第二，连续两次旋转可以合并为一次旋转，旋转角度等于原来两个角度之和。

$$
R(\phi)^{\mathsf T}=R(-\phi)=R(\phi)^{-1},\qquad
R(\alpha)R(\beta)=R(\alpha+\beta).
$$

第一条性质可以用 $\cos^2\phi+\sin^2\phi=1$ 验证，第二条来自三角函数的和角公式。利用这两条性质，query 和 key 各自的旋转矩阵可以合并为一个旋转矩阵。

$$
\begin{aligned}
\left(R(m\theta)\mathbf{q}\right)^{\mathsf T}
\left(R(n\theta)\mathbf{k}\right)
&=\mathbf{q}^{\mathsf T}R(m\theta)^{\mathsf T}R(n\theta)\mathbf{k}\\
&=\mathbf{q}^{\mathsf T}R((n-m)\theta)\mathbf{k}.
\end{aligned}
$$

这里的旋转角是 $(n-m)\theta$，而复数形式中出现的是 $(m-n)\theta$。符号的差异来自运算对象的不同。复数形式对 key 取共轭，因此 $n$ 变号。矩阵形式对 query 取转置，因此 $m$ 变号。为了直接比较两种结果，令 $\Delta=m-n$，展开上式中的矩阵乘法。

$$
\begin{aligned}
s(\Delta)
&=\mathbf{q}^{\mathsf T}R(-\Delta\theta)\mathbf{k}\\
&=(q_0k_0+q_1k_1)\cos(\Delta\theta)
+(q_0k_1-q_1k_0)\sin(\Delta\theta).
\end{aligned}
$$

这一结果与复数乘积的实部完全一致。将位置差从 $n-m$ 改写为 $m-n$ 时，余弦值保持不变，正弦值变号，因此正弦项的系数也要相应变号。

<span id="一个可以手算的例子"></span>

<span id="相对位置与旋转方向的数值例子"></span>

<span id="手算一次检查位置差和正负号"></span>

### 用数值示例验证平移不变性与旋转方向

取 $\mathbf{q}=\mathbf{k}=(1,0)^{\mathsf T}$，$\theta=\pi/6$，即位置编号每增加 1，向量就逆时针旋转 $30^\circ$。

- **平移前**，$m=1,n=3$，两个向量分别旋转 $30^\circ$ 和 $90^\circ$，点积为 $\cos60^\circ=1/2$。
- **平移后**，两个位置编号同时增加 10，变为 $m=11,n=13$。旋转角度分别为 $330^\circ$ 和 $390^\circ$，点积仍为 $1/2$。

由于余弦是偶函数，这组数据只能验证共同平移前后的点积是否一致。要进一步检查旋转方向，可以将 key 改为与 query 垂直的 $(0,1)^{\mathsf T}$。此时点积中的余弦项为零。取 $m=1,n=3$，正弦项为 $\sin(-60^\circ)=-\sqrt3/2$。如果把位置差的符号写反，计算结果就会变成正数。

一般地，在内容向量和旋转频率固定的条件下，将两个位置同时平移任意距离 $c$，都有

$$
\left\langle R((m+c)\theta)\mathbf{q},R((n+c)\theta)\mathbf{k}\right\rangle
=\left\langle R(m\theta)\mathbf{q},R(n\theta)\mathbf{k}\right\rangle.
$$

旋转还保持每个向量的长度，即 $\|R(m\theta)\mathbf{q}\|_2=\|\mathbf{q}\|_2$。因此，RoPE 对点积的影响来自两个向量之间夹角的变化。

<span id="4-为什么使用不同频率"></span>

## 4. 不同旋转频率如何区分远近位置

假设一对坐标的角频率是每个位置 $0.1$ 弧度。位置 63 对应的旋转角为 $6.3$ 弧度，只比一整圈多约 $0.0168$ 弧度。对于这对坐标，位置 63 和位置 0 对应的旋转几乎相同。

如果再引入一对角频率为每个位置 $0.01$ 弧度的坐标，位置 63 对应的旋转角就只有 $0.63$ 弧度。这一组坐标仍能体现两个位置之间的明显差异。

RoPE 为不同的坐标对分配不同的角频率，以便同时表示多种尺度的位置差。原始 RoPE 常用的频率设置为

$$
\theta_i=b^{-2i/d},\qquad
b=10000,\qquad i=0,1,\ldots,d/2-1.
$$

由于 $d$ 个坐标需要两两配对，$d$ 应取偶数。$i$ 表示坐标对的编号，基数 $b$ 控制角频率随编号增加而下降的速度。

- 编号较小的坐标对旋转频率较高，相邻位置之间的角度变化较大。
- 编号较大的坐标对旋转频率较低，需要相隔更远的位置才能产生相同的角度变化。

将位置视为连续变量时，向量旋转一整圈所对应的位置间隔称为波长，即 $\lambda_i=2\pi/\theta_i$。例如，第一对坐标的角频率为 1，波长为 $2\pi$，介于 6 和 7 之间。实际 token 的位置编号是整数，因此转满一圈的位置未必恰好对应某个 token。

<span id="5-从二维扩展到高维"></span>

<span id="5-高维向量的分组旋转"></span>

<span id="5-高维向量每两个数一组分别旋转"></span>

## 5. 高维向量的分组旋转与点积计算

将 $d$ 维向量按相邻坐标分成 $d/2$ 组，第 $i$ 组由下标为 $2i$ 和 $2i+1$ 的两个坐标组成。

$$
\mathbf{q}^{(i)}=
\begin{pmatrix}q_{2i}\\q_{2i+1}\end{pmatrix}.
$$

下图展示了 RoPE 如何将二维旋转应用到高维的 query 和 key 上。图中的频率编号从 1 开始，因此图中的 $\theta_1$ 对应本文的 $\theta_0$。

![位置 m 让二维查询向量或键向量旋转 mθ。不同坐标对按各自的频率旋转，共同表示当前位置。](/images/llm-series/sourced/roformer-figure-1.svg)

- **上图展示一对坐标的旋转过程。** 位置 $m$ 决定了绿色向量的旋转角度 $m\theta_1$，右侧的两个坐标表示旋转结果。
- **下图展示不同位置上各组坐标的旋转结果。** 每一行对应一个位置，每种颜色对应一对坐标。同一行内，各组采用不同的角频率。沿同一种颜色逐行比较，角频率保持不变，旋转角度随位置 $m$ 改变。

由于各组坐标独立旋转，可以将所有二维旋转矩阵沿主对角线排列，用一个分块对角矩阵 $R_m$ 表示整个向量的旋转。

$$
R_m=\operatorname{diag}\left(
R(m\theta_0),R(m\theta_1),\ldots,R(m\theta_{d/2-1})
\right)\in\mathbb{R}^{d\times d}.
$$

以 $d=4$ 为例，记 $c_i=\cos(m\theta_i)$、$s_i=\sin(m\theta_i)$。矩阵中的两个非零分块分别作用于前两维和后两维。

$$
R_m=
\begin{pmatrix}
c_0&-s_0&0&0\\
s_0&c_0&0&0\\
0&0&c_1&-s_1\\
0&0&s_1&c_1
\end{pmatrix}.
$$

取 $d=4,b=10000,m=1$，两组坐标的角频率分别为 $1$ 和 $0.01$。将旋转矩阵作用于向量 $(1,0,1,0)^{\mathsf T}$，得到

$$
\begin{pmatrix}\cos1\\\sin1\\\cos0.01\\\sin0.01\end{pmatrix}
\approx
\begin{pmatrix}0.540302\\0.841471\\0.999950\\0.010000\end{pmatrix}.
$$

第一组坐标旋转了 1 弧度，第二组坐标旋转了 0.01 弧度。两组坐标各自保持原有长度，因此整个向量的长度仍为 $\sqrt2$。

高维向量的点积等于各组二维向量的点积之和。对每一组分别应用第 3 节的恒等式，就可以将两次旋转合并为一次相对旋转。

$$
\begin{aligned}
(R_m\mathbf{q})^{\mathsf T}(R_n\mathbf{k})
&=\sum_{i=0}^{d/2-1}
\left(R(m\theta_i)\mathbf{q}^{(i)}\right)^{\mathsf T}
\left(R(n\theta_i)\mathbf{k}^{(i)}\right)\\
&=\sum_{i=0}^{d/2-1}
(\mathbf{q}^{(i)})^{\mathsf T}R((n-m)\theta_i)\mathbf{k}^{(i)}\\
&=\mathbf{q}^{\mathsf T}R_{n-m}\mathbf{k}.
\end{aligned}
$$

每一组的角频率虽然不同，但位置编号都只以 $n-m$ 的形式出现，因此高维向量的点积同样满足相对位置条件。

有些模型只对注意力头中的部分维度应用 RoPE。此时应按实际参与旋转的维数（rotary dimension）计算频率，其余坐标直接以原值参与点积。

<span id="6-长距离衰减哪些成立哪些不能保证"></span>

<span id="6-长距离上的点积变化与统计假设"></span>

<span id="6-距离越远注意力分数就越低吗"></span>

## 6. 相对距离对点积和注意力权重的影响

位置差进入了点积公式，是否意味着距离越远，注意力分数就越低？沿用第 3 节的例子，两个向量都取 $(1,0)^{\mathsf T}$，位置编号每增加 1，旋转角度增加 $30^\circ$。当两个位置相距 6 时，向量方向相反，点积为 $-1$。当距离增加到 12 时，相对旋转角恰好为一整圈，点积反而回升到 1。

对于高维向量，各组坐标的旋转频率不同。随着距离增加，有些组的点积为正，有些组的点积为负，求和时这些贡献会相互抵消。要分析这种抵消在不同距离上有多明显，还需要考虑内容向量的分布。

下面固定位置差，将 query 和 key 看作随机向量，计算旋转后点积的期望 $\mathbb E$。

<span id="61-先说明期望的假设"></span>

<span id="61-query-与-key-的交叉二阶矩假设"></span>

<span id="61-先假设-q-和-k-的各坐标有怎样的关系"></span>

### 6.1 计算点积的期望时，如何假设 query 和 key 的相关性？

假设 $\mathbf{q},\mathbf{k}$ 的二阶矩有限，并且满足以下条件。

$$
\mathbb{E}[q_jk_\ell]=\delta_{j\ell},\qquad
\delta_{j\ell}=
\begin{cases}1,&j=\ell,\\0,&j\ne\ell.\end{cases}
$$

这里的 $\mathbb E[q_jk_\ell]$ 是 query 的第 $j$ 个坐标与 key 的第 $\ell$ 个坐标相乘后的期望。上式假设同一编号的坐标乘积期望为 1，不同编号的坐标乘积期望为 0，即交叉二阶矩矩阵为单位矩阵。

例如，令 $\mathbf q=\mathbf k=\mathbf x$，其中 $\mathbf x$ 的各个坐标均值为 0、方差为 1，且彼此不相关，就满足这个条件。即使给 query 和 key 分别加上零均值噪声，只要两份噪声彼此独立，也都独立于 $\mathbf x$，上述等式依然成立。

如果 query 和 key 本身相互独立且均值均为 0，那么即使 $j=\ell$，乘积的期望也为 0。在这种假设下，无论两个位置相距多远，点积的期望都为 0。

<span id="62-在这个假设下计算"></span>

<span id="62-归一化点积期望的推导"></span>

<span id="62-在这个假设下点积平均会是多少"></span>

### 6.2 归一化点积期望随距离的变化

沿用交叉二阶矩矩阵为单位矩阵的假设。令 $\Delta=m-n$，记第 $i$ 组坐标的两个下标为 $u=2i,v=2i+1$。根据第 3 节的二维展开式，这一组对点积的贡献为

$$
\begin{aligned}
s_i(\Delta)
&=(q_uk_u+q_vk_v)\cos(\Delta\theta_i)\\
&\quad +(q_uk_v-q_vk_u)\sin(\Delta\theta_i).
\end{aligned}
$$

由于 $q_uk_u$ 和 $q_vk_v$ 的期望均为 1，而 $q_uk_v$ 和 $q_vk_u$ 的期望均为 0，取期望后正弦项消失，余弦项的系数为 2。将各组的结果相加，得到整个向量的点积期望。

$$
\mathbb{E}[s_i(\Delta)]=2\cos(\Delta\theta_i),\qquad
\mathbb{E}[s(\Delta)]=2\sum_{i=0}^{d/2-1}\cos(\Delta\theta_i).
$$

当位置差为 0 时，各组的余弦项都等于 1，因此点积期望为 $d$。为了比较不同维度下的变化趋势，可以用这一初始值对点积期望进行归一化。

$$
\kappa(\Delta)=\frac{\mathbb{E}[s(\Delta)]}{d}
=\frac{2}{d}\sum_{i=0}^{d/2-1}\cos(\Delta\theta_i),\qquad
\kappa(0)=1.
$$

随着距离增加，不同频率的余弦项会逐渐偏离初始值，部分正负项相互抵消。由于每一项都具有周期性，原本相互抵消的几项也可能再次同号，使归一化点积期望在局部区间内回升。

例如，$d=2$ 时只有一个余弦项，即 $\kappa(\Delta)=\cos\Delta$。当距离从 3 增加到 6 时，$\kappa(\Delta)$ 就从约 $-0.9900$ 回升到 $0.9602$。

<span id="63-更一般的情况"></span>

<span id="63-一般交叉二阶矩下的点积期望"></span>

[RoFormer 第 3.4.3 节](https://arxiv.org/html/2104.09864v5#S3.SS4.SSS3) 从另一个角度分析了长距离衰减。作者利用 Abel 变换，为复数和的模求出了一个上界。这个上界由两个因子相乘得到，其中一个取决于内容，另一个取决于旋转频率和相对距离。

![横轴表示相对距离，纵轴表示相对上界。随着距离增大，曲线整体下降，部分区间仍有回升。](/images/llm-series/sourced/roformer-long-term-decay.svg)

上图以相对距离为横轴，将第二个因子归一化后的值作为纵轴。在图示范围内，曲线整体下降，局部区间仍有多次回升。这条曲线描述的是上界中的一个因子，而前面推导的 $\kappa(\Delta)$ 描述的是特定统计假设下的归一化点积期望。

<span id="63-如果-q-和-k-不满足前面的假设"></span>

### 6.3 一般情况下的点积期望与注意力权重

实际模型中的 query 和 key 通常由不同的投影矩阵生成，它们的交叉二阶矩矩阵可能偏离单位矩阵。记该矩阵的元素为 $C_{j\ell}=\mathbb{E}[q_jk_\ell]$，对各组坐标的点积分别取期望，可以得到更一般的表达式。

$$
\mathbb{E}[s(\Delta)]
=\sum_{i=0}^{d/2-1}\left[
(C_{2i,2i}+C_{2i+1,2i+1})\cos(\Delta\theta_i)
+(C_{2i,2i+1}-C_{2i+1,2i})\sin(\Delta\theta_i)
\right].
$$

此时，余弦项的系数由相同编号坐标的乘积期望决定，正弦项的系数则由两个交叉乘积的期望之差决定。不同文本和不同注意力头对应的 $C$ 可能不同。如果不同距离上的内容分布发生变化，$C$ 本身也会随距离改变。

从点积到注意力权重还需要经过缩放和归一化。记位置 $m$ 的 query 与位置 $n$ 的 key 旋转后的点积为 $s_{mn}$，则对应的注意力权重为

$$
\alpha_{mn}=\frac{\exp(s_{mn}/\sqrt d)}
{\sum_{j\in\mathcal V_m}\exp(s_{mj}/\sqrt d)},\qquad n\in\mathcal V_m.
$$

其中，$\mathcal V_m$ 表示位置 $m$ 可以访问的所有 key 的位置集合。假设只有另一个位置的分数升高，$s_{mn}$ 和其余分数均保持不变。此时分母增大，位置 $n$ 获得的权重就会下降。因此，分析注意力权重随距离的变化时，还要考虑同一行中其他位置的匹配分数。

<span id="7-pytorch-实现明确维度和-position-ids"></span>

<span id="7-pytorch-实现与-position-id-的形状"></span>

<span id="7-用-pytorch-实现旋转传入正确的位置编号"></span>

## 7. RoPE 的 PyTorch 实现与位置编号

实现第 5 节的分组旋转时，无需显式构造分块对角矩阵。下列代码通过 `even` 和 `odd` 分别取出偶数下标和奇数下标的坐标，用 `inv_freq` 保存每组的角频率 $\theta_i$。将位置编号与角频率相乘后，`angles` 就包含了每个位置上各组坐标的旋转角度。

输入张量 `x` 的形状为 `(batch, seq_len, heads, dim)`。当整批序列共用相同的位置编号时，`position_ids` 的形状为 `(seq_len,)`。如果每条序列单独编号，则传入形状为 `(batch, seq_len)` 的张量。`unsqueeze(2)` 在正弦和余弦张量中增加一个长度为 1 的维度，便于将同一组旋转系数广播到所有注意力头。

示例根据实际的位置编号直接计算正弦和余弦。推理时也可以预先计算这些值，再按位置查表。[RoFormer 的官方示例](https://github.com/ZhuiyiTechnology/roformer#implementation) 同样采用成对坐标变换，[Meta 的 Llama 实现](https://github.com/meta-llama/llama/blob/main/llama/model.py) 则采用第 2 节介绍的复数乘法。

```python
import math
import torch


def apply_rope(x: torch.Tensor, position_ids, base: float = 10000.0):
    # x: (B, S, H, d); adjacent coordinates form a pair.
    if x.ndim != 4 or not x.is_floating_point():
        raise ValueError("x must be a floating tensor with shape (B, S, H, d)")
    B, S, H, d = x.shape
    if d == 0 or d % 2 != 0:
        raise ValueError("rotary dimension must be positive and even")
    if not math.isfinite(base) or base <= 0:
        raise ValueError("base must be finite and positive")

    pos = torch.as_tensor(position_ids, device=x.device)
    if pos.dtype not in (torch.int32, torch.int64):
        raise ValueError("position_ids must contain integers")
    if pos.shape == (S,):
        pos = pos.unsqueeze(0).expand(B, -1)
    if pos.shape != (B, S) or (pos < 0).any().item():
        raise ValueError("position_ids must have shape (S,) or (B, S), and be >= 0")

    # Avoid computing large position angles directly in FP16/BF16.
    work_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
    pair_index = torch.arange(0, d, 2, device=x.device, dtype=work_dtype)
    inv_freq = base ** (-pair_index / d)                    # (d/2,)
    angles = pos.to(work_dtype)[..., None] * inv_freq       # (B, S, d/2)
    cos = angles.cos().unsqueeze(2)                        # (B, S, 1, d/2)
    sin = angles.sin().unsqueeze(2)

    even = x[..., 0::2].to(work_dtype)                      # (B, S, H, d/2)
    odd = x[..., 1::2].to(work_dtype)
    out = torch.stack((even * cos - odd * sin,
                       even * sin + odd * cos), dim=-1)
    return out.flatten(-2).to(x.dtype)                     # (B, S, H, d)


# A small MHA example; q and k are already projected.
B, S, H, d = 2, 4, 3, 8
q = torch.randn(B, S, H, d)
k = torch.randn(B, S, H, d)
position_ids = torch.arange(S, device=q.device)
q_rotated = apply_rope(q, position_ids).transpose(1, 2)      # (B, H, S, d)
k_rotated = apply_rope(k, position_ids).transpose(1, 2)
logits = q_rotated @ k_rotated.transpose(-2, -1) / math.sqrt(d)
# logits: (B, H, S, S); mask, softmax, and value aggregation follow.
```

将这段代码用于已有模型时，需要核对模型的坐标配对方式。示例按相邻坐标配对，即 `(0,1), (2,3), …`。另一些实现将向量分成前后两半，再将两部分中偏移量相同的坐标配对。两种布局可以相互转换，但转换时需要同步调整 Q、K 投影矩阵的输出坐标顺序。

示例采用普通多头注意力（MHA），每个 query 头都有对应的 key 头，因此旋转后可以直接通过矩阵乘法计算 `logits`。对于 GQA 或 MQA，同样可以分别旋转 Q 和 K，但在计算点积时需要按模型的分组规则，让多个 query 头共享一个 key 头。

可以利用第 3 节的两个例子检查实现。

- **共同平移**。保持 `q`、`k` 不变，将 `position_ids` 的所有元素加 10 后重新计算。两次得到的 `logits` 应在浮点误差范围内一致。
- **旋转方向**。取 $\mathbf q=(1,0)^{\mathsf T}$、$\mathbf k=(0,1)^{\mathsf T}$。这段代码在 $d=2$ 时采用的角频率为每个位置 1 弧度，因此当 $m=1,n=3$ 时，未缩放的点积应为 $\sin(-2)\approx-0.9093$。

<span id="8-生成时的位置偏移与-kv-cache"></span>

<span id="8-用-kv-cache-生成时新-token-的位置怎么编号"></span>

## 8. 使用 KV Cache 时如何确定新 token 的位置

在自回归生成过程中，模型将前面各个位置的 key 和 value 保存到 KV Cache 中，后续计算可以直接复用这些中间结果。

假设缓存已经包含位置 0 到 99 的 100 个 token。模型根据位置 99 的输出预测出下一个 token。虽然下一次前向计算只输入这一个新 token，但它在完整序列中的位置是 **100**，因此计算它的 query 和 key 时也应使用位置编号 100。

对于连续输入的多个新 token，可以从已缓存序列的长度 `past_len` 开始编号，用 `new_len` 表示本次输入的 token 数量。

```python
past_len = 100
new_len = 1
position_ids = torch.arange(past_len, past_len + new_len, device=q.device)
```

常见实现将旋转后的 key 和未经旋转的 value 存入缓存。后续步骤只需旋转新增的 query 和 key，即可用新的 query 与缓存中的 key 计算点积。

以位置 97 的 key 为例，新 query 与它的位置差应为 $100-97=3$。如果每次前向计算都从 0 开始编号，位置差就会变成 $0-97=-97$，各组坐标对应的相对旋转角度也随之改变。

上述编号方式适用于从 0 开始连续编号、缓存中没有补齐位置的单条序列。在以下场景中，缓存槽位与模型使用的位置编号可能不同。

- **批内序列向左补齐**。短序列前面的补齐位置也占用缓存槽位，因此要根据各条序列的有效长度和缓存约定分别计算新位置。
- **补齐位置的处理**。可以为补齐位置设置占位编号，再用注意力掩码屏蔽这些位置。训练时还应在计算损失时忽略相应的标签。
- **独立样本的拼接**。如果每个样本都从 0 重新编号，还需要用注意力掩码隔开不同样本，避免后续样本访问前面的内容。
- **滑动窗口**。移除最早的一批 token 后，可以沿用原有位置编号。如果要将窗口起点重新设为 0，缓存中的 key 和新增的 query、key 都需要使用新的位置坐标。

关于缓存的存储方式和显存占用，可以继续阅读[推理显存：KV Cache 与 Attention](/posts/2026-06-13-llm-mem-opt-2-inference/)。

<span id="9-总结"></span>

<span id="9-rope-的计算步骤与使用条件"></span>

<span id="9-小结怎么算-rope使用时检查什么"></span>

## 9. 小结：相对位置的表示与缓存中的位置一致性

RoPE 将高维向量分成若干对坐标，让每一对坐标按各自的角频率旋转。由于 query 和 key 的对应坐标使用相同的频率，计算点积时，两次旋转可以合并为一次由位置差决定的旋转。

$$
(R_m\mathbf{q})^{\mathsf T}(R_n\mathbf{k})=\mathbf{q}^{\mathsf T}R_{n-m}\mathbf{k}.
$$

在内容向量和角频率固定的条件下，同时平移所有位置会保留任意两个位置的差值，因此点积保持不变。如果生成时只重置新 token 的编号，它与缓存中各个位置的相对距离都会改变，计算出的匹配分数也可能随之改变。

当输入长度超出预训练范围时，模型会遇到训练时没有见过的位置差。一种常见的扩展方法是调整各组坐标的旋转频率，让模型适应更长的上下文。

接下来可以阅读 [Decoding：如何选下一个 token](/posts/2026-05-16-llm-decoding-strategies/)，也可以继续了解[长上下文扩展：PI、NTK-aware 与 YaRN](/posts/2026-05-16-llm-long-context-yarn/)。完整阅读路线见 [LLM 知识地图](/posts/2026-06-03-llm-knowledge-map/)。

### 参考资料

1. Su et al. [RoFormer: Enhanced Transformer with Rotary Position Embedding](https://arxiv.org/abs/2104.09864)，arXiv:2104.09864，初稿 2021。本文参考其相对位置目标和旋转构造；统计例子另行说明了假设
2. ZhuiyiTechnology. [RoFormer 官方实现说明](https://github.com/ZhuiyiTechnology/roformer#implementation)，相邻维度配对与 sin/cos 写法
3. Meta. [Llama 官方 model.py](https://github.com/meta-llama/llama/blob/main/llama/model.py)，`precompute_freqs_cis`、`apply_rotary_emb` 与缓存位置处理
4. Vaswani et al. [Attention Is All You Need](https://arxiv.org/abs/1706.03762)，NeurIPS 2017，scaled dot-product attention 与多频率位置编码

<details class="image-credits" data-pagefind-ignore>
<summary>配图来源与许可</summary>

1. Jianlin Su 等，[RoFormer，Figure 1](https://arxiv.org/html/2104.09864v5#S3.F1)，[CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/)，[查看原尺寸图](/images/llm-series/sourced/roformer-figure-1.svg)。
2. [Su 等，RoFormer，第 3.4.3 节及图 2](https://arxiv.org/html/2104.09864v5#S3.F2)（[原图](https://arxiv.org/html/2104.09864v5/long-term-decay.svg)，[CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/)）。

</details>
