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

“我喜欢你”和“你喜欢我”只交换了两个词，意思却完全不同。要判断谁喜欢谁，就得知道“我”和“你”分别出现在“喜欢”的哪一侧。

**旋转位置编码（Rotary Position Embedding，RoPE）让两个向量之间的夹角随相对位置变化。** 它根据各自的位置旋转查询向量（query）和键向量（key）。以二维向量为例，如果保持内容向量不变，把两个词同时向后移动 10 个位置，两个向量就会多转相同的角度，夹角和点积都保持不变。如果只移动其中一个词，夹角就可能改变，匹配分数也会随之变化。

为什么要把位置引入点积？在自注意力中，模型根据 query 与各个可见位置的 key 的点积分配权重，再对这些位置的值向量（value）加权求和。假设三个词彼此可见，暂时去掉位置编码和位置偏置，关闭 dropout。“喜欢”对三个词分配的权重可能如下。

| 输入顺序 | 第一个位置 | 第二个位置 | 第三个位置 |
|---|---|---|---|
| 我喜欢你 | 我，0.5 | 喜欢，0.2 | 你，0.3 |
| 你喜欢我 | 你，0.3 | 喜欢，0.2 | 我，0.5 |

交换“我”和“你”后，每个词的 key 和 value 一起移动，权重也随之交换。因此，两句话中“喜欢”对应的输出都是 $0.5\mathbf v_{\text{我}}+0.2\mathbf v_{\text{喜欢}}+0.3\mathbf v_{\text{你}}$。仅凭这个输出，模型无法区分谁喜欢谁。

这可以推广到整个序列。用 $P$ 表示重新排列输入的置换矩阵，$X$ 表示输入向量组成的矩阵，$F$ 表示上述自注意力运算。输入按什么顺序重新排列，输出也按相同顺序重新排列，这一性质称为**置换等变性**（permutation equivariance）。

$$
F(PX)=PF(X).
$$

[Transformer Decoder](/posts/2024-04-13-text-generator-with-transformer-decoder/) 使用因果掩码，每个位置只能访问当前及之前的 token。此时，“喜欢”在第一句话里可以访问“我”，在第二句话里则可以访问“你”，上面的置换等变性通常不再成立。不过，即使两个词都在可见范围内，模型仍需要区分它们与当前位置相隔多远。这正是 RoPE 要引入的信息。

<span id="1-设定目标保留内容让位置以差值出现"></span>

<span id="1-query-与-key-内积中的相对位置条件"></span>

<span id="1-希望位置差怎样影响-q-和-k-的点积"></span>

## 1. 相对位置编码对点积的要求

假设模型正在处理位置 100 的 token，需要计算它与位置 97 的匹配分数。如果把这两个 token 移到位置 110 和 107，位置差仍然是 3。固定内容向量后，我们希望这两次计算得到相同的分数。

具体来说，位置 $m$ 的 query 和位置 $n$ 的 key 分别由对应的隐藏状态投影得到。以下采用列向量，省略偏置项。

$$
\mathbf{q}_m=W_Q\mathbf{x}_m,\qquad
\mathbf{k}_n=W_K\mathbf{x}_n.
$$

投影矩阵 $W_Q,W_K\in\mathbb R^{d\times d_{\text{model}}}$ 将 $d_{\text{model}}$ 维的隐藏状态映射到单个注意力头的 $d$ 维空间。隐藏状态可能已经包含前几层传来的上下文信息。下文固定这两个投影结果，简记为 $\mathbf q,\mathbf k$，以便单独分析当前层的位置编码对点积的影响。

用 $f_q,f_k$ 表示两个向量各自的位置编码函数，尖括号表示点积。要使共同平移前后的点积相同，编码后的点积就应该能写成下面的形式。

$$
\left\langle f_q(\mathbf{q},m),f_k(\mathbf{k},n)\right\rangle
=g(\mathbf{q},\mathbf{k},m-n).
$$

等式左侧分别使用两个绝对位置 $m,n$，右侧的函数 $g$ 只需要知道它们的差值 $m-n$ 和两个内容向量。这里保留了位置差的正负号。例如，位置 97 和 103 都与位置 100 相距 3，但一个在前，一个在后，对应的位置差分别为 $3$ 和 $-3$。

[RoFormer 论文第 3.1—3.2 节](https://arxiv.org/html/2104.09864v5#S3.SS1) 给出了一种实现方式。两个向量的点积等于它们的长度之积再乘以夹角的余弦。旋转可以保持向量长度，因此只要让夹角的变化取决于位置差，就能满足上式。

<span id="2-从二维旋转开始"></span>

<span id="2-二维旋转的几何与代数表示"></span>

<span id="2-先看二维向量怎样旋转"></span>

## 2. 二维旋转如何表示相对位置

先用二维向量说明。假设位置编号每增加 1，query 和 key 都逆时针旋转 $30^\circ$。当 query 位于 3、key 位于 0 时，query 比 key 多转了 $90^\circ$。把它们移到位置 100 和 97，尽管两个向量都已经旋转了好几圈，query 仍然只比 key 多转 $90^\circ$。

用角频率 $\theta$ 表示每个位置对应的旋转角度，单位是弧度。一整圈为 $2\pi$ 弧度，所以上例中的 $30^\circ$ 对应 $\pi/6$。位置 $m$ 的 query 和位置 $n$ 的 key 分别旋转 $m\theta$ 和 $n\theta$，从 query 指向 key 的有向夹角就改变了 $n\theta-m\theta=(n-m)\theta$。

这个过程可以用复数乘法或实数矩阵乘法来表示。复数形式便于理解两个角度为什么相减。如果更熟悉矩阵，也可以从第 2.3 节开始推导。

<span id="21-两个坐标也可以写成一个复数"></span>

<span id="21-用复数表示二维向量与点积"></span>

### 2.1 二维向量的复数表示与点积计算

二维向量的两个坐标可以分别作为复数的实部和虚部。用波浪号表示对应的复数，有

$$
\begin{aligned}
\mathbf{q}&=\begin{pmatrix}q_0\\q_1\end{pmatrix},
&\widetilde q&=q_0+\mathrm{i}q_1,\\
\mathbf{k}&=\begin{pmatrix}k_0\\k_1\end{pmatrix},
&\widetilde k&=k_0+\mathrm{i}k_1.
\end{aligned}
$$

两个向量的点积是 $q_0k_0+q_1k_1$。如果直接将两个复数相乘，由于 $\mathrm i^2=-1$，乘积的实部会变成 $q_0k_0-q_1k_1$。因此，我们先把 $\widetilde k$ 的虚部变号，取它的共轭复数，再进行乘法运算。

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

求点积时，需要对旋转后的 key 取共轭。于是它的旋转因子从 $e^{\mathrm{i}n\theta}$ 变为 $e^{-\mathrm{i}n\theta}$。再乘以 query 的旋转因子，两个角度自然相减。

$$
\operatorname{Re}\!\left[\widetilde q_m\overline{\widetilde k_n}\right]
=\operatorname{Re}\!\left[\widetilde q\,\overline{\widetilde k}\,
e^{\mathrm{i}(m-n)\theta}\right].
$$

此时，位置只通过 $(m-n)\theta$ 影响点积。这里有一个关键条件，**query 和 key 的对应坐标必须使用相同的角频率**。若两者分别使用 $\theta_q,\theta_k$，角度差就会变成 $m\theta_q-n\theta_k$，共同平移后还会多出一项与平移量有关的角度。

<span id="23-回到实数矩阵"></span>

### 2.3 二维旋转矩阵的推导

用实数矩阵表示同一次旋转，可以从两个坐标轴对应的单位向量入手。将它们同时逆时针旋转 $\phi$ 后，

- 横轴方向的 $(1,0)$ 变为 $(\cos\phi,\sin\phi)$。
- 纵轴方向的 $(0,1)$ 比横轴方向多转四分之一圈，变为 $(-\sin\phi,\cos\phi)$。

将这两个结果按列排列，就得到旋转矩阵 $R(\phi)$。

$$
R(\phi)=
\begin{pmatrix}
\cos\phi&-\sin\phi\\
\sin\phi&\cos\phi
\end{pmatrix}.
$$

对于位置 $m$ 的 query，旋转角度为 $\phi=m\theta$。把矩阵的两列分别乘以 $q_0$ 和 $q_1$ 再相加，就得到旋转后的向量。

$$
R(\phi)\mathbf{q}=
\begin{pmatrix}
q_0\cos\phi-q_1\sin\phi\\
q_0\sin\phi+q_1\cos\phi
\end{pmatrix}.
$$

例如，将 $(1,2)^{\mathsf T}$ 逆时针旋转 $\pi/2$，代入 $\cos(\pi/2)=0$ 和 $\sin(\pi/2)=1$，结果为 $(-2,1)^{\mathsf T}$，长度仍是 $\sqrt5$。如果用欧拉公式 $e^{\mathrm{i}\phi}=\cos\phi+\mathrm{i}\sin\phi$ 展开第 2.2 节的复数乘法，实部和虚部也正好对应上式中的两个坐标。

<span id="3-验证相对位置正负号和长度"></span>

<span id="3-相对位置恒等式与旋转性质"></span>

<span id="3-证明点积中的位置只剩下差值"></span>

## 3. 旋转后点积的相对位置恒等式

用矩阵计算点积时，记 $\mathbf q^{\mathsf T}\mathbf k$ 为两个列向量对应坐标的乘积之和，上标 $\mathsf T$ 表示转置。推导中会用到旋转矩阵的两条性质。

$$
\begin{aligned}
R(\phi)^{\mathsf T}&=R(-\phi)=R(\phi)^{-1},\\
R(\alpha)R(\beta)&=R(\alpha+\beta).
\end{aligned}
$$

第一条说明转置相当于反向旋转，第二条说明连续旋转可以合并为一次旋转。计算点积时，query 一侧的矩阵需要转置，所以原来的 $m\theta$ 变为 $-m\theta$，再与 key 的 $n\theta$ 相加。

$$
\begin{aligned}
&\left(R(m\theta)\mathbf{q}\right)^{\mathsf T}
\left(R(n\theta)\mathbf{k}\right)\\
&\quad=\mathbf{q}^{\mathsf T}R(m\theta)^{\mathsf T}R(n\theta)\mathbf{k}\\
&\quad=\mathbf{q}^{\mathsf T}R((n-m)\theta)\mathbf{k}.
\end{aligned}
$$

右侧可以理解为保持 query 不动，只将 key 旋转 $(n-m)\theta$。这与第 2.2 节的复数写法恰好相反，那里取共轭的是 key，剩余的旋转角度是 $(m-n)\theta$。两种写法是否会算出不同的点积？令 $\Delta=m-n$，将矩阵乘法展开。

$$
\begin{aligned}
s(\Delta)
&=\mathbf{q}^{\mathsf T}R(-\Delta\theta)\mathbf{k}\\
&=(q_0k_0+q_1k_1)\cos(\Delta\theta)\\
&\quad +(q_0k_1-q_1k_0)\sin(\Delta\theta).
\end{aligned}
$$

在复数形式中，$\widetilde q\,\overline{\widetilde k}$ 的虚部是 $q_1k_0-q_0k_1$。乘以 $e^{\mathrm i\Delta\theta}$ 后取实部，虚部对应的项要再乘以 $-\sin(\Delta\theta)$，结果恰好与上式相同。

<span id="一个可以手算的例子"></span>

<span id="相对位置与旋转方向的数值例子"></span>

<span id="手算一次检查位置差和正负号"></span>

### 用数值示例验证平移不变性与旋转方向

固定 $\mathbf q=(1,0)^{\mathsf T}$ 和 $\theta=\pi/6$。我们分别用与 query 同向和垂直的两个 key 检查公式。此时点积可以简化为 $s(\Delta)=k_0\cos(\Delta\theta)+k_1\sin(\Delta\theta)$。

| 两个位置 $(m,n)$ | 位置差 $\Delta$ | 同向的 key $(1,0)$ | 垂直的 key $(0,1)$ |
|---|---:|---:|---:|
| $(3,0)$ | 3 | $\cos 90^\circ=0$ | $\sin 90^\circ=1$ |
| $(100,97)$ | 3 | $\cos 90^\circ=0$ | $\sin 90^\circ=1$ |
| $(110,107)$ | 3 | $\cos 90^\circ=0$ | $\sin 90^\circ=1$ |
| $(97,100)$ | $-3$ | $\cos(-90^\circ)=0$ | $\sin(-90^\circ)=-1$ |

前三行说明，只要位置差相同，每一列的点积就保持不变。最后一行将两个位置对调，余弦值不变，正弦值却从 1 变成了 $-1$。**要检查旋转方向是否写反，使用相互垂直的向量比使用同向向量更合适。**

一般地，在内容向量和角频率固定的条件下，将两个位置同时平移 $c$，都有

$$
\begin{aligned}
&\left\langle R((m+c)\theta)\mathbf{q},R((n+c)\theta)\mathbf{k}\right\rangle\\
&\quad=\left\langle R(m\theta)\mathbf{q},R(n\theta)\mathbf{k}\right\rangle.
\end{aligned}
$$

注意，这里比较的是两个位置的原始点积。表中最后一行的 key 位于 query 之后，在使用因果掩码的 Decoder 中，这一项会被屏蔽。

<span id="4-为什么使用不同频率"></span>

## 4. 不同旋转频率如何区分远近位置

第 3 节的例子中，每个位置相差 $30^\circ$。位置差为 3 时，两个向量相对旋转 $90^\circ$。位置差增加到 15 时，相对旋转角为 $450^\circ$，比原来多出整整一圈，两次得到的点积完全相同。

如果再引入一对角频率为每个位置 $0.01$ 弧度的坐标，位置差为 3 和 15 时，第二组坐标的相对旋转角分别为 $0.03$ 和 $0.15$ 弧度。第一组无法区分的两段距离，在第二组仍然有区别。

这就是 RoPE 采用多种频率的原因。原始 RoPE 常用的频率设置为

$$
\theta_i=b^{-2i/d},\qquad b=10000.
$$

其中，$d$ 是参与旋转的维数。每两个坐标组成一组，所以 $d$ 必须为偶数，组号 $i$ 从 $0$ 到 $d/2-1$。基数 $b$ 控制频率随编号下降的速度。

取 $d=4,b=10000$，一个注意力头中有两组坐标。用波长 $\lambda_i=2\pi/\theta_i$ 表示旋转一整圈需要的位置间隔，可以直观地比较这两组频率。

| 坐标对 | 每个位置的旋转角度 | 旋转一圈的位置间隔 |
|---|---:|---:|
| 第 0 组 | $10000^0=1$ 弧度 | 约 6.28 |
| 第 1 组 | $10000^{-2/4}=0.01$ 弧度 | 约 628.32 |

高频组在相邻位置间就有明显的角度变化，低频组则需要更长的距离才能转过相同的角度。这里的波长按连续位置计算，实际 token 的位置编号只能取整数。

<span id="5-从二维扩展到高维"></span>

<span id="5-高维向量的分组旋转"></span>

<span id="5-高维向量每两个数一组分别旋转"></span>

## 5. 高维向量的分组旋转与点积计算

沿用第 4 节的四维示例。向量 $(q_0,q_1,q_2,q_3)^{\mathsf T}$ 的前两个坐标按照频率 1 旋转，后两个坐标按照频率 0.01 旋转。推广到 $d$ 维，按相邻坐标配对时，第 $i$ 组为

$$
\mathbf{q}^{(i)}=
\begin{pmatrix}q_{2i}\\q_{2i+1}\end{pmatrix}.
$$

下图展示了同一套频率如何应用到序列中的不同位置。图中的频率从 1 开始编号，第一组 $\theta_1$ 对应本文的 $\theta_0$。

![位置 m 让二维查询向量或键向量旋转 mθ。不同坐标对按各自的频率旋转，共同表示当前位置。](/images/llm-series/sourced/roformer-figure-1.svg)

图的上半部分展示了单组旋转，绿色向量旋转 $m\theta_1$ 后得到右侧的两个坐标。下半部分每一行对应一个位置，每种颜色代表一对坐标。沿同一行比较，位置相同而频率不同。沿同一种颜色逐行比较，频率固定，旋转角度随位置 $m$ 改变。

由于各组坐标独立旋转，可以将所有二维旋转矩阵沿主对角线排列，用一个分块对角矩阵 $R_m\in\mathbb R^{d\times d}$ 表示整个向量的旋转。

$$
R_m=\operatorname{diag}\!\left(
R(m\theta_0),\!\ldots,R(m\theta_{d/2-1})
\right).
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

现在令 $m=1$，两组坐标均取 $(1,0)^{\mathsf T}$。将频率 $1$ 和 $0.01$ 代入矩阵，向量 $(1,0,1,0)^{\mathsf T}$ 旋转后得到

$$
\begin{pmatrix}\cos1\\\sin1\\\cos0.01\\\sin0.01\end{pmatrix}
\approx
\begin{pmatrix}0.540302\\0.841471\\0.999950\\0.010000\end{pmatrix}.
$$

两组坐标各自的长度仍为 1，所以整个向量的长度仍为 $\sqrt2$。如果位置 0 的 key 也取 $(1,0,1,0)^{\mathsf T}$，它的旋转角度为 0。此时它与上述 query 的点积就是两个余弦项之和，即 $\cos 1+\cos 0.01\approx1.540252$。

高维向量的点积等于各组二维向量的点积之和。对每一组分别应用第 3 节的恒等式，就可以将两次旋转合并为一次相对旋转。

$$
\begin{aligned}
&(R_m\mathbf{q})^{\mathsf T}(R_n\mathbf{k})\\
&\;=\sum_{i=0}^{d/2-1}
\left(R(m\theta_i)\mathbf{q}^{(i)}\right)^{\mathsf T}
\left(R(n\theta_i)\mathbf{k}^{(i)}\right)\\
&\;=\sum_{i=0}^{d/2-1}
(\mathbf{q}^{(i)})^{\mathsf T}R((n-m)\theta_i)\mathbf{k}^{(i)}\\
&\;=\mathbf{q}^{\mathsf T}R_{n-m}\mathbf{k}.
\end{aligned}
$$

因此，**高维旋转仍然保留了共同平移前后的点积**。各组的角频率虽然不同，但每一组中出现的都是同一个位置差 $n-m$。

有些模型只对注意力头中的部分维度应用 RoPE。此时应按实际参与旋转的维数（rotary dimension）计算频率，其余坐标直接以原值参与点积。

<span id="6-长距离衰减哪些成立哪些不能保证"></span>

<span id="6-长距离上的点积变化与统计假设"></span>

<span id="6-距离越远注意力分数就越低吗"></span>

## 6. 相对距离对点积和注意力权重的影响

相对位置影响点积，但距离更远的 token 仍然可能获得更高的分数。沿用第 3 节的二维示例，固定 $\mathbf q=\mathbf k=(1,0)^{\mathsf T}$，角频率为 $\pi/6$。当两个位置相距 6 时，向量方向相反，点积为 $-1$。当距离增加到 12 时，相对旋转恰好满一圈，点积反而回升到了 1。

高维向量的情况更有意思。不同组的点积有正有负，求和时可能相互抵消。要知道这种抵消对分数的影响有多大，需要区分两个问题。

- 固定位置差，换成许多组不同的 query 和 key，**点积的平均值**怎样变化？
- 对于一个具体的 query，经过 softmax 后，它分配给各个位置的**注意力权重**又是怎样决定的？

<span id="61-先说明期望的假设"></span>

<span id="61-query-与-key-的交叉二阶矩假设"></span>

<span id="61-先假设-q-和-k-的各坐标有怎样的关系"></span>

### 6.1 计算点积的期望时，如何假设 query 和 key 的相关性？

先讨论第一个问题。如果 query 和 key 相互独立，各坐标的均值为 0 且二阶矩有限，那么分别从两个向量中各取一个坐标，两者乘积的期望就为 0。旋转后再计算点积，无论相距多远，平均结果也都是 0。

为了观察旋转频率的作用，可以让 query 和 key 共享一些内容。例如，令 $\mathbf q=\mathbf k=\mathbf x$，其中 $\mathbf x$ 的各个坐标均值为 0、方差为 1，且彼此不相关。这样，同一坐标与自身相乘的期望为 1，两个不同坐标相乘的期望为 0。用 $\mathbb E$ 表示期望，这个条件可以写成

$$
\mathbb{E}[q_jk_\ell]=\delta_{j\ell},\qquad
\delta_{j\ell}=
\begin{cases}1,&j=\ell,\\0,&j\ne\ell.\end{cases}
$$

把这些期望按下标 $j,\ell$ 排成矩阵，就得到 query 和 key 的交叉二阶矩矩阵。这里我们假设它是单位矩阵。令 $\mathbf q=\mathbf k$ 只是满足这个条件的一种方式。例如，给两个向量分别加上彼此独立、也与 $\mathbf x$ 独立的零均值噪声，上式仍然成立。

<span id="62-在这个假设下计算"></span>

<span id="62-归一化点积期望的推导"></span>

<span id="62-在这个假设下点积平均会是多少"></span>

### 6.2 归一化点积期望随距离的变化

令 $\Delta=m-n$，用 $u=2i,v=2i+1$ 表示第 $i$ 组的两个坐标下标。第 3 节的二维点积公式可以直接用于这一组，得到

$$
\begin{aligned}
s_i(\Delta)
&=(q_uk_u+q_vk_v)\cos(\Delta\theta_i)\\
&\quad +(q_uk_v-q_vk_u)\sin(\Delta\theta_i).
\end{aligned}
$$

根据上节的假设，余弦项的系数取期望后为 $1+1=2$，正弦项的系数取期望后为 $0-0=0$。因此每组的平均贡献只剩下一个余弦项，将 $d/2$ 组的结果相加，就得到整个向量的点积期望。

$$
\begin{aligned}
\mathbb{E}[s_i(\Delta)]&=2\cos(\Delta\theta_i),\\
\mathbb{E}[s(\Delta)]&=2\sum_{i=0}^{d/2-1}\cos(\Delta\theta_i).
\end{aligned}
$$

当位置差为 0 时，各组的余弦项都等于 1，因此点积期望为 $d$。为了比较不同维度下的变化趋势，可以用这一初始值对点积期望进行归一化。

$$
\begin{aligned}
\kappa(\Delta)&=\frac{\mathbb{E}[s(\Delta)]}{d}\\
&=\frac{2}{d}\sum_{i=0}^{d/2-1}\cos(\Delta\theta_i).
\end{aligned}
$$

归一化以后，$\kappa(\Delta)$ 正好是各组余弦值的平均数，起点为 $\kappa(0)=1$。仍取第 5 节的两组频率 $1$ 和 $0.01$，此时 $\kappa(\Delta)=(\cos\Delta+\cos(0.01\Delta))/2$。

| 位置差 $\Delta$ | 高频组 $\cos\Delta$ | 低频组 $\cos(0.01\Delta)$ | 两组的平均值 |
|---:|---:|---:|---:|
| 0 | 1.0000 | 1.0000 | 1.0000 |
| 1 | 0.5403 | 1.0000 | 0.7701 |
| 3 | -0.9900 | 0.9996 | 0.0048 |
| 6 | 0.9602 | 0.9982 | 0.9792 |

位置差为 3 时，高频组的贡献接近 $-1$，低频组的贡献接近 1，两者几乎完全抵消。位置差增加到 6 时，两组又同时接近 1。可见，多种频率既能让点积在一些距离上减小，也能让它在另一些距离上回升。

<span id="63-更一般的情况"></span>

<span id="63-一般交叉二阶矩下的点积期望"></span>

[RoFormer 第 3.4.3 节](https://arxiv.org/html/2104.09864v5#S3.SS4.SSS3) 从另一个角度分析了长距离衰减。作者对复数求和式应用 Abel 变换，得到一个上界。这个上界是两个因子的乘积，一个因子取决于内容向量，另一个取决于频率和相对距离。

![横轴表示相对距离，纵轴表示相对上界。随着距离增大，曲线整体下降，部分区间仍有回升。](/images/llm-series/sourced/roformer-long-term-decay.svg)

图中的纵轴是第二个因子归一化后的值。它在图示范围内整体下降，中间也有多次回升。阅读这张图时要区分**上界与平均值**。论文研究的是上界中与距离有关的因子，前面的表格则根据一组具体的统计假设，计算了归一化后的平均点积。

<span id="63-如果-q-和-k-不满足前面的假设"></span>

### 6.3 一般情况下的点积期望与注意力权重

实际模型的 query 和 key 通常由不同的投影矩阵生成。将交叉二阶矩记为 $C_{j\ell}=\mathbb E[q_jk_\ell]$，沿用第 6.2 节的坐标下标 $u=2i,v=2i+1$。把余弦项的系数 $1+1$ 和正弦项的系数 $0-0$ 换成相应的期望之和与期望之差，就得到第 $i$ 组的点积期望。

$$
\begin{aligned}
\mathbb{E}[s_i(\Delta)]
&=(C_{uu}+C_{vv})\cos(\Delta\theta_i)\\
&\quad +(C_{uv}-C_{vu})\sin(\Delta\theta_i).
\end{aligned}
$$

将各组的贡献相加，就得到整个向量的点积期望。

$$
\mathbb{E}[s(\Delta)]
=\sum_{i=0}^{d/2-1}\mathbb{E}[s_i(\Delta)].
$$

内容向量的统计关系会改变各组余弦项和正弦项的系数。换一个注意力头或换一批文本，得到的 $C$ 可能不同。如果比较不同距离时，内容分布也发生了变化，计算中还需要考虑 $C$ 自身的变化。

再讨论第二个问题。对于位置 $m$ 的 query，用 $\mathcal V_m$ 表示它能访问的所有位置。对每个 $n\in\mathcal V_m$，将 query 和位置 $n$ 的 key 分别旋转后，记两者的点积为 $s_{mn}$。模型将每个点积除以 $\sqrt d$，再对所有可见位置应用 softmax，得到注意力权重

$$
\alpha_{mn}=\frac{\exp(s_{mn}/\sqrt d)}
{\sum_{j\in\mathcal V_m}\exp(s_{mj}/\sqrt d)}.
$$

假设只有两个可见位置，缩放后的分数都是 0，第一个位置得到的权重为 $1/(1+1)=1/2$。如果只将第二个位置的分数提高到 $\ln 3$，第一个位置的权重就会下降到 $1/(1+3)=1/4$。

在这个例子中，第一个位置的内容、距离和点积都没有变化。它获得的权重之所以减半，是因为另一个位置的分数提高了。**分析某个 token 获得的注意力权重时，还需要考虑其他可见 token 的分数。**

<span id="7-pytorch-实现明确维度和-position-ids"></span>

<span id="7-pytorch-实现与-position-id-的形状"></span>

<span id="7-用-pytorch-实现旋转传入正确的位置编号"></span>

## 7. RoPE 的 PyTorch 实现与位置编号

第 5 节用分块对角矩阵描述了高维旋转。实际实现时，矩阵中绝大部分元素都是 0，直接对每组坐标应用二维旋转公式更方便。

仍以 `x = [1, 0, 1, 0]` 为例。`even` 取出偶数下标的坐标 `[1, 1]`，`odd` 取出奇数下标的坐标 `[0, 0]`。对位置 1 来说，`angles` 是 `[1, 0.01]`。将每组的正弦和余弦代入第 2.3 节的公式，再按原顺序交错排列，就能得到前面算出的四维向量。

下面将这个计算扩展到整个批次。输入 `x` 的形状为 `(batch, seq_len, heads, dim)`。共用位置编号时，`position_ids` 的形状为 `(seq_len,)`，每条序列独立编号时则为 `(batch, seq_len)`。`unsqueeze(2)` 在注意力头对应的维度上补一个长度为 1 的轴，让所有头共用同一组正弦和余弦值。

[RoFormer 的官方示例](https://github.com/ZhuiyiTechnology/roformer#implementation) 同样按坐标对进行旋转，[Meta 的 Llama 实现](https://github.com/meta-llama/llama/blob/main/llama/model.py) 则使用第 2 节的复数乘法。推理时也可以预先计算正弦和余弦，再按位置编号查表。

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

最后几行使用普通多头注意力（MHA），每个 query 头都有对应的 key 头。对长度为 $S$ 的序列，单个头旋转后的 $Q,K$ 都是 $S\times d$ 矩阵。将 $Q$ 与 $K$ 的转置相乘，得到 $S\times S$ 的 $QK^{\mathsf T}$，再除以 $\sqrt d$，就得到了代码中的 `logits`。对于 GQA 或 MQA，多个 query 头共享一个 key 头，需要按分组规则对齐后再计算点积。

**如何检查实现是否正确？** 第 3 节的两个结论可以直接用于验证。

- **共同平移**。固定 `q` 和 `k`，将 `position_ids` 的所有元素加 10 后重新计算，两次得到的 `logits` 应在浮点误差范围内一致。
- **旋转方向**。取 $\mathbf q=(1,0)^{\mathsf T}$、$\mathbf k=(0,1)^{\mathsf T}$，分别放在位置 100 和 97。代码在 $d=2$ 时使用的频率是 1 弧度，因此未缩放的点积应为 $\sin(3)\approx0.1411$。如果算出的是 $-0.1411$，说明相对旋转方向反了。

复用已有权重时，还要核对坐标的配对方式。对于四维向量，本例配对为 `(0,1)`、`(2,3)`，另一些实现则将向量分为前后两半，配对为 `(0,2)`、`(1,3)`。转换布局时，需要同步重排 Q、K 投影矩阵的输出坐标。

<span id="8-生成时的位置偏移与-kv-cache"></span>

<span id="8-用-kv-cache-生成时新-token-的位置怎么编号"></span>

## 8. 使用 KV Cache 时如何确定新 token 的位置

回到第 1 节的例子。缓存中已经有位置 0 到 99 的 100 个 token，模型根据位置 99 的输出预测出了下一个 token。虽然本轮只输入一个新 token，它在完整序列中的位置仍然是 100。

常见的 KV Cache 保存了各个历史位置旋转后的 key 和未经旋转的 value。本轮只需旋转新增的 query 和 key，就可以直接用新 query 与缓存中的 key 计算点积。

如果序列从 0 开始连续编号，缓存中也没有补齐位置，就可以从历史长度 `past_len` 开始给新 token 编号。`new_len` 表示本轮输入的 token 数量。

```python
past_len = 100
new_len = 1
position_ids = torch.arange(past_len, past_len + new_len, device=q.device)
```

如果按本轮输入的长度重新从 0 编号，会发生什么？仍取第 3 节中互相垂直的两个向量，固定 key 的位置为 97，每个位置对应 $30^\circ$ 的旋转角。

| 新 query 的位置 | 位置差 $\Delta$ | 未缩放的点积 $\sin(\Delta\theta)$ |
|---|---:|---:|
| 沿用完整序列的位置 100 | $100-97=3$ | $\sin(90^\circ)=1$ |
| 本轮重新从 0 编号 | $0-97=-97$ | $\sin(-2910^\circ)=-0.5$ |

可见，**只有把新 query 和历史 key 放在同一个位置坐标系中，才能保留正确的相对距离。** 直接使用缓存槽位编号时，尤其需要注意以下几种情况。

- **左侧补齐**。同一批次中，较短的序列会在开头补齐。新位置应根据每条序列的有效长度和缓存约定确定。补齐位置可使用占位编号，并通过注意力掩码屏蔽，训练时还要忽略对应的损失。
- **滑动窗口**。移除最早的一批 token 后，可以继续使用原有位置编号。如果要将窗口起点重新设为 0，就必须同步调整缓存中的 key 和新增的 query、key。
- **拼接独立样本**。每条样本可以单独从 0 编号，但位置编号只影响旋转角度。要阻止一个样本访问另一个样本，还需要用注意力掩码隔开它们。

关于缓存的存储方式和显存占用，可以继续阅读[推理显存：KV Cache 与 Attention](/posts/2026-06-13-llm-mem-opt-2-inference/)。

<span id="9-总结"></span>

<span id="9-rope-的计算步骤与使用条件"></span>

<span id="9-小结怎么算-rope使用时检查什么"></span>

## 9. 小结：相对位置的表示与缓存中的位置一致性

RoPE 根据每个 token 的绝对位置旋转 query 和 key，又通过点积将两次旋转合并为一次相对旋转。这个关系可以概括为

$$
(R_m\mathbf{q})^{\mathsf T}(R_n\mathbf{k})=\mathbf{q}^{\mathsf T}R_{n-m}\mathbf{k}.
$$

这条恒等式解释了生成时的一个常见问题。两个位置同时增加 10，右侧的位置差保持不变，点积也不变。如果只重置新 token 的位置，缓存中的 key 仍保留原来的旋转角度，两者的匹配分数就可能出错。

当输入长度超出预训练范围时，模型还会遇到更大的位置差。如何调整各组坐标的旋转频率，让模型能够利用更远的上下文，是下一步需要解决的问题。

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
