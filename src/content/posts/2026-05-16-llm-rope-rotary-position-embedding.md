---
title: RoPE 旋转位置编码：为什么旋转 Q 和 K 就能表示相对位置
published: 2026-05-16
description: 推导 RoPE 的二维旋转和高维形式，解释相对位置怎样进入点积、频率怎样设置，以及距离变大后点积会怎样变化，并介绍 PyTorch 实现和 KV Cache 的位置处理。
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

## 0. 自注意力为什么需要位置信息

“我喜欢你”和“你喜欢我”里都有“我”和“你”。如果模型正读到“喜欢”，怎么知道谁在前，谁在后？

先看一个注意力头怎样取信息。当前位置发出一个 query，和各个位置的 key 做点积。分数越高，对应的 value 在输出里占的分量就越大。比如只有两个可见位置，归一化后的权重分别是 0.7 和 0.3，这个头的输出就是 $0.7\mathbf v_0+0.3\mathbf v_1$。

RoPE（Rotary Position Embedding）在算点积之前，先按位置旋转 query 和 key。这样即使内容一样，一个词在前还是在后，也能影响它得到的分数。完整流程可以看 [Transformer Decoder](/posts/2024-04-13-text-generator-with-transformer-decoder/)。

先把旋转这一步拿掉，看看原来的分数怎么算。以下都用列向量，上标 $\mathsf T$ 表示转置。点积 $\mathbf q^{\mathsf T}\mathbf k$ 就是把对应坐标相乘再相加，例如 $(1,2)$ 和 $(3,4)$ 的点积是 $1\times3+2\times4=11$。

位置从 0 开始编号。给定位置 $m,n$ 的隐藏状态 $\mathbf{x}_m,\mathbf{x}_n$，用两个学到的投影矩阵分别算出 query 和 key。省略偏置项后有

$$
\mathbf{q}_m=W_Q\mathbf{x}_m,\qquad
\mathbf{k}_n=W_K\mathbf{x}_n,\qquad
W_Q,W_K\in\mathbb{R}^{d\times d_{\text{model}}}.
$$

$d_{\text{model}}$ 是隐藏状态的维度，$d$ 是单个头的 query 和 key 的维度。在较深的层里，隐藏状态还包含前面几层提取的上下文信息。为了单独看这一层的旋转有什么作用，下面先固定旋转前的两个向量，简写成 $\mathbf q,\mathbf k$。

把长度为 $S$ 的序列里所有 query 按行排成 $Q$，所有 key 按行排成 $K$，两个矩阵的形状都是 $S\times d$。于是 $QK^{\mathsf T}$ 是一张 $S\times S$ 的表，第 $m$ 行、第 $n$ 列放着位置 $m$ 对位置 $n$ 的点积。

实际算注意力时，还要把点积除以 $\sqrt d$，用 mask 挡住不可见的位置，最后逐行做 softmax，得到开头例子里的权重。

现在回到“我喜欢你”。假设三个词都互相可见，去掉位置编码和位置偏置，关掉 dropout。把“我”和“你”连同各自的输入向量对调，“喜欢”对这两个词的分数跟着对调，参与加权的 value 也跟着对调。结果是，“喜欢”这个位置汇总到的信息完全一样。

推广到整句，输入换个顺序，输出也跟着换同样的顺序。这叫**置换等变性**（permutation equivariance）。用 $P$ 表示换序矩阵，$F$ 表示这样的自注意力，就有

$$
F(PX)=PF(X).
$$

Decoder 的因果掩码会挡住后面的词。此时“喜欢”在两句话里能看到的词已经不同，上面的换序关系也就不再普遍成立。

但即便只看前文，我们也常常想知道一个词离当前位置有多远。RoPE 把这个距离写进了点积。

<span id="1-设定目标保留内容让位置以差值出现"></span>

<span id="1-query-与-key-内积中的相对位置条件"></span>

## 1. 希望位置差怎样影响 Q 和 K 的点积

假设一个 query 在位置 100，要看位置 97 的 key。把它们一起后移 10 格，间隔仍然是 3。只要两个内容向量没变，我们希望这两次的点积相同。

记 $f_q,f_k$ 为分别给 query 和 key 加入位置的函数，尖括号表示点积。上面的要求可以写成

$$
\left\langle f_q(\mathbf{q},m),f_k(\mathbf{k},n)\right\rangle
=g(\mathbf{q},\mathbf{k},m-n).
$$

右边的 $g$ 只需要知道 $\mathbf q,\mathbf k$ 和位置差 $m-n$。把句子里的词换掉，前两个输入也会变，分数自然可以不同。

[RoFormer 论文第 3.1—3.2 节](https://arxiv.org/html/2104.09864v5#S3.SS1) 给了一个很直观的做法。把两个向量放到同一张平面图里，看看它们转动时夹角怎么变。

<span id="2-从二维旋转开始"></span>

<span id="2-二维旋转的几何与代数表示"></span>

## 2. 先看二维向量怎样旋转

从 query 的方向转到 key 的方向，逆时针算正，顺时针算负。现在让 query 逆时针转 $m\theta$，key 逆时针转 $n\theta$，两者的有向夹角就增加了 $(n-m)\theta$。再让它们一起多转一点，夹角保持不变。旋转又保持长度，点积自然也跟着保持不变。

这里 $\theta$ 是每前进一个位置转过的弧度数。一圈是 $2\pi$ 弧度。取 $\theta=\pi/2$，位置 0、1、2 就分别对应 0、90、180 度。

下面先用复数算一次，再用实数矩阵算一次。熟悉矩阵的读者可以直接看第 2.3 节。

<span id="21-两个坐标也可以写成一个复数"></span>

### 2.1 用复数表示二维向量与点积

把两个二维向量写成：

$$
\mathbf{q}=\begin{pmatrix}q_0\\q_1\end{pmatrix},\quad
\mathbf{k}=\begin{pmatrix}k_0\\k_1\end{pmatrix},\quad
\widetilde q=q_0+\mathrm{i}q_1,\quad
\widetilde k=k_0+\mathrm{i}k_1.
$$

波浪号表示把两个坐标合成一个复数，$\mathrm i$ 是虚数单位，满足 $\mathrm i^2=-1$。把 $\widetilde k$ 的虚部变号就得到它的共轭。为什么要变号？把乘积展开就能看到，实部恰好是原来的点积。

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

### 2.2 位置乘以频率，就是旋转角度

复数乘以 $e^{\mathrm i\phi}$，等于在平面上逆时针旋转 $\phi$。于是位置 $m$ 的 query 和位置 $n$ 的 key 旋转后分别是

$$
\widetilde q_m=\widetilde q\,e^{\mathrm{i}m\theta},\qquad
\widetilde k_n=\widetilde k\,e^{\mathrm{i}n\theta}.
$$

这对坐标在 query 和 key 上共用频率 $\theta$。取共轭时，key 的旋转角变成了 $-n\theta$。两个指数相乘，角度相加，就剩下位置差了。

$$
\operatorname{Re}\!\left[\widetilde q_m\overline{\widetilde k_n}\right]
=\operatorname{Re}\!\left[\widetilde q\,\overline{\widetilde k}\,
e^{\mathrm{i}(m-n)\theta}\right].
$$

位置只通过 $m-n$ 出现。由于 $e^{\mathrm{i}m\theta}$ 的模长是 1，这个操作只改变方向，不改变向量长度。

<span id="23-回到实数矩阵"></span>

### 2.3 二维旋转矩阵的推导

在单位圆上，从横轴正方向逆时针转过 $\phi$，就到了 $(\cos\phi,\sin\phi)$。再多转四分之一圈，就到了 $(-\sin\phi,\cos\phi)$。这两个点正好是两个单位基向量 $(1,0)$ 和 $(0,1)$ 同时旋转 $\phi$ 后的终点。

因此，旋转 $(q_0,q_1)$ 时，只要把这两个新向量分别乘以 $q_0,q_1$，再加起来。把这两个单位向量旋转后的结果按列排好，就是旋转矩阵 $R(\phi)$。

用欧拉公式 $e^{\mathrm{i}\phi}=\cos\phi+\mathrm{i}\sin\phi$ 也会给出同样的结果。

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

比如 $\mathbf{q}=(1,2)^{\mathsf T}$，逆时针转 $\pi/2$ 就得到 $(-2,1)^{\mathsf T}$，长度仍是 $\sqrt5$。

<span id="3-验证相对位置正负号和长度"></span>

<span id="3-相对位置恒等式与旋转性质"></span>

## 3. 证明：点积中的位置只剩下差值

把旋转矩阵转置，相当于往回转同样的角度，也就得到了它的逆矩阵。连续转两次，相当于把两个角度相加。

$$
R(\phi)^{\mathsf T}=R(-\phi)=R(\phi)^{-1},\qquad
R(\alpha)R(\beta)=R(\alpha+\beta).
$$

第一条可以用 $\cos^2\phi+\sin^2\phi=1$ 验证，第二条来自三角函数的和角公式。用这两条性质把 query 和 key 的旋转合并起来，得到

$$
\begin{aligned}
\left(R(m\theta)\mathbf{q}\right)^{\mathsf T}
\left(R(n\theta)\mathbf{k}\right)
&=\mathbf{q}^{\mathsf T}R(m\theta)^{\mathsf T}R(n\theta)\mathbf{k}\\
&=\mathbf{q}^{\mathsf T}R((n-m)\theta)\mathbf{k}.
\end{aligned}
$$

**为什么复数里是 $m-n$，这里却是 $n-m$？** 复数写法给 key 取共轭，变号的是 $n$。矩阵写法给 query 转置，变号的是 $m$。令 $\Delta=m-n$，把矩阵乘法展开看看。

$$
\begin{aligned}
s(\Delta)
&=\mathbf{q}^{\mathsf T}R(-\Delta\theta)\mathbf{k}\\
&=(q_0k_0+q_1k_1)\cos(\Delta\theta)
+(q_0k_1-q_1k_0)\sin(\Delta\theta).
\end{aligned}
$$

用复数算，实部也正好是上式。从 $n-m$ 换成 $m-n$ 时，余弦值不变，正弦值变号。

<span id="一个可以手算的例子"></span>

<span id="相对位置与旋转方向的数值例子"></span>

### 手算一次，检查位置差和正负号

取 $\mathbf{q}=\mathbf{k}=(1,0)^{\mathsf T}$，$\theta=\pi/6$，也就是每个位置旋转 $30^\circ$：

- $m=1,n=3$ 时，两个旋转角分别为 $30^\circ,90^\circ$，点积是 $\cos60^\circ=1/2$
- 把两者同时向后移 10 个位置，$m=11,n=13$，角度变成 $330^\circ,390^\circ$，点积仍是 $1/2$

只用这组向量，哪怕把位置差写反了，余弦值也一样。试着把 key 换成 $(0,1)^{\mathsf T}$，这时点积只剩正弦项。取 $m=1,n=3$，结果是 $\sin(-60^\circ)=-\sqrt3/2$。如果算出了正数，就要回去检查旋转方向了。

一般地，对任意共同平移量 $c$，保持内容、频率不变，就有：

$$
\left\langle R((m+c)\theta)\mathbf{q},R((n+c)\theta)\mathbf{k}\right\rangle
=\left\langle R(m\theta)\mathbf{q},R(n\theta)\mathbf{k}\right\rangle.
$$

单个向量的长度也保持不变，即 $\|R(m\theta)\mathbf{q}\|_2=\|\mathbf{q}\|_2$。RoPE 之所以能改变匹配分数，靠的是两个位置旋转的角度不同，改变了向量之间的夹角。

## 4. 为什么使用不同频率

假设每走一步转 $0.1$ 弧度。走到位置 63 时，已经转了 $6.3$ 弧度，比一整圈只多约 $0.0168$ 弧度。单看这一对坐标，位置 63 和位置 0 的旋转几乎一样。

再加一对转得慢的坐标呢？比如每步转 $0.01$ 弧度，到位置 63 只转了 $0.63$ 弧度，和起点还有明显区别。

RoPE 让不同维度对使用不同频率。本文采用原始 RoPE 的常见设置：

$$
\theta_i=b^{-2i/d},\qquad
b=10000,\qquad i=0,1,\ldots,d/2-1.
$$

$d$ 个坐标两两配对，所以 $d$ 要取偶数。$i$ 给坐标对编号，$b$ 控制频率随编号下降的速度。

- 小编号的维度对旋转快，相邻位置之间的相位变化较大
- 大编号的维度对旋转慢，相位变化覆盖更长的距离尺度

每对坐标转一圈需要走过的距离叫波长，$\lambda_i=2\pi/\theta_i$。比如第一对每步转 1 弧度，波长就是 $2\pi$。它落在第 6 和第 7 步之间，所以即使转过一圈，也未必有某个整数位置恰好回到起点。

<span id="5-从二维扩展到高维"></span>

<span id="5-高维向量的分组旋转"></span>

## 5. 高维向量每两个数一组，分别旋转

把 $d$ 维向量分成 $d/2$ 对坐标，第 $i$ 对为：

$$
\mathbf{q}^{(i)}=
\begin{pmatrix}q_{2i}\\q_{2i+1}\end{pmatrix}.
$$

图的上半部分画的是刚才的二维旋转。看下半部分，同一行代表一个位置，每种颜色代表一对坐标。横着看，同一个位置上，各对坐标转过的角度不同。竖着看，同一种颜色用的频率一直没变，变化的是位置 $m$。

![Su 等人在 RoFormer 论文中的 RoPE 原图：上半部分展示位置 m 使二维 query 或 key 旋转 mθ，下半部分展示不同维度对使用不同频率，多个位置得到各自的旋转表示](/images/llm-series/sourced/roformer-figure-1.svg)

图中第一组写成 $\theta_1$，对应本文从零开始编号的 $\theta_0$。

分别旋转这些二维向量，就得到分块对角矩阵：

$$
R_m=\operatorname{diag}\left(
R(m\theta_0),R(m\theta_1),\ldots,R(m\theta_{d/2-1})
\right)\in\mathbb{R}^{d\times d}.
$$

“分块对角”表示各个二维旋转矩阵沿大矩阵的**主对角线**排列，每块只作用于对应的两维。以 $d=4$ 为例，记 $c_i=\cos(m\theta_i)$、$s_i=\sin(m\theta_i)$：

$$
R_m=
\begin{pmatrix}
c_0&-s_0&0&0\\
s_0&c_0&0&0\\
0&0&c_1&-s_1\\
0&0&s_1&c_1
\end{pmatrix}.
$$

取 $d=4,b=10000,m=1$，两组频率是 $1$ 和 $0.01$。向量 $(1,0,1,0)^{\mathsf T}$ 变成：

$$
\begin{pmatrix}\cos1\\\sin1\\\cos0.01\\\sin0.01\end{pmatrix}
\approx
\begin{pmatrix}0.540302\\0.841471\\0.999950\\0.010000\end{pmatrix}.
$$

它的长度仍为 $\sqrt2$。一对转得快，一对转得慢，互不混合。

为什么高维仍满足相对位置条件？因为点积可以按坐标对分组求和：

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

每一对坐标都满足第 3 节的恒等式，相加后位置仍然只以差值出现。

有些模型只旋转一个头里的部分坐标。这时用实际参与旋转的维数（rotary dimension）计算频率，其余坐标原样保留，照常参与点积。

<span id="6-长距离衰减哪些成立哪些不能保证"></span>

<span id="6-长距离上的点积变化与统计假设"></span>

## 6. 距离越远，注意力分数就越低吗

把第 3 节的例子再往前推一点。两个向量都取 $(1,0)^{\mathsf T}$，每步转 $30^\circ$。相隔 6 步，它们方向相反，点积是 $-1$。相隔 12 步，正好转完一整圈，点积又回到了 1。

一个注意力头里通常有许多对坐标，有的转得快，有的转得慢。距离变大后，各对坐标对点积的贡献有正有负，加起来会怎样？

先做一个简化的统计实验，看看固定距离、反复抽取不同内容向量时，点积的平均值是多少。下面用 $\mathbb E$ 表示这种平均。

<span id="61-先说明期望的假设"></span>

<span id="61-query-与-key-的交叉二阶矩假设"></span>

### 6.1 先假设 Q 和 K 的各坐标有怎样的关系

把 $\mathbf{q},\mathbf{k}$ 看作有有限二阶矩的随机向量。设它们满足：

$$
\mathbb{E}[q_jk_\ell]=\delta_{j\ell},\qquad
\delta_{j\ell}=
\begin{cases}1,&j=\ell,\\0,&j\ne\ell.\end{cases}
$$

也就是把 query 的第 $j$ 个坐标和 key 的第 $\ell$ 个坐标相乘。同一编号的乘积平均是 1，不同编号的乘积平均是 0。这些平均值排成的矩阵叫交叉二阶矩矩阵。

举个例子，让 $\mathbf q=\mathbf k=\mathbf x$，其中 $\mathbf x$ 的各个坐标均值为 0、方差为 1，彼此不相关。再给 query 和 key 各加一份零均值噪声，只要两份噪声彼此独立，也都独立于 $\mathbf x$，上面的等式仍然成立。

反过来，如果 query 和 key 本身相互独立且均值都为 0，连同一编号的乘积平均值也是 0。这时无论距离多远，平均点积都是 0。

<span id="62-在这个假设下计算"></span>

<span id="62-归一化点积期望的推导"></span>

### 6.2 在这个假设下，点积平均会是多少

令 $\Delta=m-n$，第 $i$ 对坐标取 $u=2i,v=2i+1$。由二维展开式：

$$
\begin{aligned}
s_i(\Delta)
&=(q_uk_u+q_vk_v)\cos(\Delta\theta_i)\\
&\quad +(q_uk_v-q_vk_u)\sin(\Delta\theta_i).
\end{aligned}
$$

对角项期望为 1，交叉项期望为 0，因此：

$$
\mathbb{E}[s_i(\Delta)]=2\cos(\Delta\theta_i),\qquad
\mathbb{E}[s(\Delta)]=2\sum_{i=0}^{d/2-1}\cos(\Delta\theta_i).
$$

除以零距离处的值 $d$，可以得到便于比较维度的曲线：

$$
\kappa(\Delta)=\frac{\mathbb{E}[s(\Delta)]}{d}
=\frac{2}{d}\sum_{i=0}^{d/2-1}\cos(\Delta\theta_i),\qquad
\kappa(0)=1.
$$

在距离为 0 时，所有余弦项都等于 1。距离拉大后，不同频率的项开始相互抵消，也可能重新接近。于是我们在一段距离内可以看到平均点积一边振荡一边下降，换个区间看，它又可能回升。

比如 $d=2$ 时只剩一项，$\kappa(\Delta)=\cos\Delta$。距离从 3 增加到 6，值就从约 $-0.9900$ 回升到了 $0.9602$。

<span id="63-更一般的情况"></span>

<span id="63-一般交叉二阶矩下的点积期望"></span>

[RoFormer 第 3.4.3 节](https://arxiv.org/html/2104.09864v5#S3.SS4.SSS3) 从另一个角度分析了长距离衰减。作者用 Abel 变换给复数和的模求了一个上界，其中一部分取决于内容，另一部分由频率和距离决定。

![RoFormer 论文图 2 原图：横轴为 relative distance，纵轴为 relative upper bound，曲线整体下降但有明显局部回升](/images/llm-series/sourced/roformer-long-term-decay.svg)

图里画的是上界中与频率和距离有关的部分。横轴是相对距离，在这段范围内，曲线整体下降，中间也有多次回升。要算前面定义的平均点积 $\kappa(\Delta)$，还得知道 query 和 key 的统计关系。

### 6.3 如果 Q 和 K 不满足前面的假设

若写 $C_{j\ell}=\mathbb{E}[q_jk_\ell]$，不再要求它等于单位矩阵，就有：

$$
\mathbb{E}[s(\Delta)]
=\sum_{i=0}^{d/2-1}\left[
(C_{2i,2i}+C_{2i+1,2i+1})\cos(\Delta\theta_i)
+(C_{2i,2i+1}-C_{2i+1,2i})\sin(\Delta\theta_i)
\right].
$$

现在，余弦项的系数来自同一编号坐标的乘积，正弦项的系数来自交叉乘积之差。换一批文本，或换一个注意力头，$C$ 都可能改变。不同距离处的内容本身也可能不同，这时 $C$ 还会随距离变化。

计算 attention 权重时，还需要将当前 key 的分数与其他可见 key 一起归一化：

$$
\alpha_{mn}=\frac{\exp(s_{mn}/\sqrt d)}
{\sum_{j\in\mathcal V_m}\exp(s_{mj}/\sqrt d)},\qquad n\in\mathcal V_m.
$$

$\mathcal V_m$ 是位置 $m$ 能看到的所有 key 的集合。分母里有这个集合中每个 key 的分数。哪怕位置 $n$ 的分数没变，只要另一个位置的分数升高，它分到的权重就会变小。

<span id="7-pytorch-实现明确维度和-position-ids"></span>

<span id="7-pytorch-实现与-position-id-的形状"></span>

## 7. 用 PyTorch 实现旋转，传入正确的位置编号

把前面的公式翻译成代码，最关键的是配对。`even` 和 `odd` 分别取出下标为偶数和奇数的坐标，`inv_freq` 保存各对的 $\theta_i$。用位置乘频率得到 `angles`，就能一次算完各对的旋转。

输入 `x` 的形状为 `(batch, seq_len, heads, dim)`。如果整批序列共用一套位置编号，`position_ids` 可以传 `(seq_len,)`，否则传 `(batch, seq_len)`。`unsqueeze(2)` 给角度表留出 head 这一维，所有头就能共用同一张表。

这里直接按位置算正弦和余弦，推理时也可以提前算好再按位置查表。[RoFormer 的官方示例](https://github.com/ZhuiyiTechnology/roformer#implementation) 同样逐对处理坐标，[Meta 的 Llama 实现](https://github.com/meta-llama/llama/blob/main/llama/model.py) 则用第 2 节的复数乘法。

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

接入已有模型时，先看它怎么配对。上面的代码把相邻坐标配成 `(0,1), (2,3), …`。有些模型把向量分成前后两半，再按相同的偏移量配对。两种写法可以互相转换，转换时要一起重排 Q、K 投影矩阵的输出坐标。

计算 `logits` 的那行用的是普通多头注意力（MHA），每个 query 头都有对应的 key 头。换成 GQA 或 MQA，仍然可以分别旋转 Q 和 K，算点积时再按模型的分组规则让多个 query 头共用一个 key 头。

检查实现时，可以把 `position_ids` 整体加 10，再用同一批 `q`、`k` 重算一次。按第 3 节的推导，两次的 `logits` 应该在浮点误差范围内一致。再用第 3 节那组互相垂直的向量检查旋转方向。代码里 $d=2$ 时唯一的频率是 1 弧度/步，取 $m=1,n=3$，未缩放的点积应为 $\sin(-2)\approx-0.9093$。

<span id="8-生成时的位置偏移与-kv-cache"></span>

## 8. 用 KV Cache 生成时，新 token 的位置怎么编号

生成时，模型会把前面各个位置的 key 和 value 存起来，下一步直接复用，这就是 KV Cache。

假设缓存里已有位置 0 到 99 的 100 个 token。模型在位置 99 预测出了下一个 token。再做一次前向计算时，虽然只输入这一个新 token，它的 query 和 key 也要从位置 **100** 算起。

如果后面一次送入多个连续的 token，只要把 `new_len` 改成实际数量即可。

```python
past_len = 100
new_len = 1
position_ids = torch.arange(past_len, past_len + new_len, device=q.device)
```

常见实现缓存的是已经旋转过的 key，以及未经旋转的 value。下一步只旋转新增的 query 和 key，旧 key 可以直接拿来算点积。

如果每次只输入一个 token，就把它的位置重置为 0，会发生什么？以缓存里位置 97 的 key 为例，正确的位置差是 $100-97=3$。一旦编号重置，位置差就成了 $0-97=-97$，每一组坐标都会用错角度。

容易出错的地方，是直接把缓存里的槽位编号当成 position ID。

- **左侧补齐**时，短序列前面的空位也占槽。要按每条序列的有效长度和缓存约定分别计算新位置。
- **处理补齐位置**时，可以先给一个占位 ID，再用 attention mask 挡住这些位置。训练时还要让 loss 忽略补齐的标签。
- **拼接独立样本**时，除了重置 position ID，还要用 mask 隔开样本，免得后面的样本读到前一段。
- **滑动窗口**丢掉最早的一批 token 后，可以继续用原来的位置编号。如果要把窗口起点挪回 0，缓存里的 key 和新 query 也得一起换到新的坐标系。

缓存细节可以继续读 [推理显存：KV Cache 与 Attention](/posts/2026-06-13-llm-mem-opt-2-inference/)。

<span id="9-总结"></span>

<span id="9-rope-的计算步骤与使用条件"></span>

## 9. 小结：怎么算 RoPE，使用时检查什么

回到最初的问题。为什么旋转 Q 和 K 就能把相对位置写进分数？答案就在这个恒等式里。

$$
(R_m\mathbf{q})^{\mathsf T}(R_n\mathbf{k})=\mathbf{q}^{\mathsf T}R_{n-m}\mathbf{k}.
$$

RoPE 把坐标两两配对，每对按自己的频率旋转。算点积时，两个绝对位置相减，留下了相对位置。生成时如果新 token 的位置接错了，模型看到的距离也就错了。

把位置编号继续往后排，公式照样能算。想让模型用好训练时没见过的长距离，还可以从调整这些频率入手。

沿主线继续读 [Decoding：如何选下一个 token](/posts/2026-05-16-llm-decoding-strategies/)。如果想进一步理解位置与频率的调整，可选读 [长上下文扩展：PI、NTK-aware 与 YaRN](/posts/2026-05-16-llm-long-context-yarn/)。完整阅读路线见 [LLM 知识地图](/posts/2026-06-03-llm-knowledge-map/)。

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
