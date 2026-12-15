---
title: 大模型量化：从 INT4 编码到 GPTQ、AWQ
published: 2026-05-16
description: 从 bit、scale、zero-point 和量化误差讲起，逐步推导 GPTQ 的二阶误差补偿与 AWQ 的通道缩放，并说明部署时需要检查的格式、精度和性能。
category: Deep Learning
tags:
- llm
- quantization
- deep learning
draft: false
---

[编码、误差与分组](#quantization-basics)讲清楚 4 bit 怎么存下一个权重。想了解模型怎样减少量化损失，可以接着看 [GPTQ 和 AWQ 的推导](#advanced-quantization)。如果正在选模型，可以直接看[部署检查](#quantization-deployment)。

<a id="quantization-basics"></a>

## 0. 为什么 7B 模型的权重能从 14 GB 变成 3.5 GB

一个 7B 模型有约 70 亿个参数。用 BF16 存，每个参数占 2 字节，权重就要 14 GB。换成 INT4，一个字节能塞下两个参数，存这些编码只要 3.5 GB。

省下的空间很好算，难的是精度。**4 bit 一共才 16 种编码，拿它写 0.1、−0.3 这样的权重，能有多准？误差传到模型输出里，又会有多大？**

先把权重这笔账算清楚。推理时还有哪些东西占显存，可以看[显存基础](/posts/2026-06-12-llm-mem-opt-1-fundamentals/)。

## 1. bit、byte 和数字格式

<span id="11-位数决定编码数量不直接决定数值范围"></span>

<span id="11-位宽编码数量与数值范围"></span>

### 1.1 几个 bit 能表示多少个数

1 bit 只有 0、1 两种状态，8 bits 组成 1 byte。$b$ bit 总共有 $2^b$ 种位模式；这些模式代表什么数，由编码格式决定。

| 格式 | 位数 | 常见解释 |
|---|---:|---|
| 无符号 4-bit 整数 | 4 | $0$ 到 $15$ |
| 有符号 INT4（补码） | 4 | $-8$ 到 $7$ |
| 有符号 INT8（补码） | 8 | $-128$ 到 $127$ |
| FP16 | 16 | 1 位符号、5 位指数、10 位小数部分 |
| BF16 | 16 | 1 位符号、8 位指数、7 位小数部分 |
| FP32 | 32 | 1 位符号、8 位指数、23 位小数部分 |

例如 `1101` 在无符号编码中是 $13$，在 4-bit 补码中是 $-3$。同一组 bit，因为解释规则不同，可以表示不同的数。

浮点数用符号、指数和有效数字共同编码，因此刻度并不均匀。BF16 与 FP32 的指数位数相同，数值范围接近，但 BF16 的有效数字更少；FP16 的有效数字比 BF16 多，指数范围却小得多。

BF16 有 $2^{16}=65536$ 种位模式，其中还包括正负零、无穷和 NaN。换成 4 bit 后，只剩下 16 种。好在我们可以给每组权重单独定刻度，同样的编码 3，在一组里可以表示 0.3，在另一组里可以表示 0.03。

<span id="12-4-倍压缩是理想权重编码的比例"></span>

### 1.2 BF16 与 INT4 的权重大小对比

GB 和 GiB 的换算用的是两套单位，$1\,\mathrm{GB}=10^9$ 字节，$1\,\mathrm{GiB}=2^{30}$ 字节。按恰好 70 亿个参数算，两种格式分别占：

$$
\begin{aligned}
M_{\mathrm{BF16}}&=7\times10^9\times2=14\times10^9\ \mathrm{bytes}\approx13.04\ \mathrm{GiB},\\
M_{\mathrm{INT4,payload}}&=7\times10^9\times\frac48=3.5\times10^9\ \mathrm{bytes}\approx3.26\ \mathrm{GiB}.
\end{aligned}
$$

3.5 GB 只算了打包后的整数。还要保存每组的步长（scale），有些格式还要存零点（zero-point），有些层还会保留原精度。第 5 节会算一遍，加上步长后，文件要多占多少空间。

<span id="2-从一把刻度尺理解-scale"></span>

## 2. scale：整数相差 1，原来的数相差多少

假设某组权重都很小，直接把它们舍入成整数，会把很多不同的值变成 0。对这组数据来说，整数的刻度间隔 1 太粗了。

我们可以约定：整数编码相差 1，实际数值只相差 $\Delta$。这个正数 $\Delta$ 叫作**量化步长**（scale）。本文用 $\Delta$，避免在后半的 AWQ 推导中和通道缩放系数混淆。

先让正负两边的刻度一样多，把整数限制在 $[-K,K]$。4 bit 时取 $K=7$，用 $-7$ 到 $7$，空出 $-8$。8 bit 时同理，取 $K=127$。有些格式会用满所有编码，第 3 节的图里就有这样的例子。

定义 $\operatorname{clip}(u,a,b)=\min(\max(u,a),b)$，那么：

$$
q=\operatorname{clip}\!\left(\operatorname{round}\!\left(\frac{w}{\Delta}\right),-K,K\right),
\qquad \hat w=\Delta q.
$$

- $w$ 是原始权重，$q$ 是存储的整数编码
- $\hat w$ 是反量化后用于表示这个权重的近似值
- round 选择最近整数，clip 保证编码没有超出位宽允许的范围

如果恰好落在两个整数中间，就要看舍入规则。例如 NumPy 的 `rint` 会选偶数，2.5 舍到 2，3.5 舍到 4。

<span id="21-一个可手算的例子"></span>

<span id="21-int8-量化与反量化算例"></span>

### 2.1 手算一次 INT8 量化和反量化

取一组权重 $[0.1,-0.3,0.7,-0.9,1.2]$，使用严格对称 INT8，令：

$$
\Delta=\frac{\max_i|w_i|}{127}=\frac{1.2}{127}.
$$

| $w$ | $w/\Delta$ | $q$ | $\hat w$ | $\hat w-w$ |
|---:|---:|---:|---:|---:|
| 0.1 | 10.583333 | 11 | 0.103937 | +0.003937 |
| -0.3 | -31.750000 | -32 | -0.302362 | -0.002362 |
| 0.7 | 74.083333 | 74 | 0.699213 | -0.000787 |
| -0.9 | -95.250000 | -95 | -0.897638 | +0.002362 |
| 1.2 | 127.000000 | 127 | 1.200000 | 0 |

以 0.1 为例，它落在第 10 和第 11 个刻度之间，离 11 更近。存下整数 11，读回来就是 $11\times1.2/127\approx0.103937$。这组数都在刻度范围内，误差最多是半个步长，约 0.004724。

<span id="22-覆盖最大值不等于求出了最优-scale"></span>

<span id="22-min-max-校准与量化误差的取舍"></span>

### 2.2 覆盖最大值，为什么未必误差最小

上面的 $\Delta=\max|w|/K$ 是避免范围截断的简单办法。若有极少数离群值很大，它们会把整组的刻度拉粗；缩小覆盖范围、允许这些离群值被截断，有时反而能降低总体误差。

若只关注权重均方误差，可以在候选步长中比较：

$$
\mathrm{MSE}(\Delta)=\frac1N\sum_{i=1}^N
\left[w_i-\Delta\operatorname{clip}\!\left(\operatorname{round}(w_i/\Delta),-K,K\right)\right]^2.
$$

$N$ 是组内权重数。可以先用最大绝对值定步长，再逐步缩小步长，每次都把整组数重新量化一遍。只要多数权重省下的平方误差超过少数离群值多出的平方误差，整组 MSE 就会下降。实际还可以按分位数或直方图选范围，或者直接比较层输出误差。

全零张量需要单独处理：可取约定的正 scale，再把所有编码设为 0，避免出现 $0/0$。

<span id="3-zero-point给整数刻度移动原点"></span>

## 3. zero-point：用哪个整数编码表示零

如果待量化数主要落在正半轴，严格对称的编码会空出很多负刻度。非对称仿射量化允许移动原点，用整数 **zero-point** $z$ 表示实数 0：

$$
q=\operatorname{clip}\!\left(\operatorname{round}(w/\Delta)+z,q_{\min},q_{\max}\right),
\qquad \hat w=\Delta(q-z).
$$

若要求实数 0 可以精确表示，先把校准范围扩展到包含 0：

$$
a=\min(w_{\min},0),\qquad b=\max(w_{\max},0).
$$

当 $b>a$ 时，一种常用选择是：

$$
\Delta=\frac{b-a}{q_{\max}-q_{\min}},\qquad
z=\operatorname{clip}\!\left(\operatorname{round}\!\left(q_{\min}-\frac{a}{\Delta}\right),q_{\min},q_{\max}\right).
$$

例如使用无符号 4-bit 编码 $[0,15]$，表示区间 $[-1,2]$，则 $\Delta=0.2$、$z=5$。编码 0、5、15 分别表示 $-1$、0、2；$w=0.34$ 编码为 7，反量化为 0.4。

这里 $z$ 恰好是整数，零和两个端点都能对齐。遇到需要把 $z$ 取整的情况，零仍然能精确表示，两个端点会一起偏移一点。常数输入只要非零，补上零以后也能算出步长。全零输入沿用前面的处理。

前面的有符号对称量化默认 $z=0$，可以省下零点的存储空间。非对称量化通常要存零点，推理时可以把减法合进计算内核。权重和激活各用哪种格式，既看数值分布，也看硬件支持。[PyTorch 的 observer 实现](https://github.com/pytorch/pytorch/blob/main/torch/ao/quantization/observer.py)里能看到具体怎么算这些参数。

下图把 8 bit 的三种用法画在了一起。蓝色数字是整数编码，黑色数字是它表示的实数，图里的 $s$ 就是前面说的步长 $\Delta$。

![量化白皮书原图：有符号、无符号与非对称量化网格，步长 s 和零点 z 决定编码对应的实数位置](/images/llm-series/sourced/mt-quantization-grids-original.png)

上面两条数轴都让编码 0 对应实数 0。左图用满了 $[-128,127]$，比第 2 节多一个负刻度。右图把 256 个编码全用在非负数上。再看下面那条，实数 0 移到了编码 $z$ 的位置，于是编码 0 和 255 分别表示 $-sz$ 和 $s(255-z)$。

## 4. 舍入误差、截断误差和输出误差

<span id="41-半个步长的上界有适用条件"></span>

<span id="41-舍入误差上界与截断误差"></span>

### 4.1 误差什么时候不超过半个步长

在表示范围内，最近舍入的误差满足：

$$
\hat w-w=\Delta\epsilon,\qquad |\epsilon|\le\frac12.
$$

如果数值超出了范围，先把它截到最近的端点，记作 $w_c$。总误差就能拆成两项：

$$
\hat w-w=(\hat w-w_c)+(w_c-w).
$$

第一项是范围内的舍入误差，第二项是截断误差。减小步长会改善第一项的上界，但可能加重第二项。

比如步长为 0.1、编码范围为 $[-7,7]$ 时，0.34 舍入到 0.3，绝对误差只有 0.04。换成 1.0，最大的刻度只到 0.7，截断就损失了 0.3。

<span id="42-模型关心的是这些误差如何进入输出"></span>

<span id="42-权重误差对层输出的影响"></span>

### 4.2 权重量化后，层的输出会变多少

对线性层，设 $W\in\mathbb R^{m\times n}$、输入 $x\in\mathbb R^n$，输出 $y=Wx\in\mathbb R^m$。权重量化后的输出差为：

$$
\hat y-y=(\hat W-W)x,\qquad
\hat y_i-y_i=\sum_{j=1}^n(\hat W_{ij}-W_{ij})x_j.
$$

假设某一行只有两个权重，量化误差分别是 $0.02$ 和 $-0.02$。输入为 $(1,1)^\top$ 时，两项正好抵消。换成 $(10,1)^\top$，第一项被放大了 10 倍，输出误差就变成 $0.2-0.02=0.18$。

所以 GPTQ 和 AWQ 都会拿一批样本跑一遍模型，记录每一层实际收到的输入，也就是激活。它们用这些数据来判断，哪些权重的误差对输出影响最大。这批样本就叫校准数据。

<span id="5-量化粒度哪些值共用一把尺子"></span>

## 5. 量化粒度：哪些权重共用 scale 和 zero-point

设线性层的权重布局仍是 $W\in\mathbb R^{m\times n}$：

| 粒度 | 本文采用的约定 | 主要取舍 |
|---|---|---|
| Per-tensor | 整个矩阵共用一组量化参数 | 元数据少，但容易受全局范围影响 |
| Per-channel | 每个输出通道，即每行，共用一组参数 | 可以适应各行的范围差异 |
| Per-group | 每行沿输入维，把连续的 $g$ 个权重分一组 | 范围通常更局部，但元数据更多 |

使用“channel”时，需要说明对应矩阵的哪一维。这里 per-channel 指输出通道，对应矩阵的行；AWQ 缩放的是输入通道，对应矩阵的列。

组越小，几个离群值能影响到的权重就越少，代价是需要保存更多组量化参数。看看这笔开销有多大。

假设每组有 $g$ 个权重，权重编码占 $b$ bit，scale 和 zero-point 分别占 $b_\Delta$、$b_z$ bit，忽略尾组与对齐时：

$$
\text{平均 bits/weight}\approx b+\frac{b_\Delta+b_z}{g}.
$$

例如 INT4、$g=32$、每组仅存一个 FP16 scale，则平均为 $4+16/32=4.5$ bit/weight，比纯 INT4 编码多 12.5%。如果同样把 $7\times10^9$ 个参数全按此格式量化，就是约 3.9375 GB；若还存 zero-point、其他参数或未量化层，体积会继续增加。

<span id="6-读懂一个量化配置"></span>

<span id="6-量化对象训练阶段与部署配置"></span>

## 6. 量化哪些数据，什么时候量化

先区分三个对象：

- **权重量化**减少模型参数的存储和读取量
- **激活量化**改变层间或算子内部激活的表示
- **KV Cache 量化**减少生成过程中缓存的 Key/Value，占用仍随 token 数和并发变化

例如 **W4A16**，W4 说的是权重用 4 bit 存，A16 说的是激活用 16 bit。推理时，内核可以每次只把即将用到的一小块权重还原成浮点数，算完就释放这块临时空间。要是加载时就把整份权重还原成 BF16 一直留在显存里，光这一项又要占 14 GB。累加精度和 KV Cache 格式还得分别看配置。

量化也可以发生在不同阶段。先把模型训练好，再来压缩，叫训练后量化（PTQ）。GPTQ 和 AWQ 都属于这一类。另一种做法是在训练时就模拟量化带来的误差，让模型提前适应，这叫量化感知训练（QAT）。

<a id="7-下一步为什么-gptq-和-awq-能比直接舍入更好"></a>

<span id="7-从编码误差走向输出误差"></span>

<span id="7-gptq-与-awq-的优化思路"></span>

## 7. GPTQ 和 AWQ 怎样减少输出误差

回到第 4 节的例子，两个权重的误差刚好抵消，输出就没变。GPTQ 利用了这一点，每量化一个权重，就调整后面的权重来抵消一部分误差。AWQ 从输入入手，先找出哪些通道经常出现大数值，再给这些通道的权重分配更细的刻度。

<a id="advanced-quantization"></a>

<span id="8-进阶入口矩阵方向与优化目标"></span>

<span id="8-线性层的矩阵约定与重建目标"></span>

## 8. 用矩阵写出线性层的输出误差

<span id="81-本文的矩阵方向"></span>

### 8.1 权重和输入矩阵的行列分别表示什么

固定校准输入，把一个线性层写成矩阵乘法。量化前后偏置相同，算差值时会抵消，这里就省去了。

$$
W\in\mathbb R^{m\times n},\qquad
X=[x^{(1)},\ldots,x^{(N)}]\in\mathbb R^{n\times N},\qquad
Y=WX\in\mathbb R^{m\times N}.
$$

$m$ 是输出维度，$n$ 是输入维度，$N$ 是收集到的校准向量数。这里每列放一个输入向量，所以后面要算 $XX^\top$。如果代码里每行放一个向量，形状就是 $N\times n$，同一个矩阵写作 `X.T @ X`。

下文用 $q$ 表示存储的整数编码，用 $Q(w)$ 表示反量化后的近似值。这样才能直接拿 $Q(W)$ 和浮点权重 $W$ 相减。

<span id="82-为何不用权重误差作为唯一目标"></span>

### 8.2 为什么要比较输出，而不只比较权重

第 4.2 节已经用单个输入说明权重误差如何传到输出。现在把多个校准输入并成矩阵 $X$，GPTQ 对整组输出使用重建目标：

$$
\mathcal L(\hat W)=\|(\hat W-W)X\|_F^2,\qquad \hat W^*\in\operatorname*{argmin}_{\hat W\in\mathcal Q}\mathcal L(\hat W).

$$

$\mathcal Q$ 是量化网格允许的矩阵集合。把每个输出元素的误差平方再相加，就得到这里的 Frobenius 范数平方。要是把总和除以 $N$，最优解相同，后面求出的 Hessian 也会跟着除以 $N$。

这个目标只衡量当前层在校准样本上的表现。模型上线后要处理什么输入，就尽量用相似的样本做校准，最后再用另一批样本测整网的任务表现。

<span id="9-gptq固定一个值允许其他值帮它补偿"></span>

## 9. GPTQ 的逐权重量化与误差补偿

<span id="91-二阶信息在这里来自一个精确的二次式"></span>

<span id="91-层重建误差的二次形式与-hessian"></span>

### 9.1 把输出误差展开，得到 Hessian

取 $W$ 的一行，转写成列向量 $w\in\mathbb R^n$，令权重扰动为 $\delta$。这一行输出的重建误差为：

$$
\mathcal L_{\mathrm{row}}(\delta)=\|\delta^\top X\|_2^2
=\delta^\top XX^\top\delta
=\frac12\delta^\top H\delta,\qquad H=2XX^\top.
$$

$H$ 是这一行重建误差对权重的二阶导数矩阵，也叫 Hessian，大小为 $n\times n$。用两个输入通道展开，就能看出它跟误差补偿有什么关系。

$$
\mathcal L_{\mathrm{row}}
=\delta_1^2\sum_t X_{1t}^2
+2\delta_1\delta_2\sum_t X_{1t}X_{2t}
+\delta_2^2\sum_t X_{2t}^2.
$$

首尾两项是两个权重各自带来的平方误差。中间这项可能为负，正是它给了我们抵消误差的机会。这里用到的是两个输入通道的内积 $\sum_t X_{1t}X_{2t}$，保留了原始幅值。

把所有通道两两做内积，就得到 Gram 矩阵 $XX^\top$。对 $\delta^\top XX^\top\delta$ 求导得到 $2XX^\top\delta$，再求一次导就得到 $H=2XX^\top$。固定输入后，线性层的重建误差恰好是二次式，所以这里能直接算出精确的 Hessian。

### 9.2 为什么要加 damping

假设两个输入通道在所有校准样本上都一模一样。第一个权重加 1，第二个减 1，输出一点也不变。这样的改法有无数种，矩阵 $XX^\top$ 也就没有逆。即使两个通道只是非常接近，一点数值误差也可能让算出的补偿相差很大。GPTQ 的做法是给对角线加一个小的正数：

$$
H_\lambda=2XX^\top+\lambda I,\qquad \lambda>0.
$$

$I$ 是单位矩阵。对任意非零向量 $z$，都有 $z^\top H_\lambda z=2\|X^\top z\|_2^2+\lambda\|z\|_2^2>0$。这样得到的矩阵正定，可以求逆，也可以做后面要用的 Cholesky 分解。

从目标函数看，这相当于多罚了一项 $\frac\lambda2\|\delta\|_2^2$。现在即使两个通道的贡献完全抵消，大幅改动权重也有代价。GPTQ 的原始实现会先把从未激活的输入通道对应的权重列置零，把对应的对角元设为 1，再按对角元的均值计算阻尼 $\lambda$。

<span id="93-从约束最优解得到-obsobq-补偿式"></span>

### 9.3 固定一个权重后，其他权重该怎么补偿

设 $F$ 包含所有还可以调整的权重下标。前面量化好的权重保持不动，剩下的权重已调到了这个约束下的连续最优点，所以沿这些方向的一阶导数为零。现在要把第 $j$ 个权重从当前值 $w_j$ 移到网格点 $\bar w_j$，只需最小化这一步新增的二次代价：

$$
\min_{\delta_F}\frac12\delta_F^\top H_F\delta_F,
\qquad e_j^\top\delta_F=d,\qquad d=\bar w_j-w_j.
$$

这里 $H_F=(H_\lambda)_{F,F}$。先取出仍能调整的那些行和列，再对这个小矩阵求逆。第 10 节会讲怎样复用之前的计算。

$e_j$ 用来挑出第 $j$ 项。假如只剩两个权重，$e_1=(1,0)^\top$，那么 $e_1^\top\delta_F=d$ 就要求第一项改动 $d$，第二项可以自由调整。

引入一个 Lagrange 乘子 $\mu$：

$$
\mathcal J=\frac12\delta_F^\top H_F\delta_F
+\mu(e_j^\top\delta_F-d).
$$

对 $\delta_F$ 求导并令导数为零，得到 $H_F\delta_F=-\mu e_j$。记 $G_F=H_F^{-1}$，则 $\delta_F=-\mu G_Fe_j$。取第 $j$ 项，得到 $d=-\mu(G_F)_{jj}$。解出 $\mu$ 代回去，补偿向量就是 $G_F$ 的第 $j$ 列乘一个系数：

$$
\boxed{\delta_F^*=\frac{d}{(G_F)_{jj}}(G_F)_{:,j}},\qquad
\boxed{\Delta\mathcal L_{\lambda}=\frac{d^2}{2(G_F)_{jj}}}.
$$

剪枝算法 OBS 把目标值 $\bar w_j$ 固定为 0，量化算法 OBQ 则把目标值换成量化网格点。看右边的代价公式就知道，代价既取决于权重要移动多远，也取决于其他权重能帮它补偿多少。

一个两维例子能看出补偿在做什么。取：

$$
H_F=\begin{pmatrix}2&1\\1&2\end{pmatrix},\qquad
w=\begin{pmatrix}0.6\\0.4\end{pmatrix},\qquad \bar w_1=1.
$$

第一个权重要从 0.6 增到 1，所以 $d=0.4$。$G_F$ 的第一列是 $(2/3,-1/3)^\top$，代回去得到 $(0.4,-0.2)^\top$。如果只改第一项，代价是 0.16。把第二项也从 0.4 调到 0.2，代价就降到了 0.12。下一轮，第二项会从这个新值 0.2 开始量化。

<span id="94-gptq-如何把这个过程做大"></span>

<span id="94-gptq-的计算效率改进"></span>

### 9.4 GPTQ 怎样减少计算量

对大语言模型逐行、逐参数进行贪心选择，并反复更新逆矩阵，计算开销很大。GPTQ 的主要改进可以理解为：

1. 各输出行共用一个列处理顺序，复用同一份输入二阶信息；也可先按激活统计量排列列，再沿该顺序处理
2. 同一块内仍顺序量化和补偿，块外的权重补偿暂存起来，最后用矩阵乘法一起做
3. 预先计算逆 Hessian 的 Cholesky 因子，把逐次消元所需的信息存下来，避免反复显式更新逆矩阵造成的数值问题

[GPTQ 论文第 3、4 节](https://arxiv.org/html/2210.17323v2)介绍了从 OBQ 到 GPTQ 的改进。下面看其中最费解的一步，为什么预先算好一个三角矩阵，就能应付不断缩小的自由权重集合？

<span id="10-gptq-的-cholesky-方向与逐列更新"></span>

## 10. GPTQ 的 Cholesky 分解与逐列更新

### 10.1 为什么这里用上三角因子

令：

$$
G=H_\lambda^{-1}=R^\top R,
\qquad R\text{ 为上三角矩阵}.
$$

如果库默认返回下三角 $L$，满足 $G=LL^\top$，就取 $R=L^\top$。把 $G$ 和 $R$ 的第一个坐标单独拆出来，就能看出这样分解有什么好处。

$$
G=\begin{pmatrix}a&b^\top\\b&C\end{pmatrix},\qquad
R=\begin{pmatrix}r&u\\0&R_2\end{pmatrix}.
$$

由 $G=R^\top R$ 得 $a=r^2$、$b=ru^\top$、$C=u^\top u+R_2^\top R_2$。固定第一项后，按分块求逆公式，剩余 Hessian 的逆是 $C-bb^\top/a$。减掉的 $bb^\top/a$ 恰好就是 $u^\top u$，所以只剩下 $R_2^\top R_2$。

依次固定第 $1,\ldots,j-1$ 列后，剩余坐标的逆 Hessian 等于：

$$
G_F=R_{j:n,j:n}^\top R_{j:n,j:n}.
$$

于是 $(G_F)_{jj}=R_{jj}^2$，而这一阶段的首行满足 $(G_F)_{j,k}=R_{jj}R_{jk}$。代入上一节的约束最优式，得到当前列产生的误差和补偿：

$$
E_{:,j}=\frac{W_{:,j}-\bar W_{:,j}}{R_{jj}},\qquad
W_{:,j:n}\leftarrow W_{:,j:n}-E_{:,j}R_{j,j:n}.
$$

右边是一个列向量和一个行向量的外积。第 $j$ 列减掉的正好是 $W_{:,j}-\bar W_{:,j}$，于是落在指定的网格点。右边的列则依次得到相应的补偿。要是直接取下三角因子的第 $j$ 行，对角线右边全是零，后面的列就收不到补偿了。

<span id="102-与官方实现一致的最简流程"></span>

<span id="102-gptq-逐列量化伪代码"></span>

左边白色的横条是 $R$ 的第 $j$ 行从对角线开始的部分，右边的白色竖条是正在量化的第 $j$ 列。

![GPTQ 作者原图加中文标注：逆 Hessian 的上三角因子、当前白列、粗框列块和块外补偿区](/images/llm-series/annotated/mt-gptq-block-zh.webp)

白列左边的米黄色和橙色区域已经量化完毕。白列一旦定下来，粗框内深紫色的列马上就要用到补偿。框外的浅紫色列还轮不到，可以等整块处理完再一起更新。实现里的 `blocksize` 控制的就是这个粗框的宽度。

### 10.2 按列执行 GPTQ：伪代码

先固定量化网格，按列顺序处理所有通道，暂时省略分块优化。`Q_j` 返回第 $j$ 列在对应量化网格上的**反量化值**：

```text
输入 W: m×n, X: n×N；选好量化网格和正的 damping
H = 2 * X @ X.T + lambda * I
G = inverse(H)
R = cholesky(G).T                 # 默认 cholesky 返回下三角
W_work = copy(W)
for j = 0, ..., n-1:
    W_quant[:, j] = Q_j(W_work[:, j])
    err = (W_work[:, j] - W_quant[:, j]) / R[j, j]
    W_work[:, j:] -= outer(err, R[j, j:])
返回 W_quant
```

这里显式写 `inverse` 是为了对照数学定义；实现可先对 $H$ 分解，再用 Cholesky 求逆等数值例程。[原始 `gptq.py`](https://github.com/IST-DASLab/gptq/blob/main/gptq.py)先构造逆矩阵，再调用 `cholesky(..., upper=True)`，其归一化误差除以的是这个上三角因子的对角值。

实际按列块处理时，块内执行同样的顺序更新；收集该块的归一化误差矩阵 $E_{\mathrm{block}}$ 后，再做：

$$
W_{:,\mathrm{later}}\leftarrow W_{:,\mathrm{later}}
-E_{\mathrm{block}}R_{\mathrm{block},\mathrm{later}}.
$$

固定网格、忽略浮点舍入时，逐列补偿和分块补偿算出的结果相同。每一步求出的都是当前约束下的连续最优补偿。等轮到下一列，它还得落到离散的网格点上，所以量化顺序也会影响最后的结果。

<span id="11-awq给重要输入通道更细的有效刻度"></span>

## 11. AWQ 的输入通道缩放

<span id="111-先做一个不改变线性函数的变换"></span>

<span id="111-权重与输入的等价缩放"></span>

第 4 节里，输入从 1 变成 10，同一个权重误差对输出的影响也放大了 10 倍。AWQ 的作者做了一个实验，看看优先照顾这些激活值大的通道，模型能保住多少精度。下图用困惑度（PPL）比较三种做法，这里越低越好。

![AWQ 作者原图：直接舍入、重要通道保留 FP16、量化前缩放三个方案](/images/llm-series/annotated/awq-overview-zh.webp)

左图直接把 FP16 权重舍入到最近的 INT3 刻度（RTN），PPL 是 43.2。中图里，输入的第二列颜色最深，说明这个通道的激活值大。作者挑出这样的一小部分权重保留 FP16，PPL 就降到了 13.0。代价是同一层要混用两种精度。

右图换了个做法，先放大这些通道的权重，再统一量化到 INT3。这次实验的 PPL 同样是 13.0。问题是，放大权重后，模型的输出怎么保持原样？

图中按 $XW$ 计算，输入通道对应 $W$ 的行。下文继续用 $WX$，所以同一个操作要作用在 $W$ 的列上。

### 11.1 权重放大、输入缩小，先保持输出不变

取正的通道缩放系数 $s_1,\ldots,s_n$，组成对角矩阵 $S$：

$$
S=\operatorname{diag}(s_1,\ldots,s_n),\qquad
WX=(WS)(S^{-1}X).
$$

把权重的第 $j$ 列乘以 $s_j$，同时把输入的第 $j$ 行除以 $s_j$。两边一乘一除，恰好抵消。

然后只量化变换后的权重：

$$
\hat Y=Q(WS)S^{-1}X,
\qquad
\hat Y-Y=[Q(WS)-WS]S^{-1}X.
$$

最右边的 $S^{-1}X$ 是关键。第 $j$ 列的量化误差也要除以 $s_j$，才是它在原坐标里的误差。接下来要同时看通道放大的倍数 $s_j$ 和放大后的组内步长 $\Delta'$。

<span id="112-步长变大也可能改善重要通道"></span>

<span id="112-缩放后的有效步长与误差上界"></span>

### 11.2 缩放后，这个通道的误差上界变小了吗

考虑同一组中的一个权重 $w$。缩放后组内量化步长可能由 $\Delta$ 变成 $\Delta'$。在未截断、忽略 scale 存储舍入的最近舍入模型下，记整数舍入残差为 $\epsilon,\epsilon'\in[-1/2,1/2]$，则折回原坐标的误差为：

$$
e=\Delta\epsilon,\qquad
 e'=\frac{\Delta'}{s_j}\epsilon'.
$$

由此得到缩放前后的舍入误差上界：

$$
|e|\le\frac{\Delta}{2},\qquad
|e'|\le\frac{\Delta'}{2s_j}.
$$

第 $j$ 个通道的有效步长从 $\Delta$ 变为 $\Delta'/s_j$。只要通道放大的倍数 $s_j$ 超过组内步长的增长倍数 $\Delta'/\Delta$，这个通道的刻度就会更密。至于某个权重的误差到底变了多少，还得看它落在新刻度的什么位置。

<span id="113-一个步长增大但输出误差减小的例子"></span>

<span id="113-两通道缩放与输出误差算例"></span>

### 11.3 算一个两通道的例子

设一层只有两个输入，第一项是第二项的 10 倍：

$$
W=\begin{pmatrix}0.7&1\end{pmatrix},\qquad
x=\begin{pmatrix}10\\1\end{pmatrix},\qquad y=Wx=8.
$$

两个权重共用严格对称 4-bit 网格 $[-7,7]$，步长按最大幅值计算。

直接量化时，$\Delta=1/7$，编码为 $(5,7)$，反量化为 $(5/7,1)$。代入得到：

$$
y_{\mathrm{direct}}=\frac57\times10+1=\frac{57}{7}\approx8.142857.
$$

再把第一个通道放大 2 倍。取 $S=\operatorname{diag}(2,1)$，则 $WS=(1.4,1)$，$S^{-1}x=(5,1)^\top$。新步长为：

$$
\Delta'=\frac{1.4}{7}=0.2>\Delta.
$$

新编码为 $(7,5)$，这两个值恰好都落在新网格上。因此：

$$
y_{\mathrm{scaled}}=1.4\times5+1\times1=8.
$$

第一个通道的有效步长从 $1/7$ 变成 $0.2/2=0.1$。组内步长变为原来的 1.4 倍，通道权重则变为原来的 2 倍，所以舍入误差上界降到了原来的 $1.4/2=70\%$。这次刚好两个权重都能精确表示，实际输出误差从 $1/7$ 降到了 0。

第二个通道的有效步长反而从 $1/7$ 增到 0.2，只是在本例中数值 1 恰好仍被精确表示。真实模型里，保护一个通道可能损害同组其他通道，这正是需要校准搜索的原因。

<span id="114-两个边界例子避免过度推论"></span>

<span id="114-实际误差与等比例缩放的反例"></span>

### 11.4 为什么误差不一定变小

换一组权重 $(0.3,0.7)$。严格对称 INT4 的步长是 0.1，0.3 原本正好落在刻度上。第一个通道放大到 1.1 倍后，最大幅值还是 0.7，步长也还是 0.1。现在要量化的是 0.33，只能舍入到 0.3。折回原坐标得到 $0.3/1.1\approx0.272727$。误差上界从 0.05 降到了约 0.045455，实际误差却从 0 增到了约 0.027273。

那把整组都放大呢？按最大绝对值选步长，整组乘以 $c>0$，步长也跟着变成 $c\Delta$。每个权重落在第几个刻度上完全没变，所以 $Q(cW)/c=Q(W)$。AWQ 真正要选的是同组各通道之间的相对缩放比例。

上面按精确的步长计算。实际部署时，保存步长的精度、权重裁剪和算子里的舍入也会影响结果。[AWQ 论文第 3 节](https://arxiv.org/html/2306.00978v5)讨论了怎样权衡各通道的误差。

<span id="12-awq-的校准搜索到底在做什么"></span>

<span id="12-awq-通道缩放系数的校准搜索"></span>

## 12. AWQ 怎样用校准数据选择缩放系数

接下来需要选择具体的 $s_j$。先统计每个输入通道在校准数据上的平均绝对激活：

$$
a_j=\frac1N\sum_{t=1}^N|X_{jt}|.
$$

一种搜索方式是用 $s_j(\alpha)\propto a_j^\alpha$ 生成候选缩放，再比较：

$$
\alpha^*=\arg\min_{\alpha\in\mathcal A}
\|Q(WS(\alpha))S(\alpha)^{-1}X-WX\|_F^2.
$$

$\mathcal A$ 是有限候选集合。零激活、极端数值需要正数下限与归一化保护；归一化后并不要求每个 $s_j$ 都大于 1，重要的是通道之间的相对尺度。

用第 11.3 节的 $W=(0.7,1)$，只拿 $(4,1)^\top$ 这一个输入做校准，原始输出是 3.8。试 $\alpha=0$，两个通道都不缩放，输出是 $4\times5/7+1\approx3.8571$。再试 $\alpha=1/2$，相对缩放变成 $(2,1)$，输出是 $1.4\times2+1=3.8$。在这两个候选里，$\arg\min$ 选出的就是 $1/2$。

[官方 `auto_scale.py`](https://github.com/mit-han-lab/llm-awq/blob/main/awq/quantize/auto_scale.py)试了 20 个候选指数 $0,0.05,\ldots,0.95$。每次把缩放系数限制在正数下限以上，归一化后试量化，再比较层或模块输出的 MSE。

整个搜索只需要前向计算。部署时，常见的做法是把 $S^{-1}$ 合进前一层归一化或线性计算。如果前一层的输出还会送给其他分支，就要把那些分支也算进去，否则它们收到的输入也跟着变了。权重裁剪还可以另外搜索。

<a id="quantization-deployment"></a>

<span id="13-把数学结论带回部署"></span>

<span id="13-gptqawq-的部署比较"></span>

## 13. 部署时怎样比较 GPTQ 和 AWQ

| 问题 | GPTQ | AWQ |
|---|---|---|
| 核心调整 | 量化当前列，并补偿尚未量化的列 | 量化前按输入通道缩放，并反向缩放输入 |
| 使用的校准信息 | 输入 Gram/Hessian 与量化残差 | 激活幅值与候选缩放后的输出误差 |
| 需要权衡什么 | 局部目标、量化顺序、阻尼、分组 | 重要通道与其他通道的误差、缩放与裁剪 |

先选一个未量化的模型作对照，再用同一批评测输入比较 GPTQ 和 AWQ。两份模型尽量保持相同的位宽和分组大小，记录哪些层保留浮点精度、每组怎样存步长和零点，以及推理引擎实际用了哪个计算内核。

接着固定激活、累加和 KV Cache 的精度，在同一台机器上用相同的上下文长度和并发数测任务质量、首个 token 延迟、生成吞吐和峰值显存。这样才能看出来，模型文件省下的空间，有多少转化成了部署时的收益。

沿入门路线可继续 [SFT](/posts/2026-06-16-llm-mem-opt-5-sft/)。若关心训练状态，再按需读 [AdamW](/posts/2024-04-20-weight-decay-and-l2-regularization/) 和 [ZeRO](/posts/2026-06-15-llm-mem-opt-4-zero/)。权重量化主要压缩表示，ZeRO 则从多卡训练中哪些状态需要重复保存入手，是另一条优化路线。

## 参考资料

- Nagel et al. [A White Paper on Neural Network Quantization](https://arxiv.org/abs/2106.08295)，量化参数、粒度与校准的系统介绍
- PyTorch [量化 observer 源码](https://github.com/pytorch/pytorch/blob/main/torch/ao/quantization/observer.py)，用于核对仿射量化参数与边界处理
- Frantar et al. [GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers](https://arxiv.org/abs/2210.17323)，ICLR 2023；尤其是局部重建目标与 Algorithm 1
- IST-DASLab [GPTQ 官方实现 `gptq.py`](https://github.com/IST-DASLab/gptq/blob/main/gptq.py)，用于核对 damping、上三角 Cholesky 与块更新
- Lin et al. [AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration](https://arxiv.org/abs/2306.00978)，MLSys 2024
- MIT HAN Lab [AWQ 官方 `auto_scale.py`](https://github.com/mit-han-lab/llm-awq/blob/main/awq/quantize/auto_scale.py) 与 [量化实现](https://github.com/mit-han-lab/llm-awq/blob/main/awq/quantize/quantizer.py)
- Frantar, Singh & Alistarh. [Optimal Brain Compression](https://arxiv.org/abs/2208.11580)，NeurIPS 2022；OBQ 的来源与二阶约束更新

<details class="image-credits" data-pagefind-ignore>
<summary>配图来源与许可</summary>

1. Markus Nagel 等，[A White Paper on Neural Network Quantization，Figure 3](https://arxiv.org/html/2106.08295v1#S2.F3)（CC BY 4.0），[原始 SVG](/images/llm-series/sourced/mt-quantization-grids-original.svg)。
2. Elias Frantar 等，[GPTQ，Figure 2](https://arxiv.org/html/2210.17323v2#S4.F2)（CC BY 4.0），添加中文标注，[原始 SVG](/images/llm-series/sourced/mt-gptq-block-original.svg)。
3. [AWQ](https://github.com/mit-han-lab/llm-awq)，MIT HAN Lab（MIT 许可，见[许可声明](/images/llm-series/sourced/training-image-license-notices.txt)）。添加中文标注，[查看原图](/images/llm-series/sourced/awq-overview.png)。

</details>
