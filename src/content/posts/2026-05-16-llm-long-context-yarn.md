---
title: 大模型如何扩展上下文窗口？位置插值、NTK-aware 与 YaRN
published: 2026-05-16
description: 以 4K 到 32K 的上下文扩展为例，推导三种方法如何调整 RoPE 的旋转频率，解释 YaRN 论文与代码为何算出不同结果，并用 Python 复现。
category: Deep Learning
tags:
- llm
- position encoding
- rope
- yarn
- deep learning
draft: false
---

<span id="0-前言"></span>

<span id="0-长上下文扩展中的-rope-设置"></span>

<span id="0-从-4k-扩到-32k要改-rope-的什么"></span>

## 0. 从 4K 扩展到 32K，模型如何表示更远的距离？

假设一个模型在预训练时，每条样本最多包含 4096 个 token。现在我们给它一篇长达 32768 个 token 的文档，要求它根据开头的内容回答文末的问题。训练时，两个 token 最多相隔 4095 个位置，而这篇文档的首尾相隔 32767 个位置。模型该如何利用这样一段远超训练范围的距离信息？

在上一篇介绍 [RoPE 旋转位置编码](/posts/2026-05-16-llm-rope-rotary-position-embedding/) 的文章中，我们把 query 和 key 的坐标两两配对，让每对坐标按各自的角频率旋转。计算注意力分数时，两个 token 的相对位置会通过旋转角之差影响 query 和 key 的点积。

既然旋转角等于位置编号乘以角频率，那么降低角频率，就能让相隔更远的两个位置产生与训练时相同的角度差。但这样一来，相邻位置之间的角度差也会缩小。怎样才能兼顾长距离和短距离的位置关系？

三种常见方法的区别就在于如何处理不同的频率。位置插值（Position Interpolation，PI）按同一比例降低所有频率。NTK-aware 对低频的调整幅度更大，保留了更多高频信息。YaRN 则完整保留一段高频，只调整中低频，并通过调整注意力温度改变各个位置的权重分布。

为了便于比较，下面的推导统一使用这组符号。

| 符号 | 含义 |
|---|---|
| $m,n$ | 从 0 开始的 token 位置 |
| $d$ | 参与旋转的维数，取正偶数。本文默认一个注意力头的所有维度都参与旋转 |
| $i$ | 坐标对的编号，$i=0,\ldots,d/2-1$ |
| $b$ | RoPE 的基数（base），本文的算例取 $10000$ |
| $\theta_i=b^{-2i/d}$ | 第 $i$ 对坐标的角频率，即位置编号每增加 1，旋转角增加的弧度数 |
| $\lambda_i=2\pi/\theta_i$ | 波长，即旋转一圈对应的 token 距离 |
| $L_{\text{train}},L_{\text{target}}$ | 原训练上下文长度、希望扩展到的长度 |
| $s=L_{\text{target}}/L_{\text{train}}$ | 缩放因子，即目标长度与原训练长度的比值，本文讨论 $s\geq1$ 的情形 |

本文用 4K 和 32K 分别表示 4096 和 32768 个 token，因此缩放因子为 $s=8$。推导 NTK-aware 时还需要满足 $d>2$。如果一个注意力头只有部分维度参与旋转，计算角频率时应使用这部分维数，计算缩放点积注意力时仍需使用 query 和 key 的完整维数。

<span id="1-先定位问题能计算长位置不等于能理解长文本"></span>

<span id="1-超出训练长度后的位置表示问题"></span>

<span id="1-为什么能算出更大的位置编号还不够"></span>

## 1. 为什么直接增加位置编号会影响模型表现？

根据 RoPE 的定义，位置 $m$ 上第 $i$ 对坐标的旋转角为

$$
\phi_{m,i}=m\theta_i.
$$

以 $d=4,b=10000$ 为例，一个注意力头里有两对坐标，角频率分别为 $1$ 和 $0.01$。当位置编号为 $m=10$ 时，第一对坐标已经旋转了 10 弧度，超过一整圈（$2\pi$ 弧度），而第二对坐标只旋转了 0.1 弧度。

![第 0 组坐标的旋转频率高于第 8 组，在相同的位置区间内，蓝线经历的周期更多。](/images/llm-series/sourced/yarn-rope-frequency-arron-original.png)

下文把角频率简称为频率。上图给出了更多坐标对的旋转情况，横轴表示位置编号 $m$，纵轴表示 $\sin(m\theta_i)$。从位置 0 到位置 20，第 0 组坐标对应的蓝线已经经历了几个周期，第 8 组对应的绿线变化则缓慢得多。相邻两个波峰之间相隔的位置数就是这组坐标的波长。

RoPE 的公式可以直接算出位置 32767 的旋转角。但预训练时，模型只接触过有限的角度组合。在 4K 的训练窗口内，高频坐标对可能已经旋转了数百圈，一些低频坐标对却连一圈的十分之一都没转完。把位置编号延伸到 32K，低频坐标对就会进入新的角度范围，各组相对旋转角的组合也会随之改变。

面对新的角度组合，模型可能难以判断哪些位置值得关注。位置插值的思路是把更长的序列映射回原有的位置区间，减少旋转角范围的变化。

<span id="2-方案一position-interpolationpi"></span>

<span id="2-position-interpolationpi统一缩放位置"></span>

## 2. 位置插值如何将更长的序列映射到原有区间？

<span id="21-把位置压回原范围"></span>

<span id="21-位置插值公式与缩放示例"></span>

<span id="21-把位置除以扩展倍数"></span>

### 2.1 位置间隔与缩放因子的关系

计算旋转角时，PI 将原来的位置编号 $m$ 映射为 $m'=m/s$。把新位置代入 RoPE 公式，就能得到

$$
\phi_{m,i}^{\text{PI}}=\frac{m}{s}\theta_i
=m\theta_i^{\text{PI}},
\qquad
\theta_i^{\text{PI}}=\frac{\theta_i}{s}.
$$

可见，将位置编号除以 $s$，等价于保持位置编号不变、将每一组的频率都除以 $s$。

![位置外推与位置插值的对比。上图的红点超出原训练区间，下图的绿点对应插值后的位置。](/images/llm-series/sourced/yarn-pi-chen-original.png)

如图所示，将上下文长度从 2048 扩展至 4096，缩放因子为 $s=2$。

- **位置外推（上图）**：直接延续原有的位置编号，新增位置（红点）超出了预训练时的位置范围。
- **位置插值（下图）**：将相邻位置的间隔从 1 压缩至 0.5，使原有区间能够容纳两倍数量的位置。由于位置编号从 0 开始，扩展后的最大编号为 4095，经插值映射后为 $4095/2=2047.5$，仍在区间 $[0,2048)$ 内。

回到从 4K 扩展到 32K 的例子，缩放因子为 $s=8$。对于扩展后序列中编号为 16000 和 16001 的两个 token，RoPE 分别使用 2000 和 2000.125 作为计算旋转角的位置坐标。它们在序列中仍然相邻，但 RoPE 用来区分它们的位置间隔只剩下原来的八分之一。

<span id="22-代价局部角度差也变小"></span>

<span id="22-位置插值对短距离角度差的影响"></span>

<span id="22-代价是相邻位置的角度差也变小了"></span>

### 2.2 位置插值为什么会让相邻位置更难区分？

位置间隔缩小后，每对坐标在相邻位置之间的旋转角之差也从 $\theta_i$ 缩小到 $\theta_i/s$。以频率最高的第 0 组为例，取 $s=8$，有

$$
\theta_0=1,
\qquad
\theta_0^{\text{PI}}=\frac18=0.125.
$$

换算成角度，相邻位置的旋转角之差从约 $57.30^\circ$ 缩小到了 $7.16^\circ$。假设两个相邻 token 的 key 在旋转前非常相似，那么在原始 RoPE 中，仅位置相差一步就能让它们在这组坐标上的方向明显不同。插值后，两个方向更加接近，模型也就更难利用这组坐标区分相邻位置。[PI 原论文](https://arxiv.org/abs/2306.15595) 在调整位置编码后，又通过微调让模型适应新的位置间隔。

既然高频坐标对有助于区分相邻位置，能否保留最高频率，让低频坐标对承担更多的缩放？这正是 NTK-aware 的思路。

<span id="3-方案二ntk-aware-scaling"></span>

<span id="3-ntk-aware-scaling按频率调整缩放比例"></span>

## 3. NTK-aware 如何在扩展上下文时保留高频信息？

<span id="31-先明确想保留什么"></span>

<span id="31-最高频与最低频的缩放目标"></span>

<span id="31-让最高频不变最低频缩小-s-倍"></span>

### 3.1 如何确定最高频率和最低频率的缩放比例

NTK-aware 为频率范围的两个端点分别设定了目标。最高频率保持不变，以保留相邻位置的角度差。最低频率则降至原来的 $1/s$，使这组坐标在扩展后的窗口内恰好旋转与原来相同的圈数。

要同时满足这两个条件，可以保留位置编号 $m$，只将 RoPE 公式中的基数从 $b$ 改为 $b'$。

$$
\theta_i'=b'^{-2i/d}.
$$

NTK 是神经切线核（Neural Tangent Kernel）的缩写。这里从两个端点的约束出发，就能推导出新的基数。

<span id="32-正确推导新-base"></span>

<span id="32-频率基数的推导"></span>

<span id="32-推导新的-base-应该是多少"></span>

### 3.2 从最低频率的约束推导新的基数

最高频率对应 $i=0$，无论基数取何值，都有 $\theta_0'=1$，因此第一个条件自然成立。

最低频对应 $i=d/2-1$。要把它的波长拉长到原来的 $s$ 倍，新旧频率之比就要等于 $1/s$。

$$
\frac{\theta_{d/2-1}'}{\theta_{d/2-1}}
=\left(\frac{b'}{b}\right)^{-(d-2)/d}
=\frac1s.
$$

两边取自然对数，解出 $\ln(b'/b)$。

$$
-\frac{d-2}{d}\ln\frac{b'}b=-\ln s
\quad\Longrightarrow\quad
\ln\frac{b'}b=\frac{d}{d-2}\ln s.
$$

对等式两边取指数，即可求出新的基数。

$$
\boxed{b'=b\,s^{d/(d-2)}}.
$$

这里也能看出为什么要求 $d>2$：若只有一对坐标，即 $d=2$，它同时是最高频和最低频；当 $s>1$ 时，既要求它不变、又要求它除以 $s$，两种目标无法同时满足。

将新基数代入频率公式，并展开乘积的幂，得到

$$
(b\,s^{d/(d-2)})^{-2i/d}
=b^{-2i/d}s^{-2i/(d-2)}.
$$

因此，第 $i$ 组坐标的新频率可以写成

$$
\boxed{\theta_i'=\theta_i\,s^{-2i/(d-2)}}.
$$

代入 $i=0$ 和 $i=d/2-1$，频率比例正好是 1 和 $1/s$，符合 [YaRN 论文附录 A.1](https://arxiv.org/html/2309.00071v2) 的两个端点条件。

以 $d=128,b=10000,s=8$ 为例，计算得到 $b'\approx82684.62$。为什么不直接把基数乘以 8，取 80000？因为最低频率对应的指数是 $-126/128$，直接将基数乘以 8，只能把最低频率降至原来的 $8^{-126/128}\approx0.12913$，略高于目标值 $0.125$。

再用第 1 节的四维算例比较两种方法。两对坐标的原始频率分别是 $1$ 和 $0.01$。如果要将上下文长度扩展到原来的两倍（$s=2$），结果如下。

- **PI** 将两组频率都减半，得到 $(0.5,0.005)$。
- **NTK-aware** 将基数调整为 $10000\times2^{4/2}=40000$，得到 $(1,0.005)$。第一组频率保持不变，第二组频率减半。

当参与旋转的维数大于 4 时，两个端点之间还有其他坐标对。随着编号 $i$ 增大，新频率与原频率的比值 $s^{-2i/(d-2)}$ 逐渐减小。

![增大 RoPE 基数后，坐标对的编号越大，新旋转角与原旋转角的比值越小。](/images/llm-series/sourced/yarn-ntk-scaling-arron-original.png)

上图展示了将基数增大到原来的 100 倍后，各组旋转角的变化。横轴是坐标对的编号，纵轴是同一非零位置上新旧旋转角的比值，也就是新旧频率之比。第 0 组的比值为 1，越接近低频端，频率降幅越大。

<span id="33-保留最高频不等于保留所有短文本表现"></span>

<span id="33-对短文本和高频外推的影响"></span>

<span id="33-改完以后短文本会不会受影响"></span>

### 3.3 静态缩放对短文本有什么影响？

如果在模型启动时就固定使用新的基数，那么短文本也会使用调整后的频率。以 $d=128,s=8$ 为例，即使输入只有几十个 token，64 组坐标中也只有第 0 组的旋转角与预训练时完全相同。

对于长文本，保留高频信息也有代价。由于高频坐标对的频率降幅很小，当序列长度达到 32K 时，这些坐标对仍需要外推。模型能在多长的上下文中准确回答问题，还需要在相应长度上测试。

<span id="34-静态-ntk-与-dynamic-ntk-分开看"></span>

<span id="34-dynamic-ntk-的长度参数与缓存一致性"></span>

<span id="34-dynamic-ntk-随长度改频率旧缓存怎么办"></span>

### 3.4 Dynamic NTK 如何处理长度变化和已有的 KV Cache？

为了让短文本继续使用预训练时的频率，Dynamic NTK 根据当前序列长度 $\ell$ 动态调整缩放因子。YaRN 论文给出了一种通用的计算方式。

$$
s(\ell)=\max\left(1,\frac{\ell}{L_{\text{train}}}\right).
$$

当序列长度不超过训练窗口时，$s(\ell)=1$。超过训练窗口后，缩放因子随序列长度增大。不同实现对增长速度的选择有所区别，例如 Transformers 4.44.2 的 `dynamic` 实现采用了下面的公式。

$$
\ell_* = \max(\ell,L_{\text{train}}),
\qquad
b'(\ell)=b\left(f\frac{\ell_*}{L_{\text{train}}}-(f-1)\right)^{d/(d-2)},
$$

这里的 $f$ 是配置里的 `factor`。在原训练长度内，括号里的值始终为 1。超过原长度后，比如 $\ell=2L_{\text{train}}$、$f=8$，括号里的值就是 $8\times2-7=9$，而论文的 $s(\ell)$ 是 2。[Transformers 4.44.2 源码](https://github.com/huggingface/transformers/blob/v4.44.2/src/transformers/modeling_rope_utils.py#L105-L151)

动态调整频率还会影响 KV Cache 的复用。假设缓存中保存的是位置 $n$ 上按旧频率旋转过的 key，而位置 $m$ 上的新 query 使用了新频率。此时两者的相对旋转角为 $n\theta_{\text{old}}-m\theta_{\text{new}}$。由于两项的频率不同，这个角度差就无法再写成相对距离 $(n-m)$ 与同一个频率的乘积。

一种处理方式是缓存旋转前的 key，等到计算注意力时再按当前频率旋转。这样能保证本层的 query 和 key 使用相同的频率，但深层的 key 和 value 还依赖前面各层按旧频率计算出的隐藏状态。如果要求结果与整段使用新频率重新计算完全一致，就需要重新执行前向传播。也可以在生成前按目标长度选定频率，整个生成过程都沿用这套频率。

<span id="4-方案三yarn"></span>

<span id="4-yarn分段频率缩放与注意力温度"></span>

<span id="4-yarn高低频分别处理再调整注意力温度"></span>

## 4. YaRN 如何划分频段并调整注意力温度？

NTK-aware 只保证最高频率完全不变。YaRN（Yet another RoPE extensioN）进一步保留了一整段高频，让模型继续利用这些坐标对区分近邻位置。为了确定哪些频率应该保留，YaRN 考察每对坐标在预训练窗口内能旋转多少圈。

<span id="41-先看训练区间里能转几圈"></span>

<span id="41-训练长度内的旋转圈数"></span>

<span id="41-先看每组坐标在训练长度内转了几圈"></span>

### 4.1 如何根据旋转圈数划分频段

先用原始 RoPE 的基数 $b$ 计算每组坐标的波长 $\lambda_i$。训练窗口的长度除以波长，就是这段距离对应的旋转圈数 $r_i$。

$$
\lambda_i=\frac{2\pi}{\theta_i},
\qquad
r_i=\frac{L_{\text{train}}}{\lambda_i}
=\frac{L_{\text{train}}\theta_i}{2\pi}.
$$

以 $d=128,b=10000,L_{\text{train}}=4096$ 为例，下面列出了其中四组坐标的计算结果。

| 坐标对编号 $i$ | 波长 $\lambda_i$（token 数） | 旋转圈数 $r_i$ |
|---|---:|---:|
| 0 | 6.28 | 651.90 |
| 16 | 62.83 | 65.19 |
| 32 | 628.32 | 6.52 |
| 63 | 54410.14 | 0.0753 |

第 0 组在训练窗口内能旋转 600 多圈，延长序列只会让它重复已有的周期。第 63 组却只旋转了 0.0753 圈，直接外推很快就会超出原有的角度范围。YaRN 因此保留第 0 组的频率，对第 63 组使用位置插值，并在高频区与低频区之间设置一个过渡区。

<span id="42-论文的-ramp对圈数做线性过渡"></span>

### 4.2 论文如何根据旋转圈数计算插值权重？

[YaRN 论文 §3.2](https://arxiv.org/html/2309.00071v2#S3.SS2) 的式 (18) 用两个圈数阈值 $0<\alpha<\beta$ 定义保留原频率的权重。

$$
\gamma(r)=
\begin{cases}
0, & r\leq\alpha,\\
\dfrac{r-\alpha}{\beta-\alpha}, & \alpha<r<\beta,\\
1, & r\geq\beta.
\end{cases}
$$

$\gamma$ 越大，保留的原频率就越多。中间那段从 0 线性升到 1 的斜坡，英文叫 ramp。

权重 $\gamma$ 越大，新频率就越接近原频率。剩下的权重 $1-\gamma$ 分配给位置插值后的频率，因而有

$$
\theta_i^{\text{YaRN}}
=\gamma(r_i)\theta_i+
\bigl(1-\gamma(r_i)\bigr)\frac{\theta_i}{s}.
$$

对于 LLaMA 系列，论文建议取 $\alpha=1,\beta=32$。这两个阈值将坐标对分成三组。

- **低频区**（$r_i\leq1$）采用位置插值，频率降至原来的 $1/s$。
- **高频区**（$r_i\geq32$）保留原频率。
- **过渡区**（$1<r_i<32$）按旋转圈数做线性插值，圈数越多，保留原频率的权重越大。

例如某对坐标在训练区间转过 $r_i=16.5$ 圈，正好在 1 与 32 的中间，于是 $\gamma=(16.5-1)/(32-1)=0.5$。当 $s=8$ 时，新频率为：

$$
\theta_i^{\text{YaRN}}
=0.5\theta_i+0.5\frac{\theta_i}{8}
=0.5625\theta_i.
$$

复现这个计算时，需要注意论文和代码对旋转圈数的定义。论文 v2 的式 (17) 写作 $r_i=L_{\text{train}}/(2\pi {b'}^{2i/d})$，其中 $b'$ 是式 (16) 中经 NTK-aware 调整后的基数。作者公开的代码沿用第 4.1 节中的原始基数 $b$，而且只用旋转圈数确定过渡区的边界。至于区间内各组坐标的权重，代码采用了另一种计算方式。

<span id="43-实际代码的-ramp对维度编号做线性过渡"></span>

### 4.3 为什么代码按坐标对编号插值会得到不同的结果？

[作者实现](https://github.com/jquesnelle/yarn/blob/master/scaled_rope/LlamaYaRNScaledRotaryEmbedding.py) 和 [Transformers 4.44.2](https://github.com/huggingface/transformers/blob/v4.44.2/src/transformers/modeling_rope_utils.py#L153-L222) 都先找到两端的坐标对编号，再按编号做线性插值。

要确定过渡区的边界，先得知道旋转 32 圈和 1 圈分别对应哪个编号。将第 4.1 节的公式 $r=L_{\text{train}}b^{-2i/d}/(2\pi)$ 两边乘以 $2\pi/L_{\text{train}}$，再取对数。

$$
\ln\frac{2\pi r}{L_{\text{train}}}=-\frac{2i}{d}\ln b.
$$

整理得到：

$$
i(r)=\frac{d}{2\ln b}\ln\left(\frac{L_{\text{train}}}{2\pi r}\right).
$$

代码中的 `beta_fast` 对应高频端的阈值 $\beta$，默认值为 32。`beta_slow` 对应低频端的阈值 $\alpha$，默认值为 1。代入算例中的参数后，分别对高频端和低频端的编号向下、向上取整。

$$
\left\lfloor i(32)\right\rfloor=20,
\qquad
\left\lceil i(1)\right\rceil=46.
$$

因此，编号 0 到 20 的坐标对保留原频率，编号 46 及以后的坐标对全部使用位置插值。过渡区内，编号每增加 1，位置插值的权重 $w_i$ 就增加 $1/26$。

$$
w_i=\operatorname{clip}\left(\frac{i-20}{46-20},0,1\right),
\qquad
\theta_i^{\text{impl}}=(1-w_i)\theta_i+w_i\frac{\theta_i}{s}.
$$

$w_i$ 是 PI 的占比，$\operatorname{clip}$ 把它限制在 0 到 1 之间。

以第 32 组坐标为例，位置插值的权重为 $(32-20)/26=12/26$，原频率的权重为 $14/26$。当 $s=8$ 时，新频率与原频率的比值为 $14/26+(12/26)/8\approx0.59615$。

坐标对编号每增加 1，旋转圈数就乘以 $b^{-2/d}$。也就是说，编号等间隔增加时，圈数按固定比例递减。按这两个量分别做线性插值，自然会得到不同的权重。下表仍以第 32 组为例，先只替换计算圈数的基数，再改变插值方式。

| 第 32 组的计算方法 | 确定权重的依据 | 新频率 / 原频率 |
| --- | --- | --- |
| 按论文 v2 式 (16)–(20) 逐式代入 | 用 $b'\approx82684.62$，按 $2.2671$ 圈插值 | 0.16076 |
| 固定原始基数，仍按圈数插值 | 用 $b=10000$，按 $6.5190$ 圈插值 | 0.28078 |
| 作者代码和 Transformers 4.44.2 | 用 $b=10000$ 确定边界，按编号 32 插值 | 0.59615 |

同样是把上下文扩展到原来的 8 倍，三种算法得到的频率比值从 0.16076 到 0.59615 不等。复现已有模型时，除了核对缩放因子和两个阈值，还要确认训练代码使用了哪个基数、按什么变量插值。

![原始 RoPE 与 YaRN 在不同频段的正弦曲线对比，idx 为坐标对编号。](/images/llm-series/sourced/yarn-frequency-bands-gordic-original.png)

上图用蓝色实线表示原始 RoPE，用橙色虚线表示 YaRN。图中的参数与前面的算例不同，$d=128,b=10000,L_{\text{train}}=8192,s=20$，高、低频端的阈值分别为 64 和 1，对应的边界编号为 20 和 50。

1. 第 0、9、18 组属于**高频区**。两条曲线重合，频率比例为 1。
2. 第 27、36、45 组处在**过渡区**。橙线相对于蓝线的波长逐渐增加，新旧频率之比分别约为 0.778、0.493、0.208。
3. 第 54、63 组属于**低频区**。频率降为原来的 $1/20$，周期变为原来的 20 倍。

各子图的横轴范围不同，判断频率变化时，应在同一个子图中比较两条曲线的波长。以最后一组为例，横轴需要覆盖上百万个位置，才能显示出调整后的完整周期。

<span id="44-attention-temperature这里是降低温度"></span>

<span id="44-attention-temperature-的经验公式与实现"></span>

<span id="44-调低注意力温度具体怎么计算"></span>

### 4.4 降低注意力温度如何改变各位置的权重？

调整旋转频率后，YaRN 还会在计算注意力分数时引入温度参数 $t$。设序列长度为 $T$，旋转后的 query 矩阵 $Q'$ 和 key 矩阵 $K'$ 的形状均为 $T\times d$。矩阵 $V$ 的形状为 $T\times d_v$，其中 $d_v$ 是 value 的维数。单个注意力头的输出为

$$
\operatorname{Attention}
=\operatorname{softmax}\left(\frac{Q'K'^\top}{t\sqrt d}+M\right)V.
$$

$Q'K'^\top$ 的一行对应一个 query，每一列对应一个 key。先除以 $t\sqrt d$，再加上掩码 $M$。可见位置加 0，屏蔽位置加 $-\infty$。最后沿每一行做 softmax，用得到的权重对 $V$ 加权求和。

这里的温度控制的是一个 query 对不同位置的关注程度。温度 $t$ 越低，送入 softmax 的分数差距越大，注意力权重就越集中在高分位置。生成时的采样温度则作用于词表中各个候选 token 的分数。

YaRN 作者在 LLaMA 和 Llama 2 上做了实验，给出了下面这条[经验公式](https://arxiv.org/html/2309.00071v2#S3.SS4)。

$$
a(s)=1+0.1\ln s,
\qquad
\boxed{t=\frac{1}{a(s)^2}}.
$$

$a$ 是作者代码里的 `mscale`，$\ln$ 表示自然对数。原长度下 $s=1$，此时 $a=t=1$，分数保持原样。

当 $s=8$：

$$
a\approx1.20794,\qquad a^2\approx1.45913,\qquad t\approx0.68534.
$$

假设一个 query 只能看到两个 key，经过 $\sqrt d$ 缩放后的分数为 $(1,0)$。当温度为 1 时，softmax 得到的权重约为 $(0.7311,0.2689)$。将温度降至 $0.68534$ 后，分数变为 $(1.45913,0)$，相应的权重为 $(0.8114,0.1886)$。第一个位置的注意力权重由约 73% 上升至 81%。

实现时可以直接在 RoPE 中完成这一步缩放。将旋转使用的 `cos` 和 `sin` 同时乘以 $a$，会让旋转后的 query 和 key 各放大 $a$ 倍。两者的点积因此放大 $a^2$ 倍，恰好等价于将原来的点积除以 $t$。

$$
(aQ')(aK')^\top=a^2Q'K'^\top=\frac{Q'K'^\top}{t}.
$$

前面调频率只改变方向，这一步还改变了向量的长度。以上等式假设整个头都参与旋转。如果只旋转部分坐标，给正弦和余弦乘 $a$ 也只会放大那部分坐标对点积的贡献。

<span id="45-不要用错误的期望内积来证明温度公式"></span>

<span id="45-期望内积公式的假设与局限"></span>

<span id="45-为什么不能用平均点积直接推导温度公式"></span>

### 4.5 为什么温度公式中的系数需要通过实验确定？

一个自然的想法是，既然改变旋转频率会影响 query 和 key 的点积，能否根据点积均值的变化推导出温度公式？要计算这个均值，首先得明确 query 和 key 的统计关系。

如果旋转前的 $\mathbf q,\mathbf k$ 相互独立且均值都为零，那么无论两个位置相隔多远，旋转后的点积期望都为零。现在换一个假设，令对应坐标乘积的期望为 $\sigma^2$，不同坐标乘积的期望为 0，即

$$
\mathbb E[\mathbf q\mathbf k^\top]=\sigma^2 I_d.
$$

这里 $I_d$ 是 $d$ 维单位矩阵。用 $R_m,R_n$ 表示两个位置的旋转矩阵，按坐标对展开点积再取平均。每一对里，两个对角项各贡献一份 $\sigma^2$，交叉项平均为 0，所以

$$
\mathbb E\!\left[(R_m\mathbf q)^\top(R_n\mathbf k)\right]
=2\sigma^2\sum_{i=0}^{d/2-1}\cos((m-n)\theta_i).
$$

在上述假设下，这个式子描述了点积的期望如何随相对距离变化。实际计算注意力时，softmax 会同时比较同一行中所有 key 的分数。仅凭某个点积的期望无法确定整行的权重分布，因此也无法由此推导出温度公式中的系数 $0.1$。这个系数来自作者的实验。

<span id="5-实验对比只比较有明确口径的数据"></span>

<span id="5-yarn-论文中的-proof-pile-困惑度实验"></span>

## 5. 扩展上下文后，模型在不同长度上的困惑度如何变化？

改完位置编码，模型预测下一个 token 的能力怎么样？YaRN 论文用困惑度（PPL）衡量。把每一步真实 token 的负对数概率取平均，再取指数，就是 PPL。例如每一步都给真实 token 分配 $1/4$ 的概率，PPL 就是 4。同样的评测条件下，PPL 越低越好。

[YaRN 论文 v2 表 1](https://arxiv.org/html/2309.00071v2#S4.T1) 比较了三种把 Llama 2 从 4K 扩到 8K 的方案。作者从 Proof-pile 测试集中随机选出 10 篇至少有 128K token 的文档，按各列的评测长度截取文本，用步长为 256 的滑动窗口计算 PPL。下面摘录其中四列。

| 方法 | 训练 token 数 | 2048 上下文 PPL | 4096 上下文 PPL | 8192 上下文 PPL | 10240 上下文 PPL |
|---|---:|---:|---:|---:|---:|
| PI，$s=2$ | 1B | 3.92 | 3.51 | 3.34 | 8.07 |
| NTK，base 为 20000 | 1B | 4.20 | 3.75 | 3.59 | 6.24 |
| YaRN，$s=2$ | 400M | 3.91 | 3.50 | 3.35 | 6.04 |

在扩展后的训练窗口上限（8192 个 token）处，PI 和 YaRN 的 PPL 分别为 3.34 和 3.35，表现接近。两者在扩展训练中使用的数据量却有明显差别。YaRN 使用了 4 亿个 token，相当于 PI 的 40%。

当评测长度增加到 10240，超出扩展后的 8K 训练窗口时，表中三种方法的 PPL 都明显上升。PPL 衡量的是模型对下一个 token 的平均预测能力。要检验模型能否根据文档开头的信息回答文末的问题，还需要单独做长文检索或问答测试。关于困惑度的计算细节，可以参考[这篇介绍 Perplexity 的文章](/posts/2024-04-10-perplexity/)。

<span id="6-实现与使用边界"></span>

<span id="6-公式检查与-transformers-配置示例"></span>

<span id="6-用代码检查公式再配置-transformers"></span>

## 6. 用 Python 复现频率计算并核对 Transformers 的实现

<span id="61-可独立运行的公式检查"></span>

### 6.1 用 Python 标准库复算三种插值结果

用 Python 标准库就能复算第 4.3 节表格里的三行。`ramp="paper"` 按论文 v2 的式 (16)–(20) 逐式计算，`"cycles"` 保留原始基数按圈数插值，默认的 `"dimension"` 对应 Transformers 4.44.2。`dim` 指参与旋转的维数。

```python
import math


def yarn_parameters(dim=128, base=10000.0, scale=8.0,
                    train_length=4096, beta_slow=1.0,
                    beta_fast=32.0, ramp="dimension"):
    if not isinstance(dim, int) or dim <= 2 or dim % 2:
        raise ValueError("dim must be an even integer greater than 2")
    if not math.isfinite(base) or base <= 1:
        raise ValueError("base must be finite and greater than 1")
    if not math.isfinite(scale) or scale < 1:
        raise ValueError("scale must be finite and at least 1")
    if not math.isfinite(train_length) or train_length <= 0:
        raise ValueError("train_length must be positive and finite")
    if not (math.isfinite(beta_slow) and math.isfinite(beta_fast)
            and 0 < beta_slow < beta_fast):
        raise ValueError("require 0 < beta_slow < beta_fast")
    if ramp not in {"paper", "cycles", "dimension"}:
        raise ValueError("unknown ramp")

    def clip01(value):
        return max(0.0, min(1.0, value))

    def boundary(rotations):
        return dim * math.log(train_length / (2 * math.pi * rotations)) / (
            2 * math.log(base)
        )

    # Match the boundary convention of Transformers 4.44.2.
    lower = max(0, math.floor(boundary(beta_fast)))
    upper = min(dim - 1, math.ceil(boundary(beta_slow)))
    width = upper - lower if upper != lower else 0.001

    # Eq. (17) uses b' for the cycle count; Eq. (20) mixes the original frequencies.
    cycle_base = base * scale ** (dim / (dim - 2)) if ramp == "paper" else base
    frequencies = []
    for i in range(dim // 2):
        theta = base ** (-2 * i / dim)
        if ramp in {"paper", "cycles"}:
            rotations = train_length * cycle_base ** (-2 * i / dim) / (2 * math.pi)
            keep = clip01((rotations - beta_slow) / (beta_fast - beta_slow))
        else:
            keep = 1 - clip01((i - lower) / width)
        frequencies.append(theta * (keep + (1 - keep) / scale))

    amplitude = 1 + 0.1 * math.log(scale)
    return frequencies, amplitude


frequencies, amplitude = yarn_parameters()
assert len(frequencies) == 64
assert math.isclose(frequencies[0], 1.0)
assert math.isclose(frequencies[-1], 10000 ** (-126 / 128) / 8)
assert math.isclose(1 / amplitude**2, 0.6853403266295983)

for ramp, expected in [("paper", 0.16076), ("cycles", 0.28078), ("dimension", 0.59615)]:
    freq, _ = yarn_parameters(ramp=ramp)
    assert math.isclose(freq[32] / 0.01, expected, abs_tol=5e-6)
```

第 32 组的原始频率是 $10000^{-64/128}=0.01$，所以最后一行把新频率除以 0.01，得到的就是表里的比例。

<span id="62-固定版本的-hugging-face-示例"></span>

### 6.2 验证 Transformers 4.44.2 中的 YaRN 配置

再用 **Transformers 4.44.2** 里的 `LlamaRotaryEmbedding` 对照一次。只创建这个层就够了，无需下载模型权重。选取开头两个位置和 32K 窗口的最后一个位置，检查输出形状、频率和幅度。

```python
# Requires torch and transformers==4.44.2.
import torch
import transformers
from transformers import LlamaConfig
from transformers.models.llama.modeling_llama import LlamaRotaryEmbedding

assert transformers.__version__ == "4.44.2"

config = LlamaConfig(
    hidden_size=4096,
    num_attention_heads=32,  # head dimension = 128
    max_position_embeddings=4096,
    rope_theta=10000.0,
    rope_scaling={
        "rope_type": "yarn",
        "factor": 8.0,
        "beta_fast": 32.0,
        "beta_slow": 1.0,
    },
)
rotary = LlamaRotaryEmbedding(config=config, device="cpu")
x = torch.zeros(1, 3, 128)
position_ids = torch.tensor([[0, 1, 32767]], dtype=torch.long)
cos, sin = rotary(x, position_ids)
assert cos.shape == sin.shape == (1, 3, 128)
assert abs(rotary.inv_freq[32].item() / 0.01 - 0.59615) < 5e-6
assert abs(cos[0, 0, 0].item() - 1.20794) < 5e-6
```

这里将 `max_position_embeddings` 设为 4096，即模型原来的训练窗口长度。[Transformers 4.44.2 的 YaRN 实现](https://github.com/huggingface/transformers/blob/v4.44.2/src/transformers/modeling_rope_utils.py#L177-L222) 直接用这个参数计算过渡区边界，并未读取 `original_max_position_embeddings`。如果填入目标长度 32768，程序就会按 32K 的预训练窗口计算旋转圈数，过渡区的边界也会随之改变。

最后一个断言专门检查幅度。位置 0 的旋转角为 0，余弦本来是 1，而 [Llama 的实现](https://github.com/huggingface/transformers/blob/v4.44.2/src/transformers/models/llama/modeling_llama.py#L185-L207) 还会给正弦和余弦乘上 `attention_factor`，因此这里读到的就是 $a\approx1.20794$。

<span id="7-总结"></span>

<span id="7-pintk-aware-与-yarn-的比较"></span>

<span id="7-小结三种方法分别改了哪些频率"></span>

## 7. 如何选择和验证上下文扩展方案

| 方法 | 频率调整方式 | 对模型和实现的影响 |
|---|---|---|
| PI | 所有频率都降至原来的 $1/s$ | 所有位置都映射到原有区间内，相邻位置的角度差也随之缩小 |
| 静态 NTK-aware | 调整基数，保持最高频率不变，将最低频率降至原来的 $1/s$ | 短文本也使用新频率，长文本的部分频段仍需外推 |
| Dynamic NTK | 根据当前序列长度调整基数 | 短文本可沿用原频率，生成时需处理缓存中的 key 与新频率不一致的问题 |
| YaRN | 保留高频，对低频使用 PI，在中间频段插值，同时调整注意力温度 | 复现模型时需要核对过渡区的计算方式和温度参数 |

实际部署时，可以先核对模型的预训练窗口、RoPE 基数和缩放配置，确认所用的模型权重是否已经做过上下文扩展。然后根据目标长度估算 KV Cache 的显存占用，检查推理服务允许的最大输入长度。最后，用同一篇文档和同一个问题做对照，只改变关键信息的位置，分别放在开头、中间和结尾。这样才能看出模型在多远的距离上还能准确找到答案。

### 参考资料

1. Chen et al. [Extending Context Window of Large Language Models via Positional Interpolation](https://arxiv.org/abs/2306.15595)，2023
2. Peng et al. [YaRN: Efficient Context Window Extension of Large Language Models，v2](https://arxiv.org/html/2309.00071v2)，2023；本文对应 §3、附录 A.1/A.2 与表 1
3. [YaRN 作者代码](https://github.com/jquesnelle/yarn/blob/master/scaled_rope/LlamaYaRNScaledRotaryEmbedding.py)，用于核对维度 ramp 与 `mscale`；分支可能更新，固定版本对照见下一项
4. [Transformers v4.44.2：modeling_rope_utils.py](https://github.com/huggingface/transformers/blob/v4.44.2/src/transformers/modeling_rope_utils.py)，用于核对 `linear`、`dynamic`、`yarn` 的区别
5. [Transformers v4.44.2：Llama 实现](https://github.com/huggingface/transformers/blob/v4.44.2/src/transformers/models/llama/modeling_llama.py)，用于核对 `cos`、`sin` 的幅度缩放
6. Su et al. [RoFormer: Enhanced Transformer with Rotary Position Embedding](https://arxiv.org/abs/2104.09864)，RoPE 原论文

<details class="image-credits" data-pagefind-ignore>
<summary>配图来源与许可</summary>

1. ArronAI，[《详解基于调整 RoPE 旋转角度的大模型长度外推方法》](https://developer.volcengine.com/articles/7387288003229515826)“周期性”部分，[原图](/images/llm-series/sourced/yarn-rope-frequency-arron-original.png)。
2. Chen 等，PI 论文 Figure 1（[论文](https://arxiv.org/html/2306.15595v2#S1.F1)、[原图](https://arxiv.org/html/2306.15595v2/sin.png)），CC BY 4.0，原图未改动。
3. ArronAI，[同文“NTK-Aware Interpolation”部分](https://developer.volcengine.com/articles/7387288003229515826)，[原图](/images/llm-series/sourced/yarn-ntk-scaling-arron-original.png)。
4. Aleksa Gordić，[Inside the Transformer: The Life of a Token，Figure 10](https://www.aleksagordic.com/blog/transformer)（[原图](https://www.aleksagordic.com/blog/transformer/yarn3.png)、[查看原尺寸图](/images/llm-series/sourced/yarn-frequency-bands-gordic-original.png)）。

</details>
