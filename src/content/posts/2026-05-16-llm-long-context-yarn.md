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

假设一份项目报告在开头写着「项目代号为青松」，后面附了几十页会议记录。读到最后，模型还能答对「项目代号是什么」吗？

把这份报告分词后，假设总长度为 32768 个 token。模型预训练时每条样本最长只有 4096 个 token。要让它在文末找到开头的那句话，就得处理远超训练范围的位置关系。

在上一篇介绍 [RoPE 旋转位置编码](/posts/2026-05-16-llm-rope-rotary-position-embedding/) 的文章里，我们看到 query 和 key 的点积取决于两者的相对旋转角。这个角度由两个量决定。

$$
\text{相对旋转角}=\text{相隔的位置数}\times\text{角频率}.
$$

假如距离变为原来的 8 倍，把频率降至原来的 $1/8$，相对旋转角就能保持不变。但对于相邻两个 token，这也会让它们之间的角度差缩小到原来的 $1/8$。

**扩展上下文时，难点在于既要表示更远的距离，又要保留区分相邻位置的能力。** 位置插值、NTK-aware 和 YaRN 对这个问题给出了三种不同的处理方法。下面用同一个 4K 扩展到 32K 的例子比较它们。

推导中使用的符号如下。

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

4K 和 32K 分别表示 4096 和 32768 个 token，因此本文主算例的缩放因子为 $s=8$。后文把角频率简称为频率。

<span id="1-先定位问题能计算长位置不等于能理解长文本"></span>

<span id="1-超出训练长度后的位置表示问题"></span>

<span id="1-为什么能算出更大的位置编号还不够"></span>

## 1. 为什么直接增加位置编号会影响模型表现？

根据 RoPE 的定义，位置 $m$ 上第 $i$ 对坐标的旋转角为

$$
\phi_{m,i}=m\theta_i.
$$

举个最简单的例子。让 4 个维度参与旋转，分成两对坐标，取基数 $b=10000$。从位置 0 到位置 10，两对坐标的旋转角分别是多少？

| 坐标对 | 每个位置的旋转角 | 跨越 10 个位置的旋转角 |
| --- | ---: | ---: |
| 第 0 组 | 1 弧度 | 10 弧度，超过一圈 |
| 第 1 组 | 0.01 弧度 | 0.1 弧度，约为一圈的 1.6% |

![第 0 组坐标的旋转频率高于第 8 组，在相同的位置区间内，蓝线经历的周期更多。](/images/llm-series/sourced/yarn-rope-frequency-arron-original.png)

上图展示了维数更多的情形。横轴是位置编号 $m$，纵轴是 $\sin(m\theta_i)$。从位置 0 到位置 20，蓝线已经经历了几个周期，绿线却只变化了一小段。相邻两个波峰之间相隔的位置数，就是这组坐标的波长。

这种差异决定了延长序列后，各组坐标会遇到什么情况。高频坐标对在 4K 的训练窗口里已经转过很多圈，扩展到 32K 后会重复这些周期。低频坐标对可能只转过不到一圈的十分之一，继续旋转很快就会进入训练时未见过的角度范围。

所以，RoPE 虽然能直接算出位置 32767 的旋转角，模型却未必学过如何利用这组角度去判断远处哪些信息与当前问题有关。位置插值的思路是把整段序列映射回训练时的位置区间。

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

同样的方法用在 4K 到 32K 的扩展中，缩放因子就变成了 $s=8$。以两个相邻的 token 为例：

| 原始编号 | 计算旋转角时使用的位置 |
| ---: | ---: |
| 16000 | $16000/8=2000$ |
| 16001 | $16001/8=2000.125$ |

这两个 token 在文本中仍然相邻。变化的是 RoPE 计算旋转角时使用的间隔，它从 1 缩小到了 0.125。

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

把弧度换成角度，原来相邻两个位置的旋转角相差约 $57.30^\circ$，插值后只差 $7.16^\circ$。如果相邻两个 token 的 key 原本就很相似，旋转后它们在这组坐标上的方向也会更接近。模型就更难利用这组坐标判断两者的位置关系。

[PI 原论文](https://arxiv.org/abs/2306.15595)通过微调让模型适应新的位置间隔。另一种思路是保留对短距离敏感的高频，更多地调整负责表示长距离的低频。接下来看看 NTK-aware 怎样做到这一点。

<span id="3-方案二ntk-aware-scaling"></span>

<span id="3-ntk-aware-scaling按频率调整缩放比例"></span>

## 3. NTK-aware 如何在扩展上下文时保留高频信息？

<span id="31-先明确想保留什么"></span>

<span id="31-最高频与最低频的缩放目标"></span>

<span id="31-让最高频不变最低频缩小-s-倍"></span>

### 3.1 如何确定最高频率和最低频率的缩放比例

先用第 1 节的两对坐标做对照。仍然将窗口从 4K 扩展到 32K，即 $s=8$。

| 方法 | 最高频率 | 最低频率 |
| --- | ---: | ---: |
| 原始 RoPE | 1 | 0.01 |
| 位置插值 | 0.125 | 0.00125 |
| NTK-aware | 1 | 0.00125 |

两种方法都把最低频率降到了原来的 $1/8$，使低频坐标对在 32K 内旋转的圈数与原来在 4K 内相同。区别在最高频率。使用 NTK-aware 后，第 0 组每个位置仍旋转 1 弧度，相邻位置在这一组的角度差仍然是 $57.30^\circ$。

怎样让两端的频率按不同的比例变化？NTK-aware 保留位置编号 $m$，只把 RoPE 的基数从 $b$ 改成 $b'$。

$$
\theta_i'=(b')^{-2i/d}.
$$

NTK 是神经切线核（Neural Tangent Kernel）的缩写。下面直接从这两个端点的频率要求推导 $b'$。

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

对两边取自然对数，得到

$$
-\frac{d-2}{d}\ln\frac{b'}b=-\ln s.
$$

将两边同乘 $-d/(d-2)$，再取指数，就得到新的基数：

$$
\boxed{b'=b\,s^{d/(d-2)}}.
$$

以刚才的四维算例为例，$b'=10000\times8^2=640000$。最低频率为 $1/\sqrt{640000}=0.00125$，与表中的结果一致。这里需要 $d>2$，因为至少要有两对坐标，才能分别调整最高和最低频率。

将新基数代入频率公式，并展开乘积的幂，得到

$$
(b\,s^{d/(d-2)})^{-2i/d}
=b^{-2i/d}s^{-2i/(d-2)}.
$$

因此，第 $i$ 组坐标的新频率可以写成

$$
\boxed{\theta_i'=\theta_i\,s^{-2i/(d-2)}}.
$$

代入 $i=0$ 和 $i=d/2-1$，新旧频率之比分别是 1 和 $1/s$，符合 [YaRN 论文附录 A.1](https://arxiv.org/html/2309.00071v2) 给出的两个端点条件。

实际模型里，一个注意力头往往包含许多对坐标。取 $d=128,b=10000,s=8$，可以算出 $b'\approx82684.62$。将四组坐标代入上式，比较两种方法保留了多少原始频率。

| 坐标对编号 | PI 新旧频率之比 | NTK-aware 新旧频率之比 |
| ---: | ---: | ---: |
| 0 | 0.125 | 1 |
| 16 | 0.125 | 0.590 |
| 32 | 0.125 | 0.348 |
| 63 | 0.125 | 0.125 |

位置插值对所有频率都采用同样的缩放比例。NTK-aware 中，坐标对的编号越大，原始频率越低，调整的幅度也就越大。

![增大 RoPE 基数后，坐标对的编号越大，新旋转角与原旋转角的比值越小。](/images/llm-series/sourced/yarn-ntk-scaling-arron-original.png)

上图用另一组参数展示了同一规律。作者将基数扩大到原来的 100 倍，横轴是坐标对编号，纵轴是同一非零位置上新旧旋转角之比。因为位置编号没变，这个比值也就是表中比较的频率比。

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
\begin{aligned}
\ell_* &= \max(\ell,L_{\text{train}}),\\
b'(\ell)&=b\left(f\frac{\ell_*}{L_{\text{train}}}-(f-1)\right)^{d/(d-2)}.
\end{aligned}
$$

这里的 $f$ 对应配置项 `factor`。在原训练长度以内，两种算法都保持基数不变。一旦超过原来的长度，结果就可能相差很大。比如预训练窗口是 4096，当前长度是 8192，配置中 $f=8$。

- 按论文的通用公式，缩放因子为 $8192/4096=2$。
- 按 [Transformers 4.44.2 的实现](https://github.com/huggingface/transformers/blob/v4.44.2/src/transformers/modeling_rope_utils.py#L105-L151)，代入基数公式的缩放因子为 $8\times2-(8-1)=9$。

#### 频率变化后，还能直接使用缓存中的 key 吗？

假设缓存里存放的是位置 $n$ 上已经旋转过的 key，模型正在为位置 $m$ 计算新的 query。对同一组坐标，比较下面两个角度差。

- 频率相同时，相对旋转角为 $(n-m)\theta$，只与相对距离有关。
- 频率发生变化时，相对旋转角为 $n\theta_{\text{old}}-m\theta_{\text{new}}$。这时即使 $n-m$ 相同，改变两个位置的绝对编号也会改变角度差。

如果提前知道需要多长的窗口，可以在生成前选定一套频率，后续始终沿用它。需要动态改变频率时，也可以缓存旋转前的 key，在计算注意力时按当前频率重新旋转。

后一种做法能让本层的 query 和 key 使用同一套频率。深层的 key 和 value 还依赖前面各层按旧频率算出的隐藏状态，若要得到整段都按新频率计算的结果，需要重新执行前向传播。

<span id="4-方案三yarn"></span>

<span id="4-yarn分段频率缩放与注意力温度"></span>

<span id="4-yarn高低频分别处理再调整注意力温度"></span>

## 4. YaRN 如何划分频段并调整注意力温度？

在上一节的算例里，NTK-aware 让第 0 组保留原频率，第 16 组却只保留了约 59%。如果第 16 组在训练窗口内也已经旋转了几十圈，还有必要这么大幅度地降低它的频率吗？

YaRN 用旋转圈数来回答这个问题。旋转圈数足够多的坐标对保留原频率，圈数很少的才使用位置插值。

<span id="41-先看训练区间里能转几圈"></span>

<span id="41-训练长度内的旋转圈数"></span>

<span id="41-先看每组坐标在训练长度内转了几圈"></span>

### 4.1 如何根据旋转圈数划分频段

先用原始 RoPE 的基数 $b$ 计算每组坐标的波长 $\lambda_i$。训练窗口的长度除以波长，就是这段距离对应的旋转圈数 $r_i$。

$$
\begin{aligned}
\lambda_i&=\frac{2\pi}{\theta_i},\\
r_i&=\frac{L_{\text{train}}}{\lambda_i}
=\frac{L_{\text{train}}\theta_i}{2\pi}.
\end{aligned}
$$

以 $d=128,b=10000,L_{\text{train}}=4096$ 为例，下面列出了其中四组坐标的计算结果。

| 坐标对编号 $i$ | 波长 $\lambda_i$（token 数） | 旋转圈数 $r_i$ |
|---|---:|---:|
| 0 | 6.28 | 651.90 |
| 16 | 62.83 | 65.19 |
| 32 | 628.32 | 6.52 |
| 63 | 54410.14 | 0.0753 |

第 16 组已经转了 65 圈，原有的角度范围足够覆盖后续位置，YaRN 会保留这组的频率。第 63 组只转了 0.0753 圈，继续外推很快就会遇到训练时没见过的角度，因此需要做位置插值。介于两者之间的第 32 组该怎么处理？

<span id="42-论文的-ramp对圈数做线性过渡"></span>

### 4.2 论文如何根据旋转圈数计算插值权重？

[YaRN 论文 `3.2](https://arxiv.org/html/2309.00071v2#S3.SS2) 用两个阈值 $\alpha$ 和 $\beta$ 划分频段。以论文给 LLaMA 系列建议的 $\alpha=1,\beta=32$ 为例：

| 训练窗口内的旋转圈数 | 处理方式 |
| --- | --- |
| 不超过 1 圈 | 使用位置插值，频率降至原来的 $1/s$ |
| 介于 1 圈与 32 圈之间 | 旋转圈数越多，新频率越接近原频率 |
| 至少 32 圈 | 保留原频率 |

用 $\gamma$ 表示原频率所占的权重，$1-\gamma$ 就是位置插值后的频率所占的权重。按论文式 (18)，$\gamma$ 在过渡区内随旋转圈数 $r$ 从 0 线性增加到 1，这段线性变化称为 ramp。

$$
\gamma(r)=
\begin{cases}
0, & r\leq\alpha,\\
\dfrac{r-\alpha}{\beta-\alpha}, & \alpha<r<\beta,\\
1, & r\geq\beta.
\end{cases}
$$

将两个频率按对应权重相加，得到

$$
\theta_i^{\text{YaRN}}
=\gamma(r_i)\theta_i+
\bigl(1-\gamma(r_i)\bigr)\frac{\theta_i}{s}.
$$

回到第 32 组。沿用上表按原始基数 $b=10000$ 算出的 $6.5190$ 圈，原频率的权重约为

$$
\gamma=\frac{6.5190-1}{32-1}\approx0.17803.
$$

当 $s=8$ 时，调整后的频率与原频率之比为

$$
\frac{\theta_{32}^{\text{YaRN}}}{\theta_{32}}
=\gamma+\frac{1-\gamma}{8}\approx0.28078.
$$

如果你照着论文或代码复算，可能会得到另外两个结果。原因有两个，一是计算圈数时用的基数不同，二是确定权重时用的横坐标不同。

论文 v2 的式 (17) 用的是式 (16) 中经 NTK-aware 调整后的基数 $b'$。换成 $b'\approx82684.62$ 后，第 32 组的旋转圈数变为 $2.2671$，代入同样的权重公式，频率比就降到了 $0.16076$。作者公开的代码沿用原始基数，却只用圈数来划分频段。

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

取高频端阈值 `beta_fast=32`，低频端阈值 `beta_slow=1`。把这两个圈数代入 $i(r)$，分别向下和向上取整，就得到了过渡区的两个边界。

$$
\left\lfloor i(32)\right\rfloor=20,
\qquad
\left\lceil i(1)\right\rceil=46.
$$

因此，编号 0 到 20 的坐标对保留原频率，编号 46 及以后全部使用位置插值。中间相隔 $46-20=26$ 步，编号每增加 1，位置插值的权重就增加 $1/26$。

注意这里的权重 $w_i$ 表示 **PI 频率所占的比例**，与上一节的 $\gamma$ 含义相反。函数 $\operatorname{clip}$ 将权重限制在 0 到 1 之间。

$$
\begin{aligned}
w_i&=\operatorname{clip}\left(\frac{i-20}{46-20},0,1\right),\\
\theta_i^{\text{impl}}&=(1-w_i)\theta_i+w_i\frac{\theta_i}{s}.
\end{aligned}
$$

第 32 组离高频端边界有 $32-20=12$ 步，因此 PI 权重为 $12/26$。当 $s=8$ 时，

$$
\frac{\theta_{32}^{\text{impl}}}{\theta_{32}}
=\frac{14}{26}+\frac{12}{26}\times\frac18
\approx0.59615.
$$

为什么按圈数和按编号插值会差这么多？编号每增加 1，圈数就乘以 $b^{-2/d}$，按固定比例递减。编号接近过渡区中点时，圈数已经从 32 降到约 6.52，离圈数的中点 16.5 还有很远。

现在把第 32 组的三次计算放在一起，每相邻两行只改变一个条件。

| 第 32 组的计算方法 | 确定权重的依据 | 新频率 / 原频率 |
| --- | --- | --- |
| 按论文 v2 式 (16)–(20) 逐式代入 | 用 $b'\approx82684.62$，按 $2.2671$ 圈插值 | 0.16076 |
| 固定原始基数，仍按圈数插值 | 用 $b=10000$，按 $6.5190$ 圈插值 | 0.28078 |
| 作者代码和 Transformers 4.44.2 | 用 $b=10000$ 确定边界，按编号 32 插值 | 0.59615 |

复现已有模型时，即使缩放因子和两个阈值都填对了，仍要核对训练时使用的基数和插值方式。第 6 节的代码可以复算上面三个结果。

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

频率决定不同位置之间的相对旋转角。YaRN 还通过温度 $t$ 调整一个 query 对各个位置的关注程度。**温度越低，注意力越集中在分数较高的位置。** 这里调整的是注意力分数，生成时的采样温度则作用于候选 token 的分数。

假设一个 query 只能看到两个 key，点积除以 $\sqrt d$ 后得到的分数为 $(1,0)$。先把这两个分数除以温度，再做 softmax。

| 温度 $t$ | 送入 softmax 的分数 | 两个位置的注意力权重 |
| ---: | --- | --- |
| 1 | $(1,0)$ | $(0.7311,0.2689)$ |
| 0.68534 | $(1.45913,0)$ | $(0.8114,0.1886)$ |

第一个位置的权重从约 73% 增加到了 81%。将同样的操作应用于每个 query，就得到单个注意力头的计算公式。

$$
\operatorname{Attention}
=\operatorname{softmax}\left(\frac{Q'K'^\top}{t\sqrt d}+M\right)V.
$$

矩阵 $Q'$ 和 $K'$ 分别是旋转后的 query 和 key，每行对应一个 token。$Q'K'^\top$ 的第 $m$ 行第 $n$ 列表示位置 $m$ 的 query 与位置 $n$ 的 key 的点积。掩码 $M$ 在可见位置取 0，在屏蔽位置取 $-\infty$，因此被屏蔽的位置在 softmax 后权重为 0。

#### 表里的温度 0.68534 是怎么算出来的？

YaRN 作者根据 LLaMA 和 Llama 2 上的实验，给出了缩放因子 $s$ 和温度 $t$ 之间的[经验公式](https://arxiv.org/html/2309.00071v2#S3.SS4)。

$$
a(s)=1+0.1\ln s,
\qquad
\boxed{t=\frac{1}{a(s)^2}}.
$$

$a$ 对应代码中的 `mscale`。原训练长度下 $s=1$，所以 $a=t=1$。从 4K 扩展到 32K 时，$s=8$，代入得到

$$
\begin{aligned}
a&=1+0.1\ln8\approx1.20794,\\
t&=\frac{1}{a^2}\approx0.68534.
\end{aligned}
$$

实现时，将旋转使用的 `cos` 和 `sin` 同时乘以 $a$，旋转后的 query 和 key 就各放大 $a$ 倍。两者的点积放大 $a^2\approx1.45913$ 倍，恰好等价于把分数除以 $t$。

$$
(aQ')(aK')^\top=a^2Q'K'^\top=\frac{Q'K'^\top}{t}.
$$

这个等式假设整个注意力头都参与旋转。如果只旋转部分坐标，缩放正弦和余弦只会放大这部分坐标对点积的贡献。此时计算频率应使用实际旋转的维数，缩放点积仍使用 query 和 key 的完整维数。

<span id="45-不要用错误的期望内积来证明温度公式"></span>

<span id="45-期望内积公式的假设与局限"></span>

<span id="45-为什么不能用平均点积直接推导温度公式"></span>

### 4.5 为什么温度公式中的系数需要通过实验确定？

一个自然的想法是，既然改变旋转频率会影响 query 和 key 的点积，能否根据点积均值的变化推导出温度公式？要计算这个均值，首先得明确 query 和 key 的统计关系。

如果旋转前的 $\mathbf q,\mathbf k$ 相互独立且均值都为零，那么无论两个位置相隔多远，旋转后的点积期望都为零。现在换一个假设，令对应坐标乘积的期望为 $\sigma^2$，不同坐标乘积的期望为 0，即

$$
\mathbb E[\mathbf q\mathbf k^\top]=\sigma^2 I_d.
$$

这里 $I_d$ 是 $d$ 维单位矩阵。用 $R_m$ 和 $R_n$ 表示两个位置的旋转矩阵，记旋转后的点积为 $S_{mn}=(R_m\mathbf q)^\top(R_n\mathbf k)$。逐对展开点积时，两个同编号坐标的乘积各有 $\sigma^2$ 的期望，交叉项的期望为 0。于是

$$
\mathbb E[S_{mn}]
=2\sigma^2\sum_{i=0}^{d/2-1}\cos((m-n)\theta_i).
$$

在上述假设下，这个式子描述了点积的期望如何随相对距离变化。实际计算注意力时，softmax 会同时比较同一行中所有 key 的分数。仅凭某个点积的期望无法确定整行的权重分布，因此也无法由此推导出温度公式中的系数 $0.1$。这个系数来自作者的实验。

<span id="5-实验对比只比较有明确口径的数据"></span>

<span id="5-yarn-论文中的-proof-pile-困惑度实验"></span>

## 5. 扩展上下文后，模型在不同长度上的困惑度如何变化？

[YaRN 论文 v2 表 1](https://arxiv.org/html/2309.00071v2#S4.T1) 比较了三种将 Llama 2 的上下文从 4K 扩展到 8K 的方案。作者用[困惑度（PPL）](/posts/2024-04-10-perplexity/)衡量模型预测下一个 token 的能力。在相同的评测条件下，PPL 越低，模型为真实 token 分配的概率通常就越高。

下面摘录四个评测长度的结果。评测使用 Proof-pile 测试集中随机选取的 10 篇长文，每篇至少包含 128K 个 token。作者按指定长度截取文本，再用步长为 256 的滑动窗口计算 PPL。

| 评测长度 | PI | NTK | YaRN |
| ---: | ---: | ---: | ---: |
| 2048 | 3.92 | 4.20 | 3.91 |
| 4096 | 3.51 | 3.75 | 3.50 |
| 8192 | 3.34 | 3.59 | 3.35 |
| 10240 | 8.07 | 6.24 | 6.04 |

PI 与 YaRN 均使用 $s=2$，NTK 将基数设为 20000。PI 和 NTK 各用 10 亿个 token 做扩展训练，YaRN 使用了 4 亿个。

在扩展训练的窗口上限 8192 处，PI 和 YaRN 的 PPL 只差 0.01，YaRN 使用的训练数据量是 PI 的 40%。当评测长度增加到 10240，三种方法的 PPL 都明显上升，其中 PI 从 3.34 升至 8.07。

回到开头那份报告。即使模型能准确预测大部分常见词，也可能答错项目代号。要检验模型能否找到文档里的特定信息，还需要单独做长文检索或问答测试。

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

这里有两项配置值得对照前面的推导检查。

- **训练窗口长度**。示例中的 `max_position_embeddings` 填 4096。[Transformers 4.44.2 的 YaRN 实现](https://github.com/huggingface/transformers/blob/v4.44.2/src/transformers/modeling_rope_utils.py#L177-L222)直接用它计算过渡区边界，并未读取 `original_max_position_embeddings`。如果填入 32768，程序就会把扩展后的长度当作预训练窗口，导致第 4.3 节算出的两个边界发生变化。
- **旋转后的向量幅度**。第 0 个位置的旋转角为 0，余弦值应为 1。[Llama 的实现](https://github.com/huggingface/transformers/blob/v4.44.2/src/transformers/models/llama/modeling_llama.py#L185-L207)还会乘以 `attention_factor`，因此最后一个断言读到的余弦值恰好等于第 4.4 节计算的 $a\approx1.20794$。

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

实际部署时，先核对模型的预训练窗口、RoPE 基数和已有的缩放配置，再估算目标长度下 KV Cache 的显存占用，确认推理服务能接收整段输入。

最后可以用开头的报告做个实验。准备三份长度相同的报告，把「项目代号为青松」分别放在开头、中间和结尾，其他内容和提问保持一致。如果模型只在代号靠近文末时答对，就说明还需要检查它利用远处信息的能力。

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
