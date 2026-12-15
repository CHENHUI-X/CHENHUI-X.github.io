---
title: 怎样扩展大模型上下文：PI、NTK-aware 和 YaRN
published: 2026-05-16
description: 介绍超出训练长度后 RoPE 面临的问题，推导 PI、NTK-aware 和 YaRN 的频率缩放公式，并比较论文定义、代码实现与实验结果。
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

## 0. 从 4K 扩到 32K，要改 RoPE 的什么

一个模型训练时每次最多读 4096 个 token。现在给它一份 32768 个 token 的文档，要求它读到末尾时，还能用上开头的一条信息。最后一个 token 和第一个 token 相隔 32767 步，训练时最远只见过 4095 步。模型该怎样表示这段距离？

在上一篇 [RoPE：旋转位置编码](/posts/2026-05-16-llm-rope-rotary-position-embedding/) 里，我们把 query 和 key 的坐标两两配对。位置每增加一步，每对坐标都按自己的频率转过一个角度。算点积时，两个位置相差多少步，决定了这对坐标相对转过多少角度。

要把上下文从 4K 扩到 32K，可以让这些坐标转得慢一些。问题是，哪些该慢下来，又该慢多少？

Position Interpolation（PI）让所有坐标对都按同一比例减速。NTK-aware 让转得快的少减，转得慢的多减。YaRN 则保留一整段高频，只调整中低频，另外还会改变注意力分数的尺度。

下面用同一组记号比较这三种做法。

| 符号 | 含义 |
|---|---|
| $m,n$ | 从 0 开始的 token 位置 |
| $d$ | 参与 RoPE 的维数；本文假设整个 attention head 都参与，$d$ 是正偶数 |
| $i$ | 二维旋转对的编号，$i=0,\ldots,d/2-1$ |
| $b$ | RoPE 的 base，数值例子取 $10000$，其他模型未必相同 |
| $\theta_i=b^{-2i/d}$ | 第 $i$ 对的角频率，即每前进一个 token 增加的旋转角度 |
| $\lambda_i=2\pi/\theta_i$ | 波长，即旋转一圈对应的 token 距离 |
| $L_{\text{train}},L_{\text{target}}$ | 原训练上下文长度、希望扩展到的长度 |
| $s=L_{\text{target}}/L_{\text{train}}$ | 扩展比例，本文只讨论有限的 $s\geq1$ |

这里的 4K、32K 分别指 4096、32768 个 token，所以 $s=8$。推导 NTK-aware 时还需要 $d>2$。如果模型只旋转一个头里的部分坐标，计算频率时用参与旋转的维数，缩放注意力分数时仍用整个头的维数。

<span id="1-先定位问题能计算长位置不等于能理解长文本"></span>

<span id="1-超出训练长度后的位置表示问题"></span>

## 1. 为什么能算出更大的位置编号，还不够

原始 RoPE 在位置 $m$ 使用角度：

$$
\phi_{m,i}=m\theta_i.
$$

比如 $d=4,b=10000$，一个头里有两对坐标，频率分别是 $1$ 和 $0.01$。到了位置 $m=10$，第一对已经转了 10 弧度，超过一整圈（$2\pi$ 弧度），第二对才转了 0.1 弧度。

![RoPE 不同旋转对的正弦曲线：第 0 组最快，第 8 组较慢](/images/llm-series/sourced/yarn-rope-frequency-arron-original.png)

看图中横轴 0 到 20 的这一段。蓝线（第 0 组）已经来回起伏了几次，绿线（第 8 组）变化得慢得多。纵轴画的是 $\sin(m\theta_i)$，相邻两个波峰之间的横向距离就是波长。

现在把位置从 4K 一直排到 32K。高频组已经在训练区间里转了许多圈，低频组可能连一圈的十分之一都没转完。继续往后走，低频组会转到训练时没见过的角度，多组频率组合起来也会呈现出新的变化。

模型是在原来的角度组合上学会利用距离的。要让它适应更长的文本，最直接的办法是把这些新位置挤回原来的范围。

<span id="2-方案一position-interpolationpi"></span>

## 2. Position Interpolation（PI）：统一缩放位置

<span id="21-把位置压回原范围"></span>

<span id="21-位置插值公式与缩放示例"></span>

### 2.1 把位置除以扩展倍数

PI 将位置换成 $m'=m/s$，于是：

$$
\phi_{m,i}^{\text{PI}}=\frac{m}{s}\theta_i
=m\theta_i^{\text{PI}},
\qquad
\theta_i^{\text{PI}}=\frac{\theta_i}{s}.
$$

所以把位置除以 $s$，和把所有频率除以 $s$，算出来的角度完全一样。

从 4K 扩到 32K 时，$s=8$。位置 16000 用原来位置 2000 的角度，位置 16001 则用 2000.125 的角度。两个 token 仍然各占一个位置，只在计算旋转角时用到小数。

这样，新的位置坐标都落在 $[0,L_{\text{train}})$ 内。模型还要学会在挤得更密的坐标上分辨词序。[PI 原论文](https://arxiv.org/abs/2306.15595) 在调整位置后又做了微调。

![PI 原论文示意图：外推把位置伸到训练区间外，插值把更多位置放回原区间](/images/llm-series/sourced/yarn-pi-chen-original.png)

图里从 2048 扩到 4096，$s=2$。上排直接往后编号，红点走出了原来的区间。下排每次只前进半格，原来放一个点的地方现在能放两个。按从 0 开始的编号算，最后一个位置是 4095，做插值后对应 $4095/2=2047.5$。

<span id="22-代价局部角度差也变小"></span>

<span id="22-位置插值对短距离角度差的影响"></span>

### 2.2 代价是相邻位置的角度差也变小了

相邻位置的角度差从 $\theta_i$ 降到 $\theta_i/s$。例如最高频对 $i=0$：

$$
\theta_0=1,
\qquad
\theta_0^{\text{PI}}=\frac18=0.125.
$$

这相当于把相邻位置的角度差从约 $57.30^\circ$ 缩到 $7.16^\circ$。假设相邻两个 token 的内容向量很像，原先可以靠这组转得最快的坐标拉开差别。现在它们只转开了一点，模型就更难靠这组坐标分辨前后了。

能不能让转得最快的那一组维持原速，只把转得慢的几组再放慢一些？

<span id="3-方案二ntk-aware-scaling"></span>

## 3. NTK-aware Scaling：按频率调整缩放比例

<span id="31-先明确想保留什么"></span>

<span id="31-最高频与最低频的缩放目标"></span>

### 3.1 让最高频不变，最低频缩小 s 倍

NTK-aware 选了两个端点。旋转最快的一组保持原速，最慢的一组像 PI 那样把频率除以 $s$。

位置 $m$ 保持不变，只把频率公式里的基数从 $b$ 改为 $b'$。

$$
\theta_i'=b'^{-2i/d}.
$$

NTK 这个名字来自神经切线核（Neural Tangent Kernel）。算出新的基数只需要解一个方程。

<span id="32-正确推导新-base"></span>

<span id="32-频率基数的推导"></span>

### 3.2 推导新的 base 应该是多少

最高频对应 $i=0$，无论怎样修改 base，始终有 $\theta_0'=1$。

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

再两边取指数，得到：

$$
\boxed{b'=b\,s^{d/(d-2)}}.
$$

这里也能看出为什么要求 $d>2$：若只有一对坐标，即 $d=2$，它同时是最高频和最低频；当 $s>1$ 时，既要求它不变、又要求它除以 $s$，两种目标无法同时满足。

把它代回每一对的频率，利用幂的乘法规则：

$$
(b\,s^{d/(d-2)})^{-2i/d}
=b^{-2i/d}s^{-2i/(d-2)}.
$$

因此：

$$
\boxed{\theta_i'=\theta_i\,s^{-2i/(d-2)}}.
$$

代入 $i=0$ 和 $i=d/2-1$，频率比例正好是 1 和 $1/s$，符合 [YaRN 论文附录 A.1](https://arxiv.org/html/2309.00071v2) 的两个端点条件。

比如 $d=128,b=10000,s=8$，算出来的 $b'\approx82684.62$。为什么要比 80000 多一点？因为最后一组的指数是 $-126/128$。如果直接把 base 乘 8，最低频会缩到原来的 $8^{-126/128}\approx0.12913$，还差一点才到 $0.125$。

再用 $d=4,b=10000,s=2$ 做一个容易核对的对比。原频率是 $(1,0.01)$：

- PI 得到 $(0.5,0.005)$，两对都慢一倍。
- NTK-aware 的新 base 为 $10000\times2^{4/2}=40000$，频率得到 $(1,0.005)$：快的一对不变，慢的一对慢一倍。

当一个头里有更多对坐标时，中间各组的缩放比例就顺着 $s^{-2i/(d-2)}$ 这条曲线变化。

![修改 RoPE base 后，各旋转对的角度缩放比例随编号逐渐降低](/images/llm-series/sourced/yarn-ntk-scaling-arron-original.png)

这张图把 base 放大了 100 倍。横轴是坐标对的编号，纵轴是同一个非零位置上新旧旋转角之比，也就是频率之比。最左端是 1，往右越走，频率降得越多。

<span id="33-保留最高频不等于保留所有短文本表现"></span>

<span id="33-对短文本和高频外推的影响"></span>

### 3.3 改完以后，短文本会不会受影响

会有影响。就拿 $d=128,s=8$ 来说，只有第 0 组完全不变。即使输入只有几十个 token，其他 63 组也已经在用新频率了。

另一方面，高频组减速很少，到了 32K，它们仍然要处理训练时没见过的距离。至于模型在多长的文本上还能答对问题，要在相应长度上实测。

<span id="34-静态-ntk-与-dynamic-ntk-分开看"></span>

<span id="34-dynamic-ntk-的长度参数与缓存一致性"></span>

### 3.4 Dynamic NTK 随长度改频率，旧缓存怎么办

上面的推导是**静态缩放**：一次运行选定一个 $s$，所有位置使用同一套频率。

动态缩放则根据当前长度 $\ell$ 调整参数。YaRN 论文给出的通用方式是：

$$
s(\ell)=\max\left(1,\frac{\ell}{L_{\text{train}}}\right).
$$

不同库计算 Dynamic NTK 缩放比例的公式并不完全一样。例如 Transformers 4.44.2 的 `dynamic` 实现使用：

$$
\ell_* = \max(\ell,L_{\text{train}}),
\qquad
b'(\ell)=b\left(f\frac{\ell_*}{L_{\text{train}}}-(f-1)\right)^{d/(d-2)},
$$

这里的 $f$ 是配置里的 `factor`。在原训练长度内，括号里的值始终为 1。超过原长度后，比如 $\ell=2L_{\text{train}}$、$f=8$，括号里的值就是 $8\times2-7=9$，而论文的 $s(\ell)$ 是 2。[Transformers 4.44.2 源码](https://github.com/huggingface/transformers/blob/v4.44.2/src/transformers/modeling_rope_utils.py#L105-L151)

频率一变，前面存进 KV Cache 的 key 怎么办？取一个位置 $n$ 的旧 key 和位置 $m$ 的新 query。它们相对旋转的角度是 $n\theta_{\text{old}}-m\theta_{\text{new}}$，这时已经提不出共同的频率了。

一种做法是缓存旋转前的 key，每次按当前频率重新旋转。这样能让本层的 query 和 key 用同一套频率。但深层的 key 和 value 来自前面各层算出的隐藏状态，那里还留着旧频率的影响。要和整段都用新频率的结果一致，就得重新跑一遍前向，或者从开始生成时就选定一套频率并一直用下去。

<span id="4-方案三yarn"></span>

<span id="4-yarn分段频率缩放与注意力温度"></span>

## 4. YaRN：高低频分别处理，再调整注意力温度

YaRN（Yet another RoPE extensioN）先按频率把坐标对分成三组，再调节 attention 的温度。理解分组的关键，是看每一对坐标在训练长度内能转几圈。

<span id="41-先看训练区间里能转几圈"></span>

<span id="41-训练长度内的旋转圈数"></span>

### 4.1 先看每组坐标在训练长度内转了几圈

先按原始 RoPE 的频率算一遍。

$$
\lambda_i=\frac{2\pi}{\theta_i},
\qquad
r_i=\frac{L_{\text{train}}}{\lambda_i}
=\frac{L_{\text{train}}\theta_i}{2\pi}.
$$

按论文的定义，用训练窗口的长度 $L_{\text{train}}$ 除以波长，得到圈数 $r_i$。

以 $d=128,b=10000,L_{\text{train}}=4096$ 为例：

| 旋转对 $i$ | 波长 $\lambda_i$，单位为 token 距离 | 圈数 $r_i$ |
|---|---:|---:|
| 0 | 6.28 | 651.90 |
| 16 | 62.83 | 65.19 |
| 32 | 628.32 | 6.52 |
| 63 | 54410.14 | 0.0753 |

第 0 组已经转了六百多圈，第 63 组连一圈的十分之一都没转完。YaRN 保留前者的频率，给后者做 PI，两者之间的组逐渐过渡。

### 4.2 论文的 ramp：对圈数做线性过渡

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

按这个权重混合原频率和 PI 频率，得到每组实际用来旋转的频率。

$$
\theta_i^{\text{YaRN}}
=\gamma(r_i)\theta_i+
\bigl(1-\gamma(r_i)\bigr)\frac{\theta_i}{s}.
$$

论文对 LLaMA 系列给出的经验值是 $\alpha=1,\beta=32$。因此：

- $r_i\leq1$，完全使用 PI。
- $r_i\geq32$，保留原频率。
- $1<r_i<32$，按圈数线性混合。

例如某对坐标在训练区间转过 $r_i=16.5$ 圈，正好在 1 与 32 的中间，于是 $\gamma=(16.5-1)/(32-1)=0.5$。当 $s=8$ 时，新频率为：

$$
\theta_i^{\text{YaRN}}
=0.5\theta_i+0.5\frac{\theta_i}{8}
=0.5625\theta_i.
$$

有个容易算出不同答案的地方。论文 v2 的式 (17) 写的是 $r_i=L_{\text{train}}/(2\pi {b'}^{2i/d})$，这里的 $b'$ 在式 (16) 中是 NTK-aware 调整后的基数。作者公开的 YaRN 代码用的是原始 $b$，而且线性过渡的横轴也变了。

### 4.3 实际代码的 ramp：对维度编号做线性过渡

[作者实现](https://github.com/jquesnelle/yarn/blob/master/scaled_rope/LlamaYaRNScaledRotaryEmbedding.py) 和 [Transformers 4.44.2](https://github.com/huggingface/transformers/blob/v4.44.2/src/transformers/modeling_rope_utils.py#L153-L222) 都先找到两端的坐标对编号，再按编号做线性插值。

怎样从圈数反推编号？从第 4.1 节的 $r=L_{\text{train}}b^{-2i/d}/(2\pi)$ 出发，两边乘以 $2\pi/L_{\text{train}}$，再取对数。

$$
\ln\frac{2\pi r}{L_{\text{train}}}=-\frac{2i}{d}\ln b.
$$

整理得到：

$$
i(r)=\frac{d}{2\ln b}\ln\left(\frac{L_{\text{train}}}{2\pi r}\right).
$$

代码里 `beta_fast` 对应高阈值 $\beta$，默认 32，`beta_slow` 对应低阈值 $\alpha$，默认 1。代入本例的参数，再把两个端点分别向下、向上取整。

$$
\left\lfloor i(32)\right\rfloor=20,
\qquad
\left\lceil i(1)\right\rceil=46.
$$

所以前 21 组（编号 0 到 20）都保留原频率，从编号 46 起全部用 PI。中间每走一组，PI 所占的比例就增加 $1/26$。

$$
w_i=\operatorname{clip}\left(\frac{i-20}{46-20},0,1\right),
\qquad
\theta_i^{\text{impl}}=(1-w_i)\theta_i+w_i\frac{\theta_i}{s}.
$$

$w_i$ 是 PI 的占比，$\operatorname{clip}$ 把它限制在 0 到 1 之间。

拿第 32 组算一次。$s=8$ 时，代码给出的 PI 占比是 $(32-20)/26=12/26$，所以新频率是原来的 $14/26+(12/26)/8\approx0.59615$。

把计算拆开，就能看清基数和插值方式各自带来了多大的差别。

| 第 32 组的计算方法 | 确定权重的依据 | 新频率 / 原频率 |
| --- | --- | --- |
| 按论文 v2 式 (16)–(20) 逐式代入 | 用 $b'\approx82684.62$，按 $2.2671$ 圈插值 | 0.16076 |
| 固定原始基数，仍按圈数插值 | 用 $b=10000$，按 $6.5190$ 圈插值 | 0.28078 |
| 作者代码和 Transformers 4.44.2 | 用 $b=10000$ 确定边界，按编号 32 插值 | 0.59615 |

复现已有模型时，要看训练时采用了哪种实现。要是把按编号插值改成按圈数插值，即使两个阈值和扩展倍数都没变，中间各组的频率也会变。

![YaRN 不同旋转对的频率曲线：每格按 idx 标明编号，蓝色为原始 RoPE，橙色为 YaRN](/images/llm-series/sourced/yarn-frequency-bands-gordic-original.png)

图里蓝色实线是原始 RoPE，橙色虚线是 YaRN。这里换了一组参数，$d=128,b=10000,L_{\text{train}}=8192,s=20$，两个阈值为 64 和 1，算出来的过渡边界是编号 20 和 50。

1. 第 0、9、18 组属于**高频区**。两条曲线重合，频率比例为 1。
2. 第 27、36、45 组处在**过渡区**。橙线逐渐变慢，频率比例依次约为 0.778、0.493、0.208。
3. 第 54、63 组属于**低频区**。频率降为原来的 $1/20$，周期变为原来的 20 倍。

每个小图的横轴跨度都不同。比较时看同一格里橙线和蓝线的波长，最后一格要把横轴拉到上百万个位置，才能看清低频组完整的一次起伏。

<span id="44-attention-temperature这里是降低温度"></span>

<span id="44-attention-temperature-的经验公式与实现"></span>

### 4.4 调低注意力温度，具体怎么计算

先约定 $Q',K'$ 是使用新频率旋转后的 query、key 矩阵，每行对应一个 token，形状为 $T\times d$；$V$ 的形状为 $T\times d_v$。这里 $T$ 是序列长度，$d_v$ 是 value 的维数。单个 head 的 attention 可写为：

$$
\operatorname{Attention}
=\operatorname{softmax}\left(\frac{Q'K'^\top}{t\sqrt d}+M\right)V.
$$

$Q'K'^\top$ 的一行对应一个 query，每一列对应一个 key。先除以 $t\sqrt d$，再加上掩码 $M$。可见位置加 0，屏蔽位置加 $-\infty$。最后沿每一行做 softmax，用得到的权重对 $V$ 加权求和。

温度 $t$ 控制同一行分数之间的差距。$t$ 越小，差距放大得越多，权重就越向高分位置集中。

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

比如固定一个 query，只让它看到两个 key。假设除以 $\sqrt d$ 后，两者的分数是 $(1,0)$，softmax 给出的权重约为 $(0.7311,0.2689)$。再除以 $t\approx0.68534$，分数就变成了 $(1.45913,0)$，权重变成 $(0.8114,0.1886)$。排名没变，第一项的权重从 73% 增加到了 81%。

代码里有个方便的写法。只要给旋转用的 `cos`、`sin` 同时乘一个 $a$，旋转后的 query 和 key 就各自放大 $a$ 倍，点积刚好放大 $a^2$ 倍。

$$
(aQ')(aK')^\top=a^2Q'K'^\top=\frac{Q'K'^\top}{t}.
$$

前面调频率只改变方向，这一步还改变了向量的长度。以上等式假设整个头都参与旋转。如果只旋转部分坐标，给正弦和余弦乘 $a$ 也只会放大那部分坐标对点积的贡献。

<span id="45-不要用错误的期望内积来证明温度公式"></span>

<span id="45-期望内积公式的假设与局限"></span>

### 4.5 为什么不能用平均点积直接推导温度公式

有人会从 RoPE 的平均点积出发，试着推导温度应该怎么变。问题在于，平均点积先要看 query 和 key 是怎么取的。

比如旋转前的 $\mathbf q,\mathbf k$ 相互独立，均值又都是零，那么无论相隔多远，旋转后的点积平均都是零。换一个假设，让对应坐标的乘积平均为 $\sigma^2$，不同编号坐标的乘积平均为 0，即

$$
\mathbb E[\mathbf q\mathbf k^\top]=\sigma^2 I_d.
$$

这里 $I_d$ 是 $d$ 维单位矩阵。用 $R_m,R_n$ 表示两个位置的旋转矩阵，按坐标对展开点积再取平均。每一对里，两个对角项各贡献一份 $\sigma^2$，交叉项平均为 0，所以

$$
\mathbb E\!\left[(R_m\mathbf q)^\top(R_n\mathbf k)\right]
=2\sigma^2\sum_{i=0}^{d/2-1}\cos((m-n)\theta_i).
$$

这个式子给出了在上述假设下，平均点积怎样随距离振荡。算注意力时，softmax 还要比较同一行里所有 key 的分数。只知道某一个点积的均值，推不出整行的权重分布，更推不出经验公式里的系数 $0.1$。这个数来自实验。

<span id="5-实验对比只比较有明确口径的数据"></span>

## 5. YaRN 论文中的 Proof-pile 困惑度实验

改完位置编码，模型预测下一个 token 的能力怎么样？YaRN 论文用困惑度（PPL）衡量。把每一步真实 token 的负对数概率取平均，再取指数，就是 PPL。例如每一步都给真实 token 分配 $1/4$ 的概率，PPL 就是 4。同样的评测条件下，PPL 越低越好。

[YaRN 论文 v2 表 1](https://arxiv.org/html/2309.00071v2#S4.T1) 比较了三种把 Llama 2 从 4K 扩到 8K 的方案。作者从 Proof-pile 测试集中随机选出 10 篇至少有 128K token 的文档，按各列的评测长度截取文本，用步长为 256 的滑动窗口计算 PPL。下面摘录其中四列。

| 方法 | 训练 token 数 | 2048 上下文 PPL | 4096 上下文 PPL | 8192 上下文 PPL | 10240 上下文 PPL |
|---|---:|---:|---:|---:|---:|
| PI，$s=2$ | 1B | 3.92 | 3.51 | 3.34 | 8.07 |
| NTK，base 为 20000 | 1B | 4.20 | 3.75 | 3.59 | 6.24 |
| YaRN，$s=2$ | 400M | 3.91 | 3.50 | 3.35 | 6.04 |

先看训练窗口以内的 8192 这一列。PI 和 YaRN 的 PPL 分别是 3.34 和 3.35，几乎一样。YaRN 在这次扩展训练里用了 4 亿个 token，是 PI 的 40%。

再往右看，评测长度加到 10240，三种方法的 PPL 都明显上升。如果关心的是开头那道题，模型读到文末还能不能找对开头的信息，就得再做长文检索或问答测试。PPL 的具体算法可以看 [Perplexity](/posts/2024-04-10-perplexity/)。

<span id="6-实现与使用边界"></span>

<span id="6-公式检查与-transformers-配置示例"></span>

## 6. 用代码检查公式，再配置 Transformers

### 6.1 可独立运行的公式检查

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

### 6.2 固定版本的 Hugging Face 示例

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

为什么示例里还写着 `max_position_embeddings=4096`？因为 [4.44.2 的 YaRN 实现](https://github.com/huggingface/transformers/blob/v4.44.2/src/transformers/modeling_rope_utils.py#L177-L222) 直接用它计算过渡区间的边界。把它改成 32768，就相当于告诉这个函数，模型训练时见过的窗口已经有 32K 了。这个版本的 YaRN 路径没有读取 `original_max_position_embeddings`。

最后一个断言专门检查幅度。位置 0 的旋转角为 0，余弦本来是 1，而 [Llama 的实现](https://github.com/huggingface/transformers/blob/v4.44.2/src/transformers/models/llama/modeling_llama.py#L185-L207) 还会给正弦和余弦乘上 `attention_factor`，因此这里读到的就是 $a\approx1.20794$。

<span id="7-总结"></span>

<span id="7-pintk-aware-与-yarn-的比较"></span>

## 7. 小结：三种方法分别改了哪些频率

| 方法 | 对频率做了什么 | 使用时的限制 |
|---|---|---|
| PI | 所有频率除以 $s$ | 压缩位置范围，也改变短距离角度差 |
| 静态 NTK-aware | 改 base，让最高频不变、最低频除以 $s$ | 其他频率仍变动，部分频率仍外推 |
| Dynamic NTK | 随当前长度更新 NTK 参数 | 具体公式依赖实现，需处理 KV Cache 一致性 |
| YaRN | 高频保留、低频 PI、中间混合，再放大 query/key | 论文 ramp 与代码 ramp 要区分，温度是经验设置 |

实际扩展窗口时，先查模型训练时用的长度、基数和缩放方法，尤其要确认 checkpoint 是否已经做过扩展。再看目标长度下的 KV Cache 能不能放进显存，推理服务能不能接收这段输入。最后把同一道题的关键信息分别放在开头、中间和结尾，看模型在哪些距离上还能准确回答。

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
