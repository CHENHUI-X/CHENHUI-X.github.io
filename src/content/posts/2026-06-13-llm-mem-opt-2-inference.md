---
title: 大模型显存（四）：从 Prefill、Decode 到 KV Cache
published: 2026-06-13
description: 从 Prefill 和 Decode 的执行流程出发，手算 KV Cache 的复用与增长，再用 Llama-3-8B 核算权重、缓存和临时工作区，定位推理 OOM。
category: Deep Learning
tags:
- llm
- memory
- llm-memory-optimization-series
- inference
- kv-cache
draft: false
---

上一篇[微调时怎样节省显存](/posts/2026-06-16-llm-mem-opt-5-sft/)讲的是训练。现在模型训好了，换一张有 16 GiB 显存的卡，能用 BF16 跑 Llama-3-8B 吗？

光看权重，约 14.96 GiB，似乎还放得下。可让模型读完 8,192 个 token，存下每层的 Key 和 Value 又要 1 GiB。两项加起来，卡上只剩约 43.5 MiB。模型计算时要用的临时空间又从哪儿来？

这篇从一次生成讲起，看看哪些数据用完就能释放，哪些要留到下一步。想跟着手算，可以先看[单头注意力](#cache-computation)，也可以直接跳到 [Llama 参数计数](#1-模型参数从矩阵数到精确总数)。需要补背景的话，[Transformer Decoder 入门](/posts/2024-04-13-text-generator-with-transformer-decoder/)讲 token 怎么经过模型，[解码策略](/posts/2026-05-16-llm-decoding-strategies/)讲怎么从 logits 中选出下一个 token。

<span id="0-先说明模型和计算边界"></span>

<span id="0-示例模型与计算假设"></span>

## 0. 先确定模型版本和计算条件

算例用的是原版 Meta Llama-3-8B，权重和 KV Cache 都用 BF16，全部放在一张卡上。原版的上下文上限是 8,192 个 token，后面表格中的 32K、128K 用来推算相同架构下缓存会长到多大。[Meta 的示例代码](https://github.com/meta-llama/llama3#inference)会根据最大长度和最大 batch 提前分配缓存。

沿用[显存基础的单位约定](/posts/2026-06-12-llm-mem-opt-1-fundamentals/#1-bitbytegb-与-gib)，用 $\Psi$ 记参数个数，$M$ 记字节数。$b_w$、$b_{kv}$、$b_a$ 分别表示权重、缓存、临时张量里每个元素占多少字节。下文用 GiB 比较容量，$1\text{ GiB}=2^{30}$ 字节。

推理时可以省掉梯度和优化器状态。关掉梯度记录后，各层用完的中间结果也能及时释放或复用。KV Cache 要留得久一些，原因就在生成下一段文字的过程里。

<span id="prefill-decode-flow"></span>

## 1. 一次生成先做 Prefill，再做 Decode

假设输入只有 3 个 token。第一轮，模型一次读完这 3 个 token，保存它们在每一层的 K、V，再根据末位置的输出选出第 4 个 token。这一步叫 **Prefill**。

第二轮，模型只读入刚选出的第 4 个 token，算出它的 K、V，接到前 3 个位置的缓存后面，再预测第 5 个 token。这一步叫 **Decode**。这里有个时间差。模型先选出一个 token，等下一轮把它当作输入时，才会把它的 K、V 写进缓存。

下图把一次 Decode 画了出来。试着先找出这一轮读入的词和预测的词。

<!-- concept-figure:kv-prefill-decode -->

![Hugging Face 的 KV cache 原图：当前 will 的单个 query 读取历史蓝色 K/V 和当前新增的白色 K/V，输出下一个 token be](/images/llm-series/annotated/foundation-kv-cache-zh.webp)

模型读入 `will`，用它的 Query 去查前面蓝色的 7 个位置和 `will` 自己的 K、V。绿色这一行标出它能看到的 8 个位置，各位置分到多少权重，要看点积分数经过缩放和 softmax 后的结果。右侧的 `be` 是本轮预测，它的 K、V 要等下一轮才会出现。

图里只画了一个注意力头，`A` 对应头维度 $d_h$。若已有 $n$ 个位置，Query 的形状是 $[1,1,d_h]$，K 和 V 各为 $[1,n+1,d_h]$。每轮只算一个新 Query，它要读的缓存却越来越长。

<!-- /concept-figure:kv-prefill-decode -->

两个阶段的速度也常常差在这里。长提示词可以让 Prefill 一次做大矩阵乘法，充分利用算力。小批量 Decode 每步只算几个新位置，仍要读模型权重和历史 K/V，时间容易花在搬数据上。[SARATHI 论文](https://arxiv.org/abs/2308.16369)讨论了怎样把两类工作放在一起调度。实际测速时，首个 token 要等多久、之后每个 token 要等多久、整台机器每秒能生成多少个 token，值得分开看。

还有一个问题。句子变长了，为什么前 7 个位置的 K、V 还能原样用？

<a id="cache-computation"></a>

<span id="6-计算原理kv-cache-与-flashattention"></span>

## 2. KV Cache 为什么能复用历史结果

先看带因果掩码的 Decoder，挑出一层里的一个注意力头，暂时省去批次、多头拼接、位置变换和输出投影。

<span id="61-kv-cache-的前向更新"></span>

<span id="611-先分清-k-与-w_k"></span>

<span id="611-key-向量与投影权重"></span>

### 2.1 Key 向量与投影权重

设某层当前 token 的输入是行向量 $h_t\in\mathbb R^{1\times d}$，单个 attention head 的维度为 $d_h$。这一层的投影参数为：

$$
W_Q,W_K,W_V\in\mathbb R^{d\times d_h}.
$$

当前 token 的 Query、Key、Value 分别是：

$$
q_t=h_tW_Q,\qquad k_t=h_tW_K,\qquad v_t=h_tW_V.
$$

$W_K$ 是训练得到的投影矩阵，所有位置共用。每处理一个新位置，就用它算出一行 $k_t$，追加到缓存矩阵 $K$ 末尾。$V$ 也一样。**每轮多存的是两行向量，投影矩阵的大小始终不变。**

以 Llama 为例，模型还会用 RoPE 按位置旋转 Query 和 Key。它把旋转后的 Key 写进缓存，所以复用时也要对齐位置编号。

<span id="612-为什么历史结果可以复用"></span>

### 2.2 为什么历史结果可以复用？

以图中的 `ject` 为例，因果掩码让它只能看到自己和更早的位置。后面接上 `will` 之后，`ject` 在第一层读到的内容没变，输出也就没变。这样逐层推下去，只要模型权重、前缀和位置编码保持一致，推理时又关闭了 dropout 等随机操作，旧位置在每一层的 K、V 就都能复用。

因此，已经处理了 $t-1$ 个 token 时，可以保存每一层的：

$$
K_{1:t-1},V_{1:t-1}\in\mathbb R^{(t-1)\times d_h}.
$$

当前只需计算 $q_t,k_t,v_t$，沿序列维追加：

$$
K_{1:t}=\begin{bmatrix}K_{1:t-1}\\k_t\end{bmatrix},\qquad
V_{1:t}=\begin{bmatrix}V_{1:t-1}\\v_t\end{bmatrix}.
$$

然后计算新位置这一行 attention：

$$
s_t=\frac{q_tK_{1:t}^{\top}}{\sqrt{d_h}}+M_t
\in(\mathbb R\cup\{-\infty\})^{1\times t},\qquad
 a_t=\operatorname{softmax}(s_t),\qquad
 o_t=a_tV_{1:t}\in\mathbb R^{1\times d_h}.
$$

把这行公式拆开看，先算 $q_t$ 和各个 Key 的点积，除以 $\sqrt{d_h}$，再加上掩码 $M_t$，得到分数 $s_t$。掩码在有效位置取 0，在需要跳过的位置取 $-\infty$。单步 Decode 的缓存里通常只有过去和当前的位置，批处理时还要跳过补齐的 token 和预分配的空槽。

softmax 把分数变成一组和为 1 的权重。对当前这一行，第 $j$ 个位置的权重为 $a_{t,j}=e^{s_{t,j}}/\sum_k e^{s_{t,k}}$。例如分数 $[0,\log 2]$ 取指数后是 $[1,2]$，归一化就得到 $[1/3,2/3]$。实际计算常先给整行减去最大值，防止指数溢出。

最后按这些权重把 Value 向量加起来，就得到这个头的输出 $o_t$。它还要经过后续网络和词表投影，模型才能预测下一个 token。完整定义见 [Transformer 原论文](https://arxiv.org/abs/1706.03762)。

<span id="613-一个可以逐步核算的例子"></span>

<span id="613-三个位置的单头注意力算例"></span>

### 2.3 三个位置的单头注意力算例

取三个位置，把隐藏维度和头维度都设成 2，方便手算。令 $d=d_h=2$，输入与投影矩阵分别为

$$
h_1=[1,0],\qquad h_2=[0,1],\qquad h_3=[1,1],
$$

$$
W_Q=\begin{bmatrix}1&0\\0&1\end{bmatrix},\qquad
W_K=\begin{bmatrix}1&0\\0&2\end{bmatrix},\qquad
W_V=\begin{bmatrix}1&1\\1&0\end{bmatrix}.
$$

前两个位置计算完成后，缓存是：

$$
K_{1:2}=\begin{bmatrix}1&0\\0&2\end{bmatrix},\qquad
V_{1:2}=\begin{bmatrix}1&1\\1&0\end{bmatrix}.
$$

来到第三个位置，只计算新向量 $q_3=[1,1]$、$k_3=[1,2]$、$v_3=[2,1]$，追加后得到：

$$
K_{1:3}=\begin{bmatrix}1&0\\0&2\\1&2\end{bmatrix},\qquad
V_{1:3}=\begin{bmatrix}1&1\\1&0\\2&1\end{bmatrix}.
$$

第三个位置可关注全部三个位置，因此：

$$
s_3=\frac{[1,2,3]}{\sqrt2},\qquad
 a_3\approx[0.140029,\ 0.283995,\ 0.575975],
$$

$$
o_3=a_3V_{1:3}
\approx[1.575975,\ 0.716005].
$$

输出的第一维可以直接验算。三个 Value 的第一维分别是 1、1、2，所以加权和等于 $1+a_{3,3}\approx1.575975$。第二维分别是 1、0、1，加权和就是 $1-a_{3,2}\approx0.716005$。

如果把三个位置一起送进模型，完整分数矩阵有 $3\times3$ 个元素。加上因果掩码后，前两行看不到第三个位置，第三行用到的还是上面这三个 Key 和 Value。用缓存时只算第三行，就能得到同样的输出。

<span id="614-缓存的收益与边界"></span>

<span id="614-缓存的计算收益与复用条件"></span>

<span id="614-缓存省了多少计算什么时候会失效"></span>

### 2.4 缓存省了多少计算，什么时候会失效

一层一个头，若每步重算长度为 $t$ 的整段注意力，要做 $O(t^2d_h)$ 的计算。用 KV Cache 后只算新的一行，降到 $O(td_h)$，旧位置的投影和前馈网络也省了。这个式子里还有一个 $t$，因为新 Query 仍要读前面的 K、V。缓存本身占多少显存，见[第 4 节的容量公式](#2-kv-cache缓存哪些对象数哪些头)。

比如用户改了提示词中间的一个词，从第一个变化的 token 开始，后面各位置能看到的内容就变了，通常要从这里重算。换模型权重或位置编码时，也要重新检查旧缓存是否可用。缓存形状和更新流程见 [Hugging Face Caching 文档](https://huggingface.co/docs/transformers/v4.57.1/en/cache_explanation)。

<details markdown="1">
<summary>思考：为什么通常不缓存历史 Query？</summary>

看上面的第三行，参与计算的是 $q_3$ 和三个位置的 K、V。$q_1$、$q_2$ 已经完成了各自那一行的计算，后面的 token 用不上它们。

</details>

<span id="1-模型参数从矩阵数到精确总数"></span>

<span id="1-llama-3-8b-的参数量与权重显存"></span>

## 3. Llama-3-8B 的参数量与权重显存

<span id="11-结构和符号"></span>

<span id="11-一个-token-会经过哪些层"></span>

### 3.1 一个 token 会经过哪些层

token ID 先经 embedding 变成长度为 $d$ 的向量，依次经过 $L$ 个 Transformer block，做完最后一次 RMSNorm，再由 LM head 输出 $V$ 个词表分数。每个 block 都有注意力、前馈网络（FFN）和归一化层。

下面按这条路径数参数。注意力里的每个头负责一组维度为 $d_h$ 的向量，最后的 LM head 则负责把隐藏向量投影到整个词表。这里用 $V$ 表示词表大小，注意力公式里同一个字母表示 Value 矩阵。

| 超参数 | 符号 | Llama-3-8B 的值 |
|--------|------|----------------|
| Transformer 层数 | $L$ | 32 |
| 隐藏维度 | $d$ | 4,096 |
| query 头数 | $n_h$ | 32 |
| KV 头数 | $n_{kv}$ | 8 |
| 每头维度 | $d_h$ | 128，且 $n_hd_h=d$ |
| FFN 中间维度 | $d_{ff}$ | 14,336 |
| 词表大小 | $V$ | 128,256 |

这些结构值可从 [Meta 模型配置](https://github.com/meta-llama/llama-models/blob/main/models/sku_list.py)和[模型实现](https://github.com/meta-llama/llama3/blob/main/llama/model.py)核对。输入 token embedding 与输出 LM head 不共享权重；线性层没有 bias，RMSNorm 各有 $d$ 个缩放参数。RoPE 的频率等 buffer 不属于可训练参数。

<span id="12-注意力与-ffn"></span>

<span id="12-逐个数注意力和-ffn-的权重矩阵"></span>

### 3.2 逐个数注意力和 FFN 的权重矩阵

以下矩阵用「输入维度 × 输出维度」记法。PyTorch `Linear.weight` 常按相反顺序存储，但参数个数相同。

| 每层矩阵 | 形状 | 参数个数 |
|----------|------|----------|
| $W_Q$ | $d\times n_hd_h=4096\times4096$ | 16,777,216 |
| $W_K$ | $d\times n_{kv}d_h=4096\times1024$ | 4,194,304 |
| $W_V$ | 与 $W_K$ 相同 | 4,194,304 |
| $W_O$ | $n_hd_h\times d=4096\times4096$ | 16,777,216 |
| **注意力小计** | $2dn_hd_h+2dn_{kv}d_h$ | **41,943,040** |
| FFN `gate_proj` | $d\times d_{ff}=4096\times14336$ | 58,720,256 |
| FFN `up_proj` | 与 `gate_proj` 相同 | 58,720,256 |
| FFN `down_proj` | $d_{ff}\times d=14336\times4096$ | 58,720,256 |
| **SwiGLU FFN 小计** | $3dd_{ff}$ | **176,160,768** |
| 两个 RMSNorm | $2d$ | 8,192 |
| **单个 Transformer block** | 上述各项之和 | **218,112,000** |

FFN 为什么有三个矩阵？对一个行向量 $h$，Llama 的 SwiGLU 可以写成

$$
\operatorname{FFN}(h)=[\operatorname{SiLU}(hW_{\mathrm{gate}})\odot(hW_{\mathrm{up}})]W_{\mathrm{down}}.
$$

前两路各用一个矩阵把 $d$ 个数变成 $d_{ff}$ 个数。门控分支经过 SiLU 激活后，和另一路逐元素相乘（$\odot$），再用第三个矩阵投影回 $d$ 维。每个 RMSNorm 只学一组逐维缩放系数，所以各有 $d$ 个参数。

<span id="13-别漏掉-embeddinglm-head-与最后一个-norm"></span>

<span id="13-词表矩阵末层-rmsnorm-与总参数量"></span>

<span id="13-加上词表矩阵和末层-rmsnorm得到总参数量"></span>

### 3.3 加上词表矩阵和末层 RMSNorm，得到总参数量

两个词表矩阵各有 $Vd=525,336,576$ 个参数；32 层 block 共 6,979,584,000 个；最后的 RMSNorm 还有 4,096 个。因此：

$$
\begin{aligned}
\Psi
&=2Vd+L\left(2dn_hd_h+2dn_{kv}d_h+3dd_{ff}+2d\right)+d\\
&=8{,}030{,}261{,}248
\end{aligned}
$$

一份未分片、使用同一存储宽度的裸权重满足 $M_w=\Psi b_w$。BF16 的 $b_w=2$，因此：

$$
M_w=2\Psi=16{,}060{,}522{,}496\text{ bytes}
\approx16.0605\text{ GB}\approx14.9575\text{ GiB}
$$

**FFN 占单个 block 的 80.8%，占整个模型的 70.2%。** 单个 block 里，FFN 有约 1.76 亿个参数，总共约 2.18 亿个。算全模型时，分母里还多了两个合计约 10.51 亿参数的词表矩阵，FFN 的占比自然就降了。

<span id="14-位宽换算与编码本体"></span>

<span id="14-不同位宽下的权重数据大小"></span>

### 3.4 不同位宽下的权重数据大小

| 存储方式 | 字节/参数 | Llama-3-8B 裸权重 GiB |
|----------|-----------|------------------------|
| FP32 | 4 | 29.9151 |
| BF16 / FP16 | 2 | 14.9575 |
| FP8 / INT8 | 1 | 7.4788 |
| 打包 INT4 | 0.5 | 3.7394 |

表中每一行都用精确的参数量 $8{,}030{,}261{,}248$ 乘以存储宽度。以 INT4 为例，两个参数打包进一个字节，光存编码约需 3.74 GiB。

实际量化模型还要存缩放系数（scale），有些方案还会存零点（zero-point）或让部分层保留高精度。遇到混合精度、分片或 offload，就按当前卡上实际存放的张量分别计算。MoE 模型也要把已经加载、这一步没用到的专家权重算进去。

<span id="2-kv-cache缓存哪些对象数哪些头"></span>

<span id="2-kv-cache-的内容与容量计算"></span>

## 4. KV Cache 的内容与容量计算

<span id="21-缓存省掉的是历史位置的重复前向"></span>

<span id="21-复用历史位置的-kv"></span>

<span id="21-缓存前文的-k-和-v省掉重复计算"></span>

### 4.1 缓存前文的 K 和 V，省掉重复计算

[第 2 节](#cache-computation)只算了一个头。换成 Llama-3-8B，一层有 32 个 Query 头，但只存 8 组 K/V。如果按 32 组来算，估算值就是这份缓存大小的 4 倍。为什么只用 8 组就够了？

<span id="22-mhagqamqa-对应不同-kv-头数"></span>

### 4.2 MHA、GQA、MQA 对应不同 KV 头数

| 机制 | 关系 | 含义 |
|------|------|------|
| MHA（Multi-Head Attention） | $n_{kv}=n_h$ | 每个 query head 有一组 K/V |
| GQA（Grouped-Query Attention） | 常见为 $1<n_{kv}<n_h$ | 每组 query heads 共用一组 K/V |
| MQA（Multi-Query Attention） | $n_{kv}=1$ | 所有 query heads 共用一组 K/V |

[GQA 论文](https://arxiv.org/abs/2305.13245)把 Query 头均匀分组，每组的 $n_h/n_{kv}$ 个头共用一组 K/V。每组只有一个头就回到 MHA，所有头分到同一组就是 MQA。

<span id="23-从形状推导容量"></span>

![GQA 论文原图加中文标注：相同八个 Query 头分别配八组、四组和一组 K/V](/images/llm-series/annotated/mt-gqa-zh.webp)

图中蓝色的 Query 始终有 8 个，红色的 Key 和黄色的 Value 从左到右分别有 8、4、1 组。其他条件相同，三种缓存的大小之比就是 $8:4:1$。

中间的图每两个 Query 共用一组 K/V。Llama-3-8B 则是 $32/8=4$ 个 Query 共用一组。这 4 个 Query 各自计算分数，所以**缓存按 8 组算，完整注意力分数按 32 个头算**。有些实现会在计算时把 K/V 临时展开到 32 个头，这部分计入工作区。

<span id="23-按层数头数和-token-数计算-kv-大小"></span>

### 4.3 按层数、头数和 token 数计算 KV 大小

假设有 $B$ 个请求，每个请求已经处理了 $T$ 个 token。每个位置存 $n_{kv}$ 组 K/V，每个头有 $d_h$ 个数。一层的 K 和 V 形状都是 $[B,T,n_{kv},d_h]$。

把四个维度相乘，再乘每个元素的字节数 $b_{kv}$，就得到这一层 K 的大小。V 也占同样的空间，$L$ 层各存一份，所以总字节数为

$$
M_{\text{KV,logical}}=2L n_{kv}d_h b_{kv}BT
$$

对于变长请求，把 $BT$ 换成长度和：

$$
M_{\text{KV,logical}}=2L n_{kv}d_h b_{kv}\sum_{i=1}^{B}T_i
$$

这里数的是**已经写入缓存的 token**。回到开头的例子，模型刚读完 3 个输入并选出第 4 个 token 时，$T_i$ 仍然是 3。

上式按各请求独立、每层保留完整历史、缓存规格相同来算。如果把请求都补齐到最长的 $T_{\max}$，就按 $BT_{\max}$ 个位置分配。滑动窗口只计仍保留的位置，各层规格不同时逐层相加，量化缓存还要另计 scale。

<span id="24-具体数字权重和-kv-必须用同一单位"></span>

<span id="24-llama-3-8b-的-kv-容量算例"></span>

### 4.4 Llama-3-8B 的 KV 容量算例

单请求 BF16 KV 的每 token 大小为：

$$
2\times32\times8\times128\times2=131{,}072\text{ bytes}=128\text{ KiB}
$$

| 缓存长度 $T$ | 逻辑 KV | 占 BF16 权重的比例 | 加 BF16 权重的小计 |
|--------------|---------|-------------------|----------------------|
| 512 | 64 MiB | 0.42% | 15.0200 GiB |
| 2,048 | 256 MiB | 1.67% | 15.2075 GiB |
| 4,096 | 512 MiB | 3.34% | 15.4575 GiB |
| 8,192 | 1 GiB | 6.69% | 15.9575 GiB |
| 32,768（外推） | 4 GiB，约 4.2950 GB | 26.74% | 18.9575 GiB |
| 131,072（外推） | 16 GiB，约 17.1799 GB | 106.97% | 30.9575 GiB |

最后两行按相同架构外推。长度每翻一倍，缓存也翻一倍，权重则始终是同一份。

并发也有同样的效果。同一个模型副本同时服务 8 个独立的 8K 请求，缓存一共要 8 GiB，加上权重就是约 22.96 GiB。

<span id="3-逻辑缓存不等于实际分配量"></span>

<span id="3-kv-的有效内容与实际分配空间"></span>

<span id="3-缓存只有这么多内容为什么实际占用更大"></span>

## 5. 缓存只有这么多内容，为什么实际占用更大

<span id="31-静态缓存与分页尾块"></span>

<span id="31-预留空间和没填满的分页块也占显存"></span>

### 5.1 预留空间和没填满的分页块也占显存

如果给每个请求都预留 8K 个位置，一个只有 17 个 token 的短请求也要占掉整条 8K 缓存。分页缓存把空间切成小块，用完一块再领下一块。

设每块能放 $P$ 个 token，每个请求独立领块。把各自的长度向上取整到块大小的整数倍，就能算出这些块能装多少 K/V。

$$
M_{\text{KV,blocks}}=2L n_{kv}d_h b_{kv}
\sum_i P\left\lceil\frac{T_i}{P}\right\rceil
$$

比如每块放 16 个 token。一个 17 token 的请求需要两块，另一个 33 token 的请求需要三块。一共 50 个 token，实际领了 $5\times16=80$ 个槽位。按上面的 BF16 配置，有效内容占 6.25 MiB，领到的块占 10 MiB。

[PagedAttention](https://arxiv.org/abs/2309.06180) 允许同一请求的块分散在显存的不同地方。在这种分配方式下，只有每个请求的最后一块可能留空，最多浪费 $B(P-1)$ 个槽位。多个候选序列还可以共享块，等到某个候选要改写共享内容时才复制（copy-on-write）。

再往外还有一层。引擎可能启动时就申请了一整池 KV 块，还要存页表和其他元数据。请求结束后，块还给了池子，进程占用的显存看起来可能一点没降。

<span id="32-前缀共享有条件"></span>

<span id="32-前缀共享的条件"></span>

<span id="32-什么情况下能共享前缀缓存"></span>

### 5.2 什么情况下能共享前缀缓存

例如每个请求前面都带着同一段系统提示词。引擎开启前缀缓存后，只要模型、位置和其他影响 KV 的配置一致，就能复用开头 token 完全相同的整块。后面的问题各不相同，各自存储。统计显存时，共享块只算一次。[vLLM 的前缀缓存设计](https://docs.vllm.ai/en/v0.9.1/design/v1/prefix_caching.html)介绍了引擎怎样识别这些块。

<span id="33-多卡不能无条件除以卡数"></span>

<span id="33-多卡部署中的缓存分片与复制"></span>

<span id="33-多张卡怎样分缓存什么时候还会复制"></span>

### 5.3 多张卡怎样分缓存，什么时候还会复制

- **张量并行（TP）** 常按头切分。例如 8 个 KV 头均匀分到 4 张卡上，每卡存 2 个头。若卡数超过 KV 头数，有些引擎会复制 KV 头，有些则不支持这种组合。
- **流水线并行（PP）** 按层切分，每张卡只缓存自己负责的层。切层不均或通信缓冲区大小不同，各卡峰值也会不同。
- **数据并行（DP）** 让不同模型副本服务不同请求。单独使用 DP 时，各副本都有完整的权重，KV 占用取决于各自接到的请求。

所以估算单卡 KV 时，把公式里的层数、KV 头数、请求长度都换成这张卡实际负责的数值。权重、临时工作区和通信缓冲区再分别算。

<span id="4-prefill-与-decode临时工作区为何差这么多"></span>

<span id="4-prefill-与-decode-的临时工作区"></span>

## 6. Prefill 与 decode 的临时工作区

<span id="41-从形状看差别"></span>

<span id="41-两个阶段的张量形状"></span>

<span id="41-prefill-一次处理一段decode-通常只处理一个-token"></span>

### 6.1 Prefill 一次处理一段，decode 通常只处理一个 token

若本次新处理的 query 长度是 $S$、可访问的总 key 长度是 $T$：

| 当前层临时对象 | 典型形状 | 影响因素 |
|----------------|----------|----------|
| hidden states | $[B,S,d]$ | 一次调度的 token 数 |
| Q | $[B,S,n_h,d_h]$ | query 头数 |
| 新 K/V | 各 $[B,S,n_{kv},d_h]$ | KV 头数 |
| FFN gate/up 等 | 各约 $[B,S,d_{ff}]$ | 融合、覆盖写和复用策略 |
| 显式 attention scores | $[B,n_h,S,T]$ | 是否完整存成张量，以及采用的 dtype |
| 完整 logits（若保留） | $[B,S,V]$ | 是否只计算所需位置、是否分块 |

整段 Prefill 从头算起，$S=T$。单步 Decode 时 $S=1$，$T$ 随生成增长。分块 Prefill 把长输入拆成多次处理，减小了每次的 $S$，最后要缓存的 token 数仍然一样。推测解码则可能一次验证多个位置，$S$ 会大于 1。

算峰值要看哪些张量在同一时刻占用显存。例如上一层的临时空间能给下一层复用，就只算一份。融合算子还可能直接省去某个中间张量。

<span id="42-几个能算的张量例子"></span>

<span id="42-分数矩阵ffn-与-logits-的容量算例"></span>

### 6.2 分数矩阵、FFN 与 logits 的容量算例

沿用前面的 32K 外推，取 $B=1$、$S=T=32768$、$n_h=32$。如果某一层把整张分数矩阵存成 BF16，每个分数占 $b_a=2$ 字节，单这一项就要

$$
M_{\text{scores}}=Bn_hSTb_a
=32\times32768^2\times2\text{ bytes}
=64\text{ GiB}\approx68.7195\text{ GB}
$$

换成 FP32，同样形状的张量要 128 GiB。即使因果掩码把上三角都填成 $-\infty$，稠密矩阵仍然为这些位置分配空间。

同样是 32K，一个 BF16 FFN 中间张量 $[1,32768,14336]$ 要 0.875 GiB。词表投影也值得单独看。即便输入缩短到 8K，所有位置的 BF16 logits 也有 $8192\times128256\times2$ 字节，约 1.9570 GiB。如果只为生成下一个 token 计算末位置的 logits，这一项就缩到 250.5 KiB。

<span id="43-flashattention-究竟省什么"></span>

<span id="43-flashattention-减少的中间存储"></span>

<span id="43-flashattention-省下的是哪些中间结果"></span>

### 6.3 FlashAttention 省下的是哪些中间结果

FlashAttention 逐块计算分数，算完就把结果合入输出，省下了在显存里存放完整分数和 softmax 权重的空间。上面那张 64 GiB 的大矩阵可以省掉，权重、KV Cache 和 FFN 等其他算子的工作区照常计算。

估算时先确认 Prefill 和 Decode 各自实际调用了哪个内核。想知道分块后怎么算出相同的 softmax，可以从下一篇的[在线合并算例](/posts/2026-06-14-llm-mem-opt-3-flashattention/#online-softmax)读起。

#### FlashAttention 的分块推导

<span id="62-flashattention-的分块前向"></span>

<span id="62-flashattention-怎样分块计算注意力"></span>

- [FlashAttention 的完整分块前向](/posts/2026-06-14-llm-mem-opt-3-flashattention/)：从大矩阵到逐块计算。

<span id="621-gpu-内存层级"></span>

<span id="621-数据在显存和片上存储之间怎样搬运"></span>

- [GPU 存储层级](/posts/2026-06-14-llm-mem-opt-3-flashattention/#gpu-memory)：区分 HBM、寄存器和 shared memory。

<span id="622-传统-attention-计算回顾"></span>

<span id="622-先看完整保存中间矩阵的算法"></span>

- [普通 attention 的矩阵计算](/posts/2026-06-14-llm-mem-opt-3-flashattention/#attention-definition)：先看完整分数矩阵，再沿两块前向图理解累计。

<span id="623-在线-softmax无-mask-的前向合并"></span>

<span id="623-在线-softmax每次读一块怎样合成同一个结果"></span>

- [在线 softmax 手算与递推](/posts/2026-06-14-llm-mem-opt-3-flashattention/#online-softmax)：给分子、分母统一缩放基准。

<span id="624-causal-mask-与数值边界"></span>

<span id="624-因果掩码位置偏移与全遮蔽行"></span>

<span id="624-加上因果掩码后哪些位置该跳过"></span>

- [因果掩码与 CPU 参考代码](/posts/2026-06-14-llm-mem-opt-3-flashattention/#causal-mask)：处理位置偏移和全遮蔽行。

<span id="5-三种优化分别改变哪一项"></span>

<span id="5-权重kv-与工作区的优化方法"></span>

## 7. 权重、KV 与工作区的优化方法

<span id="51-权重量化"></span>

### 7.1 权重量化

权重本身就快占满显存时，可以先看第 3.4 节的位宽表。换成量化模型，还要给元数据、高精度层和反量化工作区留空间，再用自己的任务测速度和回答质量。

部署 AWQ 模型时，`quantization="awq"` 用来选择加载方式，需要配套的 AWQ 权重。KV 和激活用什么精度还得另看。具体做法见[量化进阶部分](/posts/2026-05-16-llm-quantization-guide/#advanced-quantization)。

<span id="52-kv架构数值分配三个方向"></span>

<span id="52-kv-头数存储精度与分配策略"></span>

### 7.2 KV 头数、存储精度与分配策略

- **选模型时看 KV 头数 $n_{kv}$**。同样是 32 个 Query 头，Llama-3-8B 的 GQA 只存 8 组 K/V，缓存是同规格 MHA 的四分之一。头数在训练时就定下来了。
- **部署时看缓存精度 $b_{kv}$**。把 BF16 换成 FP8，每个元素从 2 字节减到 1 字节。32K 算例中，缓存数据就从 4 GiB 减到 2 GiB，另计 scale。
- **调度时看分页和共享**。分页减少空槽，共享前缀减少重复存储，单个 token 的 K/V 大小保持不变。

缓存用 FP8 存，计算时还可以解码成更高精度。先查设备和注意力内核支持哪些格式，再测量化对输出的影响。[vLLM 0.9.1 的 KV 量化说明](https://docs.vllm.ai/en/v0.9.1/features/quantization/quantized_kvcache.html)列出了 dtype 与 scale 的配置。

<span id="53-工作区与调度"></span>

### 7.3 工作区与调度

如果长输入容易在 Prefill 阶段爆显存，先看是否生成了整张分数矩阵和所有位置的 logits。再试分块 Prefill，限制一次处理的 token 数。分块越小，每次用的临时空间通常越少，调度次数却越多，记得一起测首 token 延迟、逐 token 延迟和总吞吐。

<a id="6-从账本走到实测"></a>

<span id="7-从账本走到实测"></span>

<span id="7-显存估算与部署测试"></span>

<span id="7-先估算显存再上设备测试"></span>

## 8. 先估算显存，再上设备测试

<span id="71-先算单请求的确定小计"></span>

<span id="71-单请求的权重与-kv-大小"></span>

### 8.1 单请求的权重与 KV 大小

BF16、已缓存 8,192 token 时：

$$
M_w+M_{\text{KV,logical}}\approx(14.9575+1)\text{ GiB}=15.9575\text{ GiB}
$$

回到开头那张 16 GiB 的卡，余量只有 $(16-15.9575)\times1024\approx43.5$ MiB。光是 8K Prefill 的一份 BF16 隐藏状态 $[1,8192,4096]$ 就有 64 MiB。如果这时权重和 8K 缓存已经全部常驻，连这份张量都放不下。

<span id="72-一个有版本边界的引擎配置示意"></span>

<span id="72-vllm-091-配置示例"></span>

### 8.2 vLLM 0.9.1 配置示例

下面用 vLLM 0.9.1 加载相同架构的 Instruct 版本，跑一条短输入，最多生成 32 个 token。运行前需要模型访问权限和支持 BF16 的 GPU 环境。

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="meta-llama/Meta-Llama-3-8B-Instruct",
    dtype="bfloat16",
    max_model_len=8192,
    gpu_memory_utilization=0.9,
    kv_cache_dtype="auto",
)
params = SamplingParams(max_tokens=32, temperature=0.0)
outputs = llm.generate(["The main idea of a KV cache is"], params)
print(outputs[0].outputs[0].text)
```

`max_model_len=8192` 限制输入和输出的总长度。`gpu_memory_utilization=0.9` 表示引擎按单卡显存的 90% 做预算，权重和工作区也要从中扣除。比如在 16 GiB 的卡上，预算只有 14.4 GiB，已经小于权重本身。这份配置需要更大的卡。参数说明见 [vLLM 版本文档](https://docs.vllm.ai/en/v0.9.1/configuration/engine_args.html)。

用 Transformers 也可以选择不同的缓存和注意力实现。比较引擎时，先对齐模型、精度、输入长度和并发，再看延迟和吞吐。可选项见[对应版本的优化指南](https://huggingface.co/docs/transformers/v4.51.3/en/llm_optims)。

<a id="oom-checklist"></a>

<span id="73-容量计算器与-oom-排查"></span>

### 8.3 容量计算器与 OOM 排查

排查 OOM，可以先用下面的计算器看看权重和 KV 各占多少，再对照报错阶段找出最可能出现峰值的地方。

<span id="可直接运行的计算器"></span>

#### 权重与 KV 容量计算器

计算器默认使用上面的 Llama-3-8B 配置。`params` 填实际参数量，`kv_heads` 填 KV 头数，`weight_bytes` 和 `kv_bytes` 分别填权重和缓存每个元素占用的字节数。

`lengths` 里每个数是一条请求已经缓存的 token 数。也可以填提示词长度加计划生成的 token 数来预留容量，记得先对照模型的上下文上限。代码只用 Python 标准库，按单卡、完整权重、请求间无共享来算。

```python
from math import isfinite

def estimate_memory(lengths, *, params=8_030_261_248,
                    layers=32, kv_heads=8, head_dim=128,
                    weight_bytes=2, kv_bytes=2):
    """Return raw weights + logical KV, excluding all runtime overhead."""
    lengths = tuple(lengths)
    counts = (params, layers, kv_heads, head_dim)
    if any(type(x) is not int or x <= 0 for x in counts):
        raise ValueError("model counts must be positive integers")
    if not lengths or any(type(t) is not int or t < 0 for t in lengths):
        raise ValueError("lengths must be nonnegative integer token counts")
    for width in (weight_bytes, kv_bytes):
        if isinstance(width, bool) or not isfinite(width) or width <= 0:
            raise ValueError("storage widths must be finite positive bytes")
    weights = params * weight_bytes
    kv = 2 * layers * kv_heads * head_dim * kv_bytes * sum(lengths)
    return {
        "weights_GiB": weights / 2**30,
        "logical_KV_GiB": kv / 2**30,
        "subtotal_GiB": (weights + kv) / 2**30,
    }

print(estimate_memory([8192]))
# weights_GiB: 14.957527..., logical_KV_GiB: 1.0,
# subtotal_GiB: 15.957527...; this is not the process peak.
```

如果小计已经超过可用显存，就得缩短上下文、降低并发、换量化模型，或把部分数据分到其他卡、卸载到 CPU。还有余量的话，接着检查缓存池、临时张量和运行时的开销。

<span id="按失败时机定位"></span>

#### 按 OOM 发生阶段排查

同样是 OOM，模型还没加载完就报错，和回答写到一半才报错，检查的顺序差别很大。

| 出现时机或症状 | 优先检查的显存占用 | 先做什么 |
|----------------|--------------|----------|
| 模型刚加载就失败 | 权重常驻量、加载期间临时副本、设备已有占用 | 核对实际参数量、加载 dtype、分片和空闲容量 |
| 短 prompt 能跑，长 prompt 失败 | Prefill 工作区、logits、缓存预分配 | 固定并发，逐步增加输入长度并记录峰值 |
| 生成一段后失败，或并发提高后失败 | 已缓存 token、请求副本、KV 池容量 | 固定输入，分别增加生成长度和活动请求数 |
| 反向或第一次 optimizer step 才失败 | 已保存激活、梯度、延迟创建的 optimizer state | 分开测前向、反向、首次更新 |
| 请求结束后进程占用仍高 | 可复用 KV 池、分配器缓存、仍被引用的张量 | 对照引擎池统计与 allocated/reserved，观察相同负载下占用是否持续增长 |

<span id="最小测试矩阵与记录要求"></span>

<span id="测试负载与测量记录"></span>

#### 该用什么输入测试，要记录哪些结果

用同一批输入做三轮测试，每轮只改一个量。

1. 固定输出长度和并发，把短输入逐步加长到接近上下文上限，观察 Prefill 峰值和首 token 延迟。
2. 固定输入和并发，逐步增加生成长度，记录实际生成的 token 数、KV 池用量和逐 token 延迟。
3. 固定输入和输出长度，把并发提高到目标值，记录吞吐和每张卡的峰值。使用 beam 或并行采样时，把候选序列也算进去。

记录模型版本、驱动和引擎版本、权重与缓存精度、并行方式、实际使用的注意力内核，以及前缀缓存、分块 Prefill 和 CUDA Graph 的开关。初始化、预热和稳定运行分开测。多进程引擎要看执行计算的 worker，GPU 异步操作要在计时边界做好同步。

自己写 PyTorch 推理循环时，除了 `model.eval()`，还要用 `torch.no_grad()` 或 `torch.inference_mode()` [关掉梯度记录](https://docs.pytorch.org/docs/2.9/notes/autograd.html#locally-disabling-gradient-computation)，避免额外保留反向传播需要的张量。

看 [PyTorch 的显存统计](https://docs.pytorch.org/docs/2.9/notes/cuda.html#memory-management)时，`reserved` 是分配器管理的内存，已经包含活跃张量占用的 `allocated`。`empty_cache()` 能把空闲缓存块还给系统，仍有引用的张量要等引用释放后才能回收。进程总占用还包括 PyTorch 分配器之外的内存。

如果报错发生在训练阶段，先按[训练状态与张量生命周期](/posts/2026-06-12-llm-mem-opt-1-fundamentals/#5-训练账本先写清配置再谈-16-字节)核算梯度、主权重和优化器状态。模型状态分片见 [ZeRO](/posts/2026-06-15-llm-mem-opt-4-zero/)，微调时怎样调小 micro-batch、控制序列长度和启用检查点，见 [SFT 与 LoRA](/posts/2026-06-16-llm-mem-opt-5-sft/)。

<a id="7-小结"></a>

<span id="8-小结"></span>

## 9. 小结

Llama-3-8B 的 BF16 权重约占 14.96 GiB，每缓存一个 token 再加 128 KiB。拿这两个数就能粗算一张卡能接多少请求，再看引擎实际预留了多少缓存、运行时还需要多少临时空间。

实测时如果显存随着会话变长逐步上涨，先看各请求的 KV。如果只在一次读入长提示词时突然冲高，可以从注意力分数矩阵和 logits 查起。

下一篇[大模型显存（五）：FlashAttention 为什么能省显存](/posts/2026-06-14-llm-mem-opt-3-flashattention/)就从那张 64 GiB 的矩阵讲起。

<span id="配图的原理来源"></span>

## 参考资料

### 原论文与实现文档

1. Vaswani et al., [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
2. Dao et al., [FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness](https://arxiv.org/abs/2205.14135)
3. Milakov and Gimelshein, [Online normalizer calculation for softmax](https://arxiv.org/abs/1805.02867)
4. [Hugging Face Caching，v4.57.1](https://huggingface.co/docs/transformers/v4.57.1/en/cache_explanation)
5. [Triton Fused Attention 教程](https://triton-lang.org/main/getting-started/tutorials/06-fused-attention.html)
6. [NVIDIA Ampere Architecture In-Depth](https://developer.nvidia.com/blog/nvidia-ampere-architecture-in-depth/)
7. Agrawal et al., [SARATHI: Efficient LLM Inference by Piggybacking Decodes with Chunked Prefills](https://arxiv.org/abs/2308.16369)

### 延伸阅读

8. [KV Caching by Hand](https://iaee.substack.com/p/kv-caching-by-hand)
9. [FlashAttention - Tri Dao | Stanford MLSys #67](https://www.youtube.com/watch?v=gMOAud7hZg4)
10. [Flash Attention 原理详解（含代码讲解）](https://zhuanlan.zhihu.com/p/676655352)
11. [Making Deep Learning Go Brrrr From First Principles](https://horace.io/brrr_intro.html)
12. [Hugging Face Flash Attention](https://huggingface.co/docs/text-generation-inference/conceptual/flash_attention)

<details class="image-credits" data-pagefind-ignore>
<summary>配图来源与许可</summary>

1. Rémi Ouazan Reboul、Arthur Zucker、Luc Georges（Hugging Face），[Continuous batching](https://huggingface.co/blog/continuous_batching#kv-cache)，[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)。[原图](/images/llm-series/sourced/huggingface-kv-cache.png)。本图添加中文标注。
2. Joshua Ainslie 等，[GQA，Figure 2](https://arxiv.org/html/2305.13245v3#S2.F2)，添加中文标注，[查看原图](/images/llm-series/sourced/mt-gqa-architecture-original.png)。原图采用 CC BY 4.0 许可。

</details>
