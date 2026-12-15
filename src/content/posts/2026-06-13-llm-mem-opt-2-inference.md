---
title: 大模型显存（四）：如何估算推理显存并排查显存不足
published: 2026-06-13
description: 以 Llama-3-8B 为例，分析模型在 Prefill 和 Decode 阶段如何更新 KV Cache，推导权重、缓存和临时张量的显存占用，并结合 vLLM 的配置排查推理时的显存不足问题。
category: Deep Learning
tags:
- llm
- memory
- llm-memory-optimization-series
- inference
- kv-cache
draft: false
---

上一篇[微调时怎样节省显存](/posts/2026-06-16-llm-mem-opt-5-sft/)讨论了训练过程中各类张量的显存占用。模型部署后，推理过程不再需要保存梯度和优化器状态。不过，即使显卡能容纳全部模型权重，推理时仍可能出现显存不足（Out of Memory，OOM）的问题。

以 Llama-3-8B 为例，采用 BF16 存储全部权重需要约 14.96 GiB 显存。如果将模型部署在一张显存为 16 GiB 的显卡上，加载权重后还有约 1 GiB 的可用空间。然而，当上下文长度达到 8,192 个 token 时，仅缓存各层的 Key 和 Value 就需要 1 GiB。扣除这两项后，剩余的约 43.5 MiB 还要容纳计算过程中产生的临时张量。

要判断这张显卡能否支持 8K 上下文推理，我们需要弄清楚哪些张量会随着上下文增长，哪些张量只在某个计算阶段占用显存。下面从一次文本生成的过程出发，通过[单头注意力的计算示例](#cache-computation)说明 KV Cache 的复用原理，再根据 [Llama-3-8B 的参数量](#1-模型参数从矩阵数到精确总数)和各阶段的张量形状估算显存需求。关于模型如何处理输入、如何根据 logits 选出下一个 token，可以分别参考 [Transformer Decoder 入门](/posts/2024-04-13-text-generator-with-transformer-decoder/)和[解码策略](/posts/2026-05-16-llm-decoding-strategies/)。

<span id="0-先说明模型和计算边界"></span>

<span id="0-示例模型与计算假设"></span>

<span id="0-先确定模型版本和计算条件"></span>

## 0. 示例模型的配置与显存估算条件

本文以原版 Meta Llama-3-8B 为例，假设模型权重和 KV Cache 均采用 BF16 格式，并且全部存放在同一张显卡上。该版本支持的最大上下文长度为 8,192 个 token。为比较不同序列长度下的缓存容量，后文还会按相同的模型结构外推至 32K 和 128K。

估算时还需要区分缓存中的有效数据量和引擎实际分配的显存。例如，[Meta 的示例代码](https://github.com/meta-llama/llama3#inference)会按照最大序列长度和最大批量预先分配缓存。即使当前请求很短，预留的空间也已占用显存。我们先计算有效数据量，再分析不同分配策略带来的额外开销。

沿用[显存基础中的单位约定](/posts/2026-06-12-llm-mem-opt-1-fundamentals/#1-bitbytegb-与-gib)，用 $\Psi$ 表示参数总量，$M$ 表示占用的字节数。$b_w$、$b_{kv}$ 和 $b_a$ 分别表示权重、KV Cache 和临时张量中每个元素占用的字节数。下文统一用 GiB 比较各项显存占用，$1\text{ GiB}=2^{30}$ 字节。

<span id="prefill-decode-flow"></span>

<span id="1-一次生成先做-prefill再做-decode"></span>

## 1. Prefill 和 Decode 阶段如何建立和更新 KV Cache

假设一段提示词经分词后包含 3 个 token，模型接下来要生成第 4 个和第 5 个 token。虽然两次预测只相隔一步，但模型处理的输入不同。

- **预填充（Prefill）**。模型并行处理提示词中的 3 个 token，在每一层缓存这 3 个位置对应的 K 和 V，再根据第 3 个位置输出的 logits 选出第 4 个 token。
- **解码（Decode）**。模型以第 4 个 token 作为输入，在每一层计算当前位置的 K 和 V，并将它们追加到前 3 个位置的缓存中。模型利用这 4 个位置的信息预测第 5 个 token。

模型在 Prefill 阶段预测第 4 个 token，直到下一轮 Decode 才会缓存它的 K 和 V。下图以英文句子为例，展示了一轮 Decode 中模型读取和写入缓存的过程。

<!-- concept-figure:kv-prefill-decode -->

![模型复用前 7 个位置的 K 和 V，追加 will 的 K 和 V，再根据 8 个位置的信息预测 be](/images/llm-series/foundation-kv-cache-zh.svg)

本轮解码的输入是 `will`。模型复用前 7 个位置的 K 和 V（蓝色区域），并将 `will` 对应的 K 和 V（橙色区域）追加到缓存中。如绿色区域中的公式所示，模型将 `will` 的 Query 分别与这 8 个位置的 Key 做点积，经缩放和 softmax 归一化后得到注意力权重，再对相应的 Value 加权求和。模型根据当前位置的输出预测出下一个 token `be`，在下一轮处理 `be` 时才会缓存它的 K 和 V。

图中展示了单个请求的一个注意力头，$d_h$ 表示头维度。设历史缓存长度为 $n$，则本轮 Query 的形状为 $[1,1,d_h]$，更新后 K 和 V 的形状均为 $[1,n+1,d_h]$。因此，常规 Decode 每轮虽然只为一个新位置计算 Query，但这个 Query 需要访问的 K 和 V 会随着生成过程不断增加。

<!-- /concept-figure:kv-prefill-decode -->

这种输入形状上的差异也会影响推理速度。处理较长的提示词时，Prefill 阶段可以通过大规模矩阵乘法并行计算多个位置，通常能较充分地利用 GPU 算力。小批量 Decode 每步只处理少量新位置，却仍需读取模型权重和历史缓存，因此更容易受到显存带宽的限制。[SARATHI 论文](https://arxiv.org/abs/2308.16369)讨论了如何结合这两类计算的特点调度请求。评估调度效果时，可以分别测量首个 token 的延迟、后续每个 token 的生成延迟以及系统的整体吞吐量。

上述过程有一个关键前提，即追加 `will` 之后，前 7 个位置在各层的 K 和 V 仍与追加之前相同。要理解这一点，需要从因果注意力的计算过程说起。

<a id="cache-computation"></a>

<span id="6-计算原理kv-cache-与-flashattention"></span>

<span id="2-kv-cache-为什么能复用历史结果"></span>

## 2. 因果注意力如何保证历史 K 和 V 可以复用

为了说明缓存的更新过程，我们只考虑 Decoder 某一层中的单个注意力头，暂时省略批次维度、多头拼接、位置变换和输出投影。

<span id="61-kv-cache-的前向更新"></span>

<span id="611-先分清-k-与-w_k"></span>

<span id="611-key-向量与投影权重"></span>

<span id="21-key-向量与投影权重"></span>

### 2.1 从投影矩阵到每个位置的 Key 和 Value 向量

设第 $t$ 个位置在当前注意力层的输入为行向量 $h_t\in\mathbb R^{1\times d}$，其中 $d$ 为隐藏维度，$d_h$ 为单个注意力头的维度。将输入映射到 Query、Key 和 Value 的三个投影矩阵具有相同的形状。

$$
W_Q,W_K,W_V\in\mathbb R^{d\times d_h}.
$$

将当前输入分别与这三个矩阵相乘，得到

$$
q_t=h_tW_Q,\qquad k_t=h_tW_K,\qquad v_t=h_tW_V.
$$

以 Key 为例，$W_K$ 是模型在训练过程中学到的投影矩阵，同一个注意力头在所有位置都使用这组参数。$k_t$ 则是第 $t$ 个位置的投影结果，取决于当前位置的输入。每处理一个新位置，模型就将 $k_t$ 和 $v_t$ 分别追加到缓存矩阵 $K$ 和 $V$ 的末尾。因此，随序列长度增长的是两个缓存矩阵的行数，投影矩阵的形状始终不变。

在 Llama 中，模型还会根据位置编号，用 RoPE 对 Query 和 Key 进行旋转。由于写入缓存的是旋转后的 Key，复用缓存时也需要保证对应的位置编码一致。

<span id="612-为什么历史结果可以复用"></span>

<span id="22-为什么历史结果可以复用"></span>

### 2.2 因果掩码与缓存的逐层更新

以上图中的 `ject` 为例。因果掩码限制了它能访问的范围，使其只能关注自身及之前的位置。即使随后追加了 `will`，`ject` 在第一层能够访问的输入仍然相同，因此第一层的输出也保持不变。相同的推理可以逐层延续下去。只要模型权重、输入前缀和位置编码保持一致，并且在推理时关闭了 dropout 等随机操作，后续层计算出的历史 K 和 V 也就可以直接复用。

假设模型已经处理了前 $t-1$ 个 token，当前层中该注意力头缓存的两个矩阵分别为

$$
K_{1:t-1},V_{1:t-1}\in\mathbb R^{(t-1)\times d_h}.
$$

处理第 $t$ 个 token 时，模型只需为新位置计算 $q_t,k_t,v_t$，并沿序列维度将 $k_t$ 和 $v_t$ 追加到对应的缓存矩阵中。

$$
K_{1:t}=\begin{bmatrix}K_{1:t-1}\\k_t\end{bmatrix},\qquad
V_{1:t}=\begin{bmatrix}V_{1:t-1}\\v_t\end{bmatrix}.
$$

由于前 $t-1$ 个位置的输出保持不变，只需用当前的 $q_t$ 与更新后的缓存计算第 $t$ 行注意力。

$$
s_t=\frac{q_tK_{1:t}^{\top}}{\sqrt{d_h}}+M_t
\in(\mathbb R\cup\{-\infty\})^{1\times t},\qquad
 a_t=\operatorname{softmax}(s_t),\qquad
 o_t=a_tV_{1:t}\in\mathbb R^{1\times d_h}.
$$

其中，$s_t$ 表示 $q_t$ 与各个 Key 的点积经过缩放并加上掩码 $M_t$ 后得到的分数。掩码在允许访问的位置取 0，在需要屏蔽的位置取 $-\infty$。单步 Decode 时，缓存中通常只包含历史位置和当前位置。批量处理时，还需要排除补齐的 token 和预分配但尚未写入的缓存位置。

softmax 沿序列维度将分数归一化，使各位置的权重之和为 1。第 $j$ 个位置的权重为 $a_{t,j}=e^{s_{t,j}}/\sum_k e^{s_{t,k}}$。例如，对分数 $[0,\log 2]$ 逐项取指数得到 $[1,2]$，再除以指数之和 3，就得到权重 $[1/3,2/3]$。实际计算时，通常会先从每个分数中减去该行的最大值，以避免指数运算溢出。

最后，模型按照这些权重对各位置的 Value 向量进行加权求和，得到该注意力头的输出 $o_t$。经过后续网络和词表投影后，模型才能根据输出的 logits 预测下一个 token。注意力计算的完整定义见 [Transformer 原论文](https://arxiv.org/abs/1706.03762)。

<span id="613-一个可以逐步核算的例子"></span>

<span id="613-三个位置的单头注意力算例"></span>

<span id="23-三个位置的单头注意力算例"></span>

### 2.3 单头注意力算例：复用前两个位置的缓存计算第三个位置的输出

为了便于手算，设隐藏维度和头维度均为 2，即 $d=d_h=2$。三个位置的输入向量及其共用的投影矩阵分别为

$$
h_1=[1,0],\qquad h_2=[0,1],\qquad h_3=[1,1],
$$

$$
W_Q=\begin{bmatrix}1&0\\0&1\end{bmatrix},\qquad
W_K=\begin{bmatrix}1&0\\0&2\end{bmatrix},\qquad
W_V=\begin{bmatrix}1&1\\1&0\end{bmatrix}.
$$

将 $h_1$ 和 $h_2$ 分别与 $W_K$、$W_V$ 相乘，得到前两个位置的缓存矩阵

$$
K_{1:2}=\begin{bmatrix}1&0\\0&2\end{bmatrix},\qquad
V_{1:2}=\begin{bmatrix}1&1\\1&0\end{bmatrix}.
$$

处理第三个位置时，将 $h_3$ 分别与三个投影矩阵相乘，得到 $q_3=[1,1]$、$k_3=[1,2]$ 和 $v_3=[2,1]$。将 $k_3$ 和 $v_3$ 追加到缓存后，两个矩阵更新为

$$
K_{1:3}=\begin{bmatrix}1&0\\0&2\\1&2\end{bmatrix},\qquad
V_{1:3}=\begin{bmatrix}1&1\\1&0\\2&1\end{bmatrix}.
$$

第三个位置可以关注全部三个位置，因此这一行的掩码均为 0。$q_3$ 与三个 Key 的点积依次为 1、2 和 3。将点积除以 $\sqrt{2}$ 并做 softmax 归一化，得到注意力权重，再对三个 Value 向量加权求和，得到输出。

$$
s_3=\frac{[1,2,3]}{\sqrt2},\qquad
 a_3\approx[0.140029,\ 0.283995,\ 0.575975],
$$

$$
o_3=a_3V_{1:3}
\approx[1.575975,\ 0.716005].
$$

利用三个权重之和为 1 这一性质，可以直接核对输出向量的两个分量。三个 Value 的第一维分别为 1、1、2，因此第一维的加权和为 $1+a_{3,3}\approx1.575975$。第二维分别为 1、0、1，对应的加权和为 $1-a_{3,2}\approx0.716005$。

如果一次性处理这三个位置，完整的注意力分数矩阵包含 $3\times3$ 个元素。因果掩码会屏蔽前两行中的第三列，因此追加第三个位置不会影响前两行的结果。第三行参与计算的 Query、Key 和 Value 与逐步解码时完全相同，这也解释了为什么复用缓存只计算第三行，就能得到与整段前向计算相同的输出。

<span id="614-缓存的收益与边界"></span>

<span id="614-缓存的计算收益与复用条件"></span>

<span id="614-缓存省了多少计算什么时候会失效"></span>

<span id="24-缓存省了多少计算什么时候会失效"></span>

### 2.4 KV Cache 对单步计算量的影响及其复用条件

对于单层中的一个注意力头，如果每生成一个 token 都重新计算长度为 $t$ 的整段序列，注意力计算量为 $O(t^2d_h)$。使用 KV Cache 后，每步只需计算新增的一行，注意力计算量降至 $O(td_h)$。历史位置的投影和前馈网络也无需重复计算。之所以仍有一个与 $t$ 成正比的开销，是因为当前 Query 需要与全部 $t$ 个 Key 比较，并对对应的 Value 加权求和。缓存这些向量所需的显存将在[第 4 节](#2-kv-cache缓存哪些对象数哪些头)中推导。

如果用户修改了提示词中间的某个词，从首个发生变化的 token 开始，后续位置能够访问的上下文就可能发生变化，因此通常要从该位置起重新计算缓存。更换模型权重或调整位置编码时，也需要重新确认原有缓存的适用范围。具体的缓存形状和更新流程见 [Hugging Face Caching 文档](https://huggingface.co/docs/transformers/v4.57.1/en/cache_explanation)。

<details markdown="1">
<summary>为什么 KV Cache 通常只保存 Key 和 Value？</summary>

在上面的例子中，计算第三行注意力只需要 $q_3$ 和三个位置的 K、V。后续位置不会再使用 $q_1$ 和 $q_2$，因此无须长期缓存它们。

</details>

<span id="1-模型参数从矩阵数到精确总数"></span>

<span id="1-llama-3-8b-的参数量与权重显存"></span>

<span id="3-llama-3-8b-的参数量与权重显存"></span>

## 3. 根据 Llama-3-8B 的模型结构估算权重显存

<span id="11-结构和符号"></span>

<span id="11-一个-token-会经过哪些层"></span>

<span id="31-一个-token-会经过哪些层"></span>

### 3.1 从输入嵌入到词表投影的参数分布

在估算缓存占用之前，我们先确定模型权重需要多少显存。Llama-3-8B 的嵌入层根据 token ID 查找对应的 $d$ 维向量。这个向量依次经过 $L$ 个 Transformer block 和最后一层 RMSNorm，再由输出层（LM head）投影为 $V$ 个词表分数。

每个 block 都包含注意力层、前馈网络（FFN）和归一化层。由于各个 block 的结构相同，我们只需计算一个 block 的参数量，乘以层数后再加上嵌入层、末层归一化和词表投影的参数量。下表中的 $d_h$ 表示单个注意力头的维度。为方便计算词表矩阵的参数量，本节用 $V$ 表示词表大小，前文注意力公式中的 $V$ 则表示 Value 矩阵。

| 超参数 | 符号 | Llama-3-8B 的值 |
|--------|------|----------------|
| Transformer 层数 | $L$ | 32 |
| 隐藏维度 | $d$ | 4,096 |
| query 头数 | $n_h$ | 32 |
| KV 头数 | $n_{kv}$ | 8 |
| 每头维度 | $d_h$ | 128，且 $n_hd_h=d$ |
| FFN 中间维度 | $d_{ff}$ | 14,336 |
| 词表大小 | $V$ | 128,256 |

根据 [Meta 的模型配置](https://github.com/meta-llama/llama-models/blob/main/models/sku_list.py)和[模型实现](https://github.com/meta-llama/llama3/blob/main/llama/model.py)，输入嵌入层和输出层的权重矩阵彼此独立，计算参数总量时需要将两者都计入。各线性层均不含偏置项，RMSNorm 只包含 $d$ 个可训练的缩放参数。RoPE 使用的频率等缓冲数据不计入可训练参数。

<span id="12-注意力与-ffn"></span>

<span id="12-逐个数注意力和-ffn-的权重矩阵"></span>

<span id="32-逐个数注意力和-ffn-的权重矩阵"></span>

### 3.2 单个 Transformer block 的参数量

下表按「输入维度 × 输出维度」列出每个矩阵的形状。PyTorch 的 `Linear.weight` 按「输出维度 × 输入维度」存储权重，两种表示对应的参数个数相同。由于 K 和 V 只有 8 个头，它们的投影宽度为 $8\times128=1024$，恰好是 Query 投影宽度的四分之一。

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

表中 FFN 一项包含三个矩阵，这与 Llama 采用的 SwiGLU 结构有关。对于输入行向量 $h$，前馈网络的计算过程可以写为

$$
\operatorname{FFN}(h)=[\operatorname{SiLU}(hW_{\mathrm{gate}})\odot(hW_{\mathrm{up}})]W_{\mathrm{down}}.
$$

$W_{\mathrm{gate}}$ 和 $W_{\mathrm{up}}$ 分别将输入从 $d$ 维投影到 $d_{ff}$ 维。门控分支经 SiLU 激活后与另一分支逐元素相乘（$\odot$），最后由 $W_{\mathrm{down}}$ 将结果投影回 $d$ 维。因此，三个矩阵的参数量均为 $dd_{ff}$。

<span id="13-别漏掉-embeddinglm-head-与最后一个-norm"></span>

<span id="13-词表矩阵末层-rmsnorm-与总参数量"></span>

<span id="13-加上词表矩阵和末层-rmsnorm得到总参数量"></span>

<span id="33-加上词表矩阵和末层-rmsnorm得到总参数量"></span>

### 3.3 模型总参数量与 BF16 权重的显存占用

将单个 block 的参数量乘以 32，得到所有 Transformer block 的参数总量 6,979,584,000。输入嵌入层和词表投影层各有 $Vd=525,336,576$ 个参数，末层 RMSNorm 还有 4,096 个缩放参数。将这几项相加，得到

$$
\begin{aligned}
\Psi
&=2Vd+L\left(2dn_hd_h+2dn_{kv}d_h+3dd_{ff}+2d\right)+d\\
&=8{,}030{,}261{,}248
\end{aligned}
$$

当模型权重完整地存放在一张显卡上，并且每个参数均占用 $b_w$ 字节时，权重占用的显存为 $M_w=\Psi b_w$。对于 BF16，$b_w=2$，因此有

$$
M_w=2\Psi=16{,}060{,}522{,}496\text{ bytes}
\approx16.0605\text{ GB}\approx14.9575\text{ GiB}
$$

从参数分布来看，单个 block 约有 2.18 亿个参数，其中 FFN 约有 1.76 亿个，占比为 **80.8%**。如果将统计范围扩大到整个模型，两个词表矩阵合计约 10.51 亿个参数也会计入分母，因此 FFN 的占比降至 **70.2%**。

<span id="14-位宽换算与编码本体"></span>

<span id="14-不同位宽下的权重数据大小"></span>

<span id="34-不同位宽下的权重数据大小"></span>

### 3.4 不同存储精度下的权重显存对比

| 存储格式 | 每个参数占用的字节数 | Llama-3-8B 权重编码占用的显存（GiB） |
|----------|-----------|------------------------|
| FP32 | 4 | 29.9151 |
| BF16 / FP16 | 2 | 14.9575 |
| FP8 / INT8 | 1 | 7.4788 |
| 打包 INT4 | 0.5 | 3.7394 |

表中各项均由实际参数量 $8{,}030{,}261{,}248$ 乘以对应的字节数得到。例如，采用 INT4 存储时，一个字节可以容纳两个参数，因此仅存储权重编码约需 3.74 GiB。

实际部署量化模型时，还需要存储缩放系数（scale）。部分量化方案会额外保存零点（zero-point），或让部分层保留较高精度。如果采用混合精度、模型分片或 CPU 卸载（offload），应按每张显卡实际存放的张量分别计算。对于 MoE 模型，已经加载到显存中的专家权重即使未参与当前 token 的计算，也需要计入显存占用。

<span id="2-kv-cache缓存哪些对象数哪些头"></span>

<span id="2-kv-cache-的内容与容量计算"></span>

<span id="4-kv-cache-的内容与容量计算"></span>

## 4. 根据 KV 头数和序列长度计算缓存容量

<span id="21-缓存省掉的是历史位置的重复前向"></span>

<span id="21-复用历史位置的-kv"></span>

<span id="21-缓存前文的-k-和-v省掉重复计算"></span>

<span id="41-缓存前文的-k-和-v省掉重复计算"></span>

### 4.1 从投影矩阵的宽度确定每个位置的缓存量

[第 2 节的算例](#cache-computation)只涉及一个注意力头。对于 Llama-3-8B，上一节的参数表已经给出了每个位置需要缓存的数据量。$W_K$ 和 $W_V$ 的输出宽度均为 1,024，因此每个位置在每一层分别保存 1,024 个 Key 元素和 1,024 个 Value 元素。按每头 128 维换算，恰好对应 8 组 K/V。若按 32 个 Query 头估算，就会得到实际缓存量的 4 倍。

<span id="22-mhagqamqa-对应不同-kv-头数"></span>

<span id="42-mhagqamqa-对应不同-kv-头数"></span>

### 4.2 MHA、GQA 和 MQA 中的 KV 共享方式

| 机制 | 关系 | 含义 |
|------|------|------|
| MHA（Multi-Head Attention） | $n_{kv}=n_h$ | 每个 Query 头独享一组 K/V |
| GQA（Grouped-Query Attention） | 常见为 $1<n_{kv}<n_h$ | 同一组内的 Query 头共享一组 K/V |
| MQA（Multi-Query Attention） | $n_{kv}=1$ | 所有 Query 头共享一组 K/V |

[GQA 论文](https://arxiv.org/abs/2305.13245)将 $n_h$ 个 Query 头平均划分为 $n_{kv}$ 组，每组中的 $n_h/n_{kv}$ 个 Query 头共享一组 K/V。当每组只有一个 Query 头时，这一结构对应 MHA。当所有 Query 头都属于同一组时，则对应 MQA。

<span id="23-从形状推导容量"></span>

![同样有 8 个查询头，MHA、GQA 和 MQA 分别使用 8 组、4 组和 1 组键值头。](/images/llm-series/annotated/mt-gqa-zh.webp)

如图所示，三种结构均包含 8 个 Query 头（蓝色），但从左至右分别使用 8 组、4 组和 1 组 Key（红色）与 Value（黄色）。在层数、序列长度、头维度及存储精度相同的条件下，三者的 KV Cache 容量之比为 $8:4:1$。

在图中的 GQA 结构中，每两个 Query 头共享一组 K/V，而 Llama-3-8B 中每组包含 $32/8=4$ 个 Query 头。由于同组的 4 个 Query 头仍需分别计算注意力分数，**估算 KV Cache 时使用 8 个 KV 头，估算完整分数矩阵时则使用 32 个 Query 头**。如果某个实现为了计算方便，将 K 和 V 临时展开到 32 个头，这部分额外的显存占用应计入临时工作区。

<span id="23-按层数头数和-token-数计算-kv-大小"></span>

<span id="43-按层数头数和-token-数计算-kv-大小"></span>

### 4.3 等长请求和变长请求的 KV Cache 容量公式

假设当前有 $B$ 个请求，每个请求已处理 $T$ 个 token。对于每一层，模型在每个位置保存 $n_{kv}$ 组 K/V，每组中的 Key 和 Value 都是 $d_h$ 维向量。因此，单层 K 和 V 的形状均为 $[B,T,n_{kv},d_h]$。

将四个维度的长度相乘，得到单层 K 的元素总数。每个元素占用 $b_{kv}$ 字节，V 与 K 占用相同的空间。假设 $L$ 层的配置相同，完整缓存所需的字节数为

$$
M_{\text{KV,logical}}=2L n_{kv}d_h b_{kv}BT
$$

实际服务中，各个请求的缓存长度通常不同。记第 $i$ 个请求的缓存长度为 $T_i$，将上式中的 $BT$ 替换为所有请求的缓存长度之和，即可得到

$$
M_{\text{KV,logical}}=2L n_{kv}d_h b_{kv}\sum_{i=1}^{B}T_i
$$

这里的 $T_i$ 指**已经写入缓存的 token 数量**。在第 1 节的例子中，模型处理了 3 个输入 token 并选出第 4 个 token 时，第 4 个位置尚未参与前向计算，因此 $T_i$ 仍然等于 3。

上式假设各个请求独立保存完整历史。如果实现中将所有请求补齐到最长序列的长度 $T_{\max}$，实际需要为 $BT_{\max}$ 个位置分配空间。采用滑动窗口时，只需统计仍保留在窗口内的位置。如果各层的缓存配置不同，则需要逐层计算后求和，量化缓存还应额外计入缩放系数。

<span id="24-具体数字权重和-kv-必须用同一单位"></span>

<span id="24-llama-3-8b-的-kv-容量算例"></span>

<span id="44-llama-3-8b-的-kv-容量算例"></span>

### 4.4 Llama-3-8B 在不同上下文长度和并发数下的缓存占用

将 Llama-3-8B 的 32 层、8 个 KV 头和 128 维头向量代入上式。采用 BF16 存储时，每个元素占 2 字节，因此每缓存一个 token 需要的显存为

$$
2\times32\times8\times128\times2=131{,}072\text{ bytes}=128\text{ KiB}
$$

| 单个请求的缓存长度 $T$ | 有效 KV 数据量 | 相对于 BF16 权重的占比 | BF16 权重与缓存合计 |
|--------------|---------|-------------------|----------------------|
| 512 | 64 MiB | 0.42% | 15.0200 GiB |
| 2,048 | 256 MiB | 1.67% | 15.2075 GiB |
| 4,096 | 512 MiB | 3.34% | 15.4575 GiB |
| 8,192 | 1 GiB | 6.69% | 15.9575 GiB |
| 32,768（外推） | 4 GiB，约 4.2950 GB | 26.74% | 18.9575 GiB |
| 131,072（外推） | 16 GiB，约 17.1799 GB | 106.97% | 30.9575 GiB |

表中最后两行是按相同模型架构外推的结果。由于每个 token 对应的缓存量固定为 128 KiB，序列长度每增加一倍，缓存占用也随之翻倍，而模型权重占用的显存保持不变。

当同一个模型副本同时处理多个独立请求时，模型权重只需要存储一次，KV Cache 则要按所有请求的缓存长度之和计算。例如，8 个请求分别缓存了 8K 个 token，缓存总量为 8 GiB，加上模型权重后共占用约 22.96 GiB 显存。

<span id="3-逻辑缓存不等于实际分配量"></span>

<span id="3-kv-的有效内容与实际分配空间"></span>

<span id="3-缓存只有这么多内容为什么实际占用更大"></span>

<span id="5-缓存只有这么多内容为什么实际占用更大"></span>

## 5. 从有效缓存量到引擎实际分配的显存

<span id="31-静态缓存与分页尾块"></span>

<span id="31-预留空间和没填满的分页块也占显存"></span>

<span id="51-预留空间和没填满的分页块也占显存"></span>

### 5.1 静态预分配与分页缓存的空间开销

如果采用静态缓存，为每个请求预留 8K 个位置，那么即使请求只包含 17 个 token，引擎也会为它分配完整的 8K 缓存。分页缓存将显存划分为固定大小的块，随着序列增长按需分配，从而减少预留空间。

假设每个块可以存储 $P$ 个 token 的 K 和 V，各请求独立分配缓存。长度为 $T_i$ 的请求需要 $\lceil T_i/P\rceil$ 个块，因此所有请求已分配的缓存块共占用

$$
M_{\text{KV,blocks}}=2L n_{kv}d_h b_{kv}
\sum_i P\left\lceil\frac{T_i}{P}\right\rceil
$$

例如，每个块可以容纳 16 个 token，长度分别为 17 和 33 的两个请求就需要 2 个和 3 个块。虽然两个请求合计只有 50 个 token，引擎却需要分配 $5\times16=80$ 个位置。按前文每个 token 占用 128 KiB 计算，有效数据量为 6.25 MiB，已分配的缓存块共占 10 MiB，差额来自两个请求末尾尚未填满的块。

[PagedAttention](https://arxiv.org/abs/2309.06180) 允许将同一请求的缓存块存放在不连续的物理地址上。按需分配时，每个请求只有最后一块可能存在空闲位置，因此 $B$ 个请求最多空出 $B(P-1)$ 个位置。对于同一请求的多个候选序列，引擎还可以让它们共享已有的缓存块，直到某个序列需要修改共享块时才复制该块，这种做法称为写时复制（copy-on-write）。

还需要区分分配给请求的缓存块和引擎管理的整个缓存池。部分引擎在启动时就会预留一批缓存块，并为页表等元数据分配空间。请求结束后，释放的块会回到缓存池供其他请求复用，因此进程占用的显存可能保持不变。

<span id="32-前缀共享有条件"></span>

<span id="32-前缀共享的条件"></span>

<span id="32-什么情况下能共享前缀缓存"></span>

<span id="52-什么情况下能共享前缀缓存"></span>

### 5.2 多个请求共享前缀缓存的条件

以多个请求共用同一段系统提示词为例。开启前缀缓存后，如果模型、位置编码以及其他影响 K 和 V 的配置一致，引擎就能复用公共前缀中 token 完全相同的完整缓存块。各请求中不同的用户问题仍需分别缓存。统计实际显存占用时，共享的物理块只计一次。[vLLM 的前缀缓存设计](https://docs.vllm.ai/en/v0.9.1/design/v1/prefix_caching.html)介绍了引擎如何识别和复用这些块。

<span id="33-多卡不能无条件除以卡数"></span>

<span id="33-多卡部署中的缓存分片与复制"></span>

<span id="33-多张卡怎样分缓存什么时候还会复制"></span>

<span id="53-多张卡怎样分缓存什么时候还会复制"></span>

### 5.3 不同并行策略下的单卡缓存占用

- **张量并行（TP）** 通常按注意力头切分 KV Cache。例如，将 8 个 KV 头均匀分配到 4 张显卡上，每张卡只需缓存 2 个头的 K 和 V。如果显卡数量超过 KV 头数，部分引擎会在多张卡上复制相同的 KV 头，另一些引擎则不支持这种配置。
- **流水线并行（PP）** 按模型层切分，每张卡只缓存分配给它的层。各卡负责的层数或通信缓冲区大小不同，峰值显存占用也会有差异。
- **数据并行（DP）** 通过不同的模型副本处理不同请求。单独使用 DP 时，每个副本都保存完整的模型权重，缓存占用则取决于该副本处理的请求数和各请求的序列长度。

因此，在多卡部署中，可以将第 4 节公式中的层数、KV 头数和请求长度替换为每张卡实际承担的数值，分别计算各卡的缓存占用。权重、临时工作区和通信缓冲区还需根据各自的分配方式单独估算。

<span id="4-prefill-与-decode临时工作区为何差这么多"></span>

<span id="4-prefill-与-decode-的临时工作区"></span>

<span id="6-prefill-与-decode-的临时工作区"></span>

## 6. Prefill 和 Decode 阶段的临时显存占用

<span id="41-从形状看差别"></span>

<span id="41-两个阶段的张量形状"></span>

<span id="41-prefill-一次处理一段decode-通常只处理一个-token"></span>

<span id="61-prefill-一次处理一段decode-通常只处理一个-token"></span>

### 6.1 本轮输入长度如何影响临时张量的形状

权重和 KV Cache 需要跨多次前向计算保存，而临时张量通常只在当前算子或当前层的计算过程中使用。设每个请求在本轮新处理 $S$ 个位置，包含历史缓存和新增位置在内的 Key 总数为 $T$。对于一批等长请求，主要张量的形状如下。

| 计算过程中产生的张量 | 典型形状 | 影响显存占用的因素 |
|----------------|----------|----------|
| 隐藏状态 | $[B,S,d]$ | 本轮处理的 token 数 |
| Query | $[B,S,n_h,d_h]$ | Query 头数 |
| 新增的 Key 和 Value | 各为 $[B,S,n_{kv},d_h]$ | KV 头数 |
| FFN 的门控和上投影结果 | 各约为 $[B,S,d_{ff}]$ | 算子融合与内存复用方式 |
| 注意力分数矩阵 | $[B,n_h,S,T]$ | 是否完整存储分数矩阵及其存储精度 |
| 所有位置的 logits | $[B,S,V]$ | 是否只计算部分位置、是否分块计算 |

当模型一次性处理整段提示词且没有历史缓存时，$S=T$，因此注意力分数矩阵的元素个数与输入长度的平方成正比。常规单步 Decode 则只有 $S=1$，此时分数矩阵的大小随 $T$ 线性增长。分块 Prefill 会将长输入拆成多次处理，从而减小单次计算的 $S$，但处理完整段提示词后的缓存长度保持不变。推测解码一次可以验证多个候选位置，此时 $S$ 可能大于 1。

估算峰值显存时，关键在于确定同一时刻有哪些张量仍在使用。例如，关闭梯度记录后，上一层释放的临时空间可以供下一层复用，因此无须将每层的临时张量全部相加。采用融合算子后，有些中间结果甚至不需要单独写入显存。

<span id="42-几个能算的张量例子"></span>

<span id="42-分数矩阵ffn-与-logits-的容量算例"></span>

<span id="62-分数矩阵ffn-与-logits-的容量算例"></span>

### 6.2 注意力分数、FFN 中间结果和 logits 的显存占用对比

沿用前面的 32K 外推条件，设 $B=1$、$S=T=32768$、$n_h=32$。如果在 Prefill 阶段完整保存单层的注意力分数矩阵，并采用 BF16 存储每个分数（$b_a=2$ 字节），则该张量占用的显存为

$$
M_{\text{scores}}=Bn_hSTb_a
=32\times32768^2\times2\text{ bytes}
=64\text{ GiB}\approx68.7195\text{ GB}
$$

如果改用 FP32，相同形状的张量就需要 128 GiB。因果掩码虽然将上三角区域的分数设为 $-\infty$，但在稠密存储下，这些元素仍然占用相同的空间。

对于同样长度的输入，FFN 中一个形状为 $[1,32768,14336]$ 的 BF16 中间张量占用 0.875 GiB。与注意力分数矩阵相比，FFN 的中间维度固定为 14,336，因此该张量的大小只随输入长度线性增长。

词表投影的显存占用则取决于需要为多少个位置计算 logits。即使将输入缩短到 8K，保存全部位置的 BF16 logits 也需要 $8192\times128256\times2$ 字节，约为 1.9570 GiB。如果只需要预测下一个 token，就可以仅对最后一个位置做词表投影，将这部分显存占用降至 250.5 KiB。

<span id="43-flashattention-究竟省什么"></span>

<span id="43-flashattention-减少的中间存储"></span>

<span id="43-flashattention-省下的是哪些中间结果"></span>

<span id="63-flashattention-省下的是哪些中间结果"></span>

### 6.3 FlashAttention 如何减少注意力计算的中间存储

FlashAttention 将注意力分数矩阵划分为若干小块，每处理完一块就更新当前的注意力输出。这样一来，前文算例中占用 64 GiB 的完整分数矩阵以及对应的 softmax 权重矩阵都无须写入显存。模型权重、KV Cache 和 FFN 等其他算子使用的临时空间仍需计入显存预算。

在实际部署中，Prefill 和 Decode 可能使用不同的注意力内核，因此估算工作区大小时需要分别确认两个阶段是否完整保存了分数矩阵。分块计算如何得到与整行 softmax 相同的结果，可以参考下一篇的[在线合并算例](/posts/2026-06-14-llm-mem-opt-3-flashattention/#online-softmax)。

<span id="flashattention-的分块推导"></span>

#### 延伸阅读：FlashAttention 的分块计算与实现

<span id="62-flashattention-的分块前向"></span>

<span id="62-flashattention-怎样分块计算注意力"></span>

- [FlashAttention 的分块前向计算](/posts/2026-06-14-llm-mem-opt-3-flashattention/)介绍了如何逐块更新注意力输出。

<span id="621-gpu-内存层级"></span>

<span id="621-数据在显存和片上存储之间怎样搬运"></span>

- [GPU 存储层级](/posts/2026-06-14-llm-mem-opt-3-flashattention/#gpu-memory)解释了 HBM、寄存器和共享内存在计算过程中各自的作用。

<span id="622-传统-attention-计算回顾"></span>

<span id="622-先看完整保存中间矩阵的算法"></span>

- [标准注意力的矩阵计算](/posts/2026-06-14-llm-mem-opt-3-flashattention/#attention-definition)说明了完整分数矩阵为何会带来额外的显存读写。

<span id="623-在线-softmax无-mask-的前向合并"></span>

<span id="623-在线-softmax每次读一块怎样合成同一个结果"></span>

- [在线 softmax 的递推公式](/posts/2026-06-14-llm-mem-opt-3-flashattention/#online-softmax)推导了如何在合并分块时同步调整分子和分母。

<span id="624-causal-mask-与数值边界"></span>

<span id="624-因果掩码位置偏移与全遮蔽行"></span>

<span id="624-加上因果掩码后哪些位置该跳过"></span>

- [因果掩码与 CPU 参考代码](/posts/2026-06-14-llm-mem-opt-3-flashattention/#causal-mask)演示了如何处理位置偏移和整行被屏蔽的情况。

<span id="5-三种优化分别改变哪一项"></span>

<span id="5-权重kv-与工作区的优化方法"></span>

<span id="7-权重kv-与工作区的优化方法"></span>

## 7. 针对不同显存瓶颈选择推理优化方法

<span id="51-权重量化"></span>

<span id="71-权重量化"></span>

### 7.1 通过量化降低模型权重的存储开销

如果加载模型后显存余量已经很小，可以参考第 3.4 节的位宽对比，估算权重量化能释放多少空间。实际部署时还要考虑量化元数据、保留高精度的层以及反量化所需的临时空间，并结合目标任务评估推理速度和回答质量。

以 AWQ 为例，部署参数 `quantization="awq"` 指定了引擎加载量化权重的方式，因此需要使用已经完成 AWQ 量化的模型。KV Cache 和激活的存储精度由各自的配置决定。不同量化方法的实现可参考[量化进阶部分](/posts/2026-05-16-llm-quantization-guide/#advanced-quantization)。

<span id="52-kv架构数值分配三个方向"></span>

<span id="52-kv-头数存储精度与分配策略"></span>

<span id="72-kv-头数存储精度与分配策略"></span>

### 7.2 从模型结构、存储精度和分配方式优化 KV Cache

- **模型结构决定 KV 头数 $n_{kv}$**。在同样包含 32 个 Query 头的情况下，Llama-3-8B 采用 GQA，只需存储 8 组 K/V，缓存容量为同规格 MHA 的四分之一。
- **存储精度决定每个元素的字节数 $b_{kv}$**。将缓存从 BF16 改为 FP8 后，每个元素的存储开销从 2 字节降至 1 字节。在前文的 32K 算例中，缓存数据量相应地从 4 GiB 降至 2 GiB，缩放系数的开销另计。
- **分配方式影响缓存空间的利用率**。分页缓存减少了预留的空闲位置，前缀共享减少了多个请求之间的重复存储，两者都保留了每个独立位置原有的 K 和 V。

即使缓存以 FP8 存储，注意力内核也可以在计算时将数据转换为更高精度。具体部署时，应先确认设备和内核支持的格式，再评估缓存量化对输出质量的影响。[vLLM 0.9.1 的 KV 量化说明](https://docs.vllm.ai/en/v0.9.1/features/quantization/quantized_kvcache.html)列出了数据类型和缩放系数的配置方法。

<span id="53-工作区与调度"></span>

<span id="73-工作区与调度"></span>

### 7.3 通过分块 Prefill 控制单次计算的显存峰值

如果只有较长的输入会在 Prefill 阶段触发 OOM，可以先检查引擎是否保存了完整的注意力分数矩阵或全部位置的 logits。若临时张量仍然占用过多显存，可以采用分块 Prefill 限制每次处理的 token 数。减小分块通常能降低单次计算的临时显存需求，但也会增加调度次数，因此需要同时观察首个 token 的延迟、后续 token 的生成延迟和整体吞吐量。

<a id="6-从账本走到实测"></a>

<span id="7-从账本走到实测"></span>

<span id="7-显存估算与部署测试"></span>

<span id="7-先估算显存再上设备测试"></span>

<span id="8-先估算显存再上设备测试"></span>

## 8. 从显存估算到部署验证与 OOM 排查

<span id="71-先算单请求的确定小计"></span>

<span id="71-单请求的权重与-kv-大小"></span>

<span id="81-单请求的权重与-kv-大小"></span>

### 8.1 16 GiB 显卡能否支持单个 8K 请求

回到开头的部署场景。假设模型权重和 KV Cache 均采用 BF16 格式，在缓存了 8,192 个 token 后，这两项合计占用的显存约为

$$
M_w+M_{\text{KV,logical}}\approx(14.9575+1)\text{ GiB}=15.9575\text{ GiB}
$$

对于一张 16 GiB 的显卡，剩余的显存只有 $(16-15.9575)\times1024\approx43.5$ MiB。如果一次处理完整的 8K 输入，形状为 $[1,8192,4096]$ 的 BF16 隐藏状态张量就需要 64 MiB。**一旦这个张量与全部权重和 8K 缓存同时驻留在显存中，总占用就会超过 16 GiB。** 这也解释了为什么只计算权重和缓存会低估实际部署所需的显存。

<span id="72-一个有版本边界的引擎配置示意"></span>

<span id="72-vllm-091-配置示例"></span>

<span id="82-vllm-091-配置示例"></span>

### 8.2 vLLM 0.9.1 的上下文长度与显存预算配置

下面以相同架构的 Llama-3-8B-Instruct 为例，使用 vLLM 0.9.1 加载模型，并根据一段简短的提示词生成最多 32 个 token。运行示例需要相应的模型访问权限，以及支持 BF16 且显存充足的 GPU。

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

其中，`max_model_len=8192` 约束输入和输出的总长度。`gpu_memory_utilization=0.9` 表示引擎将单卡显存的 90% 作为预算，扣除权重和工作区等开销后，剩余空间才能分配给 KV Cache。对于 16 GiB 显卡，预算仅为 14.4 GiB，低于 BF16 权重所需的 14.96 GiB，因此上述配置需要更大容量的显卡。各参数的含义见 [vLLM 版本文档](https://docs.vllm.ai/en/v0.9.1/configuration/engine_args.html)。

Transformers 也提供了多种缓存和注意力实现，具体可参考[对应版本的优化指南](https://huggingface.co/docs/transformers/v4.51.3/en/llm_optims)。比较不同引擎的延迟和吞吐量时，应保持模型、存储精度、输入长度和并发数一致。

<a id="oom-checklist"></a>

<span id="73-容量计算器与-oom-排查"></span>

<span id="83-容量计算器与-oom-排查"></span>

### 8.3 估算显存需求并定位 OOM 的发生阶段

排查 OOM 时，可以先估算当前请求负载下权重和缓存需要多少显存，再根据报错发生的阶段判断还需要检查哪些临时张量。

<span id="可直接运行的计算器"></span>

<span id="权重与-kv-容量计算器"></span>

#### 权重与 KV Cache 的显存估算代码

下面的函数只依赖 Python 标准库，默认采用 Llama-3-8B 的单卡配置，假设权重完整加载，且各请求之间不共享缓存。`params` 和 `kv_heads` 分别表示实际参数量和 KV 头数，`weight_bytes` 和 `kv_bytes` 则分别表示权重和缓存中每个元素占用的字节数。

`lengths` 中的每个元素表示一个请求已经缓存的 token 数。如果用于部署前的容量规划，可以将每个请求的提示词长度与计划生成的 token 数相加，以此估算所需的缓存空间。两者之和应在模型支持的上下文长度范围内。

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

如果计算结果已经超过可用显存，可以根据占比较大的项目选择优化方法。缩短上下文或降低并发数可以减少缓存占用，量化权重、将模型分片到多张显卡或将部分权重卸载到 CPU 则可以减少单卡的权重占用。若扣除这两项后仍有余量，就需要进一步检查缓存池、临时张量和运行时的额外开销。

<span id="按失败时机定位"></span>

<span id="按-oom-发生阶段排查"></span>

#### 不同阶段出现 OOM 时的排查顺序

模型在加载过程中就出现 OOM，通常要先核对权重和加载期间的临时副本。如果模型已经生成了部分回答才报错，则应优先检查不断增长的 KV Cache。

| 报错时机或现象 | 优先检查的项目 | 排查方法 |
|----------------|--------------|----------|
| 模型加载时失败 | 常驻权重、临时副本、设备已有占用 | 核对参数量、权重精度、分片方式和可用显存 |
| 短提示词可以正常推理，长提示词触发 OOM | Prefill 工作区、logits、预分配的缓存 | 固定并发数，逐步增加输入长度并记录显存峰值 |
| 生成过程中或提高并发数后出现 OOM | 已缓存的 token 数、候选序列副本、缓存池容量 | 固定输入长度，分别增加生成长度和并发请求数 |
| 训练时在反向传播或首次参数更新时失败 | 前向保存的激活、梯度、延迟创建的优化器状态 | 分别测量前向传播、反向传播和首次更新时的显存峰值 |
| 请求结束后进程占用仍然较高 | 可复用的 KV 缓存池、分配器缓存、仍被引用的张量 | 对照缓存池统计与 allocated、reserved 指标，观察相同负载下显存占用是否持续增长 |

<span id="最小测试矩阵与记录要求"></span>

<span id="测试负载与测量记录"></span>

<span id="该用什么输入测试要记录哪些结果"></span>

#### 分别测量输入长度、生成长度和并发数的影响

为了区分三类因素对显存和推理速度的影响，可以在相同的模型与硬件环境下进行三组测试，每组只调整一个变量。

1. 固定输出长度和并发数，逐步增加输入长度，直到输入和输出的总长度接近上下文上限，记录 Prefill 阶段的显存峰值和首个 token 的延迟。
2. 固定输入长度和并发数，逐步增加生成长度，记录实际生成的 token 数、缓存池用量和后续每个 token 的生成延迟。
3. 固定输入和输出长度，将并发数提高到目标值，记录系统吞吐量和每张卡的显存峰值。使用束搜索（beam search）或并行采样时，还应计入候选序列的缓存占用。

为了复现测试结果，需要记录模型、驱动和引擎的版本，权重与缓存精度、并行方式、实际使用的注意力内核，以及是否启用了前缀缓存、分块 Prefill 和 CUDA Graph。初始化、预热和稳定运行阶段应分别测量。对于多进程引擎，需要记录实际执行计算的工作进程的显存占用，并在计时开始和结束时同步 GPU 上的异步操作。

在自己编写的 PyTorch 推理循环中，除了调用 `model.eval()` 切换到评估模式，还需要使用 `torch.no_grad()` 或 `torch.inference_mode()` [关闭梯度记录](https://docs.pytorch.org/docs/2.9/notes/autograd.html#locally-disabling-gradient-computation)，以免为反向传播额外保留中间张量。

在 [PyTorch 的显存统计](https://docs.pytorch.org/docs/2.9/notes/cuda.html#memory-management)中，`reserved` 表示分配器管理的显存，已经包含活跃张量占用的 `allocated`。调用 `empty_cache()` 可以将未使用的缓存块归还给系统，仍被引用的张量则需要等到引用释放后才能回收。比较这些指标与进程总占用时，还要考虑 PyTorch 分配器以外的显存分配。

如果错误发生在训练阶段，可以根据[训练状态与张量生命周期](/posts/2026-06-12-llm-mem-opt-1-fundamentals/#5-训练账本先写清配置再谈-16-字节)核算梯度、主权重和优化器状态的显存占用。[ZeRO](/posts/2026-06-15-llm-mem-opt-4-zero/)介绍了如何对模型状态进行分片，[SFT 与 LoRA](/posts/2026-06-16-llm-mem-opt-5-sft/)则分析了微调时如何通过调整微批次大小、序列长度和激活检查点来降低显存峰值。

<a id="7-小结"></a>

<span id="8-小结"></span>

<span id="9-小结"></span>

## 9. 如何判断推理中的显存瓶颈

对于采用 BF16 的 Llama-3-8B，模型权重固定占用约 14.96 GiB，每缓存一个 token 还需要 128 KiB。由此可以根据各请求的缓存长度估算常驻数据量。要进一步判断显卡能够支持的并发数，还需要考虑引擎的缓存分配策略，以及运行期间与缓存同时占用显存的临时张量。

当显存占用随着对话长度持续增加时，可以优先检查各请求的 KV Cache。如果峰值集中出现在处理长提示词的 Prefill 阶段，则应重点检查注意力分数矩阵和词表投影产生的 logits。

下一篇[大模型显存（五）：FlashAttention 如何通过分块计算减少显存占用](/posts/2026-06-14-llm-mem-opt-3-flashattention/)将以 32K 输入对应的 64 GiB 分数矩阵为例，推导如何在不保存完整矩阵的情况下计算注意力输出。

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

1. Rémi Ouazan Reboul、Arthur Zucker、Luc Georges（Hugging Face），[Continuous batching](https://huggingface.co/blog/continuous_batching#kv-cache)，[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)。根据原文的[解码示例](/images/llm-series/sourced/huggingface-kv-cache.png)重绘。
2. Joshua Ainslie 等，[GQA，Figure 2](https://arxiv.org/html/2305.13245v3#S2.F2)，添加中文标注，[查看原图](/images/llm-series/sourced/mt-gqa-architecture-original.png)。原图采用 CC BY 4.0 许可。

</details>
