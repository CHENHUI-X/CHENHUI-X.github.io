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

一张 16 GiB 显卡能加载 BF16 格式的 Llama-3-8B，为什么处理一条 8K 的提示词时，仍然可能出现显存不足（Out of Memory，OOM）？

上一篇[微调时怎样节省显存](/posts/2026-06-16-llm-mem-opt-5-sft/)讨论了训练时需要保存的梯度、优化器状态和激活。推理时不再更新参数，显存开销主要来自三部分。

| 显存用在哪里 | 哪些因素影响占用 | Llama-3-8B 的单请求示例 |
| --- | --- | --- |
| 模型权重 | 参数量和存储精度 | 加载 BF16 权重约需 14.96 GiB |
| 历史位置的 Key 和 Value（KV Cache） | 已处理的 token 数 | 缓存 8,192 个 token 需要 1 GiB |
| 计算时的临时张量 | 一次处理的 token 数和算子实现 | 一次处理 8,192 个 token 时，一份 BF16 隐藏状态就需要 64 MiB |

前两项合计约 15.96 GiB，只剩约 43.5 MiB。此时如果还要同时保存第三项，显存就会不足。**估算推理显存的关键是确定哪些数据会在同一时刻占用显存。**

下面先通过[一次注意力计算](#cache-computation)解释为什么缓存会随着对话变长，再从 [Llama-3-8B 的参数量](#1-模型参数从矩阵数到精确总数)推算各项占用。模型的前向计算和生成策略可分别参考 [Transformer Decoder 入门](/posts/2024-04-13-text-generator-with-transformer-decoder/)和[解码策略](/posts/2026-05-16-llm-decoding-strategies/)。

<span id="0-先说明模型和计算边界"></span>

<span id="0-示例模型与计算假设"></span>

<span id="0-先确定模型版本和计算条件"></span>

## 0. 示例模型的配置与显存估算条件

本文以原版 Meta Llama-3-8B 为例，权重和 KV Cache 均采用 BF16 格式，完整存放在一张显卡上。该版本的上下文长度上限为 8K（8,192 个 token），后文的 32K 和 128K 算例用于比较同一架构下序列长度对显存的影响。

缓存容量有两种常用的计算方式。按已经处理的 token 数计算，得到的是缓存中的有效数据量。按引擎为请求预留的位置数计算，得到的则是实际分配给请求的空间。例如，[Meta 的示例代码](https://github.com/meta-llama/llama3#inference)会根据最大批量和最大序列长度提前分配缓存，即使实际输入很短，这部分空间也已占用显存。

沿用[显存基础中的单位约定](/posts/2026-06-12-llm-mem-opt-1-fundamentals/#1-bitbytegb-与-gib)，用 $\Psi$ 表示参数总量，$M$ 表示占用的字节数。$b_w$、$b_{kv}$ 和 $b_a$ 分别表示权重、KV Cache 和临时张量中每个元素占用的字节数。下文统一用 GiB 比较各项显存占用，$1\text{ GiB}=2^{30}$ 字节。

<span id="prefill-decode-flow"></span>

<span id="1-一次生成先做-prefill再做-decode"></span>

## 1. Prefill 和 Decode 阶段如何建立和更新 KV Cache

以生成英文句子 `I am sure this project will be ...` 为例。假设分词器将 `project` 拆成 `pro` 和 `ject`，加上开头的 `<bos>`，截至 `ject` 共有 7 个 token。模型接下来依次生成 `will` 和 `be`。

| 阶段 | 本轮输入 | 新增缓存 | 本轮计算结束时的缓存长度 | 预测结果 |
| --- | --- | --- | --- | --- |
| 预填充（Prefill） | 从 `<bos>` 到 `ject` 的 7 个 token | 7 个位置的 K、V | 7 | `will` |
| 解码（Decode） | `will` | `will` 的 K、V | 8 | `be` |

Prefill 阶段并行处理整个提示词，在每一层保存这 7 个位置的 K 和 V。进入 Decode 阶段后，模型直接复用已有缓存，每轮只需为新输入的 token 计算并追加一组 K 和 V。注意，**模型在上一轮预测出 `will`，在下一轮将它作为输入时才会缓存它的 K 和 V**。

<!-- concept-figure:kv-prefill-decode -->

![模型复用前 7 个位置的 K 和 V，追加 will 的 K 和 V，再根据 8 个位置的信息预测 be](/images/llm-series/foundation-kv-cache-zh.svg)

如图所示，蓝色区域是前 7 个位置的缓存，橙色区域是本轮新增的 K 和 V。模型用 `will` 的查询向量（Query）与 8 个键向量（Key）分别计算匹配分数，经缩放和 softmax 归一化后得到 8 个权重，再按这些权重对 8 个值向量（Value）加权求和。

对于单个请求的一个注意力头，设头维度为 $d_h$，历史缓存长度为 $n$。单步 Decode 的 Query 形状为 $[1,1,d_h]$，更新后的 K 和 V 形状均为 $[1,n+1,d_h]$。下一轮处理 `be` 时，Query 仍然只有一行，K 和 V 却都从 8 行增加到了 9 行。

<!-- /concept-figure:kv-prefill-decode -->

Prefill 能通过大矩阵乘法同时处理多个输入位置。提示词较长时，GPU 的算力通常能得到充分利用。小批量 Decode 每步只处理少量新位置，却要读取模型权重和不断增长的缓存，更容易受到显存带宽的限制。

因此，评估推理性能时，通常会分开测量首个 token 的延迟、后续每个 token 的生成延迟和系统吞吐量。[SARATHI 论文](https://arxiv.org/abs/2308.16369)进一步讨论了怎样利用这两个阶段的差异调度请求。

<a id="cache-computation"></a>

<span id="6-计算原理kv-cache-与-flashattention"></span>

<span id="2-kv-cache-为什么能复用历史结果"></span>

## 2. 因果注意力如何保证历史 K 和 V 可以复用

追加 `will` 后，如果重新计算整个句子，前面 7 个位置的 K 和 V 是否会发生变化？答案取决于这些位置在每一层能访问哪些信息。下面以 Decoder 中的单个注意力头为例，暂时省略批次维度、多头拼接、位置变换和输出投影。

<span id="61-kv-cache-的前向更新"></span>

<span id="611-先分清-k-与-w_k"></span>

<span id="611-key-向量与投影权重"></span>

<span id="21-key-向量与投影权重"></span>

### 2.1 从投影矩阵到每个位置的 Key 和 Value 向量

设第 $t$ 个位置的输入为 $d$ 维行向量 $h_t\in\mathbb R^{1\times d}$。为了得到三个 $d_h$ 维向量，模型分别用三个投影矩阵对输入做线性变换。

$$
W_Q,W_K,W_V\in\mathbb R^{d\times d_h}.
$$

同一个注意力头在所有位置共用这三个矩阵。对第 $t$ 个位置，投影结果为

$$
q_t=h_tW_Q,\quad k_t=h_tW_K,\quad v_t=h_tW_V.
$$

以 Key 为例，投影矩阵 $W_K$ 属于模型权重，加载一次就可以反复使用。投影结果 $k_t$ 取决于该位置的输入，每个位置都要保存一份。每处理一个新 token，缓存矩阵 $K$ 和 $V$ 就会分别增加一行，**模型参数量保持不变，缓存量随处理过的 token 数线性增长**。

在 Llama 中，模型还会根据位置编号，用 RoPE 对 Query 和 Key 进行旋转。由于写入缓存的是旋转后的 Key，复用缓存时也需要保证对应的位置编码一致。

<span id="612-为什么历史结果可以复用"></span>

<span id="22-为什么历史结果可以复用"></span>

### 2.2 因果掩码与缓存的逐层更新

以 `ject` 为例，因果掩码只允许它关注自身和之前的位置。即使将 `will` 一起输入模型，`ject` 在第一层也无法访问 `will`，所以第一层的输出保持不变。第二层接收到的前 7 个位置的输入也就相同，因此第二层计算出的这 7 组 K 和 V 仍然相同。

逐层推导，就能得到 KV Cache 的复用条件。只要模型权重、输入前缀和位置编码保持一致，并且推理时关闭了 dropout 等随机操作，追加新 token 就不会改变各层历史位置的 K 和 V。

假设模型已经处理了前 $t-1$ 个 token，当前层中该注意力头缓存的两个矩阵分别为

$$
K_{1:t-1},V_{1:t-1}\in\mathbb R^{(t-1)\times d_h}.
$$

处理第 $t$ 个 token 时，模型只需为新位置计算 $q_t,k_t,v_t$，并沿序列维度将 $k_t$ 和 $v_t$ 追加到对应的缓存矩阵中。

$$
K_{1:t}=\begin{bmatrix}K_{1:t-1}\\k_t\end{bmatrix},\qquad
V_{1:t}=\begin{bmatrix}V_{1:t-1}\\v_t\end{bmatrix}.
$$

现在只需计算第 $t$ 行的注意力。第一个式子计算当前 Query 与全部 Key 的匹配分数，第二个式子将分数转换为权重，第三个式子按权重汇总 Value。

$$
\begin{aligned}
s_t&=\frac{q_tK_{1:t}^{\top}}{\sqrt{d_h}}+M_t,\\
a_t&=\operatorname{softmax}(s_t),\\
o_t&=a_tV_{1:t}\in\mathbb R^{1\times d_h}.
\end{aligned}
$$

分数向量 $s_t\in(\mathbb R\cup\{-\infty\})^{1\times t}$ 的每一项对应一个 Key。掩码 $M_t$ 在允许访问的位置取 0，在需要屏蔽的位置取 $-\infty$。单步 Decode 时，缓存中只有过去和当前的有效 token，这一行的掩码可以全部取 0。若采用批处理或预分配缓存，还需要排除填充位置和未写入的空位。

第 $j$ 个位置的权重为 $a_{t,j}=e^{s_{t,j}}/\sum_k e^{s_{t,k}}$。例如，两个位置的分数为 $[0,\log 2]$，取指数后得到 $[1,2]$，分别除以总和 3 就得到权重 $[1/3,2/3]$。这意味着第二个 Value 在加权求和时的系数是第一个的两倍。实际计算时，通常会先从所有分数中减去该行的最大值，以避免指数溢出。

$o_t$ 是当前注意力头的输出。经过后续网络和词表投影，模型才能根据得到的 logits 预测下一个 token。注意力计算的完整定义见 [Transformer 原论文](https://arxiv.org/abs/1706.03762)。

<span id="613-一个可以逐步核算的例子"></span>

<span id="613-三个位置的单头注意力算例"></span>

<span id="23-三个位置的单头注意力算例"></span>

### 2.3 单头注意力算例：复用前两个位置的缓存计算第三个位置的输出

下面把例子缩短到 3 个位置，以便逐项比较使用缓存和整段重算的结果。设隐藏维度和头维度均为 2，即 $d=d_h=2$。三个位置的输入向量及其共用的投影矩阵分别为

$$
h_1=[1,0],\quad h_2=[0,1],\quad h_3=[1,1],
$$

$$
\begin{aligned}
W_Q&=\begin{bmatrix}1&0\\0&1\end{bmatrix},\\
W_K&=\begin{bmatrix}1&0\\0&2\end{bmatrix},\\
W_V&=\begin{bmatrix}1&1\\1&0\end{bmatrix}.
\end{aligned}
$$

**预填充前两个位置。** 将 $h_1$ 和 $h_2$ 分别与 $W_K$、$W_V$ 相乘，保存得到的两组 K 和 V。

$$
K_{1:2}=\begin{bmatrix}1&0\\0&2\end{bmatrix},\qquad
V_{1:2}=\begin{bmatrix}1&1\\1&0\end{bmatrix}.
$$

**解码第三个位置。** 将 $h_3$ 分别与三个投影矩阵相乘，得到 $q_3=[1,1]$、$k_3=[1,2]$ 和 $v_3=[2,1]$。更新后的两个缓存矩阵中，前两行直接来自上一步。

$$
K_{1:3}=\begin{bmatrix}1&0\\0&2\\1&2\end{bmatrix},\qquad
V_{1:3}=\begin{bmatrix}1&1\\1&0\\2&1\end{bmatrix}.
$$

第三个位置可以关注全部三个位置，因此这一行的掩码均为 0。$q_3=[1,1]$ 与三个 Key 的点积依次为 1、2 和 3。将它们除以 $\sqrt{2}$，再用 softmax 将分数转换为权重。

$$
\begin{aligned}
s_3&=\frac{[1,2,3]}{\sqrt2},\\
a_3&\approx[0.140029,\ 0.283995,\ 0.575975].
\end{aligned}
$$

按这三个权重对 $V_{1:3}$ 的三行加权求和，得到

$$
o_3=a_3V_{1:3}
\approx[1.575975,\ 0.716005].
$$

由于三个权重之和为 1，输出的两个分量还可以分别验算。

| 分量 | 三个 Value 在这一维的取值 | 加权求和 |
| --- | --- | --- |
| 第一维 | $[1,1,2]$ | $a_{3,1}+a_{3,2}+2a_{3,3}=1+a_{3,3}\approx1.575975$ |
| 第二维 | $[1,0,1]$ | $a_{3,1}+a_{3,3}=1-a_{3,2}\approx0.716005$ |

如果一次性输入这三个位置，注意力分数矩阵的形状为 $3\times3$。因果掩码屏蔽了前两行的第三列，因此前两个位置的输出保持不变。第三行仍然用 $q_3$ 与相同的三个 Key 计算分数，并汇总相同的三个 Value，得到的输出也就与上述结果一致。

<span id="614-缓存的收益与边界"></span>

<span id="614-缓存的计算收益与复用条件"></span>

<span id="614-缓存省了多少计算什么时候会失效"></span>

<span id="24-缓存省了多少计算什么时候会失效"></span>

### 2.4 KV Cache 对单步计算量的影响及其复用条件

对长度为 $t$ 的序列，整段重算需要为 $t$ 个 Query 分别计算注意力，每层每个头的计算量为 $O(t^2d_h)$。复用缓存后，只有当前 Query 需要与 $t$ 个 Key 计算点积，并对 $t$ 个 Value 加权求和，计算量降至 $O(td_h)$。历史位置的投影和前馈网络也无须重复计算。

代价是每层都要保存历史 K 和 V。例如，缓存长度从 4K 增加到 8K 时，单步 Decode 需要读取的 K 和 V 也会翻倍。具体的显存占用见[第 4 节](#2-kv-cache缓存哪些对象数哪些头)。

复用范围取决于输入中保持不变的前缀。假设某个提示词的前 100 个 token 保持不变，第 101 个 token 被替换。前 100 个位置的缓存仍可复用，但从第 101 个位置开始，每个位置能访问的上下文都发生了变化，通常需要重新计算。具体的缓存形状和更新流程见 [Hugging Face Caching 文档](https://huggingface.co/docs/transformers/v4.57.1/en/cache_explanation)。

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

估算权重显存时，直接用模型名称中的「8B」代替实际参数量会产生多大的误差？按 BF16 计算，每少统计 100 万个参数，就会低估约 1.91 MiB。对于开头那张只剩几十 MiB 余量的显卡，这个误差值得单独核算。

Llama-3-8B 先通过嵌入层将每个 token ID 映射为 $d$ 维向量，再依次经过 $L$ 个结构相同的 Transformer block 和最后一层 RMSNorm，最后由 LM head 投影为 $V$ 个词表分数。本节用 $V$ 表示词表大小。

由于每个 block 都包含相同结构的注意力层、前馈网络（FFN）和归一化层，可以先求出一个 block 的参数量，再乘以层数。嵌入层、最后的 RMSNorm 和词表投影则分别计算一次。

| 超参数 | 符号 | Llama-3-8B 的值 |
|--------|------|----------------|
| Transformer 层数 | $L$ | 32 |
| 隐藏维度 | $d$ | 4,096 |
| Query 头数 | $n_h$ | 32 |
| KV 头数 | $n_{kv}$ | 8 |
| 每头维度 | $d_h$ | 128，且 $n_hd_h=d$ |
| FFN 中间维度 | $d_{ff}$ | 14,336 |
| 词表大小 | $V$ | 128,256 |

根据 [Meta 的模型配置](https://github.com/meta-llama/llama-models/blob/main/models/sku_list.py)和[模型实现](https://github.com/meta-llama/llama3/blob/main/llama/model.py)，输入嵌入层和输出层的权重矩阵彼此独立，计算参数总量时需要将两者都计入。各线性层均不含偏置项，RMSNorm 只包含 $d$ 个可训练的缩放参数。RoPE 使用的频率等缓冲数据不计入可训练参数。

<span id="12-注意力与-ffn"></span>

<span id="12-逐个数注意力和-ffn-的权重矩阵"></span>

<span id="32-逐个数注意力和-ffn-的权重矩阵"></span>

### 3.2 单个 Transformer block 的参数量

投影矩阵的参数量等于输入维度与输出维度的乘积。以 $W_K$ 为例，输入维度为 4,096，输出端有 8 个 KV 头，每个头 128 维，因此输出维度为 $8\times128=1024$。同理，$W_Q$ 有 32 个 Query 头，输出维度为 $32\times128=4096$，参数量是 $W_K$ 的 4 倍。

下表按「输入维度 × 输出维度」列出形状。PyTorch 的 `Linear.weight` 按相反顺序存储权重，参数个数相同。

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
\begin{aligned}
g&=\operatorname{SiLU}(hW_{\mathrm{gate}}),\\
\operatorname{FFN}(h)&=[g\odot(hW_{\mathrm{up}})]W_{\mathrm{down}}.
\end{aligned}
$$

$W_{\mathrm{gate}}$ 和 $W_{\mathrm{up}}$ 分别将输入从 $d$ 维投影到 $d_{ff}$ 维。门控分支经 SiLU 激活后与另一分支逐元素相乘（$\odot$），最后由 $W_{\mathrm{down}}$ 将结果投影回 $d$ 维。三个矩阵各有 $dd_{ff}$ 个参数，因此 FFN 在一个 block 中占 $176{,}160{,}768/218{,}112{,}000\approx80.8\%$。

<span id="13-别漏掉-embeddinglm-head-与最后一个-norm"></span>

<span id="13-词表矩阵末层-rmsnorm-与总参数量"></span>

<span id="13-加上词表矩阵和末层-rmsnorm得到总参数量"></span>

<span id="33-加上词表矩阵和末层-rmsnorm得到总参数量"></span>

### 3.3 模型总参数量与 BF16 权重的显存占用

将单个 block 的参数量乘以 32，得到所有 Transformer block 的参数总量 6,979,584,000。输入嵌入层和词表投影层各有 $Vd=525,336,576$ 个参数，末层 RMSNorm 还有 4,096 个缩放参数。将这几项相加，得到

$$
\begin{aligned}
\Psi_{\mathrm{block}}&=2dn_hd_h+2dn_{kv}d_h\\
&\quad+3dd_{ff}+2d,\\
\Psi&=2Vd+L\Psi_{\mathrm{block}}+d\\
&=8{,}030{,}261{,}248.
\end{aligned}
$$

当模型权重完整地存放在一张显卡上，并且每个参数均占用 $b_w$ 字节时，权重占用的显存为 $M_w=\Psi b_w$。对于 BF16，$b_w=2$，因此有

$$
\begin{aligned}
M_w&=2\Psi\\
&=16{,}060{,}522{,}496\text{ bytes}\\
&\approx16.0605\text{ GB}\\
&\approx14.9575\text{ GiB}.
\end{aligned}
$$

如果直接按 80 亿个参数估算，就会少算 30,261,248 个参数，对应约 **57.7 MiB** 的 BF16 权重。这个误差已经超过开头算出的 43.5 MiB 余量。

从全模型来看，两个词表矩阵合计还有约 10.51 亿个参数，因此 FFN 在全模型中的占比为 $32\times176{,}160{,}768/\Psi\approx70.2\%$，低于它在单个 block 中的占比。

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

这张表便于比较权重编码本身的大小。实际量化模型还会存储缩放系数（scale），有些方案还需要零点（zero-point）或保留部分高精度层。对于混合精度、模型分片或 CPU 卸载（offload），应按当前显卡上实际存放的张量分别计算。MoE 模型也要计入已加载但未参与当前 token 计算的专家权重。

<span id="2-kv-cache缓存哪些对象数哪些头"></span>

<span id="2-kv-cache-的内容与容量计算"></span>

<span id="4-kv-cache-的内容与容量计算"></span>

## 4. 根据 KV 头数和序列长度计算缓存容量

<span id="21-缓存省掉的是历史位置的重复前向"></span>

<span id="21-复用历史位置的-kv"></span>

<span id="21-缓存前文的-k-和-v省掉重复计算"></span>

<span id="41-缓存前文的-k-和-v省掉重复计算"></span>

### 4.1 从投影矩阵的宽度确定每个位置的缓存量

[第 2 节的算例](#cache-computation)展示了单个头每步新增一行 K 和一行 V。将这个结论推广到 Llama-3-8B，可以从上一节 $W_K$ 和 $W_V$ 的输出宽度直接算出单层的缓存增量。

每处理一个 token，一层就会产生 1,024 个 Key 元素和 1,024 个 Value 元素。按 BF16 每个元素占 2 字节计算，单层新增 $(1024+1024)\times2=4096$ 字节，即 4 KiB。32 层合计新增 **128 KiB**。

<span id="22-mhagqamqa-对应不同-kv-头数"></span>

<span id="42-mhagqamqa-对应不同-kv-头数"></span>

### 4.2 MHA、GQA 和 MQA 中的 KV 共享方式

| 机制 | 关系 | 含义 |
|------|------|------|
| MHA（Multi-Head Attention） | $n_{kv}=n_h$ | 每个 Query 头独享一组 K/V |
| GQA（Grouped-Query Attention） | 常见为 $1<n_{kv}<n_h$ | 同一组内的 Query 头共享一组 K/V |
| MQA（Multi-Query Attention） | $n_{kv}=1$ | 所有 Query 头共享一组 K/V |

Llama-3-8B 有 32 个 Query 头，为何只需要缓存 8 组 K/V？[GQA 论文](https://arxiv.org/abs/2305.13245)将 $n_h$ 个 Query 头平均分为 $n_{kv}$ 组，同一组的 $n_h/n_{kv}$ 个头共享 K 和 V，但各自计算注意力权重。

<span id="23-从形状推导容量"></span>

![同样有 8 个查询头，MHA、GQA 和 MQA 分别使用 8 组、4 组和 1 组键值头。](/images/llm-series/annotated/mt-gqa-zh.webp)

图中的蓝色矩形表示 8 个 Query 头，红色和黄色矩形分别表示 Key 和 Value。从左至右，MHA、GQA 和 MQA 分别需要缓存 8 组、4 组和 1 组 K/V，其他条件相同时，三者的缓存量之比为 $8:4:1$。

图中每两个 Query 头共享一组 K/V。Llama-3-8B 每组则有 $32/8=4$ 个 Query 头。以 8K 上下文为例，按 8 个 KV 头计算，缓存占用 1 GiB。如果误用 32 个 Query 头，结果就会变成 4 GiB。**缓存容量取决于 KV 头数，而注意力分数的数量取决于 Query 头数。** 如果内核临时将 K/V 展开到 32 个头，额外占用的空间应计入工作区。

<span id="23-按层数头数和-token-数计算-kv-大小"></span>

<span id="43-按层数头数和-token-数计算-kv-大小"></span>

### 4.3 等长请求和变长请求的 KV Cache 容量公式

推广到 $B$ 个等长请求，每个请求已经处理 $T$ 个 token。每层的每个位置有 $n_{kv}$ 组 K/V，每组包含两个 $d_h$ 维向量，因此单层 K 和 V 的形状均为 $[B,T,n_{kv},d_h]$。

公式中的 $2L n_{kv}d_h b_{kv}$ 表示每个 token 在所有层中占用的缓存字节数，$BT$ 是已经缓存的 token 总数。将两项相乘就得到有效缓存量。

$$
M_{\text{KV,logical}}=2L n_{kv}d_h b_{kv}BT
$$

实际服务中，各个请求的缓存长度通常不同。记第 $i$ 个请求的缓存长度为 $T_i$，将上式中的 $BT$ 替换为所有请求的缓存长度之和，即可得到

$$
M_{\text{KV,logical}}=2L n_{kv}d_h b_{kv}\sum_{i=1}^{B}T_i
$$

这里的 $T_i$ 统计**已经写入缓存的 token 数量**。例如第 1 节中，模型处理完 `will` 并预测出 `be` 时，缓存长度为 8，直到下一轮输入 `be` 后才增加到 9。

若实现中将每条序列补齐到最长的 $T_{\max}$，就要为 $BT_{\max}$ 个位置分配空间。滑动窗口只统计当前保留的位置，各层缓存规格不同的模型则逐层求和。

<span id="24-具体数字权重和-kv-必须用同一单位"></span>

<span id="24-llama-3-8b-的-kv-容量算例"></span>

<span id="44-llama-3-8b-的-kv-容量算例"></span>

### 4.4 Llama-3-8B 在不同上下文长度和并发数下的缓存占用

将 Llama-3-8B 的各项参数代入上式，可以用 KV 头数再次核对第 4.1 节的结果。

$$
\begin{aligned}
&2\times32\times8\times128\times2\\
&\quad=131{,}072\text{ bytes}=128\text{ KiB}.
\end{aligned}
$$

| 单个请求的缓存长度 $T$ | 有效 KV 数据量 | 相对于 BF16 权重的占比 | BF16 权重与缓存合计 |
|--------------|---------|-------------------|----------------------|
| 512 | 64 MiB | 0.42% | 15.0200 GiB |
| 2,048 | 256 MiB | 1.67% | 15.2075 GiB |
| 4,096 | 512 MiB | 3.34% | 15.4575 GiB |
| 8,192 | 1 GiB | 6.69% | 15.9575 GiB |
| 32,768（外推） | 4 GiB，约 4.2950 GB | 26.74% | 18.9575 GiB |
| 131,072（外推） | 16 GiB，约 17.1799 GB | 106.97% | 30.9575 GiB |

每个 token 对应 128 KiB，因此一条请求的缓存长度从 4K 增长到 8K 时，模型权重仍占约 14.96 GiB，缓存却从 512 MiB 增长到 1 GiB。表中最后两行按相同架构外推，长度达到 128K 时，单条请求的缓存已经超过模型权重。

**并发请求共享同一份模型权重，各自的缓存则要按长度相加。** 在没有前缀共享的情况下，一条 8K 请求与两条 4K 请求合计都缓存了 8,192 个 token，均占用 1 GiB。若同时处理 8 条独立的 8K 请求，缓存总量就会增加到 8 GiB，加上权重共约 22.96 GiB。

<span id="3-逻辑缓存不等于实际分配量"></span>

<span id="3-kv-的有效内容与实际分配空间"></span>

<span id="3-缓存只有这么多内容为什么实际占用更大"></span>

<span id="5-缓存只有这么多内容为什么实际占用更大"></span>

## 5. 从有效缓存量到引擎实际分配的显存

<span id="31-静态缓存与分页尾块"></span>

<span id="31-预留空间和没填满的分页块也占显存"></span>

<span id="51-预留空间和没填满的分页块也占显存"></span>

### 5.1 静态预分配与分页缓存的空间开销

假设有两条请求，分别处理了 17 和 33 个 token。两条请求的有效缓存量合计为 $(17+33)\times128=6400$ KiB，即 6.25 MiB。实际分配多少空间，则取决于引擎采用的缓存策略。

| 分配方式 | 请求一占用的位置数 | 请求二占用的位置数 | 合计分配空间 |
| --- | --- | --- | --- |
| 每条请求静态预留 8K | 8,192 | 8,192 | 2 GiB |
| 每块 16 个位置，按需分配 | $2\times16=32$ | $3\times16=48$ | 10 MiB |

分页缓存把连续的 token 划分到固定大小的块中。以第一条请求为例，前 16 个 token 刚好填满一块，第 17 个 token 需要额外分配一块，所以共占用 32 个位置。

设每个块能容纳 $P$ 个位置，则长度为 $T_i$ 的请求需要 $\lceil T_i/P\rceil$ 个块。各请求独立分配缓存时，分配给请求的缓存块总大小为

$$
M_{\text{KV,blocks}}=2L n_{kv}d_h b_{kv}
\sum_i P\left\lceil\frac{T_i}{P}\right\rceil
$$

两条请求的最后一块都只写入了一个位置，合计有 30 个位置空闲。这就是已分配的 10 MiB 与有效数据量 6.25 MiB 之间相差 3.75 MiB 的原因。

[PagedAttention](https://arxiv.org/abs/2309.06180) 允许同一请求的缓存块分散在不连续的物理地址上。按需分配时，每个请求只有最后一块可能没有填满，因此 $B$ 个请求最多空出 $B(P-1)$ 个位置。

上表统计的是**分配给请求的空间**。如果引擎在启动时就建立了缓存池，请求结束后，释放的块会回到池中供其他请求复用。此时引擎能接收更多请求，但进程占用的显存可能保持不变，因为空闲块和页表仍然保存在显存中。

<span id="32-前缀共享有条件"></span>

<span id="32-前缀共享的条件"></span>

<span id="32-什么情况下能共享前缀缓存"></span>

<span id="52-什么情况下能共享前缀缓存"></span>

### 5.2 多个请求共享前缀缓存的条件

假设两条请求都以同一段 1,024 个 token 的系统提示词开头，后面各有 1,024 个 token 的不同内容。每个缓存块仍容纳 16 个 token，公共前缀恰好占 64 个完整块。

- **独立缓存**时，两条请求共保存 $2\times2048=4096$ 个位置，占用 512 MiB。
- **共享前缀**时，系统提示词只保存一次，共需保存 $1024+2\times1024=3072$ 个位置，占用 384 MiB。

节省的 128 MiB 正好是一份系统提示词的缓存。复用要求公共前缀的 token、位置编码、模型及其他影响缓存的配置一致。多个候选序列也可以先共享缓存块，直到某个候选需要改写共享块时才复制它，这种做法称为写时复制（copy-on-write）。具体实现可参考 [vLLM 的前缀缓存设计](https://docs.vllm.ai/en/v0.9.1/design/v1/prefix_caching.html)。

<span id="33-多卡不能无条件除以卡数"></span>

<span id="33-多卡部署中的缓存分片与复制"></span>

<span id="33-多张卡怎样分缓存什么时候还会复制"></span>

<span id="53-多张卡怎样分缓存什么时候还会复制"></span>

### 5.3 不同并行策略下的单卡缓存占用

同样是 4 张显卡，如果只处理一条已缓存 8K 个 token 的请求，三种并行方式对这份 1 GiB 缓存的分配并不相同。

| 并行方式 | 4 张卡如何分工 | 这条请求在每张卡上的缓存占用 |
| --- | --- | --- |
| 张量并行（TP） | 将 8 个 KV 头均分，每卡负责 2 个头 | 各 256 MiB |
| 流水线并行（PP） | 将 32 层均分，每卡负责 8 层 | 各 256 MiB |
| 数据并行（DP） | 每卡一个完整模型副本，由其中一个副本处理请求 | 处理该请求的卡占 1 GiB，其余为 0 |

表中的 TP 和 PP 都按均匀切分计算。如果 TP 的显卡数超过 KV 头数，有些引擎会在多张卡上复制 KV 头，有些则不支持这种配置。估算时应按各卡实际保存的层数、KV 头数和请求长度计算，再分别计入权重、工作区和通信缓冲区的开销。

<span id="4-prefill-与-decode临时工作区为何差这么多"></span>

<span id="4-prefill-与-decode-的临时工作区"></span>

<span id="6-prefill-与-decode-的临时工作区"></span>

## 6. Prefill 和 Decode 阶段的临时显存占用

<span id="41-从形状看差别"></span>

<span id="41-两个阶段的张量形状"></span>

<span id="41-prefill-一次处理一段decode-通常只处理一个-token"></span>

<span id="61-prefill-一次处理一段decode-通常只处理一个-token"></span>

### 6.1 本轮输入长度如何影响临时张量的形状

同样处理到第 8,192 个位置，一次性读入 8K 提示词与已经缓存 8,191 个 token、再读入一个新 token，完成后的有效缓存量都是 1 GiB。不过，前者要计算 8,192 行注意力，后者只需计算最后一行。

为了区分这两种情况，用 $S$ 表示本轮新处理的位置数，用 $T$ 表示历史缓存和新增位置合计的长度。对于一批等长请求，主要张量的形状如下。

| 计算过程中产生的张量 | 典型形状 | 影响显存占用的因素 |
|----------------|----------|----------|
| 隐藏状态 | $[B,S,d]$ | 本轮处理的 token 数 |
| Query | $[B,S,n_h,d_h]$ | Query 头数 |
| 新增的 Key 和 Value | 各为 $[B,S,n_{kv},d_h]$ | KV 头数 |
| FFN 的门控和上投影结果 | 各约为 $[B,S,d_{ff}]$ | 算子融合与内存复用方式 |
| 注意力分数矩阵 | $[B,n_h,S,T]$ | 是否完整存储分数矩阵及其存储精度 |
| 所有位置的 logits | $[B,S,V]$ | 是否只计算部分位置、是否分块计算 |

以批量为 1、32 个 Query 头为例，假设单层完整保存 BF16 格式的注意力分数矩阵。固定 $T=8192$，仅改变本轮的 $S$，显存开销就有明显差异。

| 本轮计算 | 新处理的位置数 $S$ | 每个头的分数矩阵形状 | 32 个头的分数矩阵合计 |
| --- | --- | --- | --- |
| 一次处理完整提示词 | 8,192 | $8192\times8192$ | 4 GiB |
| 分块处理提示词的最后 1K | 1,024 | $1024\times8192$ | 512 MiB |
| 单步 Decode | 1 | $1\times8192$ | 512 KiB |

整段 Prefill 时 $S=T$，因此分数矩阵的大小随输入长度的平方增长。单步 Decode 时 $S=1$，矩阵大小只随上下文长度线性增长。推测解码一次可能验证多个候选位置，此时应按实际的 $S$ 计算。

上表比较的是单层的临时张量。关闭梯度记录后，上一层释放的空间通常能供下一层复用，因而不能直接乘以 32 层来估算峰值。采用融合算子后，有些中间结果甚至无须单独写入显存。

<span id="42-几个能算的张量例子"></span>

<span id="42-分数矩阵ffn-与-logits-的容量算例"></span>

<span id="62-分数矩阵ffn-与-logits-的容量算例"></span>

### 6.2 注意力分数、FFN 中间结果和 logits 的显存占用对比

除了注意力分数，FFN 和词表投影也会产生较大的中间张量。仍以单个请求为例，假设模型一次处理整段提示词，并用 BF16 完整保存下表所列张量。

| 单个张量 | 4K 输入 | 8K 输入 | 输入长度翻倍后的变化 |
| --- | --- | --- | --- |
| 单层注意力分数 | 1 GiB | 4 GiB | 增至 4 倍 |
| FFN 上投影结果 | 112 MiB | 224 MiB | 增至 2 倍 |
| 全部位置的 logits | 1,002 MiB | 2,004 MiB | 增至 2 倍 |

注意力分数矩阵的两个维度都随序列长度增长。如果按相同架构外推至 32K，令 $B=1$、$S=T=32768$、$n_h=32$、$b_a=2$，则单层分数矩阵占用的显存为

$$
\begin{aligned}
M_{\text{scores}}&=Bn_hSTb_a\\
&=32\times32768^2\times2\text{ bytes}\\
&=64\text{ GiB}\\
&\approx68.7195\text{ GB}.
\end{aligned}
$$

如果改用 FP32，相同形状的张量就需要 128 GiB。因果掩码虽然将上三角区域的分数设为 $-\infty$，但在稠密存储下，这些元素仍然占用相同的空间。

FFN 的上投影宽度固定为 14,336，因此只有序列维度随输入增长。同样外推至 32K，一个形状为 $[1,32768,14336]$ 的 BF16 上投影结果占用 0.875 GiB。

对于词表投影，关键是任务需要哪些位置的 logits。8K 输入的全部 logits 需要 $8192\times128256\times2$ 字节，约为 1.9570 GiB。如果只是生成下一个 token，模型可以仅将最后一个位置的隐藏状态投影到词表，此时输出张量只需 $128256\times2$ 字节，即 **250.5 KiB**。

<span id="43-flashattention-究竟省什么"></span>

<span id="43-flashattention-减少的中间存储"></span>

<span id="43-flashattention-省下的是哪些中间结果"></span>

<span id="63-flashattention-省下的是哪些中间结果"></span>

### 6.3 FlashAttention 如何减少注意力计算的中间存储

FlashAttention 把分数矩阵拆成小块，每处理完一块就更新注意力输出。这样，32K 算例中占用 64 GiB 的完整分数矩阵和对应的 softmax 权重矩阵都无须写入显存。模型权重、KV Cache 和 FFN 中间结果的大小则保持不变。

因此，估算工作区大小时，需先确认 Prefill 和 Decode 实际使用的注意力内核，再决定是否计入完整的分数矩阵。分块后如何保持与整行 softmax 相同的结果，可以参考下一篇的[在线合并算例](/posts/2026-06-14-llm-mem-opt-3-flashattention/#online-softmax)。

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

如果连加载权重都很困难，缩短提示词的作用就很有限。以 Llama-3-8B 为例，按第 3.4 节的计算，从 BF16 改为每个参数占一个字节的 INT8 编码，权重数据约从 14.96 GiB 降到 7.48 GiB，而一条 8K 请求的 BF16 缓存仍占 1 GiB。

实际部署时，还要计入量化元数据、高精度层和反量化工作区，并通过目标任务验证推理速度和回答质量。

以 AWQ 为例，`quantization="awq"` 指定了引擎加载量化权重的方式，使用时需要配套的 AWQ 权重。缓存和激活仍采用各自配置的精度。不同量化方法的实现见[量化进阶部分](/posts/2026-05-16-llm-quantization-guide/#advanced-quantization)。

<span id="52-kv架构数值分配三个方向"></span>

<span id="52-kv-头数存储精度与分配策略"></span>

<span id="72-kv-头数存储精度与分配策略"></span>

### 7.2 从模型结构、存储精度和分配方式优化 KV Cache

若提高并发数后缓存成为主要开销，可以从三个方面分析。以下均以一条长度为 8K 的请求为例。

- **模型结构**决定每个 token 需要保存多少组 K/V。同样是 32 个 Query 头，Llama-3-8B 的 GQA 只需要 8 组 K/V，BF16 缓存从同规格 MHA 的 4 GiB 减少到 1 GiB。
- **缓存精度**决定每个元素的字节数。在上述 GQA 结构下，将 BF16 改为 FP8 后，缓存数据量从 1 GiB 减为 512 MiB，另计缩放系数。
- **分配方式**决定这些数据在显存中存储几份、预留多少空间。若多条 8K 请求的开头有相同的 1K 系统提示词，引擎可以共享其中的完整缓存块。对于长度差异较大的请求，分页缓存能减少预留的空闲位置。

即使缓存以 FP8 存储，注意力内核也可以在计算时将数据转换为更高精度。具体部署时，应先确认设备和内核支持的格式，再评估缓存量化对输出质量的影响。[vLLM 0.9.1 的 KV 量化说明](https://docs.vllm.ai/en/v0.9.1/features/quantization/quantized_kvcache.html)列出了数据类型和缩放系数的配置方法。

<span id="53-工作区与调度"></span>

<span id="73-工作区与调度"></span>

### 7.3 通过分块 Prefill 控制单次计算的显存峰值

将一条 8K 提示词拆成 8 个长度为 1K 的分块，最后一次计算只需为 1K 个 Query 分配临时空间。以第 6.1 节中显式保存分数矩阵的实现为例，该矩阵的峰值从 4 GiB 降到 512 MiB。每个分块仍要读取之前的缓存，因此全部处理完成后，KV Cache 仍占 1 GiB。

分块 Prefill 调整的是引擎每次调度的输入长度，FlashAttention 则在注意力算子内部划分矩阵。两者可以同时使用。减小 Prefill 分块会增加调度次数，部署时还需对照首个 token 的延迟、后续 token 的生成延迟和整体吞吐量来选择分块大小。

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

现在可以把前面的几项估算放在一起。使用 BF16 存储权重和缓存时，一个已经处理完 8,192 个 token 的请求需要

$$
\begin{aligned}
M_w+M_{\text{KV,logical}}&\approx(14.9575+1)\text{ GiB}\\
&=15.9575\text{ GiB}.
\end{aligned}
$$

假设显卡的 16 GiB 显存全部可用，剩余空间为 $(16-15.9575)\times1024\approx43.5$ MiB。即使采用 FlashAttention 省去完整的分数矩阵，一次处理 8K 输入时，形状为 $[1,8192,4096]$ 的 BF16 隐藏状态仍需要 64 MiB。

如果引擎已经预留全部 8K 缓存，这份隐藏状态与权重、缓存就会同时占用显存。仅这三项合计就超过了 16 GiB，**在这一配置下，整段 Prefill 无法完成**。改成分块 Prefill 可以缩小隐藏状态，但运行时和其他临时张量也需要空间，还要结合引擎的实际预算判断。

<span id="72-一个有版本边界的引擎配置示意"></span>

<span id="72-vllm-091-配置示例"></span>

<span id="82-vllm-091-配置示例"></span>

### 8.2 vLLM 0.9.1 的上下文长度与显存预算配置

引擎的可用预算可能比显卡容量更小。下面用 vLLM 0.9.1 加载相同架构的 Llama-3-8B-Instruct。示例需要模型访问权限和显存充足、支持 BF16 的 GPU。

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

这里有两个不同的长度限制。`max_model_len=8192` 限制输入和输出的总长度，`max_tokens=32` 只限制本次请求最多生成多少个 token。

`gpu_memory_utilization=0.9` 则让引擎按单卡显存的 90% 分配预算。对于 16 GiB 显卡，预算只有 14.4 GiB，连 14.96 GiB 的 BF16 权重都无法全部容纳。即使缩短输入也无法改变这一点，需要更大容量的显卡或更小的权重。各参数的含义见 [vLLM 版本文档](https://docs.vllm.ai/en/v0.9.1/configuration/engine_args.html)。

Transformers 也提供了多种缓存和注意力实现，具体可参考[对应版本的优化指南](https://huggingface.co/docs/transformers/v4.51.3/en/llm_optims)。比较不同引擎的延迟和吞吐量时，应保持模型、存储精度、输入长度和并发数一致。

<a id="oom-checklist"></a>

<span id="73-容量计算器与-oom-排查"></span>

<span id="83-容量计算器与-oom-排查"></span>

### 8.3 估算显存需求并定位 OOM 的发生阶段

实际排查时，可以先用下面的函数估算权重与有效缓存量，再根据报错时机检查预分配空间、临时张量和运行时开销。

<span id="可直接运行的计算器"></span>

<span id="权重与-kv-容量计算器"></span>

#### 权重与 KV Cache 的显存估算代码

函数只依赖 Python 标准库，默认采用 Llama-3-8B 的单卡配置，假设请求之间没有共享缓存。`params` 和 `kv_heads` 分别表示参数总量和 KV 头数，`weight_bytes`、`kv_bytes` 分别表示权重和缓存每个元素的字节数。

`lengths` 中的每个元素对应一条请求已经缓存的 token 数。部署前做容量规划时，也可以用提示词长度加计划生成的 token 数来预留空间，二者之和应在上下文上限以内。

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

运行 `estimate_memory([8192])` 和 `estimate_memory([4096, 4096])`，两次输出的 `subtotal_GiB` 都约为 15.96。前者表示一条 8K 请求，后者表示两条 4K 请求。如果二者的峰值显存差异明显，就需要进一步对照调度方式、缓存分配和各自的 Prefill 工作区。

<span id="按失败时机定位"></span>

<span id="按-oom-发生阶段排查"></span>

#### 不同阶段出现 OOM 时的排查顺序

相同的 OOM 报错，发生在不同阶段，优先检查的对象也不同。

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

建议分别记录初始化、预热和稳定运行阶段的峰值。对于多进程引擎，需要在实际执行计算的工作进程中采集显存数据，并在计时边界同步 GPU 操作。

比较测试结果时，还要记录模型、驱动与引擎版本、权重与缓存精度、并行方式、实际使用的注意力内核，以及前缀缓存、分块 Prefill 和 CUDA Graph 的开关状态。

在自己编写的 PyTorch 推理循环中，除了调用 `model.eval()` 切换到评估模式，还需要使用 `torch.no_grad()` 或 `torch.inference_mode()` [关闭梯度记录](https://docs.pytorch.org/docs/2.9/notes/autograd.html#locally-disabling-gradient-computation)，以免为反向传播额外保留中间张量。

在 [PyTorch 的显存统计](https://docs.pytorch.org/docs/2.9/notes/cuda.html#memory-management)中，`reserved` 表示分配器管理的显存，已经包含活跃张量占用的 `allocated`。调用 `empty_cache()` 可以将未使用的缓存块归还给系统，仍被引用的张量则需要等到引用释放后才能回收。比较这些指标与进程总占用时，还要考虑 PyTorch 分配器以外的显存分配。

如果错误发生在训练阶段，可以根据[训练状态与张量生命周期](/posts/2026-06-12-llm-mem-opt-1-fundamentals/#5-训练账本先写清配置再谈-16-字节)核算梯度、主权重和优化器状态的显存占用。[ZeRO](/posts/2026-06-15-llm-mem-opt-4-zero/)介绍了如何对模型状态进行分片，[SFT 与 LoRA](/posts/2026-06-16-llm-mem-opt-5-sft/)则分析了微调时如何通过调整微批次大小、序列长度和激活检查点来降低显存峰值。

<a id="7-小结"></a>

<span id="8-小结"></span>

<span id="9-小结"></span>

## 9. 如何判断推理中的显存瓶颈

同样缓存 8K 个 token，一条 8K 请求和两条 4K 请求都需要 1 GiB 的 BF16 缓存。但如果一次处理这两条 4K 提示词，并完整存储注意力分数，单层分数矩阵合计占用 $2\times1=2$ GiB，只有一条 8K 提示词所需 4 GiB 的一半。

这个差异来自两种计算对长度的依赖关系。**缓存量取决于已经处理的 token 总数，整段 Prefill 的分数矩阵则取决于每条序列长度的平方。** 因此，比较两个服务负载时，除了并发数和总 token 数，还需要记录各条请求的长度和一次调度的输入规模。

下一篇[大模型显存（五）：FlashAttention 为什么能节省显存？](/posts/2026-06-14-llm-mem-opt-3-flashattention/)将从前文的 32K 算例出发，推导如何在不保存完整 64 GiB 分数矩阵的情况下计算注意力输出。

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
