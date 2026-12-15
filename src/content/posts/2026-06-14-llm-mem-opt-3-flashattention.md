---
title: 大模型显存（五）：FlashAttention 为什么能省显存
published: 2026-06-14
description: 从普通 attention 的大矩阵和 GPU 存储层级出发，逐步手算 FlashAttention 的分块前向、在线 softmax 递推与因果掩码，并用 CPU 参考代码核对结果。
category: Deep Learning
tags:
- llm
- memory
- llm-memory-optimization-series
- flash-attention
draft: false
---

上一篇[Prefill、Decode 与 KV Cache](/posts/2026-06-13-llm-mem-opt-2-inference/)算出一个有点吓人的数字。一次读入 32K 个 token，32 个头，单层的注意力分数存成 BF16 就得占 64 GiB。接下来的计算却只用到注意力的输出。这 64 GiB 的分数，能不能边算边用，用完就丢？

难点在 softmax。它要用一整行分数算出共同的分母。读到前半行时，后半行的分数还没算，怎么知道前面每个位置该分到多少权重？

**FlashAttention 把除法留到最后，或者在读到新数据时修正旧结果。** 每一行只要记住几个累计量，就能接着处理下一块。计算过程中，大部分中间结果留在 GPU 片上，省下了反复读写显存的时间。

<span id="attention-definition"></span>

<span id="622-传统-attention-计算回顾"></span>

<span id="622-先看完整保存中间矩阵的算法"></span>

## 1. 普通 attention 为什么产生大矩阵

假设整段有 $N$ 个 token，先看一个注意力头，头维度是 $d_h$，暂时关掉 dropout。Query、Key、Value 三个矩阵 $Q,K,V$ 的形状都是 $N\times d_h$。把 $Q$ 的第 $i$ 行和 $K$ 的第 $j$ 行做点积，就知道位置 $i$ 和位置 $j$ 有多匹配。

把所有位置的点积写到一起，除以 $\sqrt{d_h}$，再加上掩码 $M$，得到分数矩阵 $S$。沿每行做 softmax，得到权重矩阵 $P$，最后用它对 Value 加权。

$$
S=\frac{QK^\top}{\sqrt{d_h}}+M,\qquad
P=\operatorname{softmax}_{\mathrm{row}}(S),\qquad
O=PV\in\mathbb R^{N\times d_h}.
$$

无掩码时 $M=0$。因果掩码在允许访问的位置取 0，未来位置取 $-\infty$，这些位置经过 softmax 后权重为 0。

**$S$ 和 $P$ 各有 $N$ 行、$N$ 列。** 每行对应一个 Query，每列对应一个 Key。$P_{ij}$ 表示第 $i$ 个 Query 给第 $j$ 个 Value 分到的权重。把这一行用完，得到的输出 $O_i=\sum_jP_{ij}V_j$ 又只剩 $d_h$ 个数。

对照开头的例子，批量为 1、32 个头、$N=32768$，一份 BF16 分数矩阵就有 $32\times32768^2\times2$ 字节，即 64 GiB。换成 FP32 要 128 GiB。因果掩码虽然挡住了上三角，稠密矩阵仍会给这部分留空间。

如果把计算拆成三步，就得先把 $S$ 写入显存，做 softmax 时读出 $S$、写入 $P$，最后又要读出 $P$ 和 $V$ 相乘。序列长度翻倍，两个中间矩阵的大小和这几次读写的数据量都会变成原来的四倍。

<span id="gpu-memory"></span>

<span id="621-gpu-内存层级"></span>

<span id="621-数据在显存和片上存储之间怎样搬运"></span>

## 2. 数据在 HBM 和片上存储之间怎样搬运

以使用高带宽显存（HBM）的 GPU 为例。HBM 容量大，存着 Q、K、V。计算单元附近的寄存器和共享内存（shared memory）读写快，容量却小得多。算完一块分数，如果下一步能在原地把它用掉，就省了一趟写回 HBM、再从 HBM 读回来的往返。

每次能放下多大的块，取决于一个线程块能分到多少寄存器和共享内存。硬件自动管理的缓存也能帮忙，但程序可以直接安排哪些数据放进共享内存。具体资源配置见 [NVIDIA Ampere 架构说明](https://developer.nvidia.com/blog/nvidia-ampere-architecture-in-depth/)。

FlashAttention 就这样把矩阵乘法、softmax 和对 Value 的加权合在一起。处理一块，更新输出，再把腾出来的空间交给下一块。

如果想进一步理解算力、带宽和数据搬运之间的关系，可阅读 [Making Deep Learning Go Brrrr From First Principles](https://horace.io/brrr_intro.html)。

<span id="tiled-attention"></span>

## 3. 只保留小块，怎样接着算下去

固定一批 Query，把它们要读的 K 和 V 分成两块。下图中浅蓝底的输入和输出保存在 HBM，橙色虚线框里的中间结果留在片上。先顺着红色公式往下看，再看蓝色公式。

![同一批 Query 先后读取红、蓝两块 K/V，右侧按累计指数和调整第一块输出，再加入第二块的贡献](/images/llm-series/sourced/tri-dao-flashattention-two-blocks.png)

第一块算出分数 $S^{(1)}$，逐项取指数得到 $A^{(1)}$。图中底部的 $l^{(1)}$ 是这一块每行的指数和。用它做分母，再对 $V^{(1)}$ 加权，就得到右侧的红色输出 $O^{(1)}$。

加入蓝色那一块，分母变成两块合起来的指数和 $l^{(2)}$。这时要把第一块的输出换算到新的分母上。 看右侧的灰箭头，给旧输出乘上 $l^{(1)}/l^{(2)}$，恰好抵消原来除过的 $l^{(1)}$，改为除以 $l^{(2)}$。第二块也用这个分母，两部分就可以相加了。

这样一来，算完第一块就可以丢掉 $S^{(1)}$ 和 $A^{(1)}$，只留下每行的指数和与输出。等下一块进来，再更新这两个量。

图中省略了缩放和掩码。真正计算时还有个麻烦，大分数直接取指数可能溢出。下一节把两块换成三个具体的数，看看多记一个行最大值怎么解决这个问题。

<span id="online-softmax"></span>

<span id="623-在线-softmax无-mask-的前向合并"></span>

<span id="623-在线-softmax每次读一块怎样合成同一个结果"></span>

## 4. 在线 softmax：每次读一块，怎样合成同一个结果

取一个 Query，三个位置的分数分别为 $[0,\log 2,\log 4]$，对应的 Value 是 $[2,4,8]$。这里用自然对数，分数取指数后恰好得到 $[1,2,4]$，于是 softmax 权重是 $[1/7,2/7,4/7]$。

沿用图里的分法，红色块放前两项，蓝色块放最后一项。

**先算分子、分母，最后做一次除法。** 红色块的分母是 $1+2=3$，分子是 $1\times2+2\times4=10$。蓝色块的分母是 $4$，分子是 $4\times8=32$。把分子和分母分别加起来，得到

$$
o=\frac{10+32}{3+4}=\frac{42}{7}=6.
$$

图里用的是另一种写法，第一块已经做过除法，$O^{(1)}=10/3$。把它的分母从 3 换成 7，再加上第二块的贡献，就是 $(3/7)(10/3)+(4/7)8=6$。

如果各块单独算完再取平均呢？结果是 $(10/3+8)/2=17/3$。取平均给了两块各一半的权重，第二块本来该分到 $4/7$，所以算出的结果偏小。

**分数很大时，先减去最大值。** 这相当于给分子和分母乘上同一个缩放系数，比值保持不变。第一块的最大值是 $\log 2$，减完再取指数得到 $[1/2,1]$，于是我们记下三个量

$$
m=\log2,\qquad \ell=1/2+1=3/2,\qquad
u=(1/2)\times2+1\times4=5.
$$

读到第二块，最大值升到了 $\log 4$。第一块的指数原来都除以 2，现在要改成除以 4，所以旧分子和旧分母都得再乘 $2/4=1/2$。第二块只有一项，按新基准计算出的指数为 $e^{\log 4-\log 4}=1$。更新后得到

$$
\begin{aligned}
\alpha&=1/2,\\
\ell_{\mathrm{new}}&=(1/2)(3/2)+1=7/4,\\
u_{\mathrm{new}}&=(1/2)5+1\times8=21/2,\\
o&=(21/2)/(7/4)=6.
\end{aligned}
$$

$m$ 记录读到的最大分数，$\ell$ 是减去这个最大值后的指数和，$u$ 是用这些指数给 Value 加权得到的和。换成向量形式的 Value，$u$ 也就成了向量，每个分量的算法相同。

**把三个数的例子推广到任意长度。**

先只看一个 Query 对应的一行。记所有分数 为 $s_1,\ldots,s_N$，Value 行向量为 $v_1,\ldots,v_N$。输出是：

$$
o=\frac{\sum_{j=1}^{N}e^{s_j}v_j}{\sum_{j=1}^{N}e^{s_j}}.
$$

为了数值稳定，减去行最大值 $m=\max_j s_j$，分子分母同时乘上 $e^{-m}$，比值不变：

$$
\ell=\sum_j e^{s_j-m},\qquad
u=\sum_j e^{s_j-m}v_j,\qquad
o=\frac{u}{\ell}.
$$

其中 $m$、$\ell$ 是标量，$u\in\mathbb R^{1\times d_h}$ 是尚未除以分母的输出累加量。只需要保存这三个量，就能继续读下一块，而不必保存所有分数。

假设已经处理了一些 Key，现在读到新的非空块 $J$。把旧结果与新块统一到新的最大值：

$$
m_{\mathrm{new}}=\max\left(m,\max_{j\in J}s_j\right),\qquad
\alpha=e^{m-m_{\mathrm{new}}}.
$$

新块用同一个基准计算：

$$
p_j=e^{s_j-m_{\mathrm{new}}},\qquad j\in J.
$$

于是：

$$
\ell_{\mathrm{new}}=\alpha\ell+\sum_{j\in J}p_j,\qquad
u_{\mathrm{new}}=\alpha u+\sum_{j\in J}p_jv_j.
$$

这里的 $p_j$ 只做了平移和取指数，最终还要除以整行的分母。$\alpha$ 就是前面例子里的 $1/2$，它同时修正旧分子和旧分母。

一开始取 $m=-\infty,\ell=0,u=0$。读到第一个含有效分数的块时取 $\alpha=0$，以后逐块更新 $(m,\ell,u)$，最后输出 $o=u/\ell$。这种边读边更新归一化所需信息的算法叫 **online softmax**，归一化的推导见 [Online normalizer calculation for softmax](https://arxiv.org/abs/1805.02867)。

**为什么合并后仍然正确？** 对旧块中任一分数，都有：

$$
e^{s_j-m_{\mathrm{new}}}
=e^{s_j-m}e^{m-m_{\mathrm{new}}}
=\alpha e^{s_j-m}.
$$

每个旧指数都要乘同一个 $\alpha$，所以直接给它们的和乘 $\alpha$ 就够了。这就是前面能丢掉旧分数的原因。

GPU 一次处理 $B_r$ 个 Query，读取 $B_c$ 对 Key 和 Value。临时分数块只有 $B_r\times B_c$ 个数，每个 Query 各自维护一个最大值、一个分母和一个 $d_h$ 维的分子。想象把刚才的手算并排做 $B_r$ 次，各行共用同一块 K/V 就行了。

[FlashAttention 原论文](https://arxiv.org/abs/2205.14135)和 [FlashAttention-2](https://tridao.me/publications/flash2/flash2.pdf)采用了不同的分块顺序和累加方式。想看这些公式怎么落到代码里，可以对照 [Triton Fused Attention 教程](https://triton-lang.org/main/getting-started/tutorials/06-fused-attention.html)。

<span id="causal-mask"></span>

<span id="624-causal-mask-与数值边界"></span>

<span id="624-因果掩码位置偏移与全遮蔽行"></span>

<span id="624-加上因果掩码后哪些位置该跳过"></span>

## 5. 加上因果掩码后，哪些位置该跳过

加上因果掩码，每个 Query 只和自己及更早的有效位置做计算。用绝对位置 $i$ 表示 Query、$j$ 表示 Key，就有

$$
s_{ij}=\begin{cases}
q_i k_j^\top/\sqrt{d_h},&j\le i\text{ 且 Key 有效},\\
-\infty,&\text{其他情况}.
\end{cases}
$$

**先做掩码，再求最大值和指数和。** 如果一整块都落在未来，就跳过它。跨过对角线的块里，有些位置可见，有些不可见，需要逐个判断。

有缓存时，最容易错的是对角线放在哪儿。假设已经缓存 5 个位置，现在又读进来 2 个。位置从 0 开始数，新 Query 的位置是 5、6，Key 的位置是 0 到 6。第一行能看到 0 到 5，第二行能看到 0 到 6。若把这个 $2\times7$ 矩阵左上角当作对角线起点，两行就分别只看得到 1 个和 2 个位置，漏掉了整整 5 个。

跳过无效位置时，还要区分两种情况。

1. **只有当前块全部被遮住。** 这一行的累计量原样保留。尤其在开头，旧最大值和块最大值都是 $-\infty$ 时，一旦做减法就会得到 NaN。
2. **整行都被遮住。** 这时 $\ell=0$，softmax 没有定义。有效的 Query 通常至少看得见自己。对补齐出来的 Query，可以直接跳过，或约定返回零向量并让下游忽略它。

<span id="cpu-reference"></span>

### 5.1 用 CPU 代码核对一行结果

下面的函数接收一行已经缩放过的分数 `scores`，用 `allowed` 指定能看到哪些 Key。试着把上面的例子跑一遍。

```python
import math

def online_attention_row(scores, values, allowed, block_size=2):
    if block_size <= 0 or not scores:
        raise ValueError("需要非空 scores 和正 block_size")
    if len(scores) != len(values) or len(scores) != len(allowed):
        raise ValueError("scores、values、allowed 长度必须一致")
    width = len(values[0])
    if width == 0 or any(len(v) != width for v in values):
        raise ValueError("每个 Value 必须具有相同的非零维度")

    m, denom = -math.inf, 0.0
    numer = [0.0] * width
    for start in range(0, len(scores), block_size):
        ids = [j for j in range(start, min(start + block_size, len(scores)))
               if allowed[j]]
        if not ids:
            continue  # 避免全遮蔽块中的 -inf - (-inf)
        if any(not math.isfinite(scores[j]) for j in ids):
            raise ValueError("有效位置的 score 必须有限")
        new_m = max(m, max(scores[j] for j in ids))
        alpha = 0.0 if denom == 0.0 else math.exp(m - new_m)
        weights = [math.exp(scores[j] - new_m) for j in ids]
        denom = alpha * denom + sum(weights)
        numer = [alpha * numer[c] + sum(w * values[j][c]
                 for w, j in zip(weights, ids)) for c in range(width)]
        m = new_m

    if denom == 0.0:
        raise ValueError("整行没有有效 Key，softmax 未定义")
    return [x / denom for x in numer]

scores = [0, math.log(2), math.log(4)]
values = [[2], [4], [8]]
print(online_attention_row(scores, values, [True, True, True]))   # [6.0]
print(online_attention_row(scores, values, [True, True, False]))  # [3.3333333333333335]
```

第一行输出 6。第二次把最后一个位置遮住，只剩第一块，输出回到 $10/3$。代码假设有效位置的 Value 都是有限数，遇到整行全被遮住时会报错。也可以把 `block_size` 换成 1 或 3，看看分块大小变化后结果是否一致。

<span id="backward-recomputation"></span>

### 5.2 反向也需要注意力权重，为什么没有把大矩阵存回来

训练时，反向传播还得用到注意力权重 $P$。前向算完把它丢了，反向需要哪一块就用 Q、K 重算哪一块。除了能读到 Q、K、V 和输出 $O$，还要能查到每行的归一化信息。仍然假设 dropout 为 0，恢复一个位置的权重只要算

$$
P_{ij}=\frac{e^{S_{ij}-m_i}}{\ell_i}.
$$

这里用的是**前向处理完整行后**的 $m_i$ 和 $\ell_i$，所以重算一块时，其他块的贡献已经包含在分母里。掩码沿用前向的规则，被遮住的位置权重和梯度都为零。

回到前面的单行例子，$P=[1/7,2/7,4/7]$，三个 Value 分别为 $[2,4,8]$，输出 $o=6$。设损失为 $L$，后续网络传回的梯度为 $g=\partial L/\partial o=1$。把第 $j$ 个 Value 增加 1，输出就增加 $P_j$。提高第 $j$ 个分数则会重新分配整行的权重，把输出往 $v_j$ 的方向拉。写成公式就是

$$
\frac{\partial L}{\partial v_j}=gP_j,\qquad
\frac{\partial L}{\partial s_j}=P_jg(v_j-o).
$$

代入三个位置，得到：

$$
\begin{aligned}
\frac{\partial L}{\partial V}&=[1/7,\ 2/7,\ 4/7],\\
\frac{\partial L}{\partial S}
&=[(1/7)(2-6),\ (2/7)(4-6),\ (4/7)(8-6)]\\
&=[-4/7,\ -4/7,\ 8/7].
\end{aligned}
$$

看梯度的符号也能验算。前两个 Value 都比当前输出 6 小，给它们更多权重会拉低输出，所以分数梯度为负。第三个 Value 是 8，梯度为正。三个分数梯度加起来恰好为零，因为给整行分数加上同一个常数，softmax 保持不变。

当 Value 和输出梯度 $g$ 都是向量时，分数梯度变成 $\partial L/\partial s_j=P_j\langle g,v_j-o\rangle$，尖括号表示内积。接下来沿 $QK^\top/\sqrt{d_h}$ 反传时也要除以 $\sqrt{d_h}$。多个 Query 会读到同一组 K、V，计算梯度时要把各行的贡献加起来。

[微调篇的 activation checkpointing](/posts/2026-06-16-llm-mem-opt-5-sft/#9-gradient-checkpointing用重算减少保存)也用重算来省显存。它可以重算一层或一段网络，FlashAttention 把重算安排在注意力算子内部。两者可以组合使用。

如果启用了 dropout，反向还要恢复前向用过的那一份随机掩码。具体算法见 [FlashAttention 原论文附录的反向推导与算法](https://arxiv.org/html/2205.14135v2#A2.SS2)。

## 6. 省下了什么，还留下了什么

开头那张 64 GiB 的分数矩阵，现在只需在片上逐块算。每块用完就更新每行的最大值、分子和分母，遇到更大的分数就给旧分子、旧分母一起换算。这样做在数学上和整行 softmax 等价，浮点计算的顺序变了，结果可能有细微差异。

稠密注意力要比较的 Query 和 Key 仍然那么多，单头计算量仍是 $O(N^2d_h)$。FlashAttention 省下的是完整中间矩阵占用的空间和反复读写显存的开销。回到上一篇的[工作区容量估算](/posts/2026-06-13-llm-mem-opt-2-inference/#4-prefill-与-decode临时工作区为何差这么多)，模型权重、输入输出和持久 KV 缓存都还在。实际能省多少显存、快多少，要在目标 GPU 上测。

想继续看训练时哪些张量占显存，可以读[微调实践](/posts/2026-06-16-llm-mem-opt-5-sft/)，其他主题可以从[大模型系列目录](/posts/2026-06-03-llm-knowledge-map/)找。

## 参考资料

1. Vaswani et al., [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
2. Dao et al., [FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness](https://arxiv.org/abs/2205.14135)
3. Dao, [FlashAttention-2](https://tridao.me/publications/flash2/flash2.pdf) 与 [Stanford CRFM 讲解](https://crfm.stanford.edu/2023/07/17/flash2.html#flashattention-recap)
4. Milakov and Gimelshein, [Online normalizer calculation for softmax](https://arxiv.org/abs/1805.02867)
5. [Triton Fused Attention 教程](https://triton-lang.org/main/getting-started/tutorials/06-fused-attention.html)
6. [NVIDIA Ampere Architecture In-Depth](https://developer.nvidia.com/blog/nvidia-ampere-architecture-in-depth/)
7. [FlashAttention - Tri Dao | Stanford MLSys #67](https://www.youtube.com/watch?v=gMOAud7hZg4)
8. [Flash Attention 原理详解（含代码讲解）](https://zhuanlan.zhihu.com/p/676655352)
9. [Making Deep Learning Go Brrrr From First Principles](https://horace.io/brrr_intro.html)
10. [Hugging Face Flash Attention](https://huggingface.co/docs/text-generation-inference/conceptual/flash_attention)

<details class="image-credits" data-pagefind-ignore>
<summary>配图来源与许可</summary>

1. Tri Dao，Stanford CRFM [FlashAttention-2：FlashAttention Recap](https://crfm.stanford.edu/2023/07/17/flash2.html#flashattention-recap)，见 [FlashAttention-2 论文 Fig. 1](https://tridao.me/publications/flash2/flash2.pdf#page=4) 和[原图](/images/llm-series/sourced/tri-dao-flashattention-two-blocks.png)。

</details>
