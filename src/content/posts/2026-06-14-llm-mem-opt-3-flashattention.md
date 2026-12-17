---
title: 大模型显存（五）：FlashAttention 为什么能节省显存？
published: 2026-06-14
description: 从 32K 上下文对应的注意力分数矩阵出发，推导 FlashAttention 如何利用在线 softmax 合并分块结果，并通过手算和 Python 代码验证因果掩码下的前向计算，分析反向传播如何重算注意力权重。
category: Deep Learning
tags:
- llm
- memory
- llm-memory-optimization-series
- flash-attention
draft: false
---

在上一篇[推理显存估算](/posts/2026-06-13-llm-mem-opt-2-inference/)中，我们算过一个 32K 输入的例子。当批量为 1、注意力头数为 32、每个头的维度为 128 时，单层的注意力分数矩阵用 BF16 存储需要 64 GiB，而这一层所有注意力头的输出加起来只有 256 MiB。两者相差 **256 倍**。

在每个注意力头中，一个查询位置要给 32,768 个位置分配权重，但最终只需要一个 128 维的加权和。既然后续计算只用到加权和，能否每次算出一部分权重，累加对应的结果，然后复用这部分空间？

难点在于 softmax 的分母取决于整行分数。第一块分数算完时，后面的分数尚未确定，当前各位置的权重也就无法确定。FlashAttention 利用了一个简单的性质，**归一化可以推迟到最后一步，分子和分母则可以分别按块累加**。下面先从这个分母的作用说起，再用同一个算例推导分块计算的方法。

<span id="attention-definition"></span>

<span id="622-传统-attention-计算回顾"></span>

<span id="622-先看完整保存中间矩阵的算法"></span>

<span id="1-普通-attention-为什么产生大矩阵"></span>

## 1. 标准注意力计算中的分数矩阵与权重矩阵

设序列中有 $N$ 个 token，单个注意力头的维度为 $d_h$。我们先考虑不使用 dropout 的自注意力，此时查询矩阵 $Q$、键矩阵 $K$ 和值矩阵 $V$ 的形状均为 $N\times d_h$。

对于第 $i$ 个查询位置，模型先用它的 Query 与每个位置的 Key 做点积，经过缩放并加上掩码后得到一行分数。softmax 将这一行分数转换为权重，模型再按权重对各位置的 Value 向量求和。把所有查询位置的计算写成矩阵形式，就是

$$
\begin{aligned}
S&=\frac{QK^\top}{\sqrt{d_h}}+M,\\
P&=\operatorname{softmax}_{\mathrm{row}}(S),\\
O&=PV\in\mathbb R^{N\times d_h}.
\end{aligned}
$$

其中，$M$ 是掩码。无掩码时 $M=0$，因果掩码则将未来位置的分数设为 $-\infty$，使对应的权重为 0。为了看清分块合并的过程，第 3、4 节的算例假设所有位置均可访问，第 5 节再讨论如何处理掩码。

对输出矩阵的第 $i$ 行，将 softmax 的定义代入加权和 $O_i=\sum_jP_{ij}V_j$，就能看出哪些数据必须保留。

$$
O_i=\sum_j\frac{e^{S_{ij}}}{\sum_k e^{S_{ik}}}V_j
=\frac{\sum_j e^{S_{ij}}V_j}{\sum_k e^{S_{ik}}}.
$$

每一项的分母都是这一行的指数和，所以只需累加一次分母。分子则是以指数项为系数对各个 Value 向量加权求和，维度始终为 $d_h$。无论序列有多长，**每一行只要保存一个标量分母和一个向量分子，就能继续合并其余位置的贡献**。为了避免浮点溢出，实际计算时还要额外保存一个最大值。

对照开头的 32K 输入，若将各步的结果完整存为 BF16 张量，单层的显存占用如下。

| 张量 | 单个注意力头的形状 | 32 个头合计 |
| --- | --- | --- |
| 分数矩阵 $S$ | $32768\times32768$ | 64 GiB |
| 权重矩阵 $P$ | $32768\times32768$ | 64 GiB |
| 输出矩阵 $O$ | $32768\times128$ | 256 MiB |

每个分数占 2 字节，因此完整的分数矩阵需要 $32\times32768^2\times2$ 字节。若改为 FP32，这一项就要占用 128 GiB。只要仍按稠密矩阵存储，即便因果掩码屏蔽了上三角区域，也要为这些位置分配空间。

表中列出的是各张量自身的大小。即使能复用空间，让 $P$ 覆盖 $S$，仍然需要容纳一个完整的中间矩阵。而且，如果把三个步骤拆开执行，就会产生额外的显存读写。

<span id="gpu-memory"></span>

<span id="621-gpu-内存层级"></span>

<span id="621-数据在显存和片上存储之间怎样搬运"></span>

<span id="2-数据在-hbm-和片上存储之间怎样搬运"></span>

## 2. 利用 GPU 片上存储减少对 HBM 的读写

以使用高带宽显存（HBM）的 GPU 为例。在分步实现中，第一个矩阵乘法内核将 $S$ 写入 HBM，softmax 内核从 HBM 读取 $S$ 并写入 $P$，最后一个矩阵乘法内核再读取 $P$ 与 $V$ 相乘。这样，$S$ 和 $P$ 各写入一次、读出一次。按上表估算，单是这两个中间矩阵的逻辑读写量就有 $4\times64=256$ GiB。

GPU 计算单元附近的寄存器和共享内存容量小得多，读写速度却更快。程序可以显式安排哪些数据留在共享内存中。只要选择合适的分块大小，单个线程块就能用这些片上资源处理一小部分 Query、Key 和 Value。具体的硬件资源配置见 [NVIDIA Ampere 架构说明](https://developer.nvidia.com/blog/nvidia-ampere-architecture-in-depth/)。

FlashAttention 将分数计算、softmax 和对 Value 的加权求和融合到同一个内核中。每处理完一块，内核就将这部分结果合入各行的累计值，下一块可以复用原有的片上空间。这样既节省了存放完整 $S$ 和 $P$ 的显存，也减少了内核之间传递这两个中间矩阵的开销。

关于计算能力、显存带宽与数据传输量如何共同影响执行时间，可以参考 [Making Deep Learning Go Brrrr From First Principles](https://horace.io/brrr_intro.html)。

<span id="tiled-attention"></span>

<span id="3-只保留小块怎样接着算下去"></span>

## 3. 两个 K/V 分块的注意力输出如何合并

先用一个 Query 和三个位置演示。设三个分数为 $[0,\log 2,\log 4]$，为便于手算，三个 Value 都取标量，依次为 $[2,4,8]$。这里的 $\log$ 是自然对数，因此分数取指数后恰好得到 $[1,2,4]$。

| 位置 | 分数取指数 | Value | 指数项乘以 Value |
| --- | --- | --- | --- |
| 1 | 1 | 2 | 2 |
| 2 | 2 | 4 | 8 |
| 3 | 4 | 8 | 32 |
| 合计 | **7** | | **42** |

按整行计算，三个位置的权重分别为 $[1/7,2/7,4/7]$，输出为 $42/7=6$。现在将前两个位置分到第一块，第三个位置单独作为第二块。

- 第一块的指数和为 $1+2=3$，局部输出为 $(2+8)/3=10/3$。
- 第二块只有一个位置，指数和为 4，局部输出为 $32/4=8$。

直接对两个局部输出取平均，得到 $(10/3+8)/2=17/3$，比 6 小。原因在于第二块虽然只有一个位置，却占了整行权重的 $4/7$。直接平均将它的权重降到了 $1/2$。

**合并时，每个分块的权重应等于它的指数和占整行指数和的比例。** 在这个例子中，两个分块分别占 $3/7$ 和 $4/7$，因此合并结果为 $(3/7)(10/3)+(4/7)8=6$。

下图展示了这一过程。红色和蓝色分别表示第一块和第二块的计算，浅蓝色背景表示存放在 HBM 中的数据，橙色虚线框表示只在片上计算的中间结果。

![同一批 Query 先后读取红、蓝两块 K/V，橙色虚线框表示只在片上计算的中间结果，右侧按累计指数和调整第一块输出，再加入第二块的贡献](/images/llm-series/annotated/foundation-flashattention-two-blocks-zh.webp)

先看图中的红色公式。第一块分数 $S^{(1)}$ 逐项取指数后得到 $A^{(1)}$。底部的 $l^{(1)}$ 是第一块中每行的指数和，右侧的 $O^{(1)}$ 是归一化后的局部输出。在上面的算例中，两者分别对应 3 和 $10/3$。

再看蓝色公式。将第二块的指数和加到 $l^{(1)}$ 上，得到两块共同的分母 $l^{(2)}=7$。灰色箭头指向的修正系数 $l^{(1)}/l^{(2)}$ 正是 $3/7$。第一块的局部输出乘以这个系数后，再加上第二块按共同分母计算出的贡献，就得到两块合并后的输出。

合并时，第一块只需要提供指数和与局部输出。第一块的分数 $S^{(1)}$ 和指数矩阵 $A^{(1)}$ 在计算完这两个量后，就可以释放。

图中为了突出合并过程，省略了缩放和掩码。接下来用相同的三个分数，看看实际计算时如何避免指数溢出。

<span id="online-softmax"></span>

<span id="623-在线-softmax无-mask-的前向合并"></span>

<span id="623-在线-softmax每次读一块怎样合成同一个结果"></span>

<span id="4-在线-softmax每次读一块怎样合成同一个结果"></span>

## 4. 在线 softmax 的递推公式与数值稳定性

上一节在每个分块内做了一次除法，合并时还要修正之前的分母。第 1 节的分式给出了更直接的做法，**每一块只累加分子和分母，最后再做一次除法**。

仍用前两个位置作为第一块，最后一个位置作为第二块。两块各自对分子和分母的贡献为

| 分块 | 分子，按指数项对 Value 加权求和 | 分母，指数项之和 |
| --- | --- | --- |
| 第一块 | $1\times2+2\times4=10$ | $1+2=3$ |
| 第二块 | $4\times8=32$ | $4$ |

将两列分别求和，得到同一个输出。

$$
o=\frac{10+32}{3+4}=\frac{42}{7}=6.
$$

**为什么还要保存行最大值？** 设三个分数同时增加 1,000。由于每个指数项都乘上了相同的 $e^{1000}$，分子和分母中的这个因子会相互抵消，结果仍然是 6。但如果直接用普通双精度浮点数计算 $e^{1000}$，还没来得及相除，指数运算就已经溢出。

从每个分数中减去行最大值，所有指数项都会落在 0 到 1 之间，上述问题就解决了。分块计算时，行最大值也会随着新数据的加入发生变化，因此要同步调整之前累加的分子和分母。

回到原来的三个分数。第一块中最大的分数为 $m=\log 2$，将它从两个分数中分别减去，相当于把原来的指数项 $[1,2]$ 同时除以 2，得到 $[1/2,1]$。用 $\ell$ 表示分母，$u$ 表示分子，此时保存的三个量为

$$
\begin{aligned}
m&=\log2,\\
\ell&=1/2+1=3/2,\\
u&=(1/2)\times2+1\times4=5.
\end{aligned}
$$

第二块的分数为 $\log 4$，超过了第一块的最大值 $\log 2$。若从一开始就按 $\log 4$ 计算，第一块的指数项应该是 $[1/4,1/2]$，恰好是之前的 $[1/2,1]$ 乘以 $1/2$。

因此，只需给原有的 $\ell$ 和 $u$ 同时乘上修正系数 $\alpha=2/4=1/2$。第二块的指数项为 $e^{\log 4-\log 4}=1$，它对分母的贡献为 1，对分子的贡献为 8。更新后得到

$$
\begin{aligned}
\alpha&=1/2,\\
\ell_{\mathrm{new}}&=(1/2)(3/2)+1=7/4,\\
u_{\mathrm{new}}&=(1/2)5+1\times8=21/2,\\
o&=(21/2)/(7/4)=6.
\end{aligned}
$$

可以用刚才的结果验算。新的分子 $21/2$ 和分母 $7/4$ 恰好是原始分子 42 和分母 7 同时除以 4 的结果。即使给三个分数都加上 1,000，减去各自处理阶段的最大值后，分数差仍然相同，整个过程中也无须计算 $e^{1000}$。

**推广到任意长度的序列。** 对于某个 Query，记 $N$ 个分数为 $s_1,\ldots,s_N$，对应的 Value 向量为 $v_1,\ldots,v_N$。根据第 1 节的公式，该行输出为

$$
o=\frac{\sum_{j=1}^{N}e^{s_j}v_j}{\sum_{j=1}^{N}e^{s_j}}.
$$

令 $m=\max_j s_j$。将分子和分母同时乘以 $e^{-m}$，可以将上述计算改写为

$$
\begin{aligned}
\ell&=\sum_j e^{s_j-m},\\
u&=\sum_j e^{s_j-m}v_j,\\
o&=\frac{u}{\ell}.
\end{aligned}
$$

$m$ 和 $\ell$ 都是标量，分子 $u\in\mathbb R^{1\times d_h}$ 与 Value 向量的维度相同。将最大值和求和的范围限制在已经处理过的位置上，这三个量就分别对应算例中每处理完一块所保留的状态。

假设已经处理完前几个分块，现在读入新的非空分块 $J$。首先更新最大值，并计算旧分子和旧分母的修正系数。

$$
\begin{aligned}
m_{\mathrm{new}}&=\max\left(m,\max_{j\in J}s_j\right),\\
\alpha&=e^{m-m_{\mathrm{new}}}.
\end{aligned}
$$

对于新块中的位置 $j$，用更新后的最大值计算指数项

$$
p_j=e^{s_j-m_{\mathrm{new}}},\qquad j\in J.
$$

将旧分子和旧分母乘以 $\alpha$，再分别累加新块的贡献，得到

$$
\begin{aligned}
\ell_{\mathrm{new}}&=\alpha\ell+\sum_{j\in J}p_j,\\
u_{\mathrm{new}}&=\alpha u+\sum_{j\in J}p_jv_j.
\end{aligned}
$$

算例中的新最大值从 $\log 2$ 增至 $\log 4$，因此 $\alpha=1/2$。如果下一块没有更大的分数，$m_{\mathrm{new}}=m$，此时 $\alpha=1$，直接累加新块的贡献即可。

这就是 **在线 softmax** 的计算过程。初始状态为 $m=-\infty,\ell=0,u=0$，遇到第一个含有效分数的块时取 $\alpha=0$。此后逐块更新 $(m,\ell,u)$，处理完整行后输出 $o=u/\ell$。归一化的推导见 [Online normalizer calculation for softmax](https://arxiv.org/abs/1805.02867)。

之所以可以直接缩放两个累计值，是因为对任意一个已处理的分数 $s_j$ 都有

$$
e^{s_j-m_{\mathrm{new}}}
=e^{s_j-m}e^{m-m_{\mathrm{new}}}
=\alpha e^{s_j-m}.
$$

等号右侧的 $\alpha$ 与位置 $j$ 无关，因此可以提到求和符号外。即使前面已经处理了几千个位置，更新最大值时也只需缩放一个标量 $\ell$ 和一个向量 $u$。

在 GPU 上，每次可以同时处理 $B_r$ 个 Query 和 $B_c$ 对 Key、Value。临时分数矩阵的形状为 $B_r\times B_c$，每个 Query 各自维护一组 $(m,\ell,u)$。例如，若每次处理 64 行、64 列，临时分数块只有 4,096 个元素。延长序列会增加需要处理的分块数量，但在分块大小固定时，单个分数块的大小保持不变。

[FlashAttention 原论文](https://arxiv.org/abs/2205.14135)和 [FlashAttention-2](https://tridao.me/publications/flash2/flash2.pdf)采用了不同的分块顺序和累加方式。将上述递推公式与 [Triton Fused Attention 教程](https://triton-lang.org/main/getting-started/tutorials/06-fused-attention.html)中的实现对照起来，可以进一步理解内核如何并行更新多行的累计值。

<span id="causal-mask"></span>

<span id="624-causal-mask-与数值边界"></span>

<span id="624-因果掩码位置偏移与全遮蔽行"></span>

<span id="624-加上因果掩码后哪些位置该跳过"></span>

<span id="5-加上因果掩码后哪些位置该跳过"></span>

## 5. 因果掩码下的分块计算与反向传播

前面的例子中，三个位置都参与了分子和分母的计算。若最后一个位置是未来位置，它的权重应为 0，输出就应该等于前两个位置的局部输出 $10/3$。实现这一点的关键是，**应用掩码后，再计算当前块的最大值和指数和**。

设 $i$ 和 $j$ 分别为 Query 与 Key 在完整序列中的绝对位置。使用因果掩码后，只有有效且满足 $j\le i$ 的 Key 才能参与计算。

$$
s_{ij}=\begin{cases}
q_i k_j^\top/\sqrt{d_h},&j\le i\text{ 且 Key 有效},\\
-\infty,&\text{其他情况}.
\end{cases}
$$

对于完全位于未来的分块，内核可以跳过整个分块。若分块横跨掩码边界，则需要逐行判断哪些 Key 对当前 Query 可见。

使用 KV Cache 时，要特别注意 Query 的局部行号与绝对位置之间的差异。例如，模型已缓存 5 个位置，本轮又输入 2 个 token。按从 0 开始的编号，分数矩阵的形状为 $2\times7$，其中两行分别对应位置 5 和 6。

| Query 的局部行号 | 在完整序列中的位置 | 正确可见的 Key | 误用局部行号时可见的 Key |
| --- | --- | --- | --- |
| 0 | 5 | 0 至 5 | 0 |
| 1 | 6 | 0 至 6 | 0 至 1 |

如果直接从矩阵左上角开始构造下三角掩码，每行都会漏掉 5 个有效位置。这里应先给局部行号加上缓存长度 5，再与 Key 的绝对位置比较。

掩码还会影响在线 softmax 的更新。处理时需要区分以下两种情况。

1. **当前块中没有可见的 Key**。跳过当前行在这一块中的计算，保留原有的累计值。如果此前也没有有效位置，两个最大值都是 $-\infty$，直接相减会得到 NaN。
2. **整行都没有可见的 Key**。此时 $\ell=0$，softmax 没有定义。有效的 Query 通常至少能访问自身。对于补齐序列时添加的 Query，可以跳过计算，或约定返回零向量并让后续计算忽略它。

<span id="cpu-reference"></span>

<span id="51-用-cpu-代码核对一行结果"></span>

### 5.1 用 Python 验证分块计算和掩码处理

下面的函数在 CPU 上复现前面的算例。`scores` 是缩放后的分数，`allowed` 指定哪些位置可见。循环每次读取 `block_size` 个位置，变量 `m`、`denom` 和 `numer` 分别对应最大值 $m$、分母 $\ell$ 和分子 $u$。代码假设有效位置的分数和 Value 都是有限数。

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

第一次调用保留全部三个位置，输出为 6。第二次调用屏蔽最后一个位置，第二块没有可见的 Key，因此 `continue` 直接跳过这一块，输出为 $10/3$。如果整行被屏蔽，函数则会在除法前抛出异常。

还可以把 `block_size` 分别设为 1 和 3。前者每处理一个位置就更新一次累计值，后者一次处理整行。对同一个掩码，两者应得到相同的结果。将三个分数都增加 1,000，再运行这两组测试，也可以验证减去最大值的作用。

<span id="backward-recomputation"></span>

<span id="52-反向也需要注意力权重为什么没有把大矩阵存回来"></span>

### 5.2 反向传播如何按块重算注意力权重

前向计算结束后，注意力权重矩阵 $P$ 的临时空间已经被复用。训练时，反向传播还需要用到 $P$ 来计算梯度。若为了反向传播保存整个矩阵，显存占用又会随序列长度的平方增长。

FlashAttention 在前向传播中保存每一行的归一化信息，并保留反向计算所需的 Q、K、V 和输出 $O$。反向传播时，内核用当前分块对应的 Query 和 Key 重新计算分数，再恢复这一块的权重。当 dropout 为 0 时，第 $i$ 行、第 $j$ 列的权重为

$$
P_{ij}=\frac{e^{S_{ij}-m_i}}{\ell_i}.
$$

在第 4 节未加掩码的算例中，反向传播处理第一块时，只需重算前两个分数 $[0,\log 2]$。从前向计算中读取**整行的最大值 $m=\log 4$ 和分母 $\ell=7/4$**，即可恢复两个位置的权重。

$$
P_1=\frac{1/4}{7/4}=\frac{1}{7},\qquad
P_2=\frac{1/2}{7/4}=\frac{2}{7}.
$$

如果误用第一块自己的归一化信息，就会得到 $[1/3,2/3]$，相当于忽略了第三个位置。使用整行统计量，就可以在不访问第三个位置的情况下恢复前两个权重。被掩码屏蔽的位置仍按前向规则处理，其权重和分数梯度均为零。

恢复权重后就可以计算梯度。沿用 $P=[1/7,2/7,4/7]$、$V=[2,4,8]$ 和输出 $o=6$，设损失为 $L$，后续网络传回的梯度为 $g=\partial L/\partial o=1$。

当权重固定时，将第 $j$ 个 Value 增加 1，输出就增加 $P_j$。提高第 $j$ 个分数则会改变所有位置的权重，使输出更接近 $v_j$。因此，分数梯度还取决于 $v_j$ 与当前输出 $o$ 的差值。

$$
\frac{\partial L}{\partial v_j}=gP_j,\qquad
\frac{\partial L}{\partial s_j}=P_jg(v_j-o).
$$

将三个位置的权重与 Value 代入上式，得到

$$
\begin{aligned}
\frac{\partial L}{\partial V}&=[1/7,\ 2/7,\ 4/7],\\
\frac{\partial L}{\partial S}
&=\frac{1}{7}[2-6,\ 2(4-6),\ 4(8-6)]\\
&=[-4/7,\ -4/7,\ 8/7].
\end{aligned}
$$

前两个 Value 均小于当前输出 6，提高它们的分数会降低输出，因此分数梯度为负。第三个 Value 为 8，对应的分数梯度为正。三个分数梯度之和恰好为零，这与整行分数同时增加 1,000 后输出保持不变的结论一致。

当 Value 和输出梯度 $g$ 都是向量时，分数梯度为 $\partial L/\partial s_j=P_j\langle g,v_j-o\rangle$，尖括号表示向量内积。有了前向保存的 $o$，再结合当前块的权重、Value 和传回的梯度，就能计算这一块的分数梯度。接着沿 $QK^\top/\sqrt{d_h}$ 反向传播，保留 $1/\sqrt{d_h}$ 这一缩放因子。由于多个 Query 可能访问同一组 K 和 V，计算 K 和 V 的梯度时需要累加各行的贡献。

这种按需重算的思路与[微调篇中的激活检查点（activation checkpointing）](/posts/2026-06-16-llm-mem-opt-5-sft/#9-gradient-checkpointing用重算减少保存)相通。激活检查点可以对一层或一段网络进行重算，FlashAttention 则在注意力算子内部按块重算，两者可以组合使用。

如果启用了 dropout，反向传播还需要恢复前向传播时使用的同一份随机掩码。具体实现可参考 [FlashAttention 原论文附录中的反向推导与算法](https://arxiv.org/html/2205.14135v2#A2.SS2)。

<span id="6-省下了什么还留下了什么"></span>

## 6. FlashAttention 对显存占用、访存量和计算量的影响

回到开头的 32K 输入示例。完整的分数矩阵需要 64 GiB，但在计算每个 Query 的输出时，跨分块保留的只有一个最大值、一个指数和与一个 128 维的加权和。随着新分块加入，内核按新的最大值修正这组累计量，最终得到与整行 softmax 数学等价的结果。浮点运算顺序不同，实际输出可能有细微差异。

**分块改变了中间结果的存储方式，稠密注意力的计算量仍为 $O(N^2d_h)$。** 每个 Query 依然要与所有允许访问的 Key 计算点积。训练时，反向传播还会额外重算部分中间结果，以减少读写 HBM 的开销。

结合上一篇的[工作区容量估算](/posts/2026-06-13-llm-mem-opt-2-inference/#4-prefill-与-decode临时工作区为何差这么多)，整段 Prefill 的分数矩阵有 $N$ 行，常规单步 Decode 的分数矩阵只有一行。前者更容易受完整中间矩阵的存储开销影响，后者则仍需读取随上下文增长的 KV Cache。评估 FlashAttention 的收益时，应分别测量两个阶段的显存峰值和运行时间。

关于训练时激活与模型状态分别占用多少显存，可以继续阅读[微调实践](/posts/2026-06-16-llm-mem-opt-5-sft/)。显存系列的其他文章收录在[大模型系列目录](/posts/2026-06-03-llm-knowledge-map/)中。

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
