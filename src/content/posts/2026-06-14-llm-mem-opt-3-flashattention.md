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

在上一篇[推理显存估算](/posts/2026-06-13-llm-mem-opt-2-inference/)中，我们计算了长序列在 Prefill 阶段的显存占用。当输入长度为 32K、注意力头数为 32 时，即使批量为 1，采用 BF16 存储单层的完整注意力分数矩阵也需要 64 GiB。然而，后续网络只需要注意力层的输出，分数矩阵只是计算过程中产生的中间结果。

如果能将分数矩阵拆成小块，每算完一块就累加它对输出的贡献，下一块就能复用这部分空间。难点在于，softmax 需要用整行分数的指数之和作为分母。处理第一块时，后续各块的分数尚未算出，当前块中每个位置的最终权重也就无法确定。

FlashAttention 将注意力输出写成一个分式，**按块累加分子和分母，处理完整行后再做归一化**。如果已经计算出各分块的局部输出，也可以根据新的分母修正已有结果。这样，每行只需保留少量累计值，分数和权重都可以在 GPU 片上逐块计算，避免将完整的中间矩阵反复写入显存再读出。

<span id="attention-definition"></span>

<span id="622-传统-attention-计算回顾"></span>

<span id="622-先看完整保存中间矩阵的算法"></span>

<span id="1-普通-attention-为什么产生大矩阵"></span>

## 1. 标准注意力计算中的分数矩阵与权重矩阵

假设输入序列包含 $N$ 个 token，我们以单个注意力头为例分析前向计算，暂不考虑 dropout。设每个头的维度为 $d_h$，则 Query、Key 和 Value 对应的矩阵 $Q,K,V$ 的形状均为 $N\times d_h$。

矩阵乘积 $QK^\top$ 的第 $i$ 行、第 $j$ 列是位置 $i$ 的 Query 与位置 $j$ 的 Key 的点积。将点积除以 $\sqrt{d_h}$，再加上掩码 $M$，就得到分数矩阵 $S$。对 $S$ 逐行进行 softmax 归一化，得到权重矩阵 $P$，最后用 $P$ 对 Value 向量加权求和。

$$
S=\frac{QK^\top}{\sqrt{d_h}}+M,\qquad
P=\operatorname{softmax}_{\mathrm{row}}(S),\qquad
O=PV\in\mathbb R^{N\times d_h}.
$$

不使用掩码时，$M=0$。使用因果掩码时，$M$ 在允许访问的位置取 0，在未来位置取 $-\infty$。由于 $e^{-\infty}=0$，未来位置在归一化后的权重也为 0。

$S$ 和 $P$ 的每一行对应一个 Query，每一列对应一个 Key，因此**两个中间矩阵的形状均为 $N\times N$**。其中，$P_{ij}$ 表示计算第 $i$ 个位置的输出时，第 $j$ 个 Value 所占的权重。对这一行的 $N$ 个位置加权求和后，得到的输出 $O_i=\sum_jP_{ij}V_j$ 是一个 $d_h$ 维向量。这就解释了为什么输出矩阵的大小随序列长度线性增长，两个中间矩阵却随序列长度的平方增长。

代入开头的例子，当批量为 1、注意力头数为 32、$N=32768$ 时，所有头的 BF16 分数矩阵合计占用 $32\times32768^2\times2$ 字节，即 64 GiB。如果采用 FP32，显存占用将增加到 128 GiB。因果掩码虽然屏蔽了上三角区域，但稠密矩阵仍然为这些位置分配存储空间。

如果分别执行上面的三个步骤，矩阵乘法会先将 $S$ 写入显存，softmax 再读出 $S$ 并将结果 $P$ 写回显存，最后一次矩阵乘法还要读出 $P$ 与 $V$ 相乘。序列长度每增加一倍，两个中间矩阵的存储空间和读写数据量都会变为原来的四倍。

<span id="gpu-memory"></span>

<span id="621-gpu-内存层级"></span>

<span id="621-数据在显存和片上存储之间怎样搬运"></span>

<span id="2-数据在-hbm-和片上存储之间怎样搬运"></span>

## 2. 利用 GPU 片上存储减少对 HBM 的读写

在采用高带宽显存（HBM）的 GPU 上，Q、K、V 通常存放在容量较大的 HBM 中。靠近计算单元的寄存器和共享内存（shared memory）容量有限，但读写速度更快。如果一个分数块能在片上完成归一化和加权求和，就可以省去将中间结果写入 HBM 再读回的开销。

寄存器和共享内存的可用容量限制了单个线程块每次能处理的数据量。GPU 缓存由硬件自动管理，共享内存则允许程序显式安排数据的存放和复用。具体的硬件资源配置见 [NVIDIA Ampere 架构说明](https://developer.nvidia.com/blog/nvidia-ampere-architecture-in-depth/)。

FlashAttention 将注意力分数的计算、softmax 归一化和对 Value 的加权求和融合到同一个内核中。每处理完一个分块，内核就更新各行的累计结果，并复用片上空间处理下一个分块。

关于计算能力、显存带宽与数据传输量如何共同影响执行时间，可以参考 [Making Deep Learning Go Brrrr From First Principles](https://horace.io/brrr_intro.html)。

<span id="tiled-attention"></span>

<span id="3-只保留小块怎样接着算下去"></span>

## 3. 两个 K/V 分块的注意力输出如何合并

如下图所示，固定同一组 Query，沿序列维度将 Key 和 Value 分成两块。红色公式对应第一块，蓝色公式对应第二块。浅蓝色背景表示保存在 HBM 中的输入和输出，橙色虚线框表示只在片上计算的中间结果。

![同一批 Query 先后读取红、蓝两块 K/V，右侧按累计指数和调整第一块输出，再加入第二块的贡献](/images/llm-series/sourced/tri-dao-flashattention-two-blocks.png)

- **计算第一块的局部输出（红色）**。将 $Q$ 与第一块 Key 的转置相乘，得到分数矩阵 $S^{(1)}$，再逐项取指数，得到 $A^{(1)}$。图中底部的 $l^{(1)}$ 表示第一块中各行的指数和。将 $A^{(1)}$ 的每一行除以对应的指数和，再与 $V^{(1)}$ 相乘，就得到第一块的局部输出 $O^{(1)}$。
- **合并第二块的计算结果（蓝色）**。计算第二块的分数并取指数，得到 $A^{(2)}$。将第二块的逐行指数和加到 $l^{(1)}$ 上，得到两块共同的分母 $l^{(2)}$。此时，第一块的输出仍以 $l^{(1)}$ 为分母，需要先按行乘以 $l^{(1)}/l^{(2)}$，再加上第二块按 $l^{(2)}$ 归一化后对 $V^{(2)}$ 的加权结果。

图中右侧灰色箭头指向的正是这个修正系数。以其中一行为例，乘以 $l^{(1)}$ 恰好抵消第一块已经做过的除法，再除以 $l^{(2)}$，两块的贡献就采用了相同的分母。

后续计算只需要第一块中每一行的指数和与局部输出，所以 $S^{(1)}$ 和 $A^{(1)}$ 占用的存储空间可以直接供第二块复用。

为了突出分块合并的过程，图中省略了分数缩放和掩码。实际计算还需要考虑数值稳定性，较大的分数直接取指数可能导致浮点溢出。下面通过一个具体算例，说明如何在逐块合并时同时解决这个问题。

<span id="online-softmax"></span>

<span id="623-在线-softmax无-mask-的前向合并"></span>

<span id="623-在线-softmax每次读一块怎样合成同一个结果"></span>

<span id="4-在线-softmax每次读一块怎样合成同一个结果"></span>

## 4. 在线 softmax 的递推公式与数值稳定性

假设某个 Query 对应的三个分数为 $[0,\log 2,\log 4]$，三个位置的 Value 均为标量，依次为 $[2,4,8]$。这里的 $\log$ 表示自然对数，因此对三个分数取指数后得到 $[1,2,4]$。若一次性计算整行 softmax，三个位置的权重分别为 $[1/7,2/7,4/7]$。

现在将这三个位置分为两块，第一块包含前两个位置，第二块只包含最后一个位置。我们先分别累加分子和分母，最后再做归一化。

第一块对分母的贡献为 $1+2=3$，对分子的贡献为 $1\times2+2\times4=10$。第二块对分母的贡献为 $4$，对分子的贡献为 $4\times8=32$。将两个分块的贡献分别相加，得到

$$
o=\frac{10+32}{3+4}=\frac{42}{7}=6.
$$

如果采用上一节图中的计算方式，第一块的局部输出为 $O^{(1)}=10/3$。加入第二块后，分母从 3 增加到 7，因此需要将第一块的输出乘以 $3/7$，再加上第二块的贡献，得到 $(3/7)(10/3)+(4/7)8=6$。两种计算方式的结果相同。

这个例子也说明了为什么不能直接对局部输出取平均。两个分块的指数和分别是 3 和 4，因此它们在最终输出中所占的权重分别为 $3/7$ 和 $4/7$。直接取平均相当于给每个分块分配一半的权重，得到的结果为 $(10/3+8)/2=17/3$，低于正确结果 6。

**为了避免指数运算溢出，可以先从各个分数中减去行最大值。** 这相当于给分子和分母乘以同一个缩放系数，因此不会改变两者的比值。计算第一块时，已知的最大分数为 $m=\log 2$，减去它再取指数得到 $[1/2,1]$。记指数之和为 $\ell$，以这些指数为权重得到的 Value 加权和为 $u$，则第一块的累计结果为

$$
m=\log2,\qquad \ell=1/2+1=3/2,\qquad
u=(1/2)\times2+1\times4=5.
$$

处理第二块时，最大分数从 $\log 2$ 更新为 $\log 4$。第一块的指数原先都除以了 2，现在需要改为除以 4，因此已有的分子和分母都应乘以 $2/4=1/2$。第二块按新的最大值计算，指数为 $e^{\log 4-\log 4}=1$。将修正系数记作 $\alpha$，更新过程如下。

$$
\begin{aligned}
\alpha&=1/2,\\
\ell_{\mathrm{new}}&=(1/2)(3/2)+1=7/4,\\
u_{\mathrm{new}}&=(1/2)5+1\times8=21/2,\\
o&=(21/2)/(7/4)=6.
\end{aligned}
$$

到这里，我们只用三个累计量就得到了与整行计算相同的结果。$m$ 记录已处理位置的最大分数，$\ell$ 和 $u$ 分别记录以该最大值为基准计算的分母和分子。如果 Value 是向量，$u$ 就是维度相同的向量，各分量的更新方式与标量算例相同。

将上述计算推广到长度为 $N$ 的序列。设某个 Query 对应的分数为 $s_1,\ldots,s_N$，Value 行向量为 $v_1,\ldots,v_N$，则该位置的注意力输出为

$$
o=\frac{\sum_{j=1}^{N}e^{s_j}v_j}{\sum_{j=1}^{N}e^{s_j}}.
$$

令 $m=\max_j s_j$。将分子和分母同时乘以 $e^{-m}$，可以将上述计算改写为

$$
\ell=\sum_j e^{s_j-m},\qquad
u=\sum_j e^{s_j-m}v_j,\qquad
o=\frac{u}{\ell}.
$$

其中 $m$、$\ell$ 是标量，$u\in\mathbb R^{1\times d_h}$ 是尚未归一化的加权和。上式针对完整序列成立，如果将求和与取最大值的范围限定在已经处理的位置上，就可以用同样的定义描述计算过程中的任意一步。

假设已经保存了前几个分块的 $m,\ell,u$，当前要处理的非空分块为 $J$。比较原有最大值与当前块的最大值，得到新的行最大值 $m_{\mathrm{new}}$ 以及旧分子、旧分母的修正系数 $\alpha$。

$$
m_{\mathrm{new}}=\max\left(m,\max_{j\in J}s_j\right),\qquad
\alpha=e^{m-m_{\mathrm{new}}}.
$$

对于新块中的位置 $j$，用更新后的最大值计算指数项

$$
p_j=e^{s_j-m_{\mathrm{new}}},\qquad j\in J.
$$

将旧分子和旧分母乘以 $\alpha$，再分别累加新块的贡献，得到

$$
\ell_{\mathrm{new}}=\alpha\ell+\sum_{j\in J}p_j,\qquad
u_{\mathrm{new}}=\alpha u+\sum_{j\in J}p_jv_j.
$$

$p_j$ 表示相对于当前最大值计算出的指数项，在整行归一化之前，它还会随着最大值的变化而调整。在前面的例子中，$\alpha$ 等于 $1/2$。如果新块中没有更大的分数，则 $m_{\mathrm{new}}=m$，此时 $\alpha=1$，原有的累计量无须缩放。

初始状态为 $m=-\infty,\ell=0,u=0$。首次遇到包含有效分数的块时取 $\alpha=0$，此后每处理一个分块便更新一次 $(m,\ell,u)$，直到处理完整行后输出 $o=u/\ell$。这种逐步维护归一化信息的算法称为**在线 softmax（online softmax）**，相关推导见 [Online normalizer calculation for softmax](https://arxiv.org/abs/1805.02867)。

递推公式的关键在于，行最大值发生变化时，所有已处理位置的指数项都会按相同的比例缩放。对于任意一个已经处理过的分数 $s_j$，都有

$$
e^{s_j-m_{\mathrm{new}}}
=e^{s_j-m}e^{m-m_{\mathrm{new}}}
=\alpha e^{s_j-m}.
$$

由于 $\alpha$ 与位置 $j$ 无关，可以将它提到求和符号外。因此，将 $\ell$ 和 $u$ 分别乘以 $\alpha$，就等价于按照新的最大值逐项重新计算之前的指数和与加权和。这也是分块计算无须保留历史分数的原因。

在 GPU 上，一个线程块可以同时处理 $B_r$ 个 Query，读取包含 $B_c$ 对 Key 和 Value 的分块。此时临时分数矩阵的形状为 $B_r\times B_c$。这 $B_r$ 行共用同一个 K/V 分块，但每行都独立维护自己的最大值、分母和 $d_h$ 维的分子。

[FlashAttention 原论文](https://arxiv.org/abs/2205.14135)和 [FlashAttention-2](https://tridao.me/publications/flash2/flash2.pdf)采用了不同的分块顺序和累加方式。将上述递推公式与 [Triton Fused Attention 教程](https://triton-lang.org/main/getting-started/tutorials/06-fused-attention.html)中的实现对照起来，可以进一步理解内核如何并行更新多行的累计值。

<span id="causal-mask"></span>

<span id="624-causal-mask-与数值边界"></span>

<span id="624-因果掩码位置偏移与全遮蔽行"></span>

<span id="624-加上因果掩码后哪些位置该跳过"></span>

<span id="5-加上因果掩码后哪些位置该跳过"></span>

## 5. 因果掩码下的分块计算与反向传播

使用因果掩码时，每个 Query 只能访问当前位置及之前的有效 Key。因此，计算行最大值和指数和之前，需要先确定哪些位置可以参与计算。设 $i$ 和 $j$ 分别为 Query 与 Key 在完整序列中的绝对位置，则掩码处理后的分数为

$$
s_{ij}=\begin{cases}
q_i k_j^\top/\sqrt{d_h},&j\le i\text{ 且 Key 有效},\\
-\infty,&\text{其他情况}.
\end{cases}
$$

如果当前分块中所有 Key 的位置都晚于某个 Query 的位置，就可以跳过该分块中对应行的计算。对于跨越掩码边界的分块，仍然需要逐个判断哪些位置可以参与计算。

使用 KV Cache 时，Query 的局部行号和它在序列中的绝对位置可能不同。例如，已经缓存了 5 个位置，本轮又输入 2 个 token。按从 0 开始的编号，两个新 Query 的绝对位置分别为 5 和 6，而 Key 的位置范围为 0 至 6。因此，第一行可以访问位置 0 至 5，第二行可以访问位置 0 至 6。如果直接从 $2\times7$ 矩阵的左上角构造下三角掩码，两行就只能分别访问 1 个和 2 个位置，每行都会漏掉 5 个有效位置。

应用掩码后，还需要区分当前分块没有有效 Key 和整行没有有效 Key 这两种情况。

1. **当前分块的某一行全部被屏蔽**。跳过这一行在当前分块中的计算，保留原有的累计量。如果之前还没有遇到有效位置，旧最大值和当前块的最大值都是 $-\infty$，直接计算两者之差会得到 NaN。
2. **整行都没有有效 Key**。此时 $\ell=0$，softmax 没有定义。有效的 Query 通常至少可以访问自身。对于补齐序列时添加的 Query，可以直接跳过计算，或按实现约定返回零向量，让后续计算忽略这些位置。

<span id="cpu-reference"></span>

<span id="51-用-cpu-代码核对一行结果"></span>

### 5.1 用 Python 验证分块计算和掩码处理

下面的函数在 CPU 上复现第 4 节的单行计算。`scores` 表示经过缩放的分数，`allowed` 指定当前 Query 可以访问的 Key，`block_size` 控制每次处理的位置数。代码中的 `denom` 和 `numer` 分别对应递推公式中的 $\ell$ 和 $u$。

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

第一次调用允许访问全部三个位置，输出为 6，与第 4 节的手算结果一致。第二次调用屏蔽了最后一个位置，第二块没有有效 Key，函数直接保留第一块的结果 $10/3$。将 `block_size` 调整为 1 或 3，可以验证改变分块大小后输出保持一致。函数假设有效位置的 Value 均为有限数值，如果整行都被屏蔽，则会抛出异常。

<span id="backward-recomputation"></span>

<span id="52-反向也需要注意力权重为什么没有把大矩阵存回来"></span>

### 5.2 反向传播如何按块重算注意力权重

训练时，反向传播需要用到注意力权重 $P$ 来计算梯度。如果前向传播结束后仍保留完整的 $P$，就会重新引入与序列长度平方成正比的存储开销。FlashAttention 在前向传播时保留了 Q、K、V、输出 $O$ 和每行的归一化信息。反向传播处理某个分块时，根据对应的 Query 和 Key 重新计算分数，再恢复这部分注意力权重。仍以 dropout 为 0 的情况为例，恢复公式为

$$
P_{ij}=\frac{e^{S_{ij}-m_i}}{\ell_i}.
$$

这里的 $m_i$ 和 $\ell_i$ 都来自前向传播结束时的**整行统计量**，因此分母已经包含其他分块的贡献，恢复当前块的权重时无须重新遍历整行。前向传播中被掩码屏蔽的位置，其权重和对应的分数梯度均为零。

沿用前面的标量算例，$P=[1/7,2/7,4/7]$，三个 Value 分别为 $[2,4,8]$，输出 $o=6$。设损失为 $L$，后续网络传回的输出梯度为 $g=\partial L/\partial o=1$。在注意力权重保持不变的情况下，若第 $j$ 个 Value 增加 1，输出就增加 $P_j$。而提高第 $j$ 个分数会改变整行的权重分布，使加权平均值更接近 $v_j$。分别对 Value 和分数求导，得到

$$
\frac{\partial L}{\partial v_j}=gP_j,\qquad
\frac{\partial L}{\partial s_j}=P_jg(v_j-o).
$$

将三个位置的权重与 Value 代入上式，得到

$$
\begin{aligned}
\frac{\partial L}{\partial V}&=[1/7,\ 2/7,\ 4/7],\\
\frac{\partial L}{\partial S}
&=[(1/7)(2-6),\ (2/7)(4-6),\ (4/7)(8-6)]\\
&=[-4/7,\ -4/7,\ 8/7].
\end{aligned}
$$

从梯度的符号也可以检验上述结果。前两个 Value 均小于当前输出 6，增加它们的权重会降低输出，因此对应的分数梯度为负。第三个 Value 为 8，对应的分数梯度为正。三个分数梯度之和恰好为零，这与 softmax 的平移不变性一致，即整行分数同时增加一个常数时，各位置的权重保持不变。

当 Value 和输出梯度 $g$ 都是向量时，分数梯度为 $\partial L/\partial s_j=P_j\langle g,v_j-o\rangle$，其中尖括号表示向量内积。继续沿 $QK^\top/\sqrt{d_h}$ 反向传播时，计算 Q 和 K 的梯度也要保留 $1/\sqrt{d_h}$ 这一缩放因子。由于多个 Query 可能访问同一组 K 和 V，计算 K 和 V 的梯度时需要累加各行的贡献。

这种按需重算的思路与[微调篇中的激活检查点（activation checkpointing）](/posts/2026-06-16-llm-mem-opt-5-sft/#9-gradient-checkpointing用重算减少保存)相通。激活检查点可以对一层或一段网络进行重算，FlashAttention 则在注意力算子内部按块重算，两者可以组合使用。

如果启用了 dropout，反向传播还需要恢复前向传播时使用的同一份随机掩码。具体实现可参考 [FlashAttention 原论文附录中的反向推导与算法](https://arxiv.org/html/2205.14135v2#A2.SS2)。

<span id="6-省下了什么还留下了什么"></span>

## 6. FlashAttention 对显存占用、访存量和计算量的影响

回到开头的 32K 输入示例。通过逐块更新每行的最大值、分子和分母，FlashAttention 可以在片上完成分数的计算和合并，无须在显存中保存完整的 64 GiB 分数矩阵。当行最大值变化时，对已有的分子和分母按相同比例缩放，保证了分块计算与整行 softmax 在数学上等价。浮点运算的次序不同，实际结果可能存在细微差异。

对于稠密注意力，每个 Query 仍需要与所有允许访问的 Key 计算点积，单个注意力头的计算量仍为 $O(N^2d_h)$。FlashAttention 主要减少了中间矩阵占用的显存和读写 HBM 的开销。结合上一篇的[工作区容量估算](/posts/2026-06-13-llm-mem-opt-2-inference/#4-prefill-与-decode临时工作区为何差这么多)，推理时还需要计入模型权重、输入输出和 KV Cache 的显存占用。实际的显存峰值和运行速度取决于目标 GPU、序列长度和批量大小。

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
