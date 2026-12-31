---
title: 为什么 AdamW 的权重衰减与 L2 正则化效果不同？
published: 2024-04-20
description: 结合参数更新公式与数值算例，解释 L2 正则化和权重衰减在普通 SGD 中的等价条件，以及动量和自适应缩放如何改变这种关系。
category: Deep Learning
tags:
- machine learning
- mathematics
- statistics
- deep learning
draft: false
---

<span id="0-前言"></span>

<span id="0-为什么-l2-正则化不能代替-adamw"></span>

<span id="0-有了-l2-正则化为什么还需要-adamw"></span>

## 0. 为什么 AdamW 要将权重衰减与梯度更新分开？

[上一篇讨论 L1 与 L2 正则化的文章](/posts/2024-04-20-l1-and-l2-regularization/)推导了普通 SGD 中的权重衰减公式。使用不带动量的 SGD 时，在损失中加入 L2 正则项，等价于在更新时按一定比例缩小旧权重。如果换成 Adam，即使学习率和正则化系数保持不变，两种方法也可能在第一次更新时就产生明显的差异。

假设模型只有两个权重，初值分别为 1 和 2。为了单独观察正则化的效果，令数据梯度为零，学习率取 $0.01$，L2 系数和权重衰减系数都按第 1 节的定义取 $0.1$。第一次更新后，结果如下。

| 优化方式 | 初值为 1 的权重 | 初值为 2 的权重 | 两个权重的变化 |
| --- | ---: | ---: | --- |
| Adam + L2 | 约 0.99 | 约 1.99 | 各减少约 0.01 |
| AdamW | 0.999 | 1.998 | 各减少 0.1% |

两种方法的区别在于**正则项是否参与梯度的累积和缩放**。Adam 会把 L2 正则项的梯度计入历史统计量，再据此调整各个参数的更新幅度。[AdamW](https://arxiv.org/abs/1711.05101) 只用数据梯度计算这些统计量，将权重衰减单独施加在参数上，这就是解耦权重衰减。

下面从普通 SGD 出发，分别考察动量和自适应缩放的影响，再回到这两个权重，推导表中的结果。

<span id="1-先统一符号与衰减定义"></span>

<span id="1-梯度学习率与衰减系数"></span>

<span id="1-先说清梯度学习率和衰减系数"></span>

## 1. 梯度、学习率与两种正则化系数的定义

设 $\theta_{t-1}\in\mathbb R^d$ 是第 $t$ 次更新前的参数向量，$f_t$ 是当前批次的数据损失。先不考虑正则项，将数据损失对参数的梯度记作

$$
g_t=\nabla f_t(\theta_{t-1}),\qquad t=1,2,\ldots
$$

梯度 $g_t$ 的第 $j$ 个分量表示数据损失对第 $j$ 个参数的偏导数。学习率为 $\eta_t>0$ 时，普通 SGD 的更新量为 $-\eta_tg_t$。现在比较两种让权重向零收缩的做法。

记 $\|\theta\|_2^2=\sum_{j=1}^d\theta_j^2$。为了区分两种方法，分别用 $\lambda_2\ge0$ 和 $\lambda_d\ge0$ 表示 L2 正则化系数和解耦权重衰减系数。

| 方法 | 改变哪一步 | 对应的计算 |
| --- | --- | --- |
| L2 正则化 | 在损失中加入 $(\lambda_2/2)\lVert\theta\rVert_2^2$ | 传给优化器的梯度变为 $g_t+\lambda_2\theta_{t-1}$ |
| 解耦权重衰减 | 直接缩小更新前的参数 | 将 $\theta_{t-1}$ 乘以 $1-\eta_t\lambda_d$，优化器仍然处理 $g_t$ |

L2 正则项中的 $1/2$ 用来抵消平方项求导产生的系数 2。上一篇将正则项写成 $\lambda\|w\|_2^2$，因此沿用上一篇的正则化强度时，需要设置 $\lambda_2=2\lambda$。

权重衰减采用 [PyTorch AdamW](https://docs.pytorch.org/docs/stable/generated/torch.optim.AdamW.html) 的约定，每一步从旧参数中扣除 $\eta_t\lambda_d\theta_{t-1}$。例如开头的 $\lambda_d=0.1$ 与学习率 $\eta_t=0.01$ 相乘，实际衰减比例只有 $0.001$，即 $0.1\%$。通常取 $0\le\eta_t\lambda_d<1$，以免衰减时改变参数的符号。

<span id="2-sgd不带-momentum-时可以等价"></span>

<span id="2-普通-sgd-中的等价条件"></span>

<span id="2-普通-sgd-中两种做法什么时候相同"></span>

## 2. 普通 SGD 中 L2 正则化与权重衰减的等价条件

<span id="21-将-l2-放进损失"></span>

<span id="21-损失函数加入-l2-正则项"></span>

### 2.1 在损失函数中加入 L2 正则项

普通 SGD 直接将梯度乘以学习率，再从旧参数中减去这个乘积。加入 L2 正则项后，总梯度为 $g_t+\lambda_2\theta_{t-1}$。将它代入更新式，再把包含旧参数的两项合并，就能看出权重衰减是如何出现的。

$$
\begin{aligned}
\theta_t
&=\theta_{t-1}-\eta_t\left(g_t+\lambda_2\theta_{t-1}\right)\\
&=(1-\eta_t\lambda_2)\theta_{t-1}-\eta_tg_t.
\end{aligned}
$$

<span id="22-使用解耦-weight-decay"></span>

<span id="22-直接衰减参数"></span>

### 2.2 在更新参数时直接施加权重衰减

如果单独对旧参数施加衰减，梯度部分就只剩下数据损失产生的 $g_t$，对应的更新为

$$
\theta_t=(1-\eta_t\lambda_d)\theta_{t-1}-\eta_tg_t.
$$

两式中的数据梯度项都是 $-\eta_tg_t$，旧参数前的系数也只差一个符号约定。**只要 $\lambda_d=\lambda_2$，两种更新就完全相同。** 从相同的初始参数出发，每一步使用相同的学习率和相同的数据梯度，两种方法就会得到相同的参数序列。

仍以开头的两个权重为例。由于数据梯度为零，普通 SGD 无论采用哪种方法，都会把 $(1,2)$ 乘以 $1-0.01\times0.1=0.999$，得到 $(0.999,1.998)$。

有些实现直接用 $1-d_t$ 表示衰减因子。此时等价条件应写成 $d_t=\eta_t\lambda_2$。如果希望保持 $\lambda_2$ 不变，学习率减半时，每步的实际衰减比例也要减半。

这个推导依赖于普通 SGD 对当前梯度只做一次学习率缩放。如果对加入 L2 正则项后的总梯度执行裁剪，正则项的梯度也可能随之缩小。下面再看一种更常见的变化，即在计算更新量时保留历史梯度。

<span id="3-加入-momentum看缓存里存了什么"></span>

## 3. 动量会累积 L2 正则项的梯度

带动量的 SGD 在计算当前更新量时，会保留上一步动量的 $\beta$ 倍，再加上当前梯度。如果当前梯度包含 L2 正则项的贡献，这部分贡献也会保留到后续更新中。

为便于比较，以下两种写法都取初始动量 $m_0=0$、$0\le\beta<1$，不使用 dampening 和 Nesterov 修正。上标 $\mathrm{L2}$ 和 $\mathrm{WD}$ 分别表示加入 L2 正则项和使用解耦权重衰减时的变量。

**加入 L2 正则项时**，动量会同时累积数据梯度和正则项梯度。

$$
\begin{aligned}
m_t^{\mathrm{L2}}
&=\beta m_{t-1}^{\mathrm{L2}}+g_t^{\mathrm{L2}}
+\lambda_2\theta_{t-1}^{\mathrm{L2}},\\
\theta_t^{\mathrm{L2}}
&=\theta_{t-1}^{\mathrm{L2}}-\eta_t m_t^{\mathrm{L2}}.
\end{aligned}
$$

**采用解耦权重衰减时**，动量只累积数据梯度，衰减项在更新参数时单独计算。

$$
\begin{aligned}
m_t^{\mathrm{WD}}&=\beta m_{t-1}^{\mathrm{WD}}+g_t^{\mathrm{WD}},\\
\theta_t^{\mathrm{WD}}
&=(1-\eta_t\lambda_d)\theta_{t-1}^{\mathrm{WD}}
-\eta_t m_t^{\mathrm{WD}}.
\end{aligned}
$$

这里 $g_t^{\mathrm{L2}}=\nabla f_t(\theta_{t-1}^{\mathrm{L2}})$，$g_t^{\mathrm{WD}}=\nabla f_t(\theta_{t-1}^{\mathrm{WD}})$。一旦两种方法得到的参数不同，下一步即使使用同一批数据，计算出的数据梯度也可能不同。为了只比较动量的影响，下面让数据损失保持恒定。

<span id="31-两步就能看出差别"></span>

<span id="31-两次更新的数值比较"></span>

<span id="31-算两步看看差别出在哪里"></span>

### 3.1 通过两次参数更新比较动量的影响

设模型只有一个参数，初值为 $\theta_0=1$。由于数据损失恒定，每步的数据梯度都为 0。取学习率 $\eta=0.1$、动量系数 $\beta=0.9$、正则化系数 $\lambda_2=\lambda_d=0.1$，分别记录两次更新后的动量和参数。

| 更新步骤 | 动量 SGD + L2 | 动量 SGD + 解耦权重衰减 |
| --- | --- | --- |
| 第 1 步的动量 | $m_1=0.1$ | $m_1=0$ |
| 第 1 步的参数 | $\theta_1=0.99$ | $\theta_1=0.99$ |
| 第 2 步的动量 | $m_2=0.9(0.1)+0.1(0.99)=0.189$ | $m_2=0$ |
| 第 2 步的参数 | $\theta_2=0.99-0.1(0.189)=0.9711$ | $\theta_2=0.99^2=0.9801$ |

第一步结束时，两种方法算出的参数都等于 $0.99$，差别已经体现在动量上。加入 L2 正则项后，动量中记录了 $0.1$ 的正则项梯度，而解耦衰减不会改变动量。

第二步中，两种方法都会根据当前参数扣除 $0.1\times0.1\times0.99=0.0099$。L2 还会保留上一步动量的 $0.9$ 倍，即 $0.09$，再乘以学习率 $0.1$，额外扣除 $0.009$。这正是两种方法第二步结果的差值。

<span id="4-自适应缩放同一份-l2-梯度会按坐标改变"></span>

## 4. 自适应优化器如何缩放 L2 梯度

动量使过去的正则项梯度影响当前更新。自适应缩放还会带来另一种差别，即同一步中，不同坐标的梯度可能按不同的比例缩放。

为了单独观察这种影响，暂时忽略动量，假设两种方法都从 $\theta_{t-1}$ 出发，使用相同的缩放矩阵 $M_t\in\mathbb R^{d\times d}$。此时，L2 正则项的梯度与数据梯度一起乘以 $M_t$，解耦权重衰减则直接作用于旧参数。

$$
\begin{aligned}
\theta_t^{\mathrm{L2}}
&=\theta_{t-1}-\eta_t M_tg_t
-\eta_t\lambda_2M_t\theta_{t-1},\\
\theta_t^{\mathrm{WD}}
&=\theta_{t-1}-\eta_t M_tg_t
-\eta_t\lambda_d\theta_{t-1}.
\end{aligned}
$$

两个公式的前两项完全相同，只需比较最后一项。取 $\theta_{t-1}=(1,1)$，学习率 $\eta_t=0.1$，两个系数均取 $0.1$。令 $M_t=\operatorname{diag}(1,10)$，即保持第一个坐标的梯度不变，将第二个坐标的梯度放大 10 倍。此时仅由正则化引起的参数减量分别为

- **L2 正则化**扣除 $0.1\times0.1\times(1,10)=(0.01,0.1)$。
- **解耦权重衰减**扣除 $0.1\times0.1\times(1,1)=(0.01,0.01)$。

如果把 $\lambda_2$ 降到原来的十分之一，第二个坐标的减量就会与解耦衰减一致，但第一个坐标的减量也会从 $0.01$ 降到 $0.001$。要让两种方法对所有参数向量产生相同的更新，系数必须满足

$$
\lambda_d I_d=\lambda_2M_t.
$$

左侧的 $I_d$ 是单位矩阵，表示所有坐标都按同一比例衰减。只要 $M_t$ 对不同坐标使用不同的缩放倍数，就找不到一个非零的 $\lambda_2$ 使等式成立。即使所有坐标的缩放倍数都相同，即 $M_t=c_tI_d$，也需要 $\lambda_d=c_t\lambda_2$，两种系数的换算关系会随 $c_t$ 改变。相关证明见 [AdamW 原论文附录 A](https://arxiv.org/html/1711.05101)。

这个例子假设两种方法共用一个给定的缩放矩阵。实际使用 Adam 时，优化器会根据历史梯度的平方计算缩放比例。加入 L2 正则项后，连决定缩放比例的历史统计量也会改变。

<span id="5-完整的-adam-与-adamw"></span>

## 5. Adam 与 AdamW 的完整更新公式

Adam 结合了前面两节讨论的机制。一阶矩 $m_t$ 是梯度的指数移动平均，用来平滑更新方向。二阶矩 $v_t$ 是梯度平方的指数移动平均，用来估计每个坐标的梯度尺度。更新时，Adam 将一阶矩除以二阶矩的平方根，从而根据各坐标的历史梯度调整更新幅度。

下面采用最小化损失时的标准 Adam，不使用 AMSGrad。初始状态为 $m_0=v_0=0$，$\beta_1,\beta_2\in[0,1)$ 分别控制两个移动平均保留多少历史信息。平方、平方根和除法均按坐标计算，例如 $(a,b)^{\odot2}=(a^2,b^2)$。分母中的小常数 $\epsilon>0$ 用于避免除以零。

由于初始状态为 0，最初几步的移动平均会偏向 0。以 AdamW 的第一步为例，$m_1=(1-\beta_1)g_1$，除以 $1-\beta_1$ 就能恢复为 $\hat m_1=g_1$。推广到第 $t$ 步，Adam 分别用 $1-\beta_1^t$ 和 $1-\beta_2^t$ 修正 $m_t$ 和 $v_t$，得到 $\hat m_t$ 和 $\hat v_t$。

<span id="51-adam--l2正则梯度进入两个状态"></span>

<span id="51-adam--l2正则梯度参与一阶矩和二阶矩估计"></span>

<span id="51-adam--l2把正则梯度一起存进历史状态"></span>

### 5.1 Adam 与 L2 正则化结合时的矩估计

采用 L2 正则化时，优化器接收到的是总梯度 $\tilde g_t$。正则项从第一行就参与计算，既影响分子中的一阶矩，也影响分母中的二阶矩。

$$
\begin{aligned}
\tilde g_t&=\nabla f_t(\theta_{t-1})+\lambda_2\theta_{t-1},\\
m_t&=\beta_1m_{t-1}+(1-\beta_1)\tilde g_t,\\
v_t&=\beta_2v_{t-1}+(1-\beta_2)\tilde g_t^{\odot2},\\
\hat m_t&=\frac{m_t}{1-\beta_1^t},\qquad
\hat v_t=\frac{v_t}{1-\beta_2^t},\\
\theta_t&=\theta_{t-1}
-\eta_t\frac{\hat m_t}{\sqrt{\hat v_t}+\epsilon}.
\end{aligned}
$$

<span id="52-adamw矩估计只使用数据梯度"></span>

<span id="52-adamw历史状态只记录数据梯度参数单独衰减"></span>

### 5.2 AdamW 如何将权重衰减从矩估计中分离

AdamW 将矩估计的输入换成数据梯度 $g_t$，直到最后一行更新参数时，才对旧参数乘以衰减因子 $1-\eta_t\lambda_d$。

$$
\begin{aligned}
g_t&=\nabla f_t(\theta_{t-1}),\\
m_t&=\beta_1m_{t-1}+(1-\beta_1)g_t,\\
v_t&=\beta_2v_{t-1}+(1-\beta_2)g_t^{\odot2},\\
\hat m_t&=\frac{m_t}{1-\beta_1^t},\qquad
\hat v_t=\frac{v_t}{1-\beta_2^t},\\
\theta_t&=(1-\eta_t\lambda_d)\theta_{t-1}
-\eta_t\frac{\hat m_t}{\sqrt{\hat v_t}+\epsilon}.
\end{aligned}
$$

两种方法采用相同的偏差修正公式，差异来自参与矩估计的梯度。矩估计与偏差修正的推导见 [Kingma 和 Ba 的 Adam 论文](https://arxiv.org/abs/1412.6980)，权重衰减约定见 [PyTorch AdamW 文档](https://docs.pytorch.org/docs/stable/generated/torch.optim.AdamW.html)。

实现时要注意，**衰减因子乘的是更新前的参数 $\theta_{t-1}$**。如果先完成 Adam 更新，再将整个结果乘以衰减因子，本次梯度产生的更新量也会被额外缩放。

原论文的算法 2 将两种写法放在同一段伪代码中，紫色和绿色分别对应两种可选的更新方式。

<img src="/images/_webp/llm-series/sourced/adamw-algorithm2-original.webp" alt="第 6 行把紫色的 L2 正则项计入梯度，第 12 行在更新参数时直接应用绿色的权重衰减项。" width="1000" height="490" loading="lazy" decoding="async" />

- **Adam + L2**（紫色）在第 6 行将正则项梯度加到数据梯度上，因此第 7、8 行计算的一阶矩和二阶矩都会受到影响。
- **AdamW**（绿色）在第 12 行直接衰减旧参数，衰减项不参与第 7、8 行的矩估计。

对照公式时，图中的 $\alpha$ 表示基础学习率，$\eta_t$ 表示学习率调度乘子，两者相乘才是本文的学习率。紫色项中的 $\lambda$ 可以直接对应本文的 $\lambda_2$。绿色项只乘了调度乘子，因此其中的 $\lambda$ 对应本文的 $\alpha\lambda_d$。

<span id="53-一个-adam-的数值例子"></span>

<span id="53-adam-与-adamw-的数值比较"></span>

### 5.3 数据梯度为零时，Adam + L2 与 AdamW 的更新量有何不同？

回到开头的两个权重。令 $\theta_0=(1,2)$，数据梯度为 $(0,0)$，$\eta_1=0.01$、$\lambda_2=\lambda_d=0.1$，$\epsilon=10^{-8}$。

**Adam + L2** 的总梯度为 $\tilde g_1=(0.1,0.2)$。第一步经过偏差修正后，一阶矩等于这个梯度，二阶矩等于它逐坐标的平方，因此

$$
\hat m_1=(0.1,0.2),\qquad
\hat v_1=(0.01,0.04).
$$

两个坐标的减量分别为 $0.01\times0.1/(0.1+\epsilon)$ 和 $0.01\times0.2/(0.2+\epsilon)$。尽管第二个坐标的正则项梯度是第一个的两倍，二阶矩的平方根也恰好是第一个坐标的两倍。因为 $\epsilon$ 远小于这两个分母，两个坐标上 $\hat m_1/(\sqrt{\hat v_1}+\epsilon)$ 的值都接近 1。乘以学习率后，两个权重各减少约 $0.01$，更新后的参数约为 $(0.99,1.99)$。

**AdamW** 只使用数据梯度估计两个矩，因此第一步的 $\hat m_1$ 和 $\hat v_1$ 都为零。权重衰减直接将两个参数乘以 $1-0.01\times0.1=0.999$，得到 $(0.999,1.998)$。这就解释了为什么初值相差一倍的两个权重，在 AdamW 下仍然保持原来的比例，而在 Adam + L2 下却减少了近似相同的绝对量。

<span id="6-实践时检查三件事"></span>

<span id="6-训练配置中的衰减系数与参数分组"></span>

<span id="6-配置-weight-decay-时要检查什么"></span>

## 6. 训练配置中的衰减系数、参数分组与累计衰减量

AdamW 将权重衰减与矩估计分开处理，但每一步的实际衰减比例仍然取决于学习率。沿用上一节的例子，假设初始矩状态为 0，后续每步数据梯度也始终为 0，那么每次更新都只需将旧权重乘以 $1-\eta_t\lambda_d$。连续更新 $T$ 步后，参数为

$$
\theta_T=\left[\prod_{t=1}^T(1-\eta_t\lambda_d)\right]\theta_0.
$$

固定第 5.3 节的学习率和衰减系数，每一步都将权重乘以 $0.999$。连续更新 1000 步后，权重只剩下初始值的 $0.999^{1000}\approx36.8\%$。因此，即使 `weight_decay` 的数值相同，调整训练步数或学习率调度计划也会改变累计衰减量。

对照两份训练配置时，我会结合更新公式检查以下三点。

1. **系数的定义**。损失中的 L2 正则项是否包含 $1/2$，数据损失取总和还是平均值，每步的衰减比例是否已经乘过学习率？
2. **梯度的处理顺序**。正则项何时加入，是否参与梯度裁剪、动量和二阶矩的计算？
3. **参与衰减的参数**。各参数组使用的衰减系数是多少，偏置和归一化层的参数是否也参与衰减？

<span id="reference"></span>

## 参考资料

1. [Loshchilov and Hutter, Decoupled Weight Decay Regularization](https://arxiv.org/abs/1711.05101)，SGD 的系数换算、自适应缩放与 AdamW
2. [Kingma and Ba, Adam: A Method for Stochastic Optimization](https://arxiv.org/abs/1412.6980)，矩估计和偏差修正
3. [PyTorch AdamW 文档](https://docs.pytorch.org/docs/stable/generated/torch.optim.AdamW.html)，学习率缩放的解耦衰减约定

<details class="image-credits" data-pagefind-ignore>
<summary>配图来源与许可</summary>

1. [Loshchilov、Hutter，Decoupled Weight Decay Regularization，Algorithm 2](https://arxiv.org/pdf/1711.05101#page=3)。摘自论文第 3 页。

</details>
