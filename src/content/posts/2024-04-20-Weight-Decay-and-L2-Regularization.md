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

在 [L1 与 L2 正则化](/posts/2024-04-20-l1-and-l2-regularization/) 中，我们推导了一个常用的结论。在普通梯度下降中，给损失函数加上 L2 正则项，等价于每次更新时按一定比例缩小旧权重。如果将优化器换成 Adam，这两种做法就会产生不同的结果。

**区别在于优化器如何处理正则项。** L2 正则项的梯度会与数据梯度相加，一起参与动量和自适应缩放的计算。[AdamW](https://arxiv.org/abs/1711.05101) 则将衰减直接作用于参数，单独计算数据梯度的一阶矩和二阶矩。这就是所谓的解耦权重衰减。

为了区分动量和自适应缩放的影响，我们先考虑一个简单的例子。假设数据梯度始终为 0，初始权重为 1。使用带动量的 SGD 时，即使两种方法在第一步都将权重缩小到 0.99，第二步的结果也可能不同。原因就在于第一步结束时，优化器记录的历史梯度已经不同。

<span id="1-先统一符号与衰减定义"></span>

<span id="1-梯度学习率与衰减系数"></span>

<span id="1-先说清梯度学习率和衰减系数"></span>

## 1. 梯度、学习率与两种正则化系数的定义

记第 $t$ 次更新前的参数向量为 $\theta_{t-1}\in\mathbb R^d$。用当前批次的训练样本计算数据损失 $f_t$，它对参数的梯度为

$$
g_t=\nabla f_t(\theta_{t-1}),\qquad t=1,2,\ldots
$$

$g_t$ 的第 $j$ 个分量是数据损失对第 $j$ 个参数的偏导数。普通 SGD 沿负梯度方向更新参数，更新量的大小由学习率 $\eta_t>0$ 和梯度大小共同决定。带动量的 SGD 和 Adam 还会利用之前各步的梯度信息。

记参数向量的平方范数为 $\|\theta\|_2^2=\sum_{j=1}^d\theta_j^2$。为了比较两种方法，本文用不同的符号表示它们的系数。

- **L2 正则化系数 $\lambda_2\ge0$**。在数据损失中加入 $(\lambda_2/2)\|\theta\|_2^2$，相应的梯度增加 $\lambda_2\theta$。
- **解耦权重衰减系数 $\lambda_d\ge0$**。每次更新时，将旧参数乘以衰减因子 $1-\eta_t\lambda_d$。

上一篇的 L2 项写作 $\lambda\|w\|_2^2$，对应这里的 $\lambda_2=2\lambda$。有些论文把每步衰减因子直接写成 $1-d_t$，换到这里就是 $d_t=\eta_t\lambda_d$。

本文与 PyTorch AdamW 文档采用相同约定：每步的衰减量为 $\eta_t\lambda_d\theta_{t-1}$，其中包含学习率 $\eta_t$。通常令 $0\le\eta_t\lambda_d<1$，以免衰减步骤将参数翻转符号。[PyTorch AdamW 算法定义](https://docs.pytorch.org/docs/stable/generated/torch.optim.AdamW.html)

<span id="2-sgd不带-momentum-时可以等价"></span>

<span id="2-普通-sgd-中的等价条件"></span>

<span id="2-普通-sgd-中两种做法什么时候相同"></span>

## 2. 普通 SGD 中 L2 正则化与权重衰减的等价条件

<span id="21-将-l2-放进损失"></span>

<span id="21-损失函数加入-l2-正则项"></span>

### 2.1 在损失函数中加入 L2 正则项

对加入 L2 正则项后的损失函数求导，得到总梯度 $g_t+\lambda_2\theta_{t-1}$。将它代入普通 SGD 的更新公式，再合并含有旧参数的两项，可得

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

如果只用数据损失计算梯度，并直接对旧参数施加衰减，则更新公式为

$$
\theta_t=(1-\eta_t\lambda_d)\theta_{t-1}-\eta_tg_t.
$$

比较两个更新公式可以发现，只要 $\lambda_d=\lambda_2$，旧参数的系数和数据梯度项就完全相同。因此，从相同的初始参数出发，每一步使用相同的学习率和数据梯度，两种方法就会得到相同的参数序列。

这一结论的前提是直接使用上式中的梯度。如果在加入 L2 正则项后对总梯度进行裁剪，正则项的梯度也可能随之缩小，两种方法就可能产生不同的更新量。

若某个实现直接用 $d$ 表示每步衰减的比例，则等价条件为 $d=\eta_t\lambda_2$。例如，当学习率减半时，要保持相同的 L2 正则化强度 $\lambda_2$，每步的衰减比例也应减半。

<span id="3-加入-momentum看缓存里存了什么"></span>

## 3. 动量会累积 L2 正则项的梯度

带动量的 SGD 会将上一步的动量 $m_{t-1}$ 乘以系数 $\beta$，再与当前梯度相加，得到本次更新使用的动量 $m_t$。下面取 $m_0=0$、$0\le\beta<1$，不使用 dampening 和 Nesterov 修正。

**采用 L2 正则化时**，数据梯度和正则项的梯度都会累积到动量中：

$$
\begin{aligned}
m_t^{\mathrm{L2}}
&=\beta m_{t-1}^{\mathrm{L2}}+g_t^{\mathrm{L2}}
+\lambda_2\theta_{t-1}^{\mathrm{L2}},\\
\theta_t^{\mathrm{L2}}
&=\theta_{t-1}^{\mathrm{L2}}-\eta_t m_t^{\mathrm{L2}}.
\end{aligned}
$$

**采用解耦权重衰减时**，动量只累积数据梯度，衰减直接作用于旧参数：

$$
\begin{aligned}
m_t^{\mathrm{WD}}&=\beta m_{t-1}^{\mathrm{WD}}+g_t^{\mathrm{WD}},\\
\theta_t^{\mathrm{WD}}
&=(1-\eta_t\lambda_d)\theta_{t-1}^{\mathrm{WD}}
-\eta_t m_t^{\mathrm{WD}}.
\end{aligned}
$$

这里 $g_t^{\mathrm{L2}}=\nabla f_t(\theta_{t-1}^{\mathrm{L2}})$，$g_t^{\mathrm{WD}}=\nabla f_t(\theta_{t-1}^{\mathrm{WD}})$。两种算法一旦得到不同参数，随后在这些参数上算出的数据梯度也可能不同。

<span id="31-两步就能看出差别"></span>

<span id="31-两次更新的数值比较"></span>

<span id="31-算两步看看差别出在哪里"></span>

### 3.1 通过两次参数更新比较动量的影响

设只有一个参数，初值 $\theta_0=1$，数据损失恒定，因此每步数据梯度为 0。取 $\eta=0.1$、$\beta=0.9$、$\lambda_2=\lambda_d=0.1$：

| 更新 | L2 + momentum | 解耦 Weight Decay + momentum |
| --- | --- | --- |
| 第 1 步缓存 | $m_1=0.1$ | $m_1=0$ |
| 第 1 步参数 | $\theta_1=0.99$ | $\theta_1=0.99$ |
| 第 2 步缓存 | $m_2=0.9(0.1)+0.1(0.99)=0.189$ | $m_2=0$ |
| 第 2 步参数 | $\theta_2=0.99-0.1(0.189)=0.9711$ | $\theta_2=0.99^2=0.9801$ |

第一步更新后，两种方法的参数值都是 0.99，但 L2 正则化在动量中累积了 0.1 的梯度，解耦权重衰减对应的动量仍为 0。第二步更新时，上一步的梯度以 0.9 的比例保留，额外贡献了 0.09 的动量。乘以学习率 0.1，正好得到两次计算结果之间的差值 0.009。

<span id="4-自适应缩放同一份-l2-梯度会按坐标改变"></span>

## 4. 自适应优化器如何缩放 L2 梯度

自适应优化器会根据历史梯度为不同参数选择不同的缩放比例。为了单独分析缩放的影响，暂时忽略动量，并假设两种方法在第 $t$ 步使用相同的缩放矩阵 $M_t\in\mathbb R^{d\times d}$。从同一组参数出发，两种更新公式分别为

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

两式中的数据梯度项完全相同，差别在于 L2 正则项也乘上了缩放矩阵。要让两种更新对所有参数向量都相等，必须满足

$$
\lambda_d I_d=\lambda_2M_t.
$$

左侧的 $I_d$ 是单位矩阵，因此所有坐标都按同一个比例衰减。右侧如果对不同坐标使用不同的缩放倍数，就无法用一个非零的 $\lambda_2$ 同时满足所有坐标的要求。即使 $M_t=c_tI_d$，也需要满足 $\lambda_d=c_t\lambda_2$，两个系数的换算关系会随 $c_t$ 改变。

例如，取 $M_t=\operatorname{diag}(1,10)$，使第一个坐标的梯度保持不变，第二个坐标的梯度放大 10 倍。设 $\theta=(1,1)$、$\eta_t=0.1$、$\lambda_2=\lambda_d=0.1$，分别计算两种方法从旧参数中扣除的正则化部分：

- L2 的减量是 $0.1\times0.1\times(1,10)=(0.01,0.1)$。
- 解耦衰减的减量是 $0.1\times0.1\times(1,1)=(0.01,0.01)$。

若将 $\lambda_2$ 减小至原来的十分之一，第二个坐标的减量就会与解耦衰减一致，但第一个坐标的减量也会变为原来的十分之一。相关证明见 [AdamW 原论文附录 A](https://arxiv.org/html/1711.05101)。

这个例子假设缩放矩阵 $M_t$ 已知。实际使用 Adam 时，缩放比例取决于历史梯度的平方。加入 L2 正则项后，梯度本身发生变化，用来计算缩放比例的历史状态也会随之改变。

<span id="5-完整的-adam-与-adamw"></span>

## 5. Adam 与 AdamW 的完整更新公式

Adam 同时维护两组统计量。$m_t$ 是梯度的指数移动平均，用于平滑更新方向。$v_t$ 是梯度平方的指数移动平均，用于估计各坐标的梯度尺度。$\beta_1,\beta_2$ 分别决定两组统计量保留多少历史信息。

下面讨论最小化损失时的标准 Adam，不使用 AMSGrad 变体。初始状态为 $m_0=v_0=0$，取 $\beta_1,\beta_2\in[0,1)$，并在分母中加入小常数 $\epsilon>0$ 避免除以零。平方、平方根和除法均按坐标计算，例如 $(a,b)^{\odot2}=(a^2,b^2)$。

由于初始状态为 0，最初几步的移动平均会偏向 0。Adam 分别将 $m_t$ 和 $v_t$ 除以 $1-\beta_1^t$ 和 $1-\beta_2^t$，得到偏差修正后的 $\hat m_t$ 和 $\hat v_t$。例如，AdamW 第一步的 $m_1=(1-\beta_1)g_1$，修正后为 $\hat m_1=g_1$。

<span id="51-adam--l2正则梯度进入两个状态"></span>

<span id="51-adam--l2正则梯度参与一阶矩和二阶矩估计"></span>

<span id="51-adam--l2把正则梯度一起存进历史状态"></span>

### 5.1 Adam 与 L2 正则化结合时的矩估计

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

在 Adam + L2 中，一阶矩和二阶矩都根据包含正则项的梯度 $\tilde g_t$ 计算。AdamW 则只使用数据梯度 $g_t$ 估计这两个量。因此，即使两种算法使用相同的偏差修正公式，$m_t,v_t$ 从第一步起就可能不同。矩估计与偏差修正见 [Kingma and Ba, Adam](https://arxiv.org/abs/1412.6980)，衰减约定见 [PyTorch AdamW](https://docs.pytorch.org/docs/stable/generated/torch.optim.AdamW.html)。

实现 AdamW 时还有一个容易忽略的细节。衰减因子乘的是更新前的参数 $\theta_{t-1}$。如果先完成 Adam 更新，再将更新后的参数乘以衰减因子，本次梯度产生的更新量也会被额外缩放。

原论文在算法 2 中用不同颜色标出了两种更新方式的区别。

<img src="/images/llm-series/sourced/adamw-algorithm2-original.png" alt="第 6 行把紫色的 L2 正则项计入梯度，第 12 行在更新参数时直接应用绿色的权重衰减项。" width="1000" />

- **Adam + L2（紫色）**。第 6 行将正则项的梯度加到数据梯度上，因此第 7、8 行计算的一阶矩和二阶矩都会受到影响。
- **AdamW（绿色）**。权重衰减项在第 12 行直接作用于更新前的参数，因而不参与前面的矩估计和自适应缩放。

原论文和本文采用的学习率记号有所不同。图中的 $\alpha$ 是基础学习率，$\eta_t$ 是调度乘子，两者的乘积对应本文的学习率。因此，紫色项中的 $\lambda$ 对应本文的 $\lambda_2$，绿色项中的 $\lambda$ 则对应 $\alpha\lambda_d$。

<span id="53-一个-adam-的数值例子"></span>

<span id="53-adam-与-adamw-的数值比较"></span>

### 5.3 数据梯度为零时，Adam + L2 与 AdamW 的更新量有何不同？

令初值为 $\theta_0=(1,2)$，数据梯度为 $(0,0)$，$\eta_1=0.01$、$\lambda_2=\lambda_d=0.1$，$\epsilon=10^{-8}$。对于任意满足上述条件的 $\beta_1,\beta_2$，Adam + L2 在第一步经过偏差修正后得到的矩估计为

$$
\hat m_1=(0.1,0.2),\qquad
\hat v_1=(0.01,0.04).
$$

在第一个坐标上，偏差修正后的一阶矩为 0.1，二阶矩的平方根也是 0.1，两者相除得到的值接近 1。第二个坐标同理。因此，Adam + L2 的两个坐标都约减少 $0.01$，更新后的参数约为 $(0.99,1.99)$。

AdamW 的数据梯度为零，两个矩估计也都为零，因此只需将旧参数乘以 $1-0.01\times0.1=0.999$，得到 $(0.999,1.998)$。在这个例子中，Adam + L2 使两个坐标减少了近似相同的**绝对量**，AdamW 则让两个坐标按相同的**比例**衰减。

<span id="6-实践时检查三件事"></span>

<span id="6-训练配置中的衰减系数与参数分组"></span>

<span id="6-配置-weight-decay-时要检查什么"></span>

## 6. 训练配置中的衰减系数、参数分组与累计衰减量

1. **系数定义。** 核对损失函数中的 L2 正则项是否包含 $1/2$，权重衰减是否乘以学习率，以及数据损失采用总和还是平均值。
2. **梯度处理。** 检查 `weight_decay` 在哪一步生效，确认正则项是否参与梯度裁剪、动量和二阶矩的计算，或是直接作用于参数。
3. **参数分组。** 检查各参数组的衰减系数，尤其要确认偏置和归一化层的参数是否参与权重衰减。

AdamW 将权重衰减与矩估计分开处理，但每次更新时的衰减比例仍取决于学习率。沿用数据梯度始终为 0、初始矩状态也为 0 的例子，连续更新 $T$ 步后，参数为

$$
\theta_T=\left[\prod_{t=1}^T(1-\eta_t\lambda_d)\right]\theta_0.
$$

沿用第 5.3 节的学习率和衰减系数，每一步都将权重乘以 $0.999$。连续更新 1000 步后，权重只剩初始值的 $0.999^{1000}\approx36.8\%$。因此，即使保持衰减系数不变，调整训练步数或学习率调度方案也会改变累计衰减量。

<span id="reference"></span>

## 参考资料

1. [Loshchilov and Hutter, Decoupled Weight Decay Regularization](https://arxiv.org/abs/1711.05101)，SGD 的系数换算、自适应缩放与 AdamW
2. [Kingma and Ba, Adam: A Method for Stochastic Optimization](https://arxiv.org/abs/1412.6980)，矩估计和偏差修正
3. [PyTorch AdamW 文档](https://docs.pytorch.org/docs/stable/generated/torch.optim.AdamW.html)，学习率缩放的解耦衰减约定

<details class="image-credits" data-pagefind-ignore>
<summary>配图来源与许可</summary>

1. [Loshchilov、Hutter，Decoupled Weight Decay Regularization，Algorithm 2](https://arxiv.org/pdf/1711.05101#page=3)。摘自论文第 3 页。

</details>
