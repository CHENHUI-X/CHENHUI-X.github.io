---
title: AdamW：权重衰减与 L2 正则化的区别
published: 2024-04-20
description: 比较 L2 正则化与解耦权重衰减在 SGD、动量和 Adam 中的更新公式，通过数值例子解释 AdamW 的做法。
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

## 0. 有了 L2 正则化，为什么还需要 AdamW

在 [L1 与 L2 正则化](/posts/2024-04-20-l1-and-l2-regularization/) 中，我们把普通梯度下降中的 L2 梯度拆成了一个权重缩小项。既然如此，为什么还需要 AdamW？

先想一个极端的例子。数据损失的梯度一直是 0，初始权重是 1，第一步更新后，两种方法都把它缩到了 0.99。第二步还能得到相同的结果吗？

答案取决于优化器记住了什么。**L2 把正则项的梯度和数据梯度加在一起，解耦权重衰减则直接缩小参数。** 普通 SGD 只看当前梯度，两种写法可以得到相同的结果。一旦优化器还要记录历史梯度，差别就会保留下来。[AdamW 原论文](https://arxiv.org/abs/1711.05101)

<span id="1-先统一符号与衰减定义"></span>

<span id="1-梯度学习率与衰减系数"></span>

## 1. 先说清梯度、学习率和衰减系数

设 $\theta_{t-1}\in\mathbb R^d$ 是第 $t$ 次更新前的 $d$ 个参数。每次拿一小批训练数据（一个 batch）计算损失 $f_t$，记它对参数的梯度为

$$
g_t=\nabla f_t(\theta_{t-1}),\qquad t=1,2,\ldots
$$

$g_t$ 的第 $j$ 个分量就是损失对第 $j$ 个参数的偏导数。普通 SGD 沿负梯度方向走一步，步长由学习率 $\eta_t>0$ 和梯度大小共同决定。动量和 Adam 还会参考过去几步的梯度。

平方范数 $\|\theta\|_2^2=\sum_{j=1}^d\theta_j^2$，就是把所有参数的平方相加。本文区分两个系数：

- L2 系数 $\lambda_2\ge0$：损失增加 $(\lambda_2/2)\|\theta\|_2^2$，梯度增加 $\lambda_2\theta$
- 解耦衰减系数 $\lambda_d\ge0$：每步对旧参数乘 $1-\eta_t\lambda_d$

上一篇的 L2 项写作 $\lambda\|w\|_2^2$，对应这里的 $\lambda_2=2\lambda$。有些论文把每步衰减因子直接写成 $1-d_t$，换到这里就是 $d_t=\eta_t\lambda_d$。

本文与 PyTorch AdamW 文档采用相同约定：每步的衰减量为 $\eta_t\lambda_d\theta_{t-1}$，其中包含学习率 $\eta_t$。通常令 $0\le\eta_t\lambda_d<1$，以免衰减步骤将参数翻转符号。[PyTorch AdamW 算法定义](https://docs.pytorch.org/docs/stable/generated/torch.optim.AdamW.html)

<span id="2-sgd不带-momentum-时可以等价"></span>

<span id="2-普通-sgd-中的等价条件"></span>

## 2. 普通 SGD 中，两种做法什么时候相同

<span id="21-将-l2-放进损失"></span>

### 2.1 损失函数加入 L2 正则项

$$
\begin{aligned}
\theta_t
&=\theta_{t-1}-\eta_t\left(g_t+\lambda_2\theta_{t-1}\right)\\
&=(1-\eta_t\lambda_2)\theta_{t-1}-\eta_tg_t.
\end{aligned}
$$

<span id="22-使用解耦-weight-decay"></span>

### 2.2 直接衰减参数

$$
\theta_t=(1-\eta_t\lambda_d)\theta_{t-1}-\eta_tg_t.
$$

把两行结果放在一起看，只要 $\lambda_d=\lambda_2$，旧参数前面的系数就相同，数据梯度项也完全一样。从同一组参数出发，每步用相同的学习率和相同的数据梯度，普通 SGD 就会走出完全相同的更新轨迹。

这里的前提是直接使用公式里的梯度。如果先把 L2 加进梯度，再对整个梯度做裁剪，正则项也会被一起裁掉一部分，等式就可能失效。

如果实现中每步都按固定比例 $d$ 衰减，要让两种方法匹配，就得保持 $d=\eta_t\lambda_2$。例如学习率减半，想维持相同的 $\lambda_2$，每步的衰减比例也要减半。

<span id="3-加入-momentum看缓存里存了什么"></span>

## 3. 动量会累积 L2 正则项的梯度

动量（momentum）会把上一步的梯度记录乘上 $\beta$，再加上当前梯度，存进缓存 $m_t$。下面取 $m_0=0$、$0\le\beta<1$，采用常见的无 dampening、无 Nesterov 的更新方式。

**L2 进入梯度及缓存：**

$$
\begin{aligned}
m_t^{\mathrm{L2}}
&=\beta m_{t-1}^{\mathrm{L2}}+g_t^{\mathrm{L2}}
+\lambda_2\theta_{t-1}^{\mathrm{L2}},\\
\theta_t^{\mathrm{L2}}
&=\theta_{t-1}^{\mathrm{L2}}-\eta_t m_t^{\mathrm{L2}}.
\end{aligned}
$$

**解耦衰减只修改参数：**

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

### 3.1 算两步，看看差别出在哪里

设只有一个参数，初值 $\theta_0=1$，数据损失恒定，因此每步数据梯度为 0。取 $\eta=0.1$、$\beta=0.9$、$\lambda_2=\lambda_d=0.1$：

| 更新 | L2 + momentum | 解耦 Weight Decay + momentum |
| --- | --- | --- |
| 第 1 步缓存 | $m_1=0.1$ | $m_1=0$ |
| 第 1 步参数 | $\theta_1=0.99$ | $\theta_1=0.99$ |
| 第 2 步缓存 | $m_2=0.9(0.1)+0.1(0.99)=0.189$ | $m_2=0$ |
| 第 2 步参数 | $\theta_2=0.99-0.1(0.189)=0.9711$ | $\theta_2=0.99^2=0.9801$ |

第一步结束时，两个参数都是 0.99。区别藏在缓存里。L2 留下了 0.1，到第二步，动量又带回了其中的 0.09。乘上学习率 0.1，就能解释两个结果为什么正好相差 0.009。

<span id="4-自适应缩放同一份-l2-梯度会按坐标改变"></span>

## 4. 自适应优化器如何缩放 L2 梯度

自适应优化器可以对不同参数使用不同的更新尺度。例如某个参数过去的梯度很大，优化器就可能把它当前的梯度缩小一些。先暂时不考虑 momentum，用一个**给定**的矩阵 $M_t\in\mathbb R^{d\times d}$ 表示梯度缩放。比较：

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

如果要求对**所有**参数向量都相等，必须有：

$$
\lambda_d I_d=\lambda_2M_t.
$$

$I_d$ 是单位矩阵，所以左边对每个坐标都乘同一个数。右边如果对不同坐标使用不同倍数，单靠调整一个非零的 $\lambda_2$ 就没法把它们对齐。即使 $M_t=c_tI_d$，也要满足 $\lambda_d=c_t\lambda_2$，系数换算会随 $c_t$ 一起变化。

比如取 $M_t=\operatorname{diag}(1,10)$，让第二个坐标的更新放大 10 倍。设 $\theta=(1,1)$、$\eta_t=0.1$、$\lambda_2=\lambda_d=0.1$，只看正则部分：

- L2 的减量是 $0.1\times0.1\times(1,10)=(0.01,0.1)$。
- 解耦衰减的减量是 $0.1\times0.1\times(1,1)=(0.01,0.01)$。

如果把 $\lambda_2$ 缩到原来的十分之一，第二个坐标就对上了，第一个又会差十倍。[AdamW 原论文，Appendix A](https://arxiv.org/html/1711.05101)

刚才为了单独看缩放的影响，把 $M_t$ 固定了下来。Adam 还要用历史梯度来决定怎么缩放，L2 进入梯度后，连这个缩放比例也会跟着变。

<span id="5-完整的-adam-与-adamw"></span>

## 5. Adam 与 AdamW 的完整更新公式

Adam 同时维护两个历史量：$m_t$ 是梯度的指数移动平均，用来平滑方向；$v_t$ 是梯度平方的指数移动平均，用来估计各坐标的尺度。$\beta_1,\beta_2$ 分别控制保留多少旧值。以下考虑最小化目标、不使用 AMSGrad 变体的版本。初始化 $m_0=v_0=0$，$\beta_1,\beta_2\in[0,1)$、$\epsilon>0$。平方、平方根和除法都按坐标进行；例如 $(a,b)^{\odot2}=(a^2,b^2)$，$\epsilon$ 是避免分母为零的小正数。

缓存从 0 开始，最初几步的移动平均会偏向 0。Adam 通过除以 $1-\beta_1^t$ 和 $1-\beta_2^t$ 来修正这个偏差，用帽子标出修正后的量。以 AdamW 为例，第一步 $m_1=(1-\beta_1)g_1$，修正后 $\hat m_1=g_1$。

<span id="51-adam--l2正则梯度进入两个状态"></span>

<span id="51-adam--l2正则梯度参与一阶矩和二阶矩估计"></span>

### 5.1 Adam + L2：把正则梯度一起存进历史状态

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

### 5.2 AdamW：历史状态只记录数据梯度，参数单独衰减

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

比较两组公式的前两行就能看到，Adam + L2 存的是加过正则项的 $\tilde g_t$，AdamW 存的是数据梯度 $g_t$。两边都做了偏差修正，但各自维护的 $m_t,v_t$ 从第一步起就可能不同。矩估计与偏差修正见 [Kingma and Ba, Adam](https://arxiv.org/abs/1412.6980)，衰减约定见 [PyTorch AdamW](https://docs.pytorch.org/docs/stable/generated/torch.optim.AdamW.html)。

实现 AdamW 时，衰减因子乘的是旧参数 $\theta_{t-1}$。如果先做完整的 Adam 更新，再乘衰减因子，刚刚减去的梯度更新量也会跟着缩小。

原论文把两种算法叠在同一个框里。读 Adam + L2 时看紫色项，读 AdamW 时看绿色项。

<img src="/images/llm-series/sourced/adamw-algorithm2-original.png" alt="AdamW 原论文 Algorithm 2，紫色 L2 项在第 6 行进入梯度，绿色衰减项在第 12 行直接进入参数更新" width="1000" />

紫色项在第 6 行加进梯度，第 7、8 行计算的一阶矩和二阶矩都会受到影响。绿色项到第 12 行才出现，直接作用于旧参数，绕开了自适应分母。

对照原图时要换算一次符号。图中的 $\alpha$ 是基础学习率，$\eta_t$ 是调度乘子，两者的乘积才是本文的学习率。紫色项的 $\lambda$ 对应本文的 $\lambda_2$，绿色项的 $\lambda$ 对应 $\alpha\lambda_d$。

<span id="53-一个-adam-的数值例子"></span>

### 5.3 Adam 与 AdamW 的数值比较

令初值为 $\theta_0=(1,2)$，数据梯度为 $(0,0)$，$\eta_1=0.01$、$\lambda_2=\lambda_d=0.1$，$\epsilon=10^{-8}$。采用任意合法的 $\beta_1,\beta_2$，第一步偏差修正后，Adam + L2 有：

$$
\hat m_1=(0.1,0.2),\qquad
\hat v_1=(0.01,0.04).
$$

所以两个坐标都约减少 $0.01$，得到约 $(0.99,1.99)$。AdamW 的矩估计为 0，只做相对比例相同的衰减，得到 $(0.999,1.998)$。前者在这个例子中近似按相同**绝对量**减少，后者按相同**比例**减少。

<span id="6-实践时检查三件事"></span>

<span id="6-训练配置中的衰减系数与参数分组"></span>

## 6. 配置 weight decay 时要检查什么

1. **核对系数定义。** 正则项有没有 $1/2$？Weight Decay 是否乘学习率？损失按总和还是平均值计算？
2. **确认衰减发生在哪一步。** 沿着 `weight_decay` 的计算往下看，它是否参与梯度裁剪？是否进入动量和二阶矩，还是直接从参数中扣除？
3. **检查参数分组。** 看哪些参数组设置了衰减系数，尤其留意偏置和归一化层的参数。

AdamW 把衰减从矩估计里分离出来，每步缩小多少仍由学习率决定。回到开头那个数据梯度始终为 0 的例子。初始矩状态也为 0 时，连续更新 $T$ 步就得到

$$
\theta_T=\left[\prod_{t=1}^T(1-\eta_t\lambda_d)\right]\theta_0.
$$

沿用第 5.3 节的系数，每步乘以 $0.999$。连续做 1000 步后，权重只剩初始值的 $0.999^{1000}\approx36.8\%$。所以换训练步数或者调整学习率计划时，也要重新看一遍累计衰减量。

<span id="reference"></span>

## 参考资料

1. [Loshchilov and Hutter, Decoupled Weight Decay Regularization](https://arxiv.org/abs/1711.05101)，SGD 的系数换算、自适应缩放与 AdamW
2. [Kingma and Ba, Adam: A Method for Stochastic Optimization](https://arxiv.org/abs/1412.6980)，矩估计和偏差修正
3. [PyTorch AdamW 文档](https://docs.pytorch.org/docs/stable/generated/torch.optim.AdamW.html)，学习率缩放的解耦衰减约定

<details class="image-credits" data-pagefind-ignore>
<summary>配图来源与许可</summary>

1. [Loshchilov、Hutter，Decoupled Weight Decay Regularization，Algorithm 2](https://arxiv.org/pdf/1711.05101#page=3)。摘自论文第 3 页。

</details>
