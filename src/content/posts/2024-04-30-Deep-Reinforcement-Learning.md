---
title: 深度强化学习中的策略梯度、价值估计与 PPO
published: 2024-04-30
description: 以游戏中的路径选择为例，推导策略梯度和 PPO 的裁剪目标，再从 Bellman 方程出发比较动态规划、蒙特卡洛与时序差分方法，说明如何用 TD(λ) 估计动作优势。
category: Deep Learning
tags:
- reinforcement learning
- deep learning
draft: false
---

<span id="0-前言"></span>

<span id="0-强化学习的两类基本方法"></span>

<span id="0-怎样学会选择回报更高的动作"></span>

## 0. 即时奖励与长期回报如何影响决策

在游戏的一个路口，玩家有两种选择。左转会立即扣 1 分，但再前进一步就能获得 10 分并结束游戏。右转可以立即获得 2 分，游戏也随之结束。只比较第一步，右转多得 3 分。比较整局得分，左转却以 9 分胜过了右转的 2 分。

现在假设玩家事先不知道这两条路线的奖励，只能通过反复尝试来学习。每局结束后，可以根据实际得分调整下次左转和右转的概率，也可以分别估计两条路线的长期回报，再选择估值较高的方向。前者直接学习策略，后者通过学习价值来做决策。

这两种思路还可以结合起来。例如，先估计按当前策略从路口出发平均能得多少分，再判断这次左转比平均水平高出多少。这个差值就是调整动作概率的依据。第 2 节用它推导策略梯度和 PPO 的更新目标，第 3 节讨论如何估计价值，并在第 3.5.10 节将两者联系起来，推导广义优势估计（GAE）。第 4 节给出了相应的 Python 算例。

本文是 [LLM 知识体系导航](/posts/2026-06-03-llm-knowledge-map/) 中的强化学习专题。关于如何将 PPO 和 GAE 用于语言模型训练，根据完整回答的评分调整各个 token 的生成概率，可以参考 [LLM 对齐入门](/posts/2025-12-05-a-series-on-llm-training-i/)。

<span id="1-总览和相关概念"></span>

## 1. 策略、价值与回报

<span id="11-总览"></span>

<span id="11-基于策略基于价值与-actorcritic-方法"></span>

<span id="11-直接学策略还是先学会估值"></span>

### 1.1 基于策略的方法、基于价值的方法与 Actor–Critic

假设当前策略选择左转的概率为 75%，右转为 25%。暂时不考虑奖励发生的时间，左转和右转的回报分别为 9 分和 2 分。我们可以用这个例子区分三类方法。

| 方法 | 学习的对象 | 在这个路口如何决策或更新 |
|---|---|---|
| 基于策略（Policy-based） | 策略 $\pi_\theta(a\mid s)$，即在状态 $s$ 下选择动作 $a$ 的概率 | 按 75% 和 25% 的概率选择方向，根据回报调整两个概率 |
| 基于价值（Value-based） | 各个动作的预期回报 $Q(s,a)$ | 比较左转的 9 分和右转的 2 分，选择估值更高的左转 |
| Actor–Critic | Actor 学习策略，Critic 估计价值 | Critic 估计平均回报，Actor 据此判断本次选择是否优于平均水平 |

例如，按当前策略从路口出发，平均回报为 $0.75\times9+0.25\times2=7.25$ 分，这个数就是路口的状态价值 $V(s)$。一次右转虽然得了 2 分，却比当前策略的平均表现低了 5.25 分。**回报为正，动作的相对收益也可能为负。**

Actor 和 Critic 可以使用独立的网络，也可以共享部分参数。关于三类方法的关系，可以参考 [David Silver’s RL Course](https://www.davidsilver.uk/teaching/)。

如果地图很小，我们可以用表格记录每个路口的状态价值，或分别记录各个方向的动作价值。当状态数量多到难以逐一列举时，可以用神经网络近似策略或价值函数，这就是深度强化学习中“深度”的含义。下文将先在表格形式下讨论价值更新，再介绍相应的神经网络实现。

<span id="12-状态动作和一段经历"></span>

### 1.2 状态、动作、奖励与轨迹

游戏画面是智能体获得的观测（observation）。一帧画面能反映前方车辆的位置，但仅凭这一帧很难判断车辆正在靠近还是远离。如果车速会影响下一步决策，我们可以结合连续几帧画面估计速度，把它和车辆位置一起纳入状态（state）。

下文假设状态满足马尔可夫性（Markov property）。也就是说，给定当前状态和动作后，再查阅更早的游戏记录，也不会改变我们对下一状态和奖励的概率判断。

如下图所示，智能体（Agent）根据当前状态选择动作，环境（Environment）根据该动作更新状态，并向智能体返回新的状态和本次动作产生的即时奖励。

![智能体根据当前状态选择动作，环境返回奖励和下一个状态。](/images/llm-series/sourced/spinningup-agent-environment.png)

本文按动作发生的时间为奖励编号。智能体从 $t=0$ 开始，在状态 $s_t$ 下选择动作 $a_t$，随后获得奖励 $r_t$ 并进入状态 $s_{t+1}$。有些教材按收到奖励的时间编号，将同一个奖励记为 $R_{t+1}$。

从游戏开始到结束的完整过程称为一个回合（episode）。按时间顺序记录其中的状态、动作和奖励，就得到一条轨迹（trajectory）：

$$
\tau=(s_0,a_0,r_0,\ldots,s_{T-1},a_{T-1},r_{T-1},s_T).
$$

例如，左转路线依次经历路口、终点前的最后一个位置和终点，共有 3 个状态、2 次动作，对应的奖励是 $r_0=-1$ 和 $r_1=10$。一般地，包含 $T$ 次动作的轨迹会记录 $T+1$ 个状态。

训练时，按策略采集的一段交互记录称为 rollout。它可以覆盖整个回合，也可以只包含其中一段。假如采集器在左转后就停止记录，我们只能观察到扣除的 1 分，还需要估计余下的回报。第 3.5 节会具体讨论这种情况。

<span id="13-先固定目标和符号"></span>

<span id="13-折扣回报与优化目标"></span>

<span id="13-把后续奖励加起来得到折扣回报"></span>

### 1.3 折扣回报与策略的优化目标

之前直接累加了整局得分。如果希望智能体优先获得较早的奖励，可以用折扣因子 $\gamma\in[0,1]$ 降低较晚奖励的权重。例如，取 $\gamma=0.9$，第一步的 1 分奖励按 1 分计算，第二步的 1 分按 0.9 分计算，第三步则按 0.81 分计算。

设每个回合最多包含 $T$ 步。各步奖励加权求和，得到一条轨迹的折扣回报 $R_\gamma$。调整策略参数 $\theta$ 时，我们希望所有可能轨迹上的平均折扣回报 $J(\theta)$ 尽可能大。

$$
\begin{aligned}
R_\gamma(\tau)&=\sum_{t=0}^{T-1}\gamma^t r_t,\\
J(\theta)&=\mathbb E_{\tau\sim p_\theta}[R_\gamma(\tau)].
\end{aligned}
$$

其中 $p_\theta(\tau)$ 是策略与环境交互时产生轨迹 $\tau$ 的概率。我们可以固定左转和右转的概率，只改变 $\gamma$，观察目标函数怎样变化。

| 折扣因子 | 左转回报 | 右转回报 | 当前策略的期望回报 $J$ |
|---|---:|---:|---:|
| $\gamma=1$ | $-1+10=9$ | 2 | $0.75\times9+0.25\times2=7.25$ |
| $\gamma=0.9$ | $-1+0.9\times10=8$ | 2 | $0.75\times8+0.25\times2=6.5$ |
| $\gamma=0$ | $-1$ | 2 | $0.75\times(-1)+0.25\times2=-0.25$ |

当 $\gamma=0$ 时，目标只考虑第一步的奖励，最优选择也从左转变为右转。因此，**折扣因子会影响我们希望策略学到的行为**。有限时域且奖励可积时，可以像第一行那样直接求和。对没有固定终点的持续任务，如果奖励有界且 $\gamma<1$，折扣回报依然有限。

评价第 $t$ 步的动作时，我们只关心从这一步开始的奖励。以第 $t$ 步为折扣起点，可以定义回报 $G_t$：

$$
\begin{aligned}
G_t&=\sum_{k=t}^{T-1}\gamma^{k-t}r_k\\
&=r_t+\gamma G_{t+1},\qquad G_T=0.
\end{aligned}
$$

继续取 $\gamma=0.9$。沿左转路线从终点向前递推，先得到 $G_1=10$，再得到 $G_0=-1+0.9\times10=8$。$G_0$ 与表中的整局回报 $R_\gamma$ 一致。由于每一步都可以复用下一步的结果，程序只需反向遍历一次轨迹就能计算出所有位置的回报。

当游戏有步数限制时，即使处于同一个路口，剩余十步和只剩一步所能到达的地点也可能不同。因此，有限时域下的策略和价值函数通常带有时间下标，分别记作 $\pi_\theta(a\mid s,t)$、$V_t^\pi(s)$ 和 $Q_t^\pi(s,a)$。下文省略 $t$ 时，默认状态已经包含决策所需的时间信息。

<span id="2-policy-based"></span>

<span id="2-基于策略的方法"></span>

## 2. 基于策略的方法：从策略梯度到 PPO

<span id="21-要做什么"></span>

<span id="21-策略优化的目标"></span>

<span id="21-让好动作更常见坏动作更少见"></span>

### 2.1 如何根据采样回报调整动作概率

仍用 $\gamma=0.9$ 的例子。如果将左转概率从 75% 提高到 80%，右转概率相应降到 20%，期望回报就从 6.5 分提高到 $0.8\times8+0.2\times2=6.8$ 分。多出的 0.3 分，正是两条路线的回报差 6 分乘以转移给左转的 5% 概率。

实际训练中，我们既不知道每个动作的预期回报，也很难直接对游戏引擎求导。不过，策略本身给出了每个动作的概率。只要弄清这些概率随参数如何变化，就能结合玩家实际获得的回报，估计调整参数对 $J(\theta)$ 的影响。

<span id="22-理论怎么做"></span>

### 2.2 策略梯度的推导

<span id="221-轨迹概率与梯度"></span>

#### 2.2.1 从轨迹的生成概率推导期望回报的梯度

先把路口问题简化为一次选择，沿用左转和右转各得 8 分和 2 分的设定。记左转概率为 $p=\sigma(\theta)$，其中 $\sigma(\theta)=1/(1+\exp(-\theta))$。这样无论参数 $\theta$ 取什么值，$p$ 都在 0 和 1 之间，而且 $\mathrm dp/\mathrm d\theta=p(1-p)$。

已知两个动作的回报时，可以直接求导。期望回报为 $J=8p+2(1-p)=2+6p$，因此 $\mathrm dJ/\mathrm d\theta=6p(1-p)$。当 $p=0.75$ 时，梯度为 $1.125$，增大 $\theta$ 可以提高左转概率和期望回报。

如果每局只能观察到所选路线的回报，仍然可以估计这个梯度。具体做法是用**本局回报乘以所选动作的对数概率梯度**。下表分别计算了两种采样结果。

| 动作 | 出现概率 | 对数概率对 $\theta$ 的导数 | 本次梯度估计 |
|---|---:|---:|---:|
| 左转 | $0.75$ | $(\log p)'=p'/p=1-p$ | $8\times0.25=2$ |
| 右转 | $0.25$ | $(\log(1-p))'=-p'/(1-p)=-p$ | $2\times(-0.75)=-1.5$ |

一次右转甚至会给出负的梯度估计。但按两个动作出现的概率求平均，结果为 $0.75\times2+0.25\times(-1.5)=1.125$，与直接求导完全一致。第 2.2.3 节会进一步说明怎样减小这种波动。

**从一次选择推广到整条轨迹**

当一局游戏包含多次决策时，我们仍然可以用回报乘以对数概率梯度，只是需要将单个动作的概率换成整条轨迹的概率。以下用 $\nabla_\theta$ 表示对所有策略参数求导得到的梯度向量。

设初始状态服从分布 $p_0$，环境按条件分布 $p(s',r\mid s,a)$ 产生下一状态和奖励。假设这两个分布都不依赖策略参数 $\theta$，根据条件概率的链式法则，整条轨迹的生成概率为

$$
\begin{aligned}
p_t&=p(s_{t+1},r_t\mid s_t,a_t),\\
p_\theta(\tau)&=p_0(s_0)\prod_{t=0}^{T-1}\pi_\theta(a_t\mid s_t,t)\,p_t.
\end{aligned}
$$

公式中的 $\prod$ 表示按时间步连乘。每一步包含两个概率，一是策略选择该动作的概率，二是环境在给定状态和动作后产生相应结果的概率。例如，初始状态固定，两次选择的概率分别为 $0.5$ 和 $0.4$，环境产生相应结果的条件概率分别为 $0.8$ 和 $1$，则整条轨迹的概率为 $0.5\times0.8\times0.4\times1=0.16$。

对这个乘积取对数，各步的概率就转化为可以相加的对数概率。对于一条给定的轨迹，初始状态分布和环境转移规律都与 $\theta$ 无关，因此求导后只剩下各步的策略项。下文用 $g_t$ 表示第 $t$ 步的动作对数概率梯度。

$$
\begin{aligned}
\log p_\theta(\tau)&=\log p_0(s_0)+\sum_{t=0}^{T-1}\log p_t\\
&\quad+\sum_{t=0}^{T-1}\log\pi_\theta(a_t\mid s_t,t),\\
g_t&=\nabla_\theta\log\pi_\theta(a_t\mid s_t,t),\\
\nabla_\theta\log p_\theta(\tau)&=\sum_{t=0}^{T-1}g_t.
\end{aligned}
$$

现在已经知道怎样计算 $\nabla_\theta\log p_\theta(\tau)$，还需要把它代入期望回报的导数。这里用到恒等式 $\nabla p=p\nabla\log p$。右边多出的 $p$ 恰好可以作为各条轨迹的权重，从而将求和改写成期望。假设策略可微，在所考虑的支撑集上概率为正，且求导与求和可以交换，则

$$
\begin{aligned}
\nabla_\theta J(\theta)
&=\sum_\tau R_\gamma(\tau)\nabla_\theta p_\theta(\tau)\\
&=\mathbb E_{\tau\sim p_\theta}\left[
R_\gamma(\tau)\sum_{t=0}^{T-1}g_t
\right].
\end{aligned}
$$

第一行对所有可能的轨迹求和，第二行将同一个结果写成当前策略下的期望。这样就可以用采样轨迹的平均结果估计梯度，无需枚举所有轨迹，也无需对环境求导。对于连续状态或动作，相应的概率和求和需要换成概率密度和积分。

<span id="222-因果性去掉动作发生之前的奖励"></span>

#### 2.2.2 利用因果关系排除动作发生前的奖励

以左转路线为例，第一步扣除的 1 分会影响整局回报，但第二步采取什么动作都无法改变已经发生的扣分。如果仍然用整局回报评价第二步，第一步的扣分也会影响第二步的梯度估计。

要去掉这部分影响，先固定第 $t$ 步之前的历史。当前动作的对数概率梯度 $\nabla_\theta\log\pi_\theta$ 在策略下的条件期望为零：

$$
\begin{aligned}
\mathbb E_{a_t\sim\pi_\theta}[g_t\mid s_t]&=\sum_a\nabla_\theta\pi_\theta(a\mid s_t,t)\\
&=\nabla_\theta 1=0.
\end{aligned}
$$

上式中，动作的采样概率与对数求导产生的分母相消。剩下的各项求和，等于对所有动作的概率之和 1 求导，结果为零。

给定历史后，过去的奖励 $r_0,\ldots,r_{t-1}$ 都是常数。将它们乘以上面的梯度再求条件期望，结果仍为零。因此可以去掉这些奖励，只保留从第 $t$ 步开始的奖励及其原有的折扣权重 $\gamma^k$。

$$
\begin{aligned}
\nabla_\theta J(\theta)
&=\mathbb E_{\tau\sim p_\theta}\left[
\sum_{t=0}^{T-1}g_t
\sum_{k=t}^{T-1}\gamma^k r_k\right]\\
&=\mathbb E_{\tau\sim p_\theta}\left[
\sum_{t=0}^{T-1}\gamma^t G_tg_t
\right].
\end{aligned}
$$

$G_t$ 从第 $t$ 步开始计算折扣，$J$ 则从第 0 步开始计算折扣，所以两者相差一个 $\gamma^t$ 的因子。例如左转路线的第二步对应 $t=1$，从这一步看，回报是 $G_1=10$。从整局起点看，这 10 分的权重是 $0.9$，对整局回报的贡献为 $0.9\times10=9$。

<span id="223-baselineadvantage-与-batch-估计"></span>

<span id="223-减去-baseline判断动作比平均表现好多少"></span>

#### 2.2.3 从基准值到优势函数：衡量动作的相对收益

过去的奖励之所以可以去掉，关键在于它们在选择当前动作之前就已确定。沿用相同的推理，我们也可以主动从回报中减去一个基准值（baseline）$b_t(s_t)$。只要给定状态和时间后它与当前动作无关，就有

$$
\mathbb E_{a_t\sim\pi_\theta}
[b_t(s_t)g_t\mid s_t]=0.
$$

仍然以左转概率为 75% 的路口为例。取当前策略的平均回报 6.5 分作为基准值，比较减去基准值前后的梯度估计。

| 采样动作 | 直接用回报加权 | 减去 6.5 分后再加权 |
|---|---:|---:|
| 左转 | $8\times0.25=2$ | $(8-6.5)\times0.25=0.375$ |
| 右转 | $2\times(-0.75)=-1.5$ | $(2-6.5)\times(-0.75)=3.375$ |

两种估计的期望都是 $1.125$，但减去基准值后，两个动作都给出了提高左转概率的更新方向。这也解释了为什么合适的基准值能够减小梯度估计的波动。

实际训练时，可以用采样前固定的 Critic 估计基准值。如果直接用当前批次的平均回报，基准值就包含了当前动作的影响，可能引入偏差。极端情况下，批次中只有一条单步样本，回报与均值之差就始终为零。

使用当前策略独立采集 $N$ 条完整轨迹后，REINFORCE 算法可以按下式估计策略梯度，并以学习率 $\eta$ 更新参数：

$$
\begin{aligned}
\widehat A_t^{(i)}&=G_t^{(i)}-b_t(s_t^{(i)}),\\
\widehat g&=\frac1N\sum_{i=1}^{N}\sum_{t=0}^{T-1}\gamma^t\widehat A_t^{(i)}g_t^{(i)},\\
\theta&\leftarrow\theta+\eta\widehat g.
\end{aligned}
$$

其中 $g_t^{(i)}$ 是第 $i$ 条轨迹第 $t$ 步的动作对数概率梯度。外层的 $1/N$ 表示对轨迹取平均。每条轨迹内部则按时间步求和，若回合提前结束，只需累加到终止时刻。满足前述条件时，$\widehat g$ 是目标梯度的无偏估计。

前面用作基准值的 6.5 分就是状态价值。将它与动作价值放在一起，可以更清楚地看出策略更新依据的是什么。

$$
\begin{aligned}
V_t^\pi(s)&=\mathbb E_\pi[G_t\mid S_t=s],\\
Q_t^\pi(s,a)&=\mathbb E_\pi[G_t\mid S_t=s,A_t=a],\\
A_t^\pi(s,a)&=Q_t^\pi(s,a)-V_t^\pi(s).
\end{aligned}
$$

从路口出发，如果第一步指定左转，动作价值 $Q$ 为 8 分。若连第一步也由当前策略决定，状态价值 $V$ 为 6.5 分。两者之差称为优势（advantage），衡量这个动作带来的额外收益。左转的优势为 $8-6.5=1.5$ 分，右转为 $2-6.5=-4.5$ 分。

按策略概率对优势求平均，结果为 $0.75\times1.5+0.25\times(-4.5)=0$。这是优势函数的一个基本性质，因为 $V$ 本身就是各动作价值的加权平均。

由于给定状态和动作后 $G_t$ 的条件期望就是 $Q_t^\pi$，将基准值取为 $V_t^\pi$，就可以用优势函数改写策略梯度：

$$
\nabla_\theta J(\theta)=\mathbb E_{\tau\sim p_\theta}\left[
\sum_{t=0}^{T-1}\gamma^t A_t^{\pi_\theta}(s_t,a_t)
g_t\right].
$$

在实现中，优化器通常最小化损失。因此，Actor 使用 $-\gamma^t\log\pi_\theta(a_t\mid s_t,t)\,\widehat A_t$ 作为第 $t$ 步的损失。优势为正时，提高所选动作的概率可以减小损失。优势为负时，降低概率才有利。

计算这个策略损失的梯度时，$\widehat A_t$ 只作为权重使用。Critic 通过单独的价值损失学习，以免策略损失沿着优势估计反向传播，改变用作比较基准的估值。

<span id="224-为什么有些公式看不到外层折扣"></span>

<span id="224-折扣状态分布与外层折扣因子"></span>

<span id="224-为什么有些策略梯度公式没有外层折扣"></span>

#### 2.2.4 折扣状态访问分布与外层折扣因子

有些策略梯度公式中没有显式的 $\gamma^t$。除了 $\gamma=1$ 的情形，另一种常见做法是将折扣因子纳入采样分布。为此，定义归一化常数 $C_T$ 和时间步与状态的联合分布 $d_{\theta,T}$：

$$
\begin{aligned}
C_T&=\sum_{t=0}^{T-1}\gamma^t,\\
d_{\theta,T}(t,s)&=\frac{\gamma^t\Pr_\theta(S_t=s)}{C_T}.
\end{aligned}
$$

这里 $d_{\theta,T}$ 表示经过折扣加权的状态访问分布。将前面梯度公式中的 $\gamma^t$ 和状态出现的概率合并后，先按 $d_{\theta,T}$ 抽取 $(t,s)$，再按 $\pi_\theta(\cdot\mid s,t)$ 选择动作 $a$，同一个梯度就可以写成

$$
\begin{aligned}
g_t&=\nabla_\theta\log\pi_\theta(a\mid s,t),\\
\nabla_\theta J(\theta)&=C_T\,\mathbb E[A_t^{\pi_\theta}(s,a)g_t].
\end{aligned}
$$

以两步轨迹为例，取 $\gamma=0.9$，则 $C_T=1.9$。可以把第一步的梯度乘以 1、第二步乘以 0.9 后求和，也可以分别以 $1/1.9$、$0.9/1.9$ 的概率抽取一步，将抽中那一步的梯度乘以 1.9。两种做法的期望相同。

如果程序等概率抽取时间步，采样本身就没有体现折扣，仍需另外考虑外层权重。对于无限时域且 $\gamma<1$ 的任务，归一化因子为 $1/C_\infty=1-\gamma$。

比较不同文献中的公式时，还需要关注优化目标本身。例如，[GAE 原论文第 2 节](https://arxiv.org/abs/1506.02438) 将未折扣的总奖励作为优化目标，用 $\gamma$ 调节梯度估计的偏差与方差。本文则直接在目标函数 $J$ 中对奖励进行折扣。

<span id="23-用旧策略的数据更新"></span>

<span id="23-旧策略样本与重要性采样"></span>

<span id="23-怎样用旧策略采集的数据"></span>

### 2.3 利用重要性采样校正新旧策略的分布差异

假设初始策略以 75% 的概率左转。一次参数更新后，左转概率升到 80%。如果仍用之前的游戏记录直接求平均，得到的是旧策略的期望回报 6.5 分，而新策略的期望回报已经变成了 6.8 分。**用旧数据评估新策略，首先要处理动作出现频率的变化。**

这里涉及两个容易混淆的概念。采集数据的行为策略与学习的目标策略是否一致，决定了同策略（on-policy）与异策略（off-policy）的区别。训练时能否继续与环境交互，则是在线学习（online）和离线学习（offline）的区别。智能体可以一边采集新数据，一边用旧策略的轨迹学习，同时满足在线和异策略这两个条件。

<span id="231-importance-sampling"></span>

#### 2.3.1 重要性采样的期望与方差

设已有样本来自分布 $q$，而我们希望估计函数 $f$ 在目标分布 $p$ 下的期望。重要性采样用概率比 $p(x)/q(x)$ 调整每个样本的权重：

$$
\mathbb E_{x\sim p}[f(x)]
=\mathbb E_{x\sim q}\left[\frac{p(x)}{q(x)}f(x)\right].
$$

左转在旧数据中占 75%，新策略下应占 80%，因此每条左转记录的权重为 $0.8/0.75$。同理，右转记录的权重为 $0.2/0.25$。按旧策略的采样概率计算加权后的期望，就可以还原新策略的平均回报：

$$
0.75\times\frac{0.8}{0.75}\times8+0.25\times\frac{0.2}{0.25}\times2=6.8.
$$

这个等式要求相关期望存在，且采样分布覆盖目标分布的支撑集。在离散情形下，只要 $p(x)>0$，就必须有 $q(x)>0$。否则，目标分布中可能出现的结果在采样数据中完全缺失，无法通过重新加权估计其贡献。

重要性采样保持了期望，但会改变方差。若二阶矩存在：

$$
\operatorname{Var}_{q}\left[\frac pq f\right]
=\mathbb E_p\left[\frac pq f^2\right]-\bigl(\mathbb E_p[f]\bigr)^2.
$$

假如旧策略平均每一万次才左转一次，新策略却有 80% 的概率左转，那么一条左转记录的权重就高达 $0.8/0.0001=8000$。大多数小批次根本没有左转样本，偶尔包含一条时，估计值又会突然增大。这正是重要性采样可能产生高方差的原因。

<span id="232-整条轨迹比与单步概率比"></span>

#### 2.3.2 整条轨迹的概率比与单步动作的概率比

设行为策略为 $\mu$，目标策略为 $\pi_\theta$，初始分布和环境相同。环境项抵消后，整条轨迹的比值为：

$$
W_\theta(\tau)=\frac{p_\theta(\tau)}{p_\mu(\tau)}
=\prod_{t=0}^{T-1}\frac{\pi_\theta(a_t\mid s_t,t)}{\mu(a_t\mid s_t,t)}.
$$

因此，一个精确但可能高方差的梯度表达式是：

$$
\nabla_\theta J(\theta)=\mathbb E_{\tau\sim p_\mu}\left[
W_\theta(\tau)R_\gamma(\tau)
\sum_{t=0}^{T-1}g_t\right].
$$

在单个路口的例子中，转向之后的路线已经确定，校正一次动作概率就够了。如果后续还有多个路口，情况就不同了。新策略可能更常到达某个路口，也可能在转向后选择一条回报更高的路线。单步概率比只能校正到达这个路口之后的动作选择，整条轨迹的连乘才同时考虑了前后各次选择的变化。

<span id="24-ppo"></span>

<span id="24-ppo-的替代目标与裁剪"></span>

<span id="24-ppo-怎样限制一次更新的幅度"></span>

### 2.4 PPO 的局部替代目标、KL 惩罚与概率比裁剪

直接连乘多步概率比可能放大采样波动。PPO 采用局部近似，暂时沿用旧策略访问各个状态的频率和动作优势，只调整当前动作的概率。这样，目标中每一步只需要计算一个概率比。新旧策略越接近，这个近似通常越可靠。

记采样时的策略为 $\pi_{\rm old}$，新旧策略在同一状态下选择同一动作的概率比为 $\rho_t(\theta)$，则未加约束的替代目标为

$$
\begin{aligned}
\rho_t(\theta)&=\frac{\pi_\theta(a_t\mid s_t,t)}{\pi_{\rm old}(a_t\mid s_t,t)},\\
L_{\rm surr}(\theta)&=\mathbb E_{\rm old}\left[\sum_{t=0}^{T-1}\gamma^t\rho_t(\theta)A_t^{\pi_{\rm old}}(s_t,a_t)\right].
\end{aligned}
$$

这里的期望按旧策略生成的轨迹计算。当 $\theta=\theta_{\rm old}$ 时，$\rho_t=1$，而 $\nabla\rho_t=\rho_t\nabla\log\pi_\theta$。因此，替代目标在旧策略处的梯度恰好等于第 2.2.3 节中的策略梯度。经过多次更新，访问各个状态的频率和动作优势都可能改变，继续依赖旧数据就会产生偏差。为此，[PPO 原论文](https://arxiv.org/abs/1707.06347) 提出了 KL 惩罚和概率比裁剪两种控制更新幅度的方法。

对于包含 $N$ 条轨迹的批次，设第 $i$ 条轨迹的长度为 $T_i$。沿用前面的折扣与平均方式，将各时间步的加权结果记为

$$
\widehat{\mathbb E}_w[f_t]=\frac1N\sum_{i=1}^{N}\sum_{t=0}^{T_i-1}\gamma^t f_t^{(i)}.
$$

本文按轨迹数 $N$ 取平均，[LLM 对齐篇的 PPO 损失](/posts/2025-12-05-a-series-on-llm-training-i/#33-ppo-概率比与裁剪目标)则按有效回答 token 数取平均，并取负号作为损失。二者和“每条回答先取均值，再对回答取平均”还有一处容易混淆的差别。

假设同一批中的两条回答分别有 2 个和 6 个有效 token，且 $\gamma=1$。下表列出每个 token 的目标项在求和时所乘的权重，暂时忽略损失的负号。

| 归一化方式 | 短回答中每个 token | 长回答中每个 token |
|---|---:|---:|
| 各步求和，除以 2 条轨迹 | $1/2$ | $1/2$ |
| 各步求和，除以 8 个 token | $1/8$ | $1/8$ |
| 每条回答内部先取均值，再平均 | $1/4$ | $1/12$ |

前两种方式只改变整批目标的尺度，第一种是第二种的 4 倍。第三种方式让两条回答的总权重相同，因此短回答里每个 token 的权重是长回答的 3 倍。

**用 KL 惩罚限制整个动作分布的变化**

假设某个动作的概率从 $0.2$ 提高到 $0.3$，则 $\rho_t=1.5$，即相对增加了 50%。这个比值只反映一个动作的变化。要衡量同一状态下整个动作分布的变化，可以在替代目标中扣除新旧策略的 KL 散度：

$$
\begin{aligned}
D_t&=D_{\rm KL}\bigl(\pi_{\rm old}(\cdot\mid s_t,t)\Vert\pi_\theta(\cdot\mid s_t,t)\bigr),\\
L_{\rm KL}(\theta)&=\widehat{\mathbb E}_w[\rho_t(\theta)\widehat A_t-\beta D_t].
\end{aligned}
$$

其中，$\widehat A_t$ 是根据采样轨迹估计的优势。惩罚系数 $\beta>0$，其值越大，策略偏离本轮采样策略的代价就越高。[LLM 对齐篇](/posts/2025-12-05-a-series-on-llm-training-i/#22-为什么还需要固定参考模型)还会用 KL 衡量当前策略相对于固定参考模型的偏移。两种惩罚使用不同的比较基准，可以分别设置系数。关于 KL 散度的方向与计算，见 [KL 散度](/posts/2024-04-19-kullback-leibler-divergence/)。

**用裁剪限制单个动作继续改变概率所带来的收益**

如果某个动作的优势为正，目标会鼓励模型提高它的概率。PPO-Clip 给这份收益设置了上限。具体来说，裁剪函数 $\operatorname{clip}(x,l,u)$ 将 $x$ 限定在区间 $[l,u]$ 内，区间外的值取最近的端点。取 $0<\epsilon<1$，将原始概率比和裁剪后的概率比分别乘以优势估计，再取两者中的较小值，得到

$$
\begin{aligned}
\bar\rho_t&=\operatorname{clip}(\rho_t(\theta),1-\epsilon,1+\epsilon),\\
L_{\rm clip}(\theta)&=\widehat{\mathbb E}_w[\min(\rho_t(\theta)\widehat A_t,\bar\rho_t\widehat A_t)].
\end{aligned}
$$

下图的横轴为新旧策略的动作概率比 $\rho$，纵轴为单个样本对裁剪目标的贡献。取 $\epsilon=0.2$ 时，概率比的裁剪区间为 $[0.8,1.2]$。由于优势有正负之分，上下两图中曲线趋于水平的方向恰好相反。

![PPO 的裁剪目标在优势为正时限制概率比过大带来的收益，在优势为负时限制概率比过小带来的收益。](/images/llm-series/sourced/rlhfbook-ppo-clip.png)

- **正优势（上图）**。取 $\widehat A=2$，当 $\rho$ 从 1 增至 1.2，目标值从 2 增至 2.4。继续增至 1.4，目标值仍为 $\min(2.8,2.4)=2.4$。
- **负优势（下图）**。取 $\widehat A=-2$，当 $\rho$ 从 1 降至 0.8，目标值从 −2 增至 −1.6。继续降至 0.6，目标值仍为 $\min(-1.2,-1.6)=-1.6$。

为什么还要取最小值？如果模型反而提高了负优势动作的概率，例如 $\rho=1.4$，原始目标为 $-2.8$，裁剪后的目标为 $-2.4$。取 $\min(-2.8,-2.4)=-2.8$ 能保留这部分惩罚，促使模型降低该动作的概率。

图中的 “no update” 指曲线水平区间内，该样本对应的策略损失梯度为零。由于其他样本仍在更新同一个网络，实际概率比仍可能超出裁剪区间。训练时可以同时监控 KL 散度，在策略偏移过大时提前结束本轮更新。

实际训练时，PPO 先用旧策略采集一批轨迹，保存各步动作的对数概率并计算优势估计，随后将数据划分为小批量，经过若干轮参数更新后再重新采样。常用的优势估计方法 GAE 依赖 Critic 对状态价值的预测，因此在介绍 GAE 之前，我们先讨论价值函数的学习方法。

<span id="3-value-based"></span>

<span id="3-基于价值的方法"></span>

## 3. 基于价值的方法：从 Bellman 方程到时序差分学习

<span id="31-价值函数解决什么问题"></span>

### 3.1 状态价值、动作价值与最优价值

在第 2 节的例子中，已知左转的价值为 8 分、右转的价值为 2 分，我们就能直接判断左转更好。真正困难的是如何得到这两个数。尤其在大型游戏中，一次转向之后还可能有成百上千次决策，无法事先列出每条路线的总回报。

解决这个问题的关键，是把当前动作的价值拆成两部分，即**执行动作时获得的奖励，以及到达下一状态后还能获得的折扣回报**。这样，只要已经估计出下一状态的价值，就能反过来估计当前动作的价值。

用状态、动作、状态转移、奖励和折扣因子描述上述问题，就得到了马尔可夫决策过程（MDP）。沿用第 1.2 节的马尔可夫假设，并假设转移和奖励规律不随时间改变。给定平稳策略 $\pi$，用 $\mathbb E_{s,a}$ 表示在 $S_t=s,A_t=a$ 的条件下求期望，则状态价值和动作价值满足

$$
\begin{aligned}
V^\pi(s)&=\sum_a\pi(a\mid s)Q^\pi(s,a),\\
Q^\pi(s,a)&=\mathbb E_{s,a}[r_t+\gamma V^\pi(S_{t+1})].
\end{aligned}
$$

将两个式子用于左转路线，可以从终点反推出路口的价值。左转后只需再前进一步就能获得 10 分，因此下一状态的价值为 10。代入第二个等式，左转的动作价值为 $-1+0.9\times10=8$。右转立即结束游戏，动作价值就是 2。再代入第一个等式，得到状态价值 $0.75\times8+0.25\times2=6.5$。

这里的 6.5 分取决于当前策略。如果允许改变策略，状态和动作能够达到的最高预期回报分别为

$$
\begin{aligned}
V^*(s)&=\max_\pi V^\pi(s),\\
Q^*(s,a)&=\max_\pi Q^\pi(s,a).
\end{aligned}
$$

在这个路口，每次都左转的策略可以达到 8 分，因此最优状态价值为 8。下文讨论表格型算法的收敛性时，默认状态和动作有限、奖励有界且 $\gamma<1$。对于有限时域任务，可以从终点的 $V_T=0$ 开始递推。

<span id="32-bellman-equation"></span>

### 3.2 Bellman 方程

<span id="321-固定策略对动作取平均"></span>

#### 3.2.1 Bellman 期望方程：按给定策略计算价值

刚才的例子中，左转之后一定能到达同一个位置。如果环境也有随机性，比如同一个动作有时成功、有时失败，我们还需要按各种结果出现的概率求平均。将 $G_t=r_t+\gamma G_{t+1}$ 代入价值函数的定义，将下一状态 $S_{t+1}$ 简记为 $S'$，展开条件期望就得到 Bellman 期望方程：

$$
\begin{aligned}
V^\pi(s)
&=\mathbb E_\pi[r_t+\gamma G_{t+1}|S_t=s]\\
&=\sum_a\pi(a|s)\,\mathbb E_{s,a}
\bigl[r_t+\gamma V^\pi(S')\bigr],\\
Q^\pi(s,a)
&=\mathbb E_{s,a}
\Bigl[r_t\\&\quad+\gamma\sum_{a'}\pi(a'|S')Q^\pi(S',a')\Bigr].
\end{aligned}
$$

这里的 $\mathbb E_{s,a}$ 表示对所有可能的下一状态 $s'$ 和奖励 $r$，按概率 $p(s',r\mid s,a)$ 加权求和。计算 $V^\pi(s)$ 时，当前动作尚未确定，要对各个动作及其可能产生的结果求平均。计算 $Q^\pi(s,a)$ 时，当前动作已经给定，式中的 $\pi(a'\mid S')$ 描述的是到达下一状态后如何选择动作。

例如，某个状态只有一个可选动作。执行后，智能体有 50% 的概率获得 2 分并结束游戏，另有 50% 的概率获得 0 分并进入价值为 4 的状态。由于终止状态的后续价值为 0，取 $\gamma=0.9$ 时，当前状态的价值为 $0.5\times2+0.5\times(0+0.9\times4)=2.8$。

<span id="322-最优策略对动作取最大价值"></span>

#### 3.2.2 Bellman 最优方程：选择预期回报最高的动作

回到最初的路口，按策略求平均得到 6.5 分，选价值更高的动作则得到 $\max(8,2)=8$ 分。智能体可以选择动作，但无法选择环境返回哪种结果。因此，求最优价值时，只将对动作的加权平均改为取最大值，保留对环境结果的期望。

$$
\begin{aligned}
V^*(s)&=\max_a\mathbb E_{s,a}
\bigl[r_t+\gamma V^*(S')\bigr],\\
Q^*(s,a)&=\mathbb E_{s,a}
\left[r_t+\gamma\max_{a'}Q^*(S',a')\right].
\end{aligned}
$$

公式中的 $\max$ 返回最大的动作价值，即 8 分。真正执行策略时，需要的是取得最大值的动作，记作 $\arg\max$，在这里就是左转。

对于有限时域任务，最优状态价值满足 $V_t^*(s)=\max_a\mathbb E[r_t+\gamma V_{t+1}^*(S_{t+1})\mid s,a]$，终止条件为 $V_T^*=0$。

<span id="33-dynamic-programming-based"></span>

<span id="33-动态规划方法"></span>

### 3.3 利用环境模型求解 Bellman 方程

如果环境模型已知，可以直接根据 Bellman 方程计算期望。困难在于各个状态的价值相互依赖。例如，路口的价值取决于转向之后的位置有多大价值，而后者可能又取决于下一个路口。动态规划（DP）的做法是先给每个状态一个初始估值，再反复利用后继状态的估值进行更新。

<span id="331-policy-evaluation"></span>

<span id="331-策略评估"></span>

<span id="331-策略评估计算当前策略能拿到多少回报"></span>

#### 3.3.1 策略评估：迭代计算给定策略的状态价值

在策略评估阶段，我们固定策略 $\pi$，用第 $k$ 轮对后继状态的估值计算第 $k+1$ 轮的状态价值：

$$
V_{k+1}(s)=\sum_a\pi(a\mid s)\mathbb E_{s,a}
\bigl[r_t+\gamma V_k(S')\bigr].
$$

假设所有状态的初始估值都为 0，策略仍以 75% 的概率左转。每一轮都只使用上一轮的估值，得到以下结果。

| 迭代轮次 | 左转后所在位置的估值 | 起点路口的估值 |
|---|---:|---:|
| 初始值 | 0 | 0 |
| 第 1 轮 | 10 | $0.75\times(-1)+0.25\times2=-0.25$ |
| 第 2 轮 | 10 | $0.75\times(-1+0.9\times10)+0.25\times2=6.5$ |

第 1 轮结束时，终点的 10 分奖励只影响了离它最近的那个位置。到第 2 轮，这个位置的新估值才参与起点的计算。这里的迭代轮次 $k$ 表示更新了多少次价值表，和游戏中的时间步 $t$ 是两个概念。

在前述折扣条件下，每次更新后，两组估值之间的最大绝对差至多为原来的 $\gamma$ 倍。这种性质称为压缩性，它保证反复迭代最终收敛到唯一的 $V^\pi$。

<span id="332-policy-improvement"></span>

<span id="332-策略改进"></span>

<span id="332-策略改进改选估值更高的动作"></span>

#### 3.3.2 策略改进：根据动作价值构造贪心策略

得到 $V^\pi$ 后，可以结合环境模型计算每个动作的 $Q^\pi$。让新策略 $\pi'$ 在每个状态选择一个价值最高的动作，就得到相对于 $Q^\pi$ 的贪心策略：

$$
\pi'(s)\in\arg\max_a Q^\pi(s,a).
$$

例如，当前策略在起点的价值为 6.5 分。改为每次都选择左转后，价值就提高到了 8 分。一般地，各动作价值的最大值至少与加权平均值一样大。根据策略改进定理，按精确的 $Q^\pi$ 贪心选择动作，可以保证 $V^{\pi'}(s)\geq V^\pi(s)$。若使用近似估值，预测误差可能改变动作排序，这时就需要实际评估新策略的效果。

<span id="333-policy-iteration"></span>

<span id="333-策略迭代"></span>

<span id="333-策略迭代反复评估和改进"></span>

#### 3.3.3 策略迭代：交替评估和改进策略

上例只有一个路口，一次改进就能找到最优策略。如果前面还有其他路口，当前路口的价值从 6.5 提高到 8，就可能改变此前各条路线的优劣顺序。因此，每次改进后都要重新评估策略，再根据新的动作价值继续改进。

当策略在每个状态下都已经选择了自身 $Q^\pi$ 最大的动作时，就满足了 Bellman 最优性条件。若多个动作价值相同，可以固定选择规则，避免策略在等价动作之间反复切换。

还可以在策略评估完全收敛之前开始下一次改进。更一般地，策略评估与策略改进相互促进的过程称为广义策略迭代（Generalized Policy Iteration），详见 [Sutton 与 Barto 教材](https://web.stanford.edu/class/psych209/Readings/SuttonBartoIPRLBook2ndEd.pdf)。

<span id="334-value-iteration"></span>

<span id="334-价值迭代"></span>

<span id="334-价值迭代每次更新都取最大价值"></span>

#### 3.3.4 价值迭代：直接迭代求解最优价值

策略迭代需要先评估当前策略，再改进策略。价值迭代（Value Iteration）将两步合并，在每次更新状态价值时直接比较各动作的预期回报，并取其中的最大值：

$$
V_{k+1}(s)=\max_a\mathbb E_{s,a}
\bigl[r_t+\gamma V_k(S')\bigr].
$$

仍然从全零估值开始。第 1 轮，起点的估值为 $\max(-1,2)=2$，此时选择右转。第 2 轮，左转之后的状态价值已经更新为 10，起点估值变为 $\max(-1+0.9\times10,2)=8$，贪心动作随之变成左转。

与第 3.3.1 节的表格对照，策略评估在两轮后得到 6.5 分，价值迭代得到 8 分。前者回答的是原策略平均能得多少分，后者求的是最优策略能得多少分。在前述折扣条件下，价值迭代收敛到 $V^*$，对应的贪心策略就是最优策略。

相关推导参见 [Sutton 与 Barto 教材](https://web.stanford.edu/class/psych209/Readings/SuttonBartoIPRLBook2ndEd.pdf)。

<span id="335-dp-的边界"></span>

<span id="335-动态规划对环境模型的要求"></span>

<span id="335-不知道环境模型时怎么办"></span>

#### 3.3.5 从已知环境模型到采样估计

上述方法都需要根据环境模型计算期望。如果转移概率未知，或者可能出现的后继状态过多，逐一枚举就很困难。蒙特卡洛方法和时序差分方法利用智能体与环境的实际交互记录估计价值，省去了枚举这一步。

相关推导参见 [Monte Carlo Methods 课程](https://www.youtube.com/watch?v=P0ZvxeQqv0A)。

<span id="34-monte-carlo-based"></span>

<span id="34-monte-carlo-方法"></span>

### 3.4 蒙特卡洛方法：利用完整回合估计价值

<span id="341-从完整回报估计状态价值"></span>

#### 3.4.1 根据多次访问后的实际回报估计状态价值

如果不知道左转之后的奖励和转移概率，可以让智能体按当前策略反复尝试，记录每次从路口出发到游戏结束的实际回报。蒙特卡洛方法（Monte Carlo，MC）用这些样本的平均值估计状态价值。

假设连续四局的选择依次为左、左、右、左，折扣回报分别为 8、8、2、8，样本均值为 $(8+8+2+8)/4=6.5$。这四局恰好有 75% 的左转，样本均值才与理论期望相同。换一批样本，结果也会随之变化。

设状态 $s$ 对应的第 $n$ 个回报样本为 $G^{(n)}$，则可以根据前 $n-1$ 个样本的均值递推计算新的均值：

$$
V_n(s)=V_{n-1}(s)+\frac1n\bigl(G^{(n)}-V_{n-1}(s)\bigr).
$$

例如，前三局的均值是 6。第四局的回报为 8 分，只需将原来的均值向 8 调整四分之一，就得到 $6+(8-6)/4=6.5$。这也是实现时只需保存当前均值和样本数的原因。若将 $1/n$ 换成固定步长 $\alpha$，则近期样本在估计中占有更高权重。

同一个回合可能多次经过同一个路口。首次访问 MC（first-visit MC）只使用本回合第一次到达该状态后的回报，每次访问 MC（every-visit MC）则将每次到达该状态后的回报都作为样本。

相关推导参见 [Sutton 与 Barto 教材](https://web.stanford.edu/class/psych209/Readings/SuttonBartoIPRLBook2ndEd.pdf)、[Monte Carlo Methods 课程](https://www.youtube.com/watch?v=P0ZvxeQqv0A)。

<span id="342-动作价值与探索"></span>

#### 3.4.2 动作价值估计与 ε-贪心探索

类似地，只对选择左转的回合取平均，就能估计左转的动作价值 $Q(s,\text{左转})$。但如果前几局恰好只尝试了右转，之后又始终选择已知得分最高的方向，智能体可能一直没有机会发现左转的长期收益。

常用的 $\epsilon$-greedy 策略将一部分决策机会留给随机探索。假设两个动作中左转的估值更高，取 $\epsilon=0.2$。智能体有 80% 的概率直接左转，另有 20% 的概率在两个方向中等概率选择。随机探索也可能选中左转，所以最终左转概率为 $0.8+0.2/2=0.9$，右转概率为 $0.1$。

推广到 $m$ 个动作，若只有一个动作的估值最高，则选中它的总概率为 $1-\epsilon+\epsilon/m$，其余动作各为 $\epsilon/m$。这里 $\epsilon$ 控制探索概率，PPO 则用同一字母表示裁剪宽度。

相关推导参见 [Sutton 与 Barto 教材](https://web.stanford.edu/class/psych209/Readings/SuttonBartoIPRLBook2ndEd.pdf)。

<span id="35-temporal-difference-based"></span>

<span id="35-时序差分方法"></span>

### 3.5 时序差分学习与多步回报

<span id="351-从完整回报改成一步目标"></span>

#### 3.5.1 从完整回报到一步时序差分目标

假设智能体刚刚左转，获得了 $-1$ 分，此时它估计从当前位置到终点还能得到 6 分。两种方法更新起点价值的时机和依据就不同了。

- **MC** 等待游戏结束，观测到最后一步的 10 分，再用实际回报 $G_0=-1+0.9\times10=8$ 更新起点估值。
- **一步 TD** 在左转后立即更新，用下一状态的估值 6 代替尚未观测到的 10 分，得到目标 $-1+0.9\times6=4.4$。

时序差分方法（Temporal Difference，TD）将 $G_t=r_t+\gamma G_{t+1}$ 中的 $G_{t+1}$ 替换为 $V(s_{t+1})$，因而每观察到一次转移就能构造更新目标。这种利用已有估值构造新目标的做法称为自举（bootstrap）。

<span id="352-td-prediction"></span>

<span id="352-td-状态价值预测"></span>

#### 3.5.2 利用 TD 误差更新状态价值

对于固定策略，Bellman 方程描述的是条件期望：

$$
V^\pi(s)=\mathbb E_\pi[r_t+\gamma V^\pi(S_{t+1})\mid S_t=s].
$$

每次与环境交互后，我们都能观察到奖励 $r_t$ 和下一状态 $s_{t+1}$。将二者代入一步目标，再减去当前状态的估值，就得到 TD 误差 $\delta_t$。其中，$d_t$ 是终止标记，回合结束时取 1，否则取 0。

$$
\begin{aligned}
\delta_t&=r_t+\gamma(1-d_t)V(s_{t+1})-V(s_t),\\
V(s_t)&\leftarrow V(s_t)+\alpha\delta_t.
\end{aligned}
$$

接着上一节的例子，若起点的估值为 2，TD 目标为 4.4，二者相差 $4.4-2=2.4$。取步长 $\alpha=0.1$，更新后的估值为 $2+0.1\times2.4=2.24$。

这次更新只用到一次状态转移，因此不受后续奖励随机波动的直接影响，通常能降低方差。代价也很直观，下一状态的价值被低估了 4 分，当前目标就比完整回报低了 $0.9\times4=3.6$ 分。

将价值表换成神经网络 $V_\phi$ 后，可以让网络最小化损失 $\tfrac12(V_\phi(s_t)-y_t)^2$，其中 $y_t=r_t+\gamma(1-d_t)V_{\bar\phi}(s_{t+1})$。反向传播时将目标 $y_t$ 视为常数，只对当前状态的预测值求导。这称为半梯度 TD（semi-gradient TD）。其中 $\bar\phi$ 可以取自网络参数的一份固定快照。

相关推导参见 [DRL Lecture 3: Q-learning](https://youtu.be/o_g9JUMw1Oc?t=924)。

<span id="353-sarsa-on-policy-td-control"></span>

#### 3.5.3 SARSA：同策略 TD 控制

估计状态价值时，一步 TD 只需要知道下一状态的估值。若要估计动作价值，还要决定下一状态下用哪个动作的 $Q$ 值。SARSA 直接采用行为策略实际选中的下一动作 $a_{t+1}$：

$$
\begin{gathered}
y_t=r_t+\gamma(1-d_t)Q(s_{t+1},a_{t+1}),\\
\delta_t=y_t-Q(s_t,a_t),\\
Q(s_t,a_t)\leftarrow Q(s_t,a_t)+\alpha\delta_t.
\end{gathered}
$$

SARSA 的名称来自更新所需的五个量，即状态、动作、奖励、下一状态和下一动作。计算目标时，它使用的正是智能体实际执行的策略，包括这个策略中的随机探索。因此，SARSA 属于同策略方法。若回合终止，更新目标就是 $r_t$。

相关推导参见 [Sutton 与 Barto 教材](https://web.stanford.edu/class/psych209/Readings/SuttonBartoIPRLBook2ndEd.pdf)。

<span id="354-q-learningdqn-与-double-dqn"></span>

#### 3.5.4 从 Q-Learning 到 DQN 与 Double DQN

在 Q-Learning 中，智能体可以使用带探索的策略与环境交互，但计算更新目标时，使用的是下一状态下所有动作估值的最大值：

$$
\begin{gathered}
y_t=r_t+\gamma(1-d_t)\max_{a'}Q(s_{t+1},a'),\\
\delta_t=y_t-Q(s_t,a_t),\\
Q(s_t,a_t)\leftarrow Q(s_t,a_t)+\alpha\delta_t.
\end{gathered}
$$

假设智能体刚获得 1 分，到达一个新的路口。它估计左转的价值为 5，右转的价值为 4，但这次为了探索选择了右转。取 $\gamma=0.9$，比较两个算法对**上一步动作**的更新目标：

- SARSA 使用实际选择的右转，目标为 $1+0.9\times4=4.6$。
- Q-Learning 使用估值最高的左转，目标为 $1+0.9\times5=5.5$。

两者使用了同一条转移记录，差别只在于如何评价下一步。Q-Learning 允许采样动作与目标策略所选动作不同，因而属于异策略方法。在各状态动作对得到充分访问、步长适当递减等条件下，表格型 Q-Learning 收敛到 $Q^*$。使用神经网络近似动作价值时，收敛性需要另行分析。

相关推导参见 [DRL Lecture 3: Q-learning](https://youtu.be/o_g9JUMw1Oc?t=924)。

**用神经网络估计动作价值**

DQN 用在线网络 $Q_\theta$ 预测动作价值。如果每次更新都用这个网络产生新的训练目标，预测值和目标值就会同时变化。为减缓目标的变化，DQN 另设更新较慢的目标网络 $Q_{\bar\theta}$。

智能体将每次交互的状态、动作、奖励、下一状态和终止标记存入经验回放池（replay buffer）。训练时从中抽取 $B$ 条转移记录，按下式更新在线网络：

$$
\begin{aligned}
v_{t+1}&=\max_{a'}Q_{\bar\theta}(s_{t+1},a'),\\
y_t^{\rm DQN}&=r_t+\gamma(1-d_t)v_{t+1},\\
e_i&=Q_\theta(s_i,a_i)-\operatorname{stopgrad}(y_i),\\
\mathcal L_Q(\theta)&=\frac1{2B}\sum_{i=1}^{B}e_i^2.
\end{aligned}
$$

其中 $\operatorname{stopgrad}$ 表示反向传播时把目标视为常数。训练时通常每隔若干步将在线网络的参数复制给目标网络，即 $\bar\theta\leftarrow\theta$。上式使用均方误差，也可以换成 Huber 损失。

当动作价值估计存在误差时，取最大值容易选中被高估的动作。如果又用同一组估值计算该动作的价值，训练目标就容易偏高。[Double DQN](https://arxiv.org/abs/1509.06461) 将这两个步骤分开，**由在线网络选择动作，再由目标网络估计所选动作的价值**。

$$
\begin{aligned}
a_t^{\rm sel}&\in\arg\max_{a'}Q_\theta(s_{t+1},a'),\\
y_t^{\rm DDQN}&=r_t+\gamma(1-d_t)Q_{\bar\theta}(s_{t+1},a_t^{\rm sel}).
\end{aligned}
$$

继续用刚才的路口，奖励 $r=1$、$\gamma=0.9$，且回合尚未结束。在线网络对左转和右转的估值为 $(5,4)$，目标网络的估值为 $(3,6)$。两者恰好对哪个方向更好有不同的判断。

- DQN 由目标网络选择右转并估值，训练目标为 $1+0.9\times6=6.4$。
- Double DQN 由在线网络选择左转，再取目标网络对左转的估值 3，训练目标为 $1+0.9\times3=3.7$。

如果当前动作使回合终止，两种方法的目标都等于即时奖励 $1$。对于非终止状态，Double DQN 能在多大程度上缓解高估，还取决于两个网络的估计误差之间的相关性。

<span id="355-sarsa-与-q-learning-的取舍"></span>

<span id="355-为什么-sarsa-可能选一条更远离悬崖的路"></span>

#### 3.5.5 悬崖行走任务中 SARSA 与 Q-Learning 的路径选择

在悬崖行走（cliff-walking）任务中，沿悬崖边缘行走的路线最短，但一次随机探索就可能使智能体跌落悬崖。SARSA 用实际选择的下一动作计算目标，因此探索导致的损失也会逐渐降低靠近悬崖的路线的估值。Q-Learning 假设此后都选择估值最高的动作，因此可能更偏向沿边缘的短路线。

这也解释了评估时为什么要说明是否保留探索。保留探索时，绕行可能因减少跌落次数而获得更高的平均回报。关闭探索时，沿悬崖边缘的短路线则可能更快到达终点。详见 [Sutton 与 Barto 教材](https://web.stanford.edu/class/psych209/Readings/SuttonBartoIPRLBook2ndEd.pdf)。

<span id="356-dpmc-与-td"></span>

<span id="356-dpmc-和-td-分别用什么来更新估值"></span>

#### 3.5.6 DP、MC 与 TD 的更新目标对比

仍以左转为例，假设两条路线的转移都是确定的，当前策略以 75% 的概率左转，左转后那个位置的估值暂时只有 6 分。三种方法更新同一个路口的状态价值时，使用的信息如下。

| 方法 | 本次更新依据 | 更新目标 |
|---|---|---:|
| DP 策略评估 | 根据环境模型和策略，对两个方向求期望 | $0.75\times4.4+0.25\times2=3.8$ |
| MC | 采到左转，等待最后一步的 10 分 | $-1+0.9\times10=8$ |
| TD(0) | 采到左转，使用下一状态的估值 | $-1+0.9\times6=4.4$ |

MC 和 TD 的两行都对应一次左转样本。若这次采到的是右转，两者的目标都会变成 2。对两种可能的动作求期望，TD 目标的均值恰好是 DP 的 3.8 分，MC 目标的均值则为 6.5 分。两者相差的 2.7 分来自左转后那一状态的估值偏差。

<span id="357-forward-view-of-td-λ"></span>

<span id="357-tdλ-的前向视角"></span>

<span id="357-tdλ-前向视角混合不同步数的回报"></span>

#### 3.5.7 TD(λ) 的前向视角：对不同步数的回报加权

一步 TD 只观察第一个奖励，MC 则观察直到终点的全部奖励。两者之间还可以选择一个步数 $n$，使用前 $n$ 步的实际奖励，再用第 $n$ 步之后的状态价值补足剩余回报。下文固定一个策略，用它采样并估计它的状态价值。

设回合在时刻 $T$ 终止，从当前时刻 $t$ 到终点还剩 $h=T-t$ 步。固定用于计算目标的价值函数 $V$，并令 $V(s_T)=0$，则 $1\leq n\leq h$ 时的 $n$ 步回报为

$$
G_t^{(n)}=\sum_{j=0}^{n-1}\gamma^j r_{t+j}
+\gamma^n V(s_{t+n}).
$$

分别展开前 1、2、3 步的回报，可以更清楚地看到实际奖励和估计值各自所占的部分：

$$
\begin{aligned}
G_t^{(1)}&=r_t+\gamma V(s_{t+1}),\\
G_t^{(2)}&=r_t+\gamma r_{t+1}+\gamma^2V(s_{t+2}),\\
G_t^{(3)}&=r_t+\gamma r_{t+1}+\gamma^2r_{t+2}\\&\quad+\gamma^3V(s_{t+3}).
\end{aligned}
$$

观察上面三行，每多等一步，就能用一次实际奖励替代一部分估值。TD(λ) 不必事先选定某个 $n$，它将不同步数的回报按权重组合成一个更新目标，即 λ 回报（λ-return）。取 $0\leq\lambda\leq1$，则

$$
\begin{aligned}
G_t^\lambda&=(1-\lambda)\sum_{n=1}^{h-1}\lambda^{n-1}G_t^{(n)}\\
&\quad+\lambda^{h-1}G_t^{(h)}.
\end{aligned}
$$

可以把这个加权过程理解为，每增加一步，就把剩余权重中的 $1-\lambda$ 分配给当前的回报，其余权重继续分给更长的回报。到达终点后，最后一项接收全部剩余权重。因此，各项权重之和为 $(1-\lambda)\sum_{n=1}^{h-1}\lambda^{n-1}+\lambda^{h-1}=1$。

**用同一条轨迹比较三种步数**

设一局游戏有 3 步，奖励依次为 $(1,2,3)$，状态估值依次为 $(0.5,1,1.5,0)$，最后一个状态是终点。取 $\gamma=0.9$、$\lambda=0.8$，从起点计算可得：

| 回报长度 | 实际奖励与后继估值 | 混合权重 |
|---|---:|---:|
| 一步 | $1+0.9\times1=1.9$ | $0.2$ |
| 两步 | $1+0.9\times2+0.9^2\times1.5=4.015$ | $0.8\times0.2=0.16$ |
| 三步 | $1+0.9\times2+0.9^2\times3=5.23$ | $0.8^2=0.64$ |

于是，起点的 λ 回报为 $0.2\times1.9+0.16\times4.015+0.64\times5.23=4.3696$。当 $\lambda=0$ 时，全部权重落在一步 TD 目标上。当 $\lambda=1$ 时，只保留完整回报，得到 MC 目标。

对持续任务，当 $\lambda<1$ 且级数收敛时，可以写成 $(1-\lambda)\sum_{n=1}^{\infty}\lambda^{n-1}G_t^{(n)}$。相关推导见 [Sutton 与 Barto 教材](https://web.stanford.edu/class/psych209/Readings/SuttonBartoIPRLBook2ndEd.pdf)。

<span id="358-backward-view-of-td-λ"></span>

<span id="358-tdλ-的后向视角"></span>

<span id="358-tdλ-后向视角用新误差更新之前的状态"></span>

#### 3.5.8 TD(λ) 的后向视角：利用资格迹更新先前访问过的状态

从前向视角（forward view）出发，需要先收集后续奖励，才能算出起点的 λ 回报。后向视角（backward view）将计算顺序反过来，每次观察到新的 TD 误差，就用它修正先前访问过的状态。

例如，终点的奖励高于预期时，我们希望此前经过的几个路口也能得到更新。资格迹（eligibility trace）为每个状态记录一个权重，用来决定这次误差应该对它产生多大的影响。

以表格型累积资格迹（accumulating trace）为例，初始化 $e_{-1}(s)=0$。每个时间步先更新各状态的资格迹，再利用当前的 TD 误差更新价值函数：

$$
\begin{aligned}
e_t(s)&=\gamma\lambda e_{t-1}(s)+\mathbb 1\{s_t=s\},\\
\delta_t&=r_t+\gamma(1-d_t)V(s_{t+1})-V(s_t),\\
V(s)&\leftarrow V(s)+\alpha\delta_t e_t(s)\quad\text{对每个状态 }s.
\end{aligned}
$$

在每个时间步，所有状态原有的资格迹都乘以 $\gamma\lambda$，当前访问状态的资格迹再增加 1。同一状态在一个回合中多次出现时，各次访问的影响会累积。回合结束并完成最后一次价值更新后，将所有资格迹清零。

例如 $\gamma\lambda=0.72$，智能体先后访问状态 A 和 B。第一步 $e(A)=1$，第二步 $e(A)=0.72,e(B)=1$。若第二步 $\delta=2$、$\alpha=0.1$，B 的估值增加 $0.1\times2=0.2$，A 的估值增加 $0.2\times0.72=0.144$。两次更新用的是同一个误差，只是之前访问的 A 对应的权重衰减了一次。式中的 $\mathbb{1}\{s_t=s\}$ 在当前状态为 $s$ 时取 1，否则取 0。

如果采用替换资格迹（replacing trace），每次访问时会将当前状态的资格迹直接设为 1。后面提到的 Dutch trace 则结合步长和特征向量修正累积方式。

上述同策略价值预测的推导见 [Sutton 与 Barto 教材](https://web.stanford.edu/class/psych209/Readings/SuttonBartoIPRLBook2ndEd.pdf)。如果采样策略和待评估策略不同，通常还需要对各步累积的权重进行校正或截断。

<span id="359-forward-与-backward-何时等价"></span>

<span id="359-前向与后向视角的等价条件"></span>

<span id="359-前向和后向更新什么时候相同"></span>

#### 3.5.9 TD(λ) 前向与后向更新的等价条件

要比较两种计算方式，先假设整个回合内使用同一个固定的价值函数 $V$。记 $\delta_k=r_k+\gamma V(s_{k+1})-V(s_k)$，终止状态满足 $V(s_T)=0$。将连续 $n$ 步的 TD 误差按折扣因子加权求和，中间状态的价值项会两两抵消：

$$
\begin{aligned}
\sum_{j=0}^{n-1}\gamma^j\delta_{t+j}
&=\sum_{j=0}^{n-1}\gamma^j
r_{t+j}\\&\quad+\gamma^n V(s_{t+n})-V(s_t)\\
&=G_t^{(n)}-V(s_t).
\end{aligned}
$$

以两步回报为例，$\delta_t$ 中包含 $+\gamma V(s_{t+1})$，而 $\gamma\delta_{t+1}$ 中包含 $-\gamma V(s_{t+1})$。两项抵消后，结果为 $r_t+\gamma r_{t+1}+\gamma^2 V(s_{t+2})-V(s_t)$。

再考虑第 3.5.7 节的三步例子。第一步误差出现在全部三种回报中，总权重为 1。第二步误差只出现在两步和三步回报中，总权重为 $0.16+0.64=0.8$。第三步误差仅出现在三步回报中，权重为 $0.64$。这三个系数正好是 $1,\lambda,\lambda^2$。

一般地，$\delta_{t+j}$ 只出现在长度至少为 $j+1$ 的回报中，这些回报的权重之和为 $\lambda^j$。乘以原有的折扣因子 $\gamma^j$，误差的最终权重就是 $(\gamma\lambda)^j$：

$$
G_t^\lambda-V(s_t)=\sum_{j=0}^{T-t-1}(\gamma\lambda)^j\delta_{t+j}.
$$

这组权重与后向视角中的资格迹完全一致。将累积资格迹展开，得到 $e_k(s)=\sum_{t=0}^{k}(\gamma\lambda)^{k-t}\mathbb1\{s_t=s\}$。如果在整个回合内固定 $V$ 和步长 $\alpha$，等回合结束后统一更新，便可以交换求和顺序，将“每次误差影响了哪些状态”改写成“每次访问受到了哪些误差的影响”：

$$
\begin{aligned}
\Delta V(s)
&=\alpha\sum_{k=0}^{T-1}\delta_k e_k(s)\\
&=\alpha\sum_{t=0}^{T-1}\mathbb1\{s_t=s\}
\sum_{k=t}^{T-1}(\gamma\lambda)^{k-t}\delta_k\\
&=\alpha\sum_{t=0}^{T-1}\mathbb1\{s_t=s\}
\bigl[G_t^\lambda-V(s_t)\bigr].
\end{aligned}
$$

因此，在整个回合内固定价值函数和步长，并在回合结束后统一更新价值表时，用累积资格迹分配 TD 误差，与直接使用各次访问对应的 λ 回报，得到的总更新量相同。

当 $\lambda=1$，$\sum_{j=0}^{T-t-1}\gamma^j\delta_{t+j}=G_t-V(s_t)$，每次访问都用完整回报来更新，对应 every-visit MC。当 $\lambda=0$，两种视角都只剩一步 TD。

如果每一步都立即更新 $V$，相邻两次计算可能使用不同的估值，中间项就无法按上面的方式抵消。[True Online TD(λ)](https://proceedings.mlr.press/v32/seijen14.html) 将估值随时间的变化纳入前向定义，再用 Dutch trace 和修正后的更新式实现相应的后向计算。论文在表格和线性函数近似下证明了两种视角的等价性。

<span id="3510-从-td-error-到-gae"></span>

#### 3.5.10 从多步 TD 误差推导广义优势估计（GAE）

第 3.5.7 节算出的 λ 回报为 4.3696，Critic 在起点的估值是 0.5。两者相减得到 3.8696，表示从这次动作开始的回报估计比预期高了多少。这个差值正是 PPO 可以使用的**广义优势估计**。

假设智能体按策略 $\pi$ 采样，且 Critic 给出的估值恰好满足 $V=V^\pi$。给定当前状态和动作后，TD 误差的条件期望为

$$
\begin{aligned}
\mathbb E[\delta_t\mid s_t,a_t]
&=Q^\pi(s_t,a_t)-V^\pi(s_t)\\
&=A^\pi(s_t,a_t).
\end{aligned}
$$

因此，单步 TD 误差可以估计优势。实际使用的 Critic 存在估值误差，可以像第 3.5.9 节那样，用多步回报构造 $G_t^{(n)}-V(s_t)$，降低对下一状态估值的依赖。将这些估计按 λ 回报的权重组合起来，就是广义优势估计（[Generalized Advantage Estimation](https://arxiv.org/abs/1506.02438)，GAE）。

$$
\begin{aligned}
\widehat A_t^{\rm GAE}&=\sum_{j=0}^{T-t-1}(\gamma\lambda)^j\delta_{t+j}
\\
&=G_t^\lambda-V(s_t).
\end{aligned}
$$

假设整条轨迹的估值都由同一份 Critic 参数计算，且回合已结束，终止状态的价值为零。由于相邻两步的优势估计共享了后续误差，我们可以从最后一步向前递推一次，得到所有位置的优势估计：

$$
\widehat A_t=\delta_t+\gamma\lambda\widehat A_{t+1},\qquad\widehat A_T=0.
$$

再用上面的三步轨迹验算一次。取 $\gamma=0.9$、$\lambda=0.8$，则 $\gamma\lambda=0.72$。按时间倒序计算，得到：

| 时间步 | TD 误差 $\delta_t$ | 优势估计 $\widehat A_t$ |
|---|---:|---:|
| $t=2$ | $3-1.5=1.5$ | $1.5$ |
| $t=1$ | $2+0.9\times1.5-1=2.35$ | $2.35+0.72\times1.5=3.43$ |
| $t=0$ | $1+0.9\times1-0.5=1.4$ | $1.4+0.72\times3.43=3.8696$ |

起点的结果与直接计算 $G_0^\lambda-V(s_0)$ 完全一致。若取 $\lambda=0$，优势估计就等于单步 TD 误差。若取 $\lambda=1$，则 $\widehat A_t=G_t-V(s_t)$，三个位置的优势估计变为 $(4.73,3.7,1.5)$。这时 Critic 只提供与当前动作无关的基准值，按第 2.2.3 节的条件停止对它求导后，策略梯度估计仍然无偏。

**回合结束与采样截断的区别**

假设采集器只记录了前两步。若第三步仍会发生，第二步的 TD 误差仍为 $2+0.9\times1.5-1=2.35$，只是无法再累加第三步的误差。如果游戏规定执行两步就结束，则后续价值为零，第二步的 TD 误差变为 $2-1=1$。

两种情况下都应停止优势递推，区别在于是否保留下一状态的估值。实现时可以用掩码 $b_t$ 控制是否保留下一状态的价值，用 $c_t$ 控制是否累加下一步的优势：

$$
\begin{aligned}
\delta_t&=r_t+\gamma b_t V(s_{t+1})-V(s_t),\\
\widehat A_t&=\delta_t+\gamma\lambda c_t\widehat A_{t+1}.
\end{aligned}
$$

| 转移所在位置 | 保留下一状态的估值 $b_t$ | 累加下一步的优势 $c_t$ |
|---|---:|---:|
| 片段内部 | 1 | 1 |
| 游戏结束 | 0 | 0 |
| 采样截断，任务尚未终止 | 1 | 0 |

一般地，若采样在时刻 $H$ 截断，即使取 $\lambda=1$，优势估计仍为 $\sum_{j=0}^{H-t-1}\gamma^j r_{t+j}+\gamma^{H-t}V(s_H)-V(s_t)$。若环境自动重置，$V(s_H)$ 必须使用重置前的最终状态，否则就会混入下一回合的预期回报。若任务本身有步数限制，剩余步数也应计入状态。

在 [LLM 对齐篇的 token 级 GAE](/posts/2025-12-05-a-series-on-llm-training-i/#32-序列奖励与-token-优势估计) 中，状态对应问题和已生成的前缀，动作对应下一个 token。那篇文章取 $\gamma=1$，并将回答位置从 $t=1$ 编号至 $t=T$，因此递推式中的终止位置是 $T+1$。本文从 $t=0$ 开始编号，对应的终止位置是 $T$。

<span id="4-一个可以直接验算的例子"></span>

<span id="4-gae-与-double-dqn-的-python-算例"></span>

## 4. 用 Python 验算 GAE 与 Double DQN 的更新目标

下面的代码只依赖 Python 标准库，分别复现第 3.5.10 节的 GAE 算例和第 3.5.4 节的 Double DQN 算例。这里直接使用已经计算好的奖励、状态价值和动作价值，便于检查终止标记和动作选择对结果的影响。

```python
import math


def gae(rewards, values, terminated, gamma=0.9, lam=0.8):
    """One continuous rollout; values includes the final observation's value.

    An external cutoff is not termination. If the last transition merely
    truncates collection, pass terminated[-1] = False and bootstrap values[-1].
    Internal true terminations are rejected. Split at every reset, including
    external truncation/reset; this function cannot infer such boundaries.
    """
    n = len(rewards)
    if n == 0 or len(values) != n + 1 or len(terminated) != n:
        raise ValueError("expected n rewards, n+1 values, n termination flags")
    if not (0 <= gamma <= 1 and 0 <= lam <= 1):
        raise ValueError("gamma and lambda must lie in [0, 1]")
    if not all(type(flag) is bool for flag in terminated):
        raise ValueError("termination flags must be boolean")
    if any(terminated[:-1]):
        raise ValueError("split rollouts at terminal transitions")
    if not all(math.isfinite(x) for x in [*rewards, *values]):
        raise ValueError("rewards and values must be finite")
    advantages = [0.0] * n
    tail = 0.0
    for t in reversed(range(n)):
        bootstrap = 0.0 if terminated[t] else values[t + 1]
        delta = rewards[t] + gamma * bootstrap - values[t]
        continuation = 0.0 if terminated[t] else tail
        tail = delta + gamma * lam * continuation
        advantages[t] = tail
    return advantages


def double_dqn_target(reward, online_next, target_next, terminated, gamma=0.9):
    if not online_next or len(online_next) != len(target_next):
        raise ValueError("Q vectors must be nonempty and have equal lengths")
    if not 0 <= gamma <= 1 or type(terminated) is not bool:
        raise ValueError("invalid gamma or termination flag")
    if not all(math.isfinite(x) for x in [reward, *online_next, *target_next]):
        raise ValueError("reward and Q values must be finite")
    if terminated:
        return float(reward)
    action = max(range(len(online_next)), key=online_next.__getitem__)
    return reward + gamma * target_next[action]


advantages = gae([1, 2, 3], [0.5, 1, 1.5, 0], [False, False, True])
print([round(x, 4) for x in advantages])  # [3.8696, 3.43, 1.5]
print(double_dqn_target(1, [5, 4], [3, 6], False))  # 3.7
```

代码中，`gae` 返回的是各步的优势估计。起点的 $3.8696$ 为正，因此在 PPO 裁剪生效之前，提高这个动作的概率有助于增大目标值。`double_dqn_target` 返回的 $3.7$ 则是动作价值的训练目标。如果在线网络原本的预测值是 5，训练就会将这个预测值向 3.7 调整。两个函数都利用了后继状态的估值，输出在训练中承担的角色却不同。

<span id="reference"></span>

## 参考资料

1. [David Silver — UCL Course on Reinforcement Learning](https://www.davidsilver.uk/teaching/)
2. [Sutton 与 Barto — Reinforcement Learning: An Introduction，教材 PDF](https://web.stanford.edu/class/psych209/Readings/SuttonBartoIPRLBook2ndEd.pdf)
3. [Schulman et al. — Proximal Policy Optimization Algorithms，2017](https://arxiv.org/abs/1707.06347)
4. [Schulman et al. — High-Dimensional Continuous Control Using Generalized Advantage Estimation，ICLR 2016](https://arxiv.org/abs/1506.02438)
5. [van Hasselt, Guez 与 Silver — Deep Reinforcement Learning with Double Q-learning，AAAI 2016](https://arxiv.org/abs/1509.06461)
6. [van Seijen 与 Sutton — True Online TD(λ)，ICML 2014，PMLR 32(1):692–700](https://proceedings.mlr.press/v32/seijen14.html)

<details class="image-credits" data-pagefind-ignore>
<summary>配图来源与许可</summary>

1. [OpenAI Spinning Up：强化学习入门](https://spinningup.openai.com/en/latest/spinningup/rl_intro.html)，[原图](/images/llm-series/sourced/spinningup-agent-environment.png)，[MIT 许可及版权声明](/images/llm-series/sourced/training-image-license-notices.txt)。
2. Nathan Lambert，[RLHF Book：Policy Gradients](https://rlhfbook.com/c/11-policy-gradients)，PPO objective 图，[CC BY-NC-SA 4.0 许可](/images/llm-series/sourced/rlhfbook-license-chapters.txt)。

</details>
