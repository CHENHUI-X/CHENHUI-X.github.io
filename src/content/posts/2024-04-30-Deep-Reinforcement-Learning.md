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

假设在一款游戏中，玩家需要在路口选择行进方向。左转会立即扣除 1 分，但再前进一步就能到达终点，获得 10 分奖励。右转可以立即获得 2 分，却需要绕行更长的距离。如果只比较当前这一步的奖励，玩家会选择右转。一旦考虑后续奖励及其出现的时间，左转就可能是更好的选择。

强化学习要解决的一个基本问题，就是如何根据多次与环境交互的结果，学会选择长期回报更高的动作。以这个路口为例，我们可以直接调整策略，提高预期回报较高的转向动作的概率，也可以分别估计左转和右转的预期回报，依据估值选择方向。第 2 节从前一种思路出发，推导策略梯度和 PPO 的优化目标。第 3 节从后一种思路出发，介绍 Bellman 方程、Q-Learning 和时序差分方法。

在实际训练中，这两类方法经常结合使用。例如，PPO 可以利用价值函数估计从当前路口出发的平均回报，再以此为基准，判断选择左转带来了多少额外收益。第 3.5.10 节将推导这一过程中常用的广义优势估计（GAE），第 4 节给出了对应的 Python 算例。

本文是 [LLM 知识体系导航](/posts/2026-06-03-llm-knowledge-map/) 中的强化学习专题。关于如何将 PPO 和 GAE 用于语言模型训练，根据完整回答的评分调整各个 token 的生成概率，可以参考 [LLM 对齐入门](/posts/2025-12-05-a-series-on-llm-training-i/)。

<span id="1-总览和相关概念"></span>

## 1. 策略、价值与回报

<span id="11-总览"></span>

<span id="11-基于策略基于价值与-actorcritic-方法"></span>

<span id="11-直接学策略还是先学会估值"></span>

### 1.1 基于策略的方法、基于价值的方法与 Actor–Critic

- **基于策略的方法**（Policy-based）直接学习策略 $\pi_\theta(a\mid s)$，即智能体在状态 $s$ 下选择动作 $a$ 的概率分布。例如，当前策略以 75% 的概率选择左转，以 25% 的概率选择右转。训练过程中，智能体有机会尝试两个方向，并根据后续回报调整选择概率。
- **基于价值的方法**（Value-based）通过估计预期回报来指导动作选择。状态价值 $V(s)$ 衡量从当前路口出发、按给定策略行动的预期回报。动作价值 $Q(s,a)$ 进一步指定第一步的动作，因此可以直接比较左转与右转的价值。
- **Actor–Critic 方法**结合了这两种思路。Actor 根据策略选择动作，Critic 估计状态或动作的价值，为 Actor 调整策略提供依据。两者可以使用独立的网络，也可以共享部分参数。

关于这三类方法的关系，可以参考 [David Silver’s RL Course](https://www.davidsilver.uk/teaching/)。

如果地图很小，我们可以用表格记录每个路口的状态价值，或分别记录各个方向的动作价值。当状态数量多到难以逐一列举时，可以用神经网络近似策略或价值函数，这就是深度强化学习中“深度”的含义。下文将先在表格形式下讨论价值更新，再介绍相应的神经网络实现。

<span id="12-状态动作和一段经历"></span>

### 1.2 状态、动作、奖励与轨迹

智能体从环境中获得的信息称为观测（observation）。例如，一帧游戏画面记录了前方车辆的位置，但通常需要比较连续几帧画面，才能判断车辆的速度和行驶方向。为了做出决策，我们需要用状态（state）概括与未来有关的信息。下文假设状态满足马尔可夫性（Markov property），即给定当前状态和动作后，下一状态与奖励的条件分布不再依赖更早的交互历史。

如下图所示，智能体（Agent）根据当前状态选择动作，环境（Environment）根据该动作更新状态，并向智能体返回新的状态和本次动作产生的即时奖励。

![智能体根据当前状态选择动作，环境返回奖励和下一个状态。](/images/llm-series/sourced/spinningup-agent-environment.png)

本文按动作发生的时间为奖励编号。智能体从 $t=0$ 开始，在状态 $s_t$ 下选择动作 $a_t$，随后获得奖励 $r_t$ 并进入状态 $s_{t+1}$。有些教材按收到奖励的时间编号，将同一个奖励记为 $R_{t+1}$。

从游戏开始到结束的完整过程称为一个回合（episode）。按时间顺序记录其中的状态、动作和奖励，就得到一条轨迹（trajectory）：

$$
\tau=(s_0,a_0,r_0,s_1,a_1,r_1,\ldots,s_{T-1},a_{T-1},r_{T-1},s_T).
$$

上式描述了包含 $T$ 次动作的完整轨迹。训练时，智能体按策略采集的一段交互记录称为 rollout，既可以覆盖整个回合，也可以只包含其中一段。如果采样在回合结束前停止，估计回报时还要考虑截断点之后的奖励。

以开头的左转路线为例，智能体在第一步左转，获得奖励 $r_0=-1$，第二步到达终点，获得奖励 $r_1=10$。评价第一步的选择时，需要考虑这两次奖励对总回报的贡献。

<span id="13-先固定目标和符号"></span>

<span id="13-折扣回报与优化目标"></span>

<span id="13-把后续奖励加起来得到折扣回报"></span>

### 1.3 折扣回报与策略的优化目标

假设每个回合最多包含 $T$ 步。用折扣因子 $\gamma$ 对各步的奖励加权求和，得到整条轨迹的折扣回报 $R_\gamma$。策略优化的目标是调整参数 $\theta$，使折扣回报的期望 $J(\theta)$ 尽可能大。

$$
R_\gamma(\tau)=\sum_{t=0}^{T-1}\gamma^t r_t,
\qquad
J(\theta)=\mathbb E_{\tau\sim p_\theta}[R_\gamma(\tau)],
\qquad 0\leq\gamma\leq1.
$$

其中，$p_\theta(\tau)$ 表示参数为 $\theta$ 的策略与环境交互时产生轨迹 $\tau$ 的概率。一局游戏的回报对应一次采样结果，$J$ 衡量的则是该策略在所有可能轨迹上的平均表现。

$\gamma$ 决定较晚收到的奖励占多大权重。有限时域、奖励可积时，可以取 $\gamma=1$，把所有奖励直接相加。对没有固定终点的任务，如果奖励有界且 $\gamma<1$，折扣后的总回报依然有限。

评价第 $t$ 步的动作时，我们只关心从这一步开始的奖励。以第 $t$ 步为折扣起点，可以定义回报 $G_t$：

$$
G_t=\sum_{k=t}^{T-1}\gamma^{k-t}r_k
=r_t+\gamma G_{t+1},\qquad G_T=0.
$$

当 $t=0$ 时，$G_0$ 就是整局回报 $R_\gamma$。在左转的例子中，取 $\gamma=0.9$，可以从终点向前递推，先得到 $G_1=10$，再得到 $G_0=-1+0.9\times10=8$。由于每一步都可以复用下一步的计算结果，程序只需反向遍历一次轨迹，就能计算出所有位置的回报。

当游戏有步数限制时，即使处于同一个路口，剩余十步和只剩一步所能到达的地点也可能不同。因此，有限时域下的策略和价值函数通常带有时间下标，分别记作 $\pi_\theta(a\mid s,t)$、$V_t^\pi(s)$ 和 $Q_t^\pi(s,a)$。下文省略 $t$ 时，默认状态已经包含决策所需的时间信息。

<span id="2-policy-based"></span>

<span id="2-基于策略的方法"></span>

## 2. 基于策略的方法：从策略梯度到 PPO

<span id="21-要做什么"></span>

<span id="21-策略优化的目标"></span>

<span id="21-让好动作更常见坏动作更少见"></span>

### 2.1 如何根据采样回报调整动作概率

假设历史记录中有 100 次左转。仅凭动作出现的次数，我们只能了解原策略的选择倾向。要判断是否有必要提高左转的概率，可以比较这些选择带来的回报与同一状态下的平均回报。只要左转能带来高于平均水平的预期回报，提高左转概率就有助于增大 $J(\theta)$。

难点在于，游戏引擎通常无法提供回报对策略参数的导数。不过，调整策略会改变不同轨迹出现的概率。只要求出这些概率对参数的导数，就可以结合实际观测到的回报估计策略梯度。

<span id="22-理论怎么做"></span>

### 2.2 策略梯度的推导

<span id="221-轨迹概率与梯度"></span>

#### 2.2.1 从轨迹的生成概率推导期望回报的梯度

为了说明这个思路，先考虑一个只有一个状态、执行一次动作就结束的游戏。动作 A 的奖励为 2 分，动作 B 的奖励为 0 分。策略以 $p=\sigma(\theta)$ 的概率选择 A，其中 sigmoid 函数 $\sigma(\theta)=1/(1+\exp(-\theta))$ 将实数参数映射为 0 到 1 之间的概率，且 $\mathrm dp/\mathrm d\theta=p(1-p)$。

已知两个动作的奖励，就可以直接写出期望回报 $J=2p$，求导得到 $\mathrm dJ/\mathrm d\theta=2p(1-p)$。当 $p=0.5$ 时，梯度为 $0.5$，沿梯度方向增大 $\theta$ 会提高选择 A 的概率。

选择 A 时，对数概率的导数为 $\mathrm d\log p/\mathrm d\theta=(1/p)p(1-p)=1-p$；选择 B 时则为 $\mathrm d\log(1-p)/\mathrm d\theta=-p(1-p)/(1-p)=-p$。

如果事先不知道两个动作的奖励，我们可以在每次采样后，将实际回报乘以所选动作的对数概率梯度。在 $p=0.5$ 时，选择 A 得到的估计为 $2(1-p)=1$，选择 B 得到的估计为 $0(-p)=0$。由于两个动作等概率出现，估计值的期望仍为 $0.5$，与直接对期望回报求导的结果相同。

把这个计算推广到多步决策和多维参数时，我们用 $\nabla_\theta$ 表示各个偏导数组成的梯度向量。为了最大化回报，参数沿梯度方向更新。对于默认最小化损失的优化器，可以将目标取负作为损失。

设初始状态服从分布 $p_0$，环境按条件分布 $p(s',r\mid s,a)$ 产生下一状态和奖励。假设这两个分布都不依赖策略参数 $\theta$，根据条件概率的链式法则，整条轨迹的生成概率为

$$
p_\theta(\tau)=p_0(s_0)\prod_{t=0}^{T-1}
\pi_\theta(a_t\mid s_t,t)\,p(s_{t+1},r_t\mid s_t,a_t).
$$

其中，$\prod$ 表示将各步的条件概率相乘。假设初始状态固定，策略在两步中选择相应动作的概率分别为 $0.5$ 和 $0.4$，环境在两步中产生相应结果的条件概率分别为 $0.8$ 和 $1$，则这条轨迹出现的概率为 $0.5\times0.8\times0.4\times1=0.16$。

策略会影响智能体访问哪些状态以及访问的频率。不过，对于一条给定的轨迹，初始状态和环境转移对应的概率项都与 $\theta$ 无关。因此，对轨迹概率取对数并求导后，结果只包含每一步的策略梯度项。

$$
\begin{aligned}
\log p_\theta(\tau)
&=\log p_0(s_0)+\sum_{t=0}^{T-1}
\bigl[\log\pi_\theta(a_t\mid s_t,t)+\log p(s_{t+1},r_t\mid s_t,a_t)\bigr],\\
\nabla_\theta\log p_\theta(\tau)
&=\sum_{t=0}^{T-1}\nabla_\theta\log\pi_\theta(a_t\mid s_t,t).
\end{aligned}
$$

接下来要将轨迹的对数概率梯度与期望回报的梯度联系起来。由 $\nabla\log p=(\nabla p)/p$ 可得 $\nabla p=p\nabla\log p$。假设策略可微且在所考虑的支撑集上概率为正，并且可以交换求导与求和的顺序，将这个恒等式代入 $J(\theta)$ 的导数，就得到

$$
\begin{aligned}
\nabla_\theta J(\theta)
&=\sum_\tau R_\gamma(\tau)\nabla_\theta p_\theta(\tau)\\
&=\mathbb E_{\tau\sim p_\theta}\left[
R_\gamma(\tau)\sum_{t=0}^{T-1}\nabla_\theta\log\pi_\theta(a_t\mid s_t,t)
\right].
\end{aligned}
$$

第一行对所有可能的轨迹求和，第二行将同一个结果写成当前策略下的期望。这样就可以用采样轨迹的平均结果估计梯度，无需枚举所有轨迹，也无需对环境求导。对于连续状态或动作，相应的概率和求和需要换成概率密度和积分。

<span id="222-因果性去掉动作发生之前的奖励"></span>

#### 2.2.2 利用因果关系排除动作发生前的奖励

上式用整条轨迹的回报为每一步的梯度加权，其中也包含动作发生前已经获得的奖励 $r_0,\ldots,r_{t-1}$。由于第 $t$ 步的动作无法影响这些奖励，我们可以把它们从这一步的梯度估计中去掉。证明的关键在于，给定动作发生前的历史，动作对数概率梯度 $\nabla_\theta\log\pi_\theta$（也称为 score）的条件期望为零。

$$
\mathbb E_{a_t\sim\pi_\theta(\cdot\mid s_t,t)}
[\nabla_\theta\log\pi_\theta(a_t\mid s_t,t)]
=\sum_a\nabla_\theta\pi_\theta(a\mid s_t,t)=0.
$$

上式最后一步利用了所有动作的概率之和恒为 1，因此它们的梯度之和为零。给定历史后，过去的奖励已经确定，可以提到条件期望之外。因此，过去的奖励与当前动作的对数概率梯度相乘后，条件期望为零，对所有轨迹取平均仍然为零。保留从第 $t$ 步开始的奖励，并沿用原目标中各项的折扣权重 $\gamma^k$，就得到

$$
\begin{aligned}
\nabla_\theta J(\theta)
&=\mathbb E_{\tau\sim p_\theta}\left[
\sum_{t=0}^{T-1}\nabla_\theta\log\pi_\theta(a_t\mid s_t,t)
\sum_{k=t}^{T-1}\gamma^k r_k\right]\\
&=\mathbb E_{\tau\sim p_\theta}\left[
\sum_{t=0}^{T-1}\gamma^t G_t\nabla_\theta\log\pi_\theta(a_t\mid s_t,t)
\right].
\end{aligned}
$$

这里的 $G_t$ 从第 $t$ 步开始计算折扣，而优化目标 $J$ 从第 0 步开始计算折扣。两者的时间起点相差 $t$ 步，因此还需要在 $G_t$ 外乘以 $\gamma^t$。例如，取 $\gamma=0.9$、$t=2$，若此后两次奖励分别为 $3,4$，则 $G_2=3+0.9\times4=6.6$。换算到回合起点，这部分回报对梯度的权重为 $0.9^2\times6.6=5.346$。

<span id="223-baselineadvantage-与-batch-估计"></span>

<span id="223-减去-baseline判断动作比平均表现好多少"></span>

#### 2.2.3 从基准值到优势函数：衡量动作的相对收益

靠近终点时，多个方向都可能带来较高的回报。直接用回报为梯度加权，很难区分高回报究竟来自有利的位置，还是来自这次动作的选择。为此，我们可以从回报中减去一个反映当前状态的基准值（baseline）$b_t(s_t)$。只要给定状态和时间后，基准值与当前动作无关，按照上一节的推导就有

$$
\mathbb E_{a_t\sim\pi_\theta}
[b_t(s_t)\nabla_\theta\log\pi_\theta(a_t\mid s_t,t)\mid s_t]=0.
$$

因此，减去基准值不会改变梯度估计的期望。合适的基准值还能减小估计的方差。实践中，可以用采样前固定的 Critic 估计基准值。如果直接采用当前批次的平均回报，基准值就包含了当前动作的影响，可能引入偏差。例如，一批数据只有一条单步样本时，样本回报与均值之差始终为 0，策略也就无法从中学习。

使用当前策略独立采集 $N$ 条完整轨迹后，REINFORCE 算法可以按下式估计策略梯度，并以学习率 $\eta$ 更新参数：

$$
\widehat g=\frac1N\sum_{i=1}^{N}\sum_{t=0}^{T-1}
\gamma^t\bigl(G_t^{(i)}-b_t(s_t^{(i)})\bigr)
\nabla_\theta\log\pi_\theta(a_t^{(i)}\mid s_t^{(i)},t),
\qquad
\theta\leftarrow\theta+\eta\widehat g.
$$

在上述条件下，$\widehat g$ 是目标梯度的无偏估计。若某条轨迹提前结束，只需累加到终止时刻，相当于在其后补充奖励为零的吸收状态。这里对每条轨迹内的梯度贡献求和，再按轨迹数 $N$ 取平均。第 2.4 节将比较这种计算方式与按时间步取平均的差异。

一种自然的基准值是当前策略下的状态价值。为了说明它和动作价值的关系，我们将两者以及对应的优势函数定义为

$$
\begin{aligned}
V_t^\pi(s)&=\mathbb E_\pi[G_t\mid S_t=s],\\
Q_t^\pi(s,a)&=\mathbb E_\pi[G_t\mid S_t=s,A_t=a],\\
A_t^\pi(s,a)&=Q_t^\pi(s,a)-V_t^\pi(s).
\end{aligned}
$$

计算 $Q$ 时，当前动作已经指定，后续动作由策略 $\pi$ 决定。计算 $V$ 时，从当前这一步起，所有动作都由策略 $\pi$ 决定。两者的差值称为优势（advantage），衡量指定动作相对于当前策略平均表现的额外收益。给定状态和动作后，一条轨迹上的实际回报 $G_t$ 就是估计 $Q$ 的一个样本。

例如，在另一个路口，策略以 75% 的概率左转、25% 的概率右转，两个动作的价值分别为 4 和 0。状态价值为 $V=0.75\times4+0.25\times0=3$，因此左转的优势为 1，右转的优势为 −3。按策略概率对两者求平均，结果恰好为零，即 $0.75\times1+0.25\times(-3)=0$。

由于给定状态和动作后 $G_t$ 的条件期望就是 $Q_t^\pi$，将基准值取为 $V_t^\pi$，就可以用优势函数改写策略梯度：

$$
\nabla_\theta J(\theta)=\mathbb E_{\tau\sim p_\theta}\left[
\sum_{t=0}^{T-1}\gamma^t A_t^{\pi_\theta}(s_t,a_t)
\nabla_\theta\log\pi_\theta(a_t\mid s_t,t)\right].
$$

实现时，Actor 将 $-\gamma^t\log\pi_\theta(a_t\mid s_t,t)\,\widehat A_t$ 作为第 $t$ 步的损失，反向传播时将优势估计 $\widehat A_t$ 视为常数。Critic 则通过单独的价值损失学习。如果用 Critic 的估值代替尚未观测到的后续回报，估值误差也会影响优势估计。

<span id="224-为什么有些公式看不到外层折扣"></span>

<span id="224-折扣状态分布与外层折扣因子"></span>

<span id="224-为什么有些策略梯度公式没有外层折扣"></span>

#### 2.2.4 折扣状态访问分布与外层折扣因子

有些策略梯度公式中没有显式的 $\gamma^t$。除了 $\gamma=1$ 的情形，另一种常见做法是将折扣因子纳入采样分布。为此，定义归一化常数 $C_T$ 和时间步与状态的联合分布 $d_{\theta,T}$：

$$
C_T=\sum_{t=0}^{T-1}\gamma^t,\qquad
d_{\theta,T}(t,s)=\frac{\gamma^t\Pr_\theta(S_t=s)}{C_T}.
$$

这里 $d_{\theta,T}$ 表示经过折扣加权的状态访问分布。将前面梯度公式中的 $\gamma^t$ 和状态出现的概率合并后，可以将同一个梯度写成

$$
\nabla_\theta J(\theta)=C_T\,
\mathbb E_{(t,s)\sim d_{\theta,T},\ a\sim\pi_\theta(\cdot\mid s,t)}
[A_t^{\pi_\theta}(s,a)\nabla_\theta\log\pi_\theta(a\mid s,t)].
$$

这相当于按 $\gamma^t$ 为各个时间步分配采样概率。当 $0<\gamma<1$ 时，越早的时间步被采到的概率越高。在无限时域且 $\gamma<1$ 时，$1/C_\infty=1-\gamma$。如果从固定长度的轨迹中均匀抽取时间步，则采样分布本身没有体现折扣，$\gamma<1$ 时仍需单独考虑外层折扣因子。

比较不同文献中的公式时，还需要关注优化目标本身。例如，[GAE 原论文第 2 节](https://arxiv.org/abs/1506.02438) 将未折扣的总奖励作为优化目标，用 $\gamma$ 调节梯度估计的偏差与方差。本文则直接在目标函数 $J$ 中对奖励进行折扣。

<span id="23-用旧策略的数据更新"></span>

<span id="23-旧策略样本与重要性采样"></span>

<span id="23-怎样用旧策略采集的数据"></span>

### 2.3 利用重要性采样校正新旧策略的分布差异

前面的推导假设用于采样的行为策略与正在学习的目标策略相同，这类方法称为同策略方法（on-policy）。如果允许两者不同，就需要考虑异策略学习（off-policy）。另一个常见的划分依据是训练期间是否继续与环境交互，即在线学习（online）和离线学习（offline）。例如，智能体一边采集新数据，一边复用旧策略产生的轨迹，就可以同时采用在线学习和异策略学习。

<span id="231-importance-sampling"></span>

#### 2.3.1 重要性采样的期望与方差

设已有样本来自分布 $q$，而我们希望估计函数 $f$ 在目标分布 $p$ 下的期望。重要性采样用概率比 $p(x)/q(x)$ 调整每个样本的权重：

$$
\mathbb E_{x\sim p}[f(x)]
=\mathbb E_{x\sim q}\left[\frac{p(x)}{q(x)}f(x)\right].
$$

例如两种结果的 $f$ 值为 $(1,3)$，目标概率 $p=(0.8,0.2)$，采样概率 $q=(0.5,0.5)$。直接在 $q$ 下平均得到 2；乘比值 $(1.6,0.4)$ 后，平均为 $0.5\times1.6\times1+0.5\times0.4\times3=1.4$，正好等于 $p$ 下的 $0.8\times1+0.2\times3$。比值改变每个样本的贡献，不会改变已经抽到的样本。

这个等式要求相关期望存在，且采样分布覆盖目标分布的支撑集。在离散情形下，只要 $p(x)>0$，就必须有 $q(x)>0$。否则，目标分布中可能出现的结果在采样数据中完全缺失，无法通过重新加权估计其贡献。

重要性采样保持了期望，但会改变方差。若二阶矩存在：

$$
\operatorname{Var}_{q}\left[\frac pq f\right]
=\mathbb E_p\left[\frac pq f^2\right]-\bigl(\mathbb E_p[f]\bigr)^2.
$$

例如，某个结果在目标分布 $p$ 下很常见，在采样分布 $q$ 下却平均每一万次才出现一次。多数小批量样本会漏掉这个结果，而包含它的批次又会因为权重过大受到显著影响。如果概率比缺乏约束，加权估计的方差甚至可能无穷大。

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
\sum_{t=0}^{T-1}\nabla_\theta\log\pi_\theta(a_t\mid s_t,t)\right].
$$

对于路口转向的例子，第 $t$ 步的概率比只能校正**智能体到达该路口后选择不同方向的概率**。智能体到达这个路口的概率取决于此前的动作，转向之后的回报又取决于后续的选择。整条轨迹的概率比同时考虑了这些影响。其他异策略学习方法也可以按决策逐步累乘概率比，或直接校正状态访问分布。

<span id="24-ppo"></span>

<span id="24-ppo-的替代目标与裁剪"></span>

<span id="24-ppo-怎样限制一次更新的幅度"></span>

### 2.4 PPO 的局部替代目标、KL 惩罚与概率比裁剪

直接连乘整条轨迹上的动作概率比，可能导致梯度估计的方差过大。如果新旧策略相近，可以暂时固定旧策略的状态访问分布和各动作的优势，只考察改变动作概率所带来的收益。PPO 据此构造局部替代目标（surrogate），并通过 KL 惩罚或概率比裁剪控制更新幅度，具体推导见 [PPO 原论文](https://arxiv.org/abs/1707.06347)。

记采样时的策略为 $\pi_{\rm old}$，新旧策略在同一状态下选择同一动作的概率比为 $\rho_t(\theta)$，则未加约束的替代目标为

$$
\rho_t(\theta)=\frac{\pi_\theta(a_t\mid s_t,t)}{\pi_{\rm old}(a_t\mid s_t,t)},
\qquad
L_{\rm surr}(\theta)=\mathbb E_{\tau\sim p_{\rm old}}\left[
\sum_{t=0}^{T-1}\gamma^t\rho_t(\theta)A_t^{\pi_{\rm old}}(s_t,a_t)\right].
$$

当 $\theta=\theta_{\rm old}$ 时，$\rho_t=1$，且 $\nabla\rho_t=\nabla\log\pi_\theta$。将它们代入上式，恰好得到第 2.2.3 节中 $J$ 的梯度。随着策略更新，智能体访问各个状态的概率和动作优势也会改变，继续使用旧策略的估计就可能产生偏差。这正是 PPO 需要控制更新幅度的原因。

对于包含 $N$ 条轨迹的批次，设第 $i$ 条轨迹的长度为 $T_i$。沿用前面的折扣与平均方式，将各时间步的加权结果记为

$$
\widehat{\mathbb E}_w[f_t]=\frac1N\sum_{i=1}^{N}\sum_{t=0}^{T_i-1}\gamma^t f_t^{(i)}.
$$

这里先对每条轨迹内的各步求和，再除以轨迹数。[LLM 对齐篇的 PPO 损失](/posts/2025-12-05-a-series-on-llm-training-i/#33-ppo-概率比与裁剪目标)则用有效回答 token 的总数作为分母，并取负号以便最小化损失。假设两条回答分别包含 2 和 6 个 token，且 $\gamma=1$。对同一组裁剪项求和后，按轨迹平均的分母为 2，按 token 平均的分母为 8，因此前者的绝对值是后者的 4 倍。如果先在每条回答内部取均值，再对回答取平均，两条回答的总权重就会相同。

第一种方法是在替代目标中加入 KL 惩罚，得到

$$
L_{\rm KL}(\theta)=\widehat{\mathbb E}_w\left[
\rho_t(\theta)\widehat A_t-\beta\,
D_{\rm KL}\bigl(\pi_{\rm old}(\cdot\mid s_t,t)\Vert\pi_\theta(\cdot\mid s_t,t)\bigr)
\right],\qquad\beta>0.
$$

其中，$\widehat A_t$ 是根据采样轨迹估计的优势。假设策略将某个动作的概率从 $0.2$ 提高到 $0.3$，则 $\rho_t=1.5$，即该动作的概率相对增加了 50%。要衡量整个策略在该状态下的变化，还需要比较其他动作的概率。

KL 对比同一状态下所有动作的概率分布，$\beta$ 越大，偏离旧策略的代价就越高。这里的旧策略每次采样时都会刷新。[LLM 对齐篇](/posts/2025-12-05-a-series-on-llm-training-i/#22-为什么还需要固定参考模型)也用 KL，不过它衡量的是当前策略离固定参考模型有多远。两种惩罚可以各自设定系数。关于 KL 的方向及其与交叉熵的关系，见 [KL 散度](/posts/2024-04-19-kullback-leibler-divergence/)。

第二种方法是 PPO-Clip。裁剪函数 $\operatorname{clip}(x,l,u)$ 将小于 $l$ 的值替换为 $l$，将大于 $u$ 的值替换为 $u$，区间内的值保持不变。PPO-Clip 分别用原始概率比和裁剪后的概率比乘以优势估计，取两者中较小的结果作为该样本对目标的贡献，再最大化加权后的目标。

$$
L_{\rm clip}(\theta)=\widehat{\mathbb E}_w\left[
\min\left(\rho_t(\theta)\widehat A_t,
\operatorname{clip}(\rho_t(\theta),1-\epsilon,1+\epsilon)\widehat A_t\right)
\right],\qquad 0<\epsilon<1.
$$

下图的横轴为新旧策略的动作概率比 $\rho$，纵轴为单个样本对裁剪目标的贡献。取 $\epsilon=0.2$ 时，概率比的裁剪区间为 $[0.8,1.2]$。由于优势有正负之分，上下两图中曲线趋于水平的方向恰好相反。

![PPO 的裁剪目标在优势为正时限制概率比过大带来的收益，在优势为负时限制概率比过小带来的收益。](/images/llm-series/sourced/rlhfbook-ppo-clip.png)

- **正优势（上图）**。当 $\widehat A=2$ 时，提高该动作的概率有助于增大目标值。概率比达到 $\rho=1.2$ 后，裁剪项保持不变。即使概率比继续增至 $1.4$，该样本对目标的贡献仍为 $\min(2.8,2.4)=2.4$。
- **负优势（下图）**。当 $\widehat A=-2$ 时，降低该动作的概率有助于增大目标值。概率比降至 $\rho=0.8$ 后，曲线进入水平区间。若概率比继续降至 $0.6$，该样本的贡献仍为 $\min(-1.2,-1.6)=-1.6$。但若概率比反而升至 $1.4$，目标值会继续下降至 $\min(-2.8,-2.4)=-2.8$。

图中的 “no update” 指曲线水平区间内，该样本对应的策略损失梯度为零。由于其他样本仍在更新同一个网络，实际概率比仍可能超出裁剪区间。训练时可以同时监控 KL 散度，在策略偏移过大时提前结束本轮更新。

实际训练时，PPO 先用旧策略采集一批轨迹，保存各步动作的对数概率并计算优势估计，随后将数据划分为小批量，经过若干轮参数更新后再重新采样。常用的优势估计方法 GAE 依赖 Critic 对状态价值的预测，因此在介绍 GAE 之前，我们先讨论价值函数的学习方法。

<span id="3-value-based"></span>

<span id="3-基于价值的方法"></span>

## 3. 基于价值的方法：从 Bellman 方程到时序差分学习

<span id="31-价值函数解决什么问题"></span>

### 3.1 状态价值、动作价值与最优价值

第 2 节介绍的状态价值 $V$、动作价值 $Q$ 和优势 $A$ 都是标量，单位与回报相同。我们用 $V$ 作为评价动作的基准。如果能够同时估计各个动作的价值 $Q$，我们还可以直接比较它们，据此选择动作。例如，当一个状态有 $m$ 个离散动作可选时，神经网络可以一次输出一个长度为 $m$ 的向量，每个分量都是对应动作的预期回报。

马尔可夫决策过程（Markov Decision Process，MDP）用状态、动作、状态转移、奖励和折扣因子来描述这类问题。沿用第 1.2 节的马尔可夫假设，并假设环境的转移和奖励规律不随时间改变。对于给定的平稳策略 $\pi$，状态价值和动作价值满足

$$
V^\pi(s)=\sum_a\pi(a\mid s)Q^\pi(s,a),
\qquad
Q^\pi(s,a)=\mathbb E[r_t+\gamma V^\pi(S_{t+1})\mid S_t=s,A_t=a].
$$

第一个等式按策略选择各个动作的概率，对动作价值求加权平均。第二个等式则固定当前动作，对环境可能返回的奖励和下一状态的折扣价值之和求期望。进一步在所有策略中寻找能够取得最高预期回报的策略，就得到最优状态价值和最优动作价值：

$$
V^*(s)=\max_\pi V^\pi(s),\qquad Q^*(s,a)=\max_\pi Q^\pi(s,a).
$$

下文讨论表格型算法的最优性和收敛性时，假设状态和动作的数量有限、奖励有界，且 $\gamma<1$。对于有限时域任务，可以从终止条件 $V_T=0$ 开始向前递推。对于 $\gamma=1$ 的持续任务，则需要另行分析回报是否收敛。

<span id="32-bellman-equation"></span>

### 3.2 Bellman 方程

<span id="321-固定策略对动作取平均"></span>

#### 3.2.1 Bellman 期望方程：按给定策略计算价值

将 $G_t=r_t+\gamma G_{t+1}$ 代入价值函数的定义，再分别展开策略和环境对应的条件期望，就得到 Bellman 期望方程：

$$
\begin{aligned}
V^\pi(s)
&=\mathbb E_\pi[r_t+\gamma G_{t+1}\mid S_t=s]\\
&=\sum_a\pi(a\mid s)\sum_{s',r}p(s',r\mid s,a)
\bigl[r+\gamma V^\pi(s')\bigr],\\
Q^\pi(s,a)
&=\sum_{s',r}p(s',r\mid s,a)
\left[r+\gamma\sum_{a'}\pi(a'\mid s')Q^\pi(s',a')\right].
\end{aligned}
$$

两个式子中的求和顺序有所不同。计算 $V^\pi$ 时，外层求和遍历当前策略可能选择的动作，内层求和遍历执行相应动作后可能得到的奖励和下一状态。计算 $Q^\pi$ 时，当前动作已经给定，因此外层求和遍历环境的反馈，内层求和才涉及策略在下一状态选择的动作。

例如，某个状态只有一个可选动作。执行后，智能体有 50% 的概率获得 2 分并结束游戏，另有 50% 的概率获得 0 分并进入价值为 4 的状态。由于终止状态的后续价值为 0，取 $\gamma=0.9$ 时，当前状态的价值为 $0.5\times2+0.5\times(0+0.9\times4)=2.8$。

<span id="322-最优策略对动作取最大价值"></span>

#### 3.2.2 Bellman 最优方程：选择预期回报最高的动作

如果目标是求最优价值，就应当在每个决策点选择动作价值最高的动作。将上式中按策略概率计算的加权平均替换为对动作价值取最大值，同时保留对环境随机性的期望，就得到

$$
\begin{aligned}
V^*(s)&=\max_a\sum_{s',r}p(s',r\mid s,a)
\bigl[r+\gamma V^*(s')\bigr],\\
Q^*(s,a)&=\sum_{s',r}p(s',r\mid s,a)
\left[r+\gamma\max_{a'}Q^*(s',a')\right].
\end{aligned}
$$

这里要区分 $\arg\max$ 和 $\max$。假设在下一状态中，左转和右转的动作价值分别为 4 分和 2 分，$\arg\max$ 返回价值最高的动作“左转”，$\max$ 返回该动作的价值 4 分。计算当前动作价值时，这个下一状态对期望的贡献取决于它出现的概率、相应的即时奖励和折扣后的 4 分。

对于有限时域任务，最优状态价值满足 $V_t^*(s)=\max_a\mathbb E[r_t+\gamma V_{t+1}^*(S_{t+1})\mid s,a]$，终止条件为 $V_T^*=0$。

<span id="33-dynamic-programming-based"></span>

<span id="33-动态规划方法"></span>

### 3.3 利用环境模型求解 Bellman 方程

当环境的转移概率和奖励分布已知时，我们可以像前面的例子一样，枚举执行动作后可能出现的结果，并按概率求期望。动态规划（DP）利用这种计算反复更新各个状态的价值，进而寻找最优策略。

<span id="331-policy-evaluation"></span>

<span id="331-策略评估"></span>

<span id="331-策略评估计算当前策略能拿到多少回报"></span>

#### 3.3.1 策略评估：迭代计算给定策略的状态价值

在策略评估阶段，我们固定策略 $\pi$，用第 $k$ 轮对后继状态的估值计算第 $k+1$ 轮的状态价值：

$$
V_{k+1}(s)=\sum_a\pi(a\mid s)\sum_{s',r}p(s',r\mid s,a)
\bigl[r+\gamma V_k(s')\bigr].
$$

在前述折扣条件下，这个更新算子是压缩映射。直观地说，两组估值之间的最大绝对差经过一次更新后，至多为原来的 $\gamma$ 倍。因此，反复迭代就会收敛到唯一的状态价值函数 $V^\pi$。

<span id="332-policy-improvement"></span>

<span id="332-策略改进"></span>

<span id="332-策略改进改选估值更高的动作"></span>

#### 3.3.2 策略改进：根据动作价值构造贪心策略

得到 $V^\pi$ 后，可以结合环境模型计算每个动作的 $Q^\pi$。让新策略 $\pi'$ 在每个状态选择一个价值最高的动作，就得到相对于 $Q^\pi$ 的贪心策略：

$$
\pi'(s)\in\arg\max_a Q^\pi(s,a).
$$

根据策略改进定理，$V^{\pi'}(s)\geq V^\pi(s)$。这里使用的是精确的 $Q^\pi$。如果改用 Critic 的近似估值，预测误差可能改变动作的排序，导致新策略的实际回报下降。

<span id="333-policy-iteration"></span>

<span id="333-策略迭代"></span>

<span id="333-策略迭代反复评估和改进"></span>

#### 3.3.3 策略迭代：交替评估和改进策略

新策略改变了后续动作的选择，也可能改变此前各个状态的价值。因此，每次改进策略后，我们都要重新评估新策略，再根据新的动作价值继续改进。如果当前策略已经在每个状态选择了自身 $Q^\pi$ 最大的动作，就满足了 Bellman 最优性条件。多个动作价值相同时，固定选择规则可以避免策略在等价动作之间反复切换。

还可以在策略评估完全收敛之前开始下一次改进。更一般地，策略评估与策略改进相互促进的过程称为广义策略迭代（Generalized Policy Iteration），详见 [Sutton 与 Barto 教材](https://web.stanford.edu/class/psych209/Readings/SuttonBartoIPRLBook2ndEd.pdf)。

<span id="334-value-iteration"></span>

<span id="334-价值迭代"></span>

<span id="334-价值迭代每次更新都取最大价值"></span>

#### 3.3.4 价值迭代：直接迭代求解最优价值

价值迭代（Value Iteration）将价值更新与贪心选择合并在同一步中。每轮迭代根据当前估值计算各个动作的预期回报，并将最大值作为该状态的新估值：

$$
V_{k+1}(s)=\max_a\sum_{s',r}p(s',r\mid s,a)
\bigl[r+\gamma V_k(s')\bigr].
$$

在前述折扣条件下，价值迭代收敛到 $V^*$。此时，在每个状态选择使上式右侧达到最大值的动作，就能得到最优策略。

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

根据状态价值的定义，只要知道智能体每次访问某个状态后实际获得的回报，就可以用这些回报的平均值估计该状态的价值。蒙特卡洛方法（Monte Carlo，MC）在每个回合结束后，利用完整轨迹计算各个时间步的折扣回报 $G_t$。同一条轨迹可以为其中访问过的多个状态提供样本。

设状态 $s$ 对应的第 $n$ 个回报样本为 $G^{(n)}$，则可以根据前 $n-1$ 个样本的均值递推计算新的均值：

$$
V_n(s)=V_{n-1}(s)+\frac1n\bigl(G^{(n)}-V_{n-1}(s)\bigr).
$$

若用固定步长 $\alpha$ 代替 $1/n$，就得到一个对近期样本赋予较高权重的指数加权估计。

同一个回合可能多次经过同一个路口。首次访问 MC（first-visit MC）只使用本回合第一次到达该状态后的回报，每次访问 MC（every-visit MC）则将每次到达该状态后的回报都作为样本。

相关推导参见 [Sutton 与 Barto 教材](https://web.stanford.edu/class/psych209/Readings/SuttonBartoIPRLBook2ndEd.pdf)、[Monte Carlo Methods 课程](https://www.youtube.com/watch?v=P0ZvxeQqv0A)。

<span id="342-动作价值与探索"></span>

#### 3.4.2 动作价值估计与 ε-贪心探索

同理，利用每次在状态 $s_t$ 下执行动作 $a_t$ 后获得的回报 $G_t$，可以估计 $Q(s_t,a_t)$。如果智能体始终选择当前估值最高的动作，其他动作就可能因为缺少样本而长期被低估。

一种常见的探索策略是 $\epsilon$-greedy。智能体以概率 $1-\epsilon$ 选择当前估值最高的动作，以概率 $\epsilon$ 在全部动作中均匀采样。由于随机探索也可能选中贪心动作，当 $m$ 个动作中只有一个估值最高时，该动作被选中的总概率为 $1-\epsilon+\epsilon/m$，其余动作各为 $\epsilon/m$。这里的 $\epsilon$ 控制探索概率，在 PPO 中则表示裁剪宽度。

相关推导参见 [Sutton 与 Barto 教材](https://web.stanford.edu/class/psych209/Readings/SuttonBartoIPRLBook2ndEd.pdf)。

<span id="35-temporal-difference-based"></span>

<span id="35-时序差分方法"></span>

### 3.5 时序差分学习与多步回报

<span id="351-从完整回报改成一步目标"></span>

#### 3.5.1 从完整回报到一步时序差分目标

蒙特卡洛方法需要等到回合结束才能计算完整回报。时序差分方法（Temporal Difference，TD）则利用已有的状态价值估计来预测后续回报，因此每观察到一次状态转移就可以更新估值。这种利用已有估计构造更新目标的做法称为自举（bootstrap）。

具体来说，MC 使用实际回报 $G_t$ 作为目标，TD(0) 则用下一状态的估值代替 $G_{t+1}$，得到一步目标 $r_t+\gamma V(s_{t+1})$。

<span id="352-td-prediction"></span>

<span id="352-td-状态价值预测"></span>

#### 3.5.2 利用 TD 误差更新状态价值

对于固定策略，Bellman 方程描述的是条件期望：

$$
V^\pi(s)=\mathbb E_\pi[r_t+\gamma V^\pi(S_{t+1})\mid S_t=s].
$$

每次与环境交互后，我们都能观察到奖励 $r_t$ 和下一状态 $s_{t+1}$。将二者代入一步目标，再减去当前状态的估值，就得到 TD 误差 $\delta_t$。其中，$d_t$ 是终止标记，回合结束时取 1，否则取 0。

$$
\delta_t=r_t+\gamma(1-d_t)V(s_{t+1})-V(s_t),
\qquad
V(s_t)\leftarrow V(s_t)+\alpha\delta_t.
$$

假设当前状态的估值 $V(s_t)=2$，智能体获得奖励 1，随后进入估值为 4 的非终止状态。取 $\gamma=0.9$，则 TD 目标为 $1+0.9\times4=4.6$，对应的 TD 误差为 $4.6-2=2.6$。当步长 $\alpha=0.1$ 时，本次更新将当前估值向目标调整差值的 10%，得到 $2+0.1\times2.6=2.26$。

相比 MC，一步 TD 减少了后续随机事件对本次更新的影响，通常能降低估计的方差。代价是当前目标依赖下一状态的估值，如果该估值存在偏差，偏差也会传递到当前目标中。

当价值函数由神经网络 $V_\phi$ 表示时，可以最小化损失 $\tfrac12(V_\phi(s_t)-y_t)^2$，其中 $y_t=r_t+\gamma(1-d_t)V_{\bar\phi}(s_{t+1})$。训练时将 $y_t$ 视为常数，反向传播只对预测值求导，这种更新方式称为半梯度 TD（semi-gradient TD）。计算目标时，$\bar\phi$ 可以使用网络参数的一份固定快照。

相关推导参见 [DRL Lecture 3: Q-learning](https://youtu.be/o_g9JUMw1Oc?t=924)。

<span id="353-sarsa-on-policy-td-control"></span>

#### 3.5.3 SARSA：同策略 TD 控制

SARSA 用当前行为策略实际选出的下一动作 $a_{t+1}$ 构造目标：

$$
Q(s_t,a_t)\leftarrow Q(s_t,a_t)+\alpha
\bigl[r_t+\gamma(1-d_t)Q(s_{t+1},a_{t+1})-Q(s_t,a_t)\bigr].
$$

SARSA 的名称取自一次更新所需的五个量，即当前状态、当前动作、奖励、下一状态和下一动作（State、Action、Reward、State、Action）。由于目标中的下一动作也由采样策略选出，例如按照同一个 $\epsilon$-greedy 策略采样，SARSA 属于同策略方法。当回合终止时，无需再选择 $a_{t+1}$，更新目标就是 $r_t$。

相关推导参见 [Sutton 与 Barto 教材](https://web.stanford.edu/class/psych209/Readings/SuttonBartoIPRLBook2ndEd.pdf)。

<span id="354-q-learningdqn-与-double-dqn"></span>

#### 3.5.4 从 Q-Learning 到 DQN 与 Double DQN

在 Q-Learning 中，智能体可以使用带探索的策略与环境交互，但计算更新目标时，使用的是下一状态下所有动作估值的最大值：

$$
Q(s_t,a_t)\leftarrow Q(s_t,a_t)+\alpha
\left[r_t+\gamma(1-d_t)\max_{a'}Q(s_{t+1},a')-Q(s_t,a_t)\right].
$$

例如，智能体到达下一个路口后，可能为了探索而选择右转。只要左转的估值更高，Q-Learning 仍会用左转的价值计算前一步的更新目标。这种采样策略与目标策略可以不同的学习方式属于异策略学习。对于表格型 Q-Learning，当各状态动作对都得到充分访问、步长适当递减等条件成立时，估值收敛到 $Q^*$。使用神经网络近似动作价值时，收敛性需要另行分析。

相关推导参见 [DRL Lecture 3: Q-learning](https://youtu.be/o_g9JUMw1Oc?t=924)。

DQN 用在线网络 $Q_\theta$ 预测动作价值，用更新较慢的目标网络 $Q_{\bar\theta}$ 计算训练目标。智能体将每次交互的当前状态、动作、奖励、下一状态和终止标记存入经验回放池（replay buffer），训练时再从中抽取一批样本，按下式更新在线网络：

$$
y_t^{\rm DQN}=r_t+\gamma(1-d_t)\max_{a'}Q_{\bar\theta}(s_{t+1},a'),
\qquad
\mathcal L_Q(\theta)=\frac1B\sum_{i=1}^{B}
\frac12\bigl(Q_\theta(s_i,a_i)-\operatorname{stopgrad}(y_i)\bigr)^2.
$$

上式中，$B$ 是每批抽取的转移样本数。除了均方误差，也可以采用 Huber 损失。智能体在采样时通常使用 $\epsilon$-greedy 策略探索，训练时每隔若干步将在线网络的参数复制给目标网络，即 $\bar\theta\leftarrow\theta$。

当动作价值估计存在误差时，取最大值容易选中被高估的动作。如果又用同一组估值计算该动作的价值，训练目标就容易偏高。[Double DQN](https://arxiv.org/abs/1509.06461) 将这两个步骤分开，**由在线网络选择动作，再由目标网络估计所选动作的价值**。

$$
a_t^{\rm sel}\in\arg\max_{a'}Q_\theta(s_{t+1},a'),
\qquad
y_t^{\rm DDQN}=r_t+\gamma(1-d_t)
Q_{\bar\theta}(s_{t+1},a_t^{\rm sel}).
$$

假设下一状态下，在线网络对两个动作的估值为 $(5,4)$，目标网络的估值为 $(3,6)$。当前奖励 $r=1$，折扣因子 $\gamma=0.9$，且回合尚未结束。

- DQN 直接选取目标网络输出的最大值 6，因此训练目标为 $1+0.9\times6=6.4$。
- Double DQN 根据在线网络的估值选择第一个动作，再从目标网络中取出该动作的估值 3，因此训练目标为 $1+0.9\times3=3.7$。

如果当前动作使回合终止，两种方法的目标都等于即时奖励 $1$。对于非终止状态，Double DQN 能在多大程度上缓解高估，还取决于两个网络的估计误差之间的相关性。

<span id="355-sarsa-与-q-learning-的取舍"></span>

<span id="355-为什么-sarsa-可能选一条更远离悬崖的路"></span>

#### 3.5.5 悬崖行走任务中 SARSA 与 Q-Learning 的路径选择

在悬崖行走（cliff-walking）任务中，沿悬崖边缘行走的路线较短，但一次随机探索就可能使智能体跌落悬崖。如果训练期间始终保留随机探索，SARSA 在计算目标时会考虑这种风险，因而往往学到离悬崖较远的路线。Q-Learning 按后续采取贪心动作时的回报估计价值，因此可能更偏向沿悬崖边缘的短路线。

这也解释了为什么评估时是否保留探索会影响比较结果。保留随机探索时，绕行可以降低跌落的风险。关闭探索、仅执行贪心动作时，沿悬崖边缘行走则可能更快到达终点。详见 [Sutton 与 Barto 教材](https://web.stanford.edu/class/psych209/Readings/SuttonBartoIPRLBook2ndEd.pdf)。

<span id="356-dpmc-与-td"></span>

<span id="356-dpmc-和-td-分别用什么来更新估值"></span>

#### 3.5.6 DP、MC 与 TD 的更新目标对比

| 方法 | 状态转移与奖励的来源 | 后续回报的计算方式 |
|---|---|---|
| DP | 根据环境模型对可能的结果求期望 | 使用后继状态的价值估计 |
| MC | 采集完整回合 | 累加实际观测到的折扣奖励 |
| TD(0) | 采样一次状态转移 | 使用后继状态的价值估计 |

<span id="357-forward-view-of-td-λ"></span>

<span id="357-tdλ-的前向视角"></span>

<span id="357-tdλ-前向视角混合不同步数的回报"></span>

#### 3.5.7 TD(λ) 的前向视角：对不同步数的回报加权

对比上表，TD(0) 只使用一步实际奖励，MC 则使用直到回合结束的全部奖励。我们也可以在两者之间折中，先采集 $n$ 步奖励，再根据此时所处的状态估计剩余回报。下文假设智能体按固定策略采样，并利用这些样本估计同一策略的状态价值。

设回合在时刻 $T$ 终止，从当前时刻 $t$ 到终点还剩 $h=T-t$ 步。固定用于计算目标的价值函数 $V$，并令 $V(s_T)=0$，则 $n$ 步回报为

$$
G_t^{(n)}=\sum_{j=0}^{n-1}\gamma^j r_{t+j}
+\gamma^n V(s_{t+n}),\qquad 1\leq n\leq h.
$$

分别展开前 1、2、3 步的回报，可以更清楚地看到实际奖励和估计值各自所占的部分：

$$
\begin{aligned}
G_t^{(1)}&=r_t+\gamma V(s_{t+1}),\\
G_t^{(2)}&=r_t+\gamma r_{t+1}+\gamma^2V(s_{t+2}),\\
G_t^{(3)}&=r_t+\gamma r_{t+1}+\gamma^2r_{t+2}+\gamma^3V(s_{t+3}).
\end{aligned}
$$

随着 $n$ 增大，实际观测到的奖励逐项替代原先由价值函数估计的部分。TD(λ) 用参数 $\lambda$ 对这些不同步数的回报加权，得到有限回合下的 λ 回报（λ-return）：

$$
G_t^\lambda=(1-\lambda)\sum_{n=1}^{h-1}\lambda^{n-1}G_t^{(n)}
+\lambda^{h-1}G_t^{(h)},\qquad 0\leq\lambda\leq1.
$$

由于回合在第 $h$ 步结束，完整回报对应的最后一项保留了所有尚未分配的权重。各项权重之和为 $(1-\lambda)\sum_{n=1}^{h-1}\lambda^{n-1}+\lambda^{h-1}=1$。当回合只剩一步时，前面的求和为空，唯一的目标就是 $G_t^{(1)}$。

- $\lambda=0$：只保留一步 TD 目标。
- $\lambda=1$：完整回报的权重为 1，更新目标与 MC 相同。
- $0<\lambda<1$：更新目标是不同步数回报的加权平均。

例如，假设回合还剩 3 步，取 $\lambda=0.8$，一步、两步、三步回报的权重依次为 $0.2$、$0.16$、$0.64$。其中，三步回报已经包含直到终点的所有奖励，因此其权重直接取剩余的 $0.8^2=0.64$。

对持续任务，当 $\lambda<1$ 且级数收敛时，可以写成 $(1-\lambda)\sum_{n=1}^{\infty}\lambda^{n-1}G_t^{(n)}$。相关推导见 [Sutton 与 Barto 教材](https://web.stanford.edu/class/psych209/Readings/SuttonBartoIPRLBook2ndEd.pdf)。

<span id="358-backward-view-of-td-λ"></span>

<span id="358-tdλ-的后向视角"></span>

<span id="358-tdλ-后向视角用新误差更新之前的状态"></span>

#### 3.5.8 TD(λ) 的后向视角：利用资格迹更新先前访问过的状态

从前向视角（forward view）出发，计算某个状态的 λ 回报要用到此后多个时间步的奖励。换一个角度，每次观察到新的 TD 误差时，我们也可以立即用它修正此前访问过的状态的估值。这就是后向视角（backward view）。其中，资格迹（eligibility trace）记录本次误差对各个状态更新的影响权重。

以表格型累积资格迹（accumulating trace）为例，初始化 $e_{-1}(s)=0$。每个时间步先更新各状态的资格迹，再利用当前的 TD 误差更新价值函数：

$$
\begin{aligned}
e_t(s)&=\gamma\lambda e_{t-1}(s)+\mathbb 1\{s_t=s\},\\
\delta_t&=r_t+\gamma(1-d_t)V(s_{t+1})-V(s_t),\\
V(s)&\leftarrow V(s)+\alpha\delta_t e_t(s)\quad\text{对每个状态 }s.
\end{aligned}
$$

在每个时间步，所有状态原有的资格迹都乘以 $\gamma\lambda$，当前访问状态的资格迹再增加 1。同一状态在一个回合中多次出现时，各次访问的影响会累积。回合结束并完成最后一次价值更新后，将所有资格迹清零。

例如 $\gamma\lambda=0.72$，先访问 A 再访问 B。第一步 $e(A)=1$，第二步 $e(A)=0.72,e(B)=1$。若第二步 $\delta=2$、$\alpha=0.1$，B 的估值增加 $0.1\times2=0.2$，前一步经过的 A 也会增加 $0.2\times0.72=0.144$。式中的 $\mathbb{1}\{s_t=s\}$ 是指示函数，条件成立取 1，否则取 0。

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
\bigl[r_{t+j}+\gamma V(s_{t+j+1})-V(s_{t+j})\bigr]\\
&=G_t^{(n)}-V(s_t).
\end{aligned}
$$

以两步回报为例，$\delta_t$ 中包含 $+\gamma V(s_{t+1})$，而 $\gamma\delta_{t+1}$ 中包含 $-\gamma V(s_{t+1})$。两项抵消后，结果为 $r_t+\gamma r_{t+1}+\gamma^2 V(s_{t+2})-V(s_t)$。

将这一结果代入有限回合的 λ 回报。第 $t+j$ 步的误差 $\delta_{t+j}$ 只出现在长度至少为 $j+1$ 的回报中，这些回报的权重之和为 $\lambda^j$。再乘以误差原有的折扣因子 $\gamma^j$，就得到

$$
G_t^\lambda-V(s_t)=\sum_{j=0}^{T-t-1}(\gamma\lambda)^j\delta_{t+j}.
$$

而 accumulating trace 展开为 $e_k(s)=\sum_{t=0}^{k}(\gamma\lambda)^{k-t}\mathbb1\{s_t=s\}$。若整局计算期间固定 $V$、固定步长 $\alpha$，最后统一应用累积更新，则交换有限求和次序得到：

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

第 2 节介绍 PPO 时，我们还没有说明如何从一条采样轨迹中估计动作优势。前面的推导已经给出了计算所需的两个量，即不同步数的回报和当前状态的价值估计。

假设智能体按策略 $\pi$ 采样，且 Critic 给出的估值恰好满足 $V=V^\pi$。给定当前状态和动作后，TD 误差的条件期望为

$$
\mathbb E[\delta_t\mid s_t,a_t]
=Q^\pi(s_t,a_t)-V^\pi(s_t)=A^\pi(s_t,a_t).
$$

这说明单步 TD 误差可以用来估计动作优势。实际训练中，Critic 的估值通常存在误差。为了降低估计对下一状态价值的依赖，可以利用第 3.5.9 节的结果，构造多步优势估计 $G_t^{(n)}-V(s_t)$。将这些估计按 λ 回报的权重组合起来，就得到广义优势估计（[Generalized Advantage Estimation](https://arxiv.org/abs/1506.02438)，GAE）。

$$
\widehat A_t^{\rm GAE}=\sum_{j=0}^{T-t-1}(\gamma\lambda)^j\delta_{t+j}
=G_t^\lambda-V(s_t).
$$

上式假设采样轨迹覆盖完整回合，终止状态的价值为零，且所有时间步的估值均由同一份 Critic 参数计算。

在 [LLM 对齐篇的 token 级 GAE](/posts/2025-12-05-a-series-on-llm-training-i/#32-序列奖励与-token-优势估计) 中，状态对应问题和已经生成的回答前缀，动作对应下一个 token。该文将回答中的 token 从 $t=1$ 编号至 $t=T$，本文则从 $t=0$ 编号至 $T-1$，两者的终止状态分别位于 $T+1$ 和 $T$。此外，对齐篇取 $\gamma=1$，因此递推式中省略了折扣因子。

- $\lambda=0$：$\widehat A_t=\delta_t$，只用一步信息。
- $\lambda=1$：完整回合的优势估计为 $\widehat A_t=G_t-V(s_t)$。如果 $V$ 估计偏高，优势就会偏低。不过，只要按照第 2.2.3 节的做法，使用与当前动作无关的基准值并停止对其求导，策略梯度估计仍然无偏。
- $0<\lambda<1$：增大 $\lambda$ 会使权重向较长的回报转移，降低对近期估值的依赖，同时也让后续奖励的波动对当前估计产生更大的影响。

计算相邻两个时间步的优势时，可以复用后续误差的加权和。因此，实际实现只需从轨迹末尾向前递推一次：

$$
\widehat A_t=\delta_t+\gamma\lambda\widehat A_{t+1},\qquad\widehat A_T=0.
$$

如果环境仍在运行，只是采样过程在时刻 $H$ 截断，就需要用 $V(s_H)$ 估计未观测到的后续回报。此时即使取 $\lambda=1$，优势估计仍包含尾部的价值项，具体为 $\sum_{j=0}^{H-t-1}\gamma^j r_{t+j}+\gamma^{H-t}V(s_H)-V(s_t)$。如果任务本身规定每个回合最多执行 $H$ 步，则步数耗尽就是终止条件，后续价值为零，状态中也应包含剩余步数。

这两种情形的区别在于，采样截断时仍需保留下一状态的估值，但两种情形都必须在当前位置停止优势递推。因此可以分别用掩码 $b_t$ 控制是否保留下一状态的价值，用 $c_t$ 控制是否累加下一步的优势：

$$
\delta_t=r_t+\gamma b_t V(s_{t+1})-V(s_t),\qquad
\widehat A_t=\delta_t+\gamma\lambda c_t\widehat A_{t+1}.
$$

| 转移所在位置 | 保留下一状态的估值 $b_t$ | 累加下一步的优势 $c_t$ |
|---|---:|---:|
| 片段内部 | 1 | 1 |
| 游戏结束 | 0 | 0 |
| 采样截断，任务尚未终止 | 1 | 0 |

如果环境在采样截断时自动重置，应使用重置前的最终状态计算 $V(s_H)$。若误用重置后的初始状态，当前轨迹的优势估计就会混入下一回合的预期回报。

例如，假设三个时间步的奖励为 $(1,2,3)$，Critic 对各状态的估值为 $(0.5,1,1.5,0)$，回合在第三步结束。取 $\gamma=0.9$、$\lambda=0.8$，可以算出 TD 误差为 $(1.4,2.35,1.5)$。由于 $\gamma\lambda=0.72$，从最后一步向前递推，依次得到 $\widehat A_2=1.5$、$\widehat A_1=2.35+0.72\times1.5=3.43$ 和 $\widehat A_0=1.4+0.72\times3.43=3.8696$。改用 $\lambda=1$ 时，结果变为 $(4.73,3.7,1.5)$，与各步的折扣 MC 回报减去基准值的结果一致。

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

这两个函数都用到了下一状态的估值，但输出在训练中的用途不同。第一个函数得到的 $3.8696$ 衡量第一个动作相对当前策略的优势，PPO 根据它调整该动作的概率。第二个函数得到的 $3.7$ 是当前动作价值的训练目标，Double DQN 用它修正在线网络的预测。实现这两类算法时，可以从损失函数反推每个量的用途，再检查采样策略、估值来源和轨迹边界是否与推导一致。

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
