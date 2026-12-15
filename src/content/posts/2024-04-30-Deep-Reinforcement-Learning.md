---
title: 深度强化学习：策略梯度、PPO 与价值学习
published: 2024-04-30
description: 介绍强化学习中的策略梯度和价值学习，逐步推导 PPO、Bellman 方程、Q-Learning、TD(λ) 与 GAE，并用数值例子说明各方法的更新过程。
category: Deep Learning
tags:
- reinforcement learning
- deep learning
draft: false
---

<span id="0-前言"></span>

<span id="0-强化学习的两类基本方法"></span>

## 0. 怎样学会选择回报更高的动作

假设你在游戏里走到一个路口。往左拐，先扣 1 分，再走一步就能到终点，拿到 10 分。往右拐，眼前能拿 2 分，接下来却要绕一大圈。下次走到这里，该往哪边拐？

强化学习要从一局局游戏里学会做这样的选择。可以直接调整左转和右转的概率，让回报高的动作更常出现，也可以先估算两条路各能拿多少分，再选更划算的那条。第 2 节沿着第一条思路推导策略梯度和 PPO，第 3 节沿着第二条思路讲 Bellman 方程、Q-Learning 和 TD。

两条思路在 GAE 这里碰到了一起。它把估值用到策略更新里，帮我们判断这次左转比平常好多少。想先动手算一遍，可以看第 3.5.10 节的例子和第 4 节的 Python 代码。

这篇是 [LLM 知识体系导航](/posts/2026-06-03-llm-knowledge-map/) 里的强化学习专题。[LLM 对齐入门](/posts/2025-12-05-a-series-on-llm-training-i/) 把同样的思路用在语言模型上，看看 PPO 和 GAE 怎样根据整条回答的评分，调整每个 token 的生成概率。

<span id="1-总览和相关概念"></span>

## 1. 策略、价值与回报

<span id="11-总览"></span>

<span id="11-基于策略基于价值与-actorcritic-方法"></span>

### 1.1 直接学策略，还是先学会估值

- **Policy Based** 直接学策略 $\pi_\theta(a\mid s)$。比如到了路口，负责选动作的 Actor 给左转 75% 的概率，给右转 25%，训练时两条路都有机会试。
- **Value Based** 先学价值。$V(s)$ 估计从路口出发能拿多少分，$Q(s,a)$ 还指定了第一步往哪边走。比较左右两边的 $Q$ 就可以选方向。
- **Actor–Critic** 把两者结合起来。Actor 选方向，Critic 估算从路口出发通常能拿多少分。把实际回报和这个估计一比，Actor 就有了调整概率的依据。两个角色可以各用一个网络，也可以共享部分参数。

相关推导参见：[David Silver’s RL Course](https://www.davidsilver.uk/teaching/)。

“深度”指用神经网络来表示策略或价值函数。如果地图很小，直接用一张表记录每个路口的估值就够了。换成神经网络，学习目标和 Bellman 方程依然适用。

<span id="12-状态动作和一段经历"></span>

### 1.2 状态、动作、奖励与轨迹

游戏画面是你观察到的信息（observation）。如果前面有一辆车，光看一帧很难判断它在靠近还是远离。多看几帧，就能估计速度。我们把做决策和预测下一步所需的信息合在一起，称为状态（state）。下文假设，给定当前状态和动作，下一状态与奖励的分布就确定了，再往前翻历史也不会得到更多信息。这就是 Markov 性。

在下面的循环里，智能体（Agent）按策略选动作，环境（Environment）执行动作，再把新的状态和这一步的奖励反馈给智能体。

![OpenAI Spinning Up 原图：Agent 发出动作，Environment 返回状态与奖励](/images/llm-series/sourced/spinningup-agent-environment.png)

为了看清每笔奖励算在哪一步，我们从 $t=0$ 开始记。智能体在 $s_t$ 选了动作 $a_t$，随后收到奖励 $r_t$，来到 $s_{t+1}$。有些教材按收到奖励的时刻编号，把同一笔奖励写成 $R_{t+1}$。

一局完整的游戏是一个 episode（回合），这一局中的经历构成一条 trajectory（轨迹）：

$$
\tau=(s_0,a_0,r_0,s_1,a_1,r_1,\ldots,s_{T-1},a_{T-1},r_{T-1},s_T).
$$

这里一共走了 $T$ 步。训练时收集到的一段经历叫 rollout，它可以是一整局，也可以只是一局中的几步。要是采到路口就停了，后面到达终点的分数还得另想办法估计。

先看一条走完的轨迹。第一步在路口左转，$r_0=-1$，第二步走到终点，$r_1=10$。要评价左转，后面拿到的 10 分也得算上。

<span id="13-先固定目标和符号"></span>

<span id="13-折扣回报与优化目标"></span>

### 1.3 把后续奖励加起来，得到折扣回报

先假设一局最多有 $T$ 步。把每一步奖励按时间折扣后加起来，就得到整局的回报 $R_\gamma$；我们的目标 $J$ 是让这个回报的期望尽可能大：

$$
R_\gamma(\tau)=\sum_{t=0}^{T-1}\gamma^t r_t,
\qquad
J(\theta)=\mathbb E_{\tau\sim p_\theta}[R_\gamma(\tau)],
\qquad 0\leq\gamma\leq1.
$$

$\theta$ 是策略网络的可训练参数，$p_\theta(\tau)$ 是这套策略产生轨迹 $\tau$ 的概率。一局游戏只能给出一个样本，$J$ 则把各种可能的经历按发生概率加权，衡量这套策略的平均表现。

$\gamma$ 决定较晚收到的奖励占多大权重。有限时域、奖励可积时，可以取 $\gamma=1$，把所有奖励直接相加。对没有固定终点的任务，如果奖励有界且 $\gamma<1$，折扣后的总回报依然有限。

如果只想看第 $t$ 步之后能得到多少回报，可以从这一步重新开始计算折扣，记为 $G_t$：

$$
G_t=\sum_{k=t}^{T-1}\gamma^{k-t}r_k
=r_t+\gamma G_{t+1},\qquad G_T=0.
$$

在上面的两步例子里，若 $\gamma=0.9$，则 $G_1=10$、$G_0=-1+0.9\times10=8$。程序中可以从后往前累加，而不必对每个时间步重新计算整段和。

从起点算起，$G_0$ 就是整局回报 $R_\gamma$。

如果一局有步数限制，同一个路口还剩十步和只剩一步时，能走的路线就不同。我们可以把时间写进策略和价值函数，记作 $\pi_\theta(a\mid s,t)$、$V_t^\pi(s)$、$Q_t^\pi(s,a)$。下文省略 $t$ 时，默认状态里已经包含了所需的时间信息。

<span id="2-policy-based"></span>

## 2. 基于策略的方法

<span id="21-要做什么"></span>

<span id="21-策略优化的目标"></span>

### 2.1 让好动作更常见，坏动作更少见

假如游戏记录里有 100 次左转，照着记录模仿，就只学到了过去多常左转。Actor 要提高的是平均回报 $J(\theta)$，它还得知道那些左转后来走得怎么样。回报比平时高，就提高左转的概率，反之就降低。

难点在于环境通常不可微：我们没法直接对游戏引擎求导。因此，下面换一个方向，对“当前策略产生这段经历的概率”求导。

<span id="22-理论怎么做"></span>

### 2.2 策略梯度的推导

#### 2.2.1 轨迹概率与梯度

先看只有一个状态、一次动作的简化游戏。动作 A 得 2 分，B 得 0 分，策略以 $p=\sigma(\theta)$ 的概率选 A。这里 $\sigma(\theta)=1/(1+\exp(-\theta))$ 是 sigmoid，它把任意实数参数变成 0 到 1 之间的概率，且 $\mathrm dp/\mathrm d\theta=p(1-p)$。期望回报为 $J=2p$，直接求导得 $\mathrm dJ/\mathrm d\theta=2p(1-p)$。在 $p=0.5$ 时梯度为 $0.5$：沿正方向更新 $\theta$，会增加选 A 的概率。

选择 A 时，对数概率的导数为 $\mathrm d\log p/\mathrm d\theta=(1/p)p(1-p)=1-p$；选择 B 时则为 $\mathrm d\log(1-p)/\mathrm d\theta=-p(1-p)/(1-p)=-p$。

如果只能玩游戏采样，而不知道每个动作的奖励表，可以用“本次回报 × 本次动作的对数概率梯度”：采到 A 时为 $2(1-p)=1$，采到 B 时为 $0(-p)=0$。两者各半，平均仍为 $0.5$。这个单步例子体现了下面轨迹推导的基本思路：单次估计会波动，但其平均值可以给出正确的梯度方向。

$\nabla_\theta$ 表示对所有参数分别求偏导，得到一个向量。我们的目标是让回报变大，因此沿梯度方向更新；如果优化器只能最小化目标，就先给目标加一个负号。

设初始分布为 $p_0$，环境转移与奖励分布为 $p(s',r\mid s,a)$。假设它们不随 $\theta$ 改变，则：

$$
p_\theta(\tau)=p_0(s_0)\prod_{t=0}^{T-1}
\pi_\theta(a_t\mid s_t,t)\,p(s_{t+1},r_t\mid s_t,a_t).
$$

这个乘积来自条件概率的链式分解：先抽初始状态，再按策略抽动作，再由环境产生奖励和下一状态，如此重复。$\prod$ 就是连乘符号。例如两步动作概率为 $0.5$、$0.4$，两次所见环境结果的条件概率为 $0.8$、$1$，若初始状态固定，则该轨迹概率为 $0.5\times0.8\times0.4\times1=0.16$。

策略变了，去哪些路口、各去多少次都会变。但沿着一条给定的轨迹看，起点和环境的转移规则都与 $\theta$ 无关。对上式取对数再求导，留下的就只有各步的策略项：

$$
\begin{aligned}
\log p_\theta(\tau)
&=\log p_0(s_0)+\sum_{t=0}^{T-1}
\bigl[\log\pi_\theta(a_t\mid s_t,t)+\log p(s_{t+1},r_t\mid s_t,a_t)\bigr],\\
\nabla_\theta\log p_\theta(\tau)
&=\sum_{t=0}^{T-1}\nabla_\theta\log\pi_\theta(a_t\mid s_t,t).
\end{aligned}
$$

接下来用到一个对数求导公式：$\nabla\log p=(\nabla p)/p$。两边乘以 $p$，得到 $\nabla p=p\nabla\log p$。借助它，我们可以把概率的导数写成采样后的平均值，不必枚举所有轨迹。

假设可交换求导与期望、策略可微且在需要的支撑集上概率为正，利用 $\nabla p=p\nabla\log p$ 得到：

$$
\begin{aligned}
\nabla_\theta J(\theta)
&=\sum_\tau R_\gamma(\tau)\nabla_\theta p_\theta(\tau)\\
&=\mathbb E_{\tau\sim p_\theta}\left[
R_\gamma(\tau)\sum_{t=0}^{T-1}\nabla_\theta\log\pi_\theta(a_t\mid s_t,t)
\right].
\end{aligned}
$$

离散情况写作求和；连续状态或动作相应使用密度和积分。该推导没有要求知道环境的导数。

#### 2.2.2 因果性：去掉动作发生之前的奖励

第 $t$ 步的动作不可能改变之前已经收到的奖励 $r_0,\ldots,r_{t-1}$。要从梯度公式里去掉这些过去的奖励，可以先看一个性质：给定动作发生前的历史，策略 score 的条件期望为零。

$$
\mathbb E_{a_t\sim\pi_\theta(\cdot\mid s_t,t)}
[\nabla_\theta\log\pi_\theta(a_t\mid s_t,t)]
=\sum_a\nabla_\theta\pi_\theta(a\mid s_t,t)=0.
$$

这里把对数概率的梯度 $\nabla_\theta\log\pi_\theta$ 简称为 score。所有动作的概率加起来恒为 1，求导就得到上式的 0。给定历史后，过去的奖励都是常数，可以从对当前动作的期望中提出来。

因此，过去的奖励乘以 score 后，对所有轨迹取期望，结果是零。公式里只需保留从第 $t$ 步开始的奖励；原目标中的折扣仍然是 $\gamma^k$：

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

为什么 $G_t$ 外面还要乘 $\gamma^t$？$G_t$ 从第 $t$ 步才开始算折扣，整局目标从第 0 步就开始算了。比如 $\gamma=0.9$、$t=2$，接下来两次奖励是 $3,4$，则 $G_2=3+0.9\times4=6.6$。从整局起点看，这部分的权重还要打两次九折，得到 $0.9^2\times6.6=5.346$。

<span id="223-baselineadvantage-与-batch-估计"></span>

#### 2.2.3 减去 baseline，判断动作比平均表现好多少

在离终点很近的路口，随便选个方向也许都能拿高分。我们更想知道，这次选择比从这个路口出发的平均表现好多少。为此，可以从回报里减去一个基准值（baseline）$b_t(s_t)$。只要给定状态和时间后，基准值与这次选的动作无关，上一节的推导就能用上：

$$
\mathbb E_{a_t\sim\pi_\theta}
[b_t(s_t)\nabla_\theta\log\pi_\theta(a_t\mid s_t,t)\mid s_t]=0.
$$

减掉这一项，梯度的期望保持不变。合适的基准值还能减小采样波动。实践中可以用采样前就固定的 Critic 来估计基准值。如果直接用这批样本的平均回报，其中也包含了当前动作带来的回报，估计就可能有偏。极端一点，一批只有一条单步样本时，回报减去自身就只剩 0。

对当前策略独立采集 $N$ 条完整轨迹，REINFORCE 的一个 batch 估计是：

$$
\widehat g=\frac1N\sum_{i=1}^{N}\sum_{t=0}^{T-1}
\gamma^t\bigl(G_t^{(i)}-b_t(s_t^{(i)})\bigr)
\nabla_\theta\log\pi_\theta(a_t^{(i)}\mid s_t^{(i)},t),
\qquad
\theta\leftarrow\theta+\eta\widehat g.
$$

反复采样，$\widehat g$ 的期望就是目标梯度。提前结束的轨迹算到终点即可，相当于后面接上奖励为零的吸收状态。这里按轨迹数 $N$ 取平均，后面比较 PPO 的不同写法时会用到这个分母。

一个自然的 baseline 是状态价值：

$$
\begin{aligned}
V_t^\pi(s)&=\mathbb E_\pi[G_t\mid S_t=s],\\
Q_t^\pi(s,a)&=\mathbb E_\pi[G_t\mid S_t=s,A_t=a],\\
A_t^\pi(s,a)&=Q_t^\pi(s,a)-V_t^\pi(s).
\end{aligned}
$$

$Q$ 先指定这一步怎么走，后面照原策略走。$V$ 从这一步起就按原策略走。两种走法的平均回报相减，就得到优势（advantage）。每次走完拿到的 $G_t$，都是给定状态和动作后用来估计 $Q$ 的一个样本。

假设在另一个路口，策略以 75% 的概率左转、25% 的概率右转，两边的动作价值分别为 4、0。于是 $V=0.75\times4+0.25\times0=3$。左转比平均水平高 1 分，右转低 3 分。按策略概率加权，两者刚好抵消，$0.75\times1+0.25\times(-3)=0$。

使用精确的 advantage 可以将梯度写为：

$$
\nabla_\theta J(\theta)=\mathbb E_{\tau\sim p_\theta}\left[
\sum_{t=0}^{T-1}\gamma^t A_t^{\pi_\theta}(s_t,a_t)
\nabla_\theta\log\pi_\theta(a_t\mid s_t,t)\right].
$$

实现时，Actor 用 $-\gamma^t\log\pi_\theta(a_t\mid s_t,t)\,\widehat A_t$ 作为这一步的损失，把估计出的优势 $\widehat A_t$ 当常数。Critic 通过单独的价值损失学习。后面会看到，如果拿 Critic 的估值来补足还没走完的路，估值偏差也会传到优势里。

<span id="224-为什么有些公式看不到外层折扣"></span>

<span id="224-折扣状态分布与外层折扣因子"></span>

#### 2.2.4 为什么有些策略梯度公式没有外层折扣

有两种常见情况：一是 $\gamma=1$，折扣系数本身就是 1；二是折扣已经放进了采样分布。先定义：

$$
C_T=\sum_{t=0}^{T-1}\gamma^t,\qquad
d_{\theta,T}(t,s)=\frac{\gamma^t\Pr_\theta(S_t=s)}{C_T}.
$$

这是把时间也包含在内的、归一化后的折扣状态访问分布。于是同一梯度可以写成：

$$
\nabla_\theta J(\theta)=C_T\,
\mathbb E_{(t,s)\sim d_{\theta,T},\ a\sim\pi_\theta(\cdot\mid s,t)}
[A_t^{\pi_\theta}(s,a)\nabla_\theta\log\pi_\theta(a\mid s,t)].
$$

这相当于按 $\gamma^t$ 的大小抽取时间步，越早的状态越容易被抽到。无限时域且 $\gamma<1$ 时，$1/C_\infty=1-\gamma$。如果实际做法是从固定长度轨迹中均匀抽取时间步，$\gamma<1$ 时仍要单独考虑外层折扣。

还有一种区别来自优化目标。[GAE 原论文第 2 节](https://arxiv.org/abs/1506.02438) 要最大化的是未折扣的总奖励，用 $\gamma$ 调节梯度估计的偏差和方差。本篇则从一开始就把折扣写进了 $J$。

<span id="23-用旧策略的数据更新"></span>

<span id="23-旧策略样本与重要性采样"></span>

### 2.3 怎样用旧策略采集的数据

**On-policy / off-policy** 看采样和学习用的是不是同一套策略。**Online / offline** 看训练时还会不会跟环境交互。例如，边玩边把以前几局的经历拿出来训练，可以同时是 online 和 off-policy。

<span id="231-importance-sampling"></span>

#### 2.3.1 重要性采样的期望与方差

假设我们手里只有从分布 $q$ 抽出的样本，却想知道分布 $p$ 下的平均结果。重要性采样的做法是给每个样本乘上概率比 $p(x)/q(x)$：

$$
\mathbb E_{x\sim p}[f(x)]
=\mathbb E_{x\sim q}\left[\frac{p(x)}{q(x)}f(x)\right].
$$

例如两种结果的 $f$ 值为 $(1,3)$，目标概率 $p=(0.8,0.2)$，采样概率 $q=(0.5,0.5)$。直接在 $q$ 下平均得到 2；乘比值 $(1.6,0.4)$ 后，平均为 $0.5\times1.6\times1+0.5\times0.4\times3=1.4$，正好等于 $p$ 下的 $0.8\times1+0.2\times3$。比值改变每个样本的贡献，不会改变已经抽到的样本。

前提是：只要目标分布中某个事件可能发生，采样分布也必须有机会采到它，即 $p(x)>0$ 时 $q(x)>0$（更一般地，要求 $p$ 对 $q$ 绝对连续），而且相关期望要存在。完全采不到的事件，无法靠加权补回来。

重要性采样保持了期望，但会改变方差。若二阶矩存在：

$$
\operatorname{Var}_{q}\left[\frac pq f\right]
=\mathbb E_p\left[\frac pq f^2\right]-\bigl(\mathbb E_p[f]\bigr)^2.
$$

比如 $p$ 很看重的结果，在 $q$ 下每一万次才出现一次。大多数批次里都见不到它，一旦出现，巨大的概率比又会让它左右整个批次的估计。严重时，估计的方差甚至可能无穷大。

#### 2.3.2 整条轨迹比与单步概率比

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

如果只取第 $t$ 步的概率比，能校正的只有**到了这个路口以后往哪边拐**。有多大机会走到这个路口，取决于前面的一连串动作。拐完以后能拿多少分，又取决于后面的选择。上式的连乘把两段影响都算了进去。其他精确的 off-policy 推导也可以按决策逐步累乘，或直接校正状态的访问分布。

<span id="24-ppo"></span>

<span id="24-ppo-的替代目标与裁剪"></span>

### 2.4 PPO 怎样限制一次更新的幅度

整条轨迹的概率比连乘起来，方差可能很大。PPO 换了个问法。假设沿途经过的路口和各个动作的优势都和上一批数据一样，只改变在每个路口选方向的概率，回报能改善多少？
这个近似在新旧策略相近时最有用。[PPO 原论文](https://arxiv.org/abs/1707.06347) 用 KL penalty 或 clipping 来控制更新幅度。先固定旧策略 $\pi_{\rm old}$ 及其优势，写出局部替代目标（surrogate）：

$$
\rho_t(\theta)=\frac{\pi_\theta(a_t\mid s_t,t)}{\pi_{\rm old}(a_t\mid s_t,t)},
\qquad
L_{\rm surr}(\theta)=\mathbb E_{\tau\sim p_{\rm old}}\left[
\sum_{t=0}^{T-1}\gamma^t\rho_t(\theta)A_t^{\pi_{\rm old}}(s_t,a_t)\right].
$$

旧策略的采样分布和优势保持固定。当 $\theta=\theta_{\rm old}$ 时，$\rho_t=1$，且 $\nabla\rho_t=\nabla\log\pi_\theta$，所以此处替代目标的梯度与前面的 $J$ 一致。但离开旧策略后，替代目标不再是对 $J(\theta)$ 的精确改写，因此还需要控制更新幅度。

本文按以下方式对 batch 中的样本加权：

$$
\widehat{\mathbb E}_w[f_t]=\frac1N\sum_{i=1}^{N}\sum_{t=0}^{T_i-1}\gamma^t f_t^{(i)}.
$$

这里先把每条轨迹的各步加总，再除以轨迹数。[LLM 对齐篇的 PPO 损失](/posts/2025-12-05-a-series-on-llm-training-i/#33-ppo-概率比与裁剪目标)则除以有效回答 token 总数，并取负号让优化器最小化。举例说，两条回答分别有 2 和 6 个 token，$\gamma=1$ 时，同一组裁剪项在这里除以 2，在那篇除以 8。忽略符号，前者是后者的 4 倍。如果先在每条回答里取均值再平均，两条回答的总权重就一样了。

KL penalty 形式可写为：

$$
L_{\rm KL}(\theta)=\widehat{\mathbb E}_w\left[
\rho_t(\theta)\widehat A_t-\beta\,
D_{\rm KL}\bigl(\pi_{\rm old}(\cdot\mid s_t,t)\Vert\pi_\theta(\cdot\mid s_t,t)\bigr)
\right],\qquad\beta>0.
$$

$\widehat A_t$ 是采样估计的优势。假设某个动作的概率从 $0.2$ 变为 $0.3$，则 $\rho_t=1.5$，即相对增加了 50%。要评估这次调整的幅度，还得看其他动作的概率怎么变了。

KL 对比同一状态下所有动作的概率分布，$\beta$ 越大，偏离旧策略的代价就越高。这里的旧策略每次采样时都会刷新。[LLM 对齐篇](/posts/2025-12-05-a-series-on-llm-training-i/#22-为什么还需要固定参考模型)也用 KL，不过它衡量的是当前策略离固定参考模型有多远。两种惩罚可以各自设定系数。关于 KL 的方向及其与交叉熵的关系，见 [KL 散度](/posts/2024-04-19-kullback-leibler-divergence/)。

截断操作 $\operatorname{clip}(x,l,u)$ 的意思是：$x$ 小于下限 $l$ 时取 $l$，大于上限 $u$ 时取 $u$，在范围内则保留原值。更常见的 PPO-Clip 最大化下面的目标：

$$
L_{\rm clip}(\theta)=\widehat{\mathbb E}_w\left[
\min\left(\rho_t(\theta)\widehat A_t,
\operatorname{clip}(\rho_t(\theta),1-\epsilon,1+\epsilon)\widehat A_t\right)
\right],\qquad 0<\epsilon<1.
$$

取 $\epsilon=0.2$，对照图上的两个平台来看。横轴是新旧概率比 $\rho$，纵轴是这条样本对裁剪目标的贡献。

![RLHF Book 原图：正优势在右侧形成平台，负优势在左侧形成平台，反方向仍保留梯度](/images/llm-series/sourced/rlhfbook-ppo-clip.png)

- **上半图，优势为正。** 如果 $\widehat A=2$，提高这个动作的概率会让目标变大。到 $\rho=1.2$ 时曲线进入平台。即使再提高到 $1.4$，这一项也只算 $\min(2.8,2.4)=2.4$。
- **下半图，优势为负。** 如果 $\widehat A=-2$，降低动作概率才有利。到 $\rho=0.8$ 时进入平台，再降到 $0.6$，这一项仍是 $\min(-1.2,-1.6)=-1.6$。反过来把概率比提高到 $1.4$，目标会继续下降到 $\min(-2.8,-2.4)=-2.8$。

再看图中的 “no update”，进入平台后，**这条样本的策略项**就不再贡献梯度了。其他样本仍在更新同一个网络，所以实际概率比可能越过裁剪区间。想限制整批策略的偏移，还可以监控 KL，必要时提前结束这轮更新。

实际训练时，先用旧策略采样，记下对应的对数概率和优势，再把这批数据拆成小批量，更新几轮就重新采样。优势可以用后面的 GAE 估计。它需要 Critic 帮忙判断从某个状态出发，后面还能拿多少分。接下来就看这个估值怎么学。

<span id="3-value-based"></span>

## 3. 基于价值的方法

### 3.1 价值函数解决什么问题

第 2 节介绍的 $V$、$Q$、$A$ 都是标量，单位与未来回报相同。如果有 $m$ 个离散动作，网络可以一次输出长度为 $m$ 的 Q 向量；向量里的每个分量，才是一个动作对应的价值。

MDP（Markov Decision Process，马尔可夫决策过程）用状态、动作、状态转移、奖励和折扣来描述决策问题。这里沿用第 1.2 节的 Markov 假设；“平稳”指转移和奖励的规律不随时间改变。在平稳的折扣 MDP 中，省略时间后：

$$
V^\pi(s)=\sum_a\pi(a\mid s)Q^\pi(s,a),
\qquad
Q^\pi(s,a)=\mathbb E[r_t+\gamma V^\pi(S_{t+1})\mid S_t=s,A_t=a].
$$

$Q$ 把同一个动作可能带来的不同结果按概率加权，再用策略对各动作的 $Q$ 加权，就得到 $V$。如果允许我们挑选策略，能达到的最高价值是：

$$
V^*(s)=\max_\pi V^\pi(s),\qquad Q^*(s,a)=\max_\pi Q^\pi(s,a).
$$

以下最优性与收敛讨论采用有限状态/动作、奖励有界、$\gamma<1$ 的标准表格型条件。有限时域则通过 $V_T=0$ 反向计算；持续任务取 $\gamma=1$ 时，需要另行分析收敛条件。

<span id="32-bellman-equation"></span>

### 3.2 Bellman 方程

#### 3.2.1 固定策略：对动作取平均

将回报拆成“本步奖励 + 后续回报”，得到：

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

先看 $V^\pi$ 这一行。外层按策略概率平均“选哪个动作”，内层按环境概率平均“选完后发生什么”。到 $Q^\pi$ 这一行，当前动作已经给定，先对环境结果求和，再看下一状态会怎么选动作。

比如某个状态只有一个动作，一半机会拿到 2 分并结束游戏，另一半机会拿到 0 分、进入价值为 4 的状态。终点之后的价值为 0，所以取 $\gamma=0.9$ 时，当前价值为 $0.5\times2+0.5\times(0+0.9\times4)=2.8$。这就是固定策略下的 Bellman 期望方程。

#### 3.2.2 最优策略：对动作取最大价值

最优决策不再按固定策略平均，而是选择价值最大的动作：

$$
\begin{aligned}
V^*(s)&=\max_a\sum_{s',r}p(s',r\mid s,a)
\bigl[r+\gamma V^*(s')\bigr],\\
Q^*(s,a)&=\sum_{s',r}p(s',r\mid s,a)
\left[r+\gamma\max_{a'}Q^*(s',a')\right].
\end{aligned}
$$

假如下一步左转值 4 分，右转值 2 分，$\arg\max$ 告诉我们该选“左转”，$\max$ 则给出 4 分。要算这一步的价值，就把这 4 分打个折，再加上眼前的奖励。

有限时域的对应式是 $V_t^*(s)=\max_a\mathbb E[r_t+\gamma V_{t+1}^*(S_{t+1})\mid s,a]$，以 $V_T^*=0$ 结束。

<span id="33-dynamic-programming-based"></span>

### 3.3 动态规划方法

知道环境的转移和奖励规律，就能像刚才那样把各种结果列出来，直接求期望。这是动态规划（DP）的出发点。

<span id="331-policy-evaluation"></span>

<span id="331-策略评估"></span>

#### 3.3.1 策略评估：计算当前策略能拿到多少回报

固定 $\pi$，使用第 $k$ 轮的估值计算第 $k+1$ 轮：

$$
V_{k+1}(s)=\sum_a\pi(a\mid s)\sum_{s',r}p(s',r\mid s,a)
\bigl[r+\gamma V_k(s')\bigr].
$$

这一步反复更新的是价值估计，策略本身保持不变。在上面所说的折扣表格条件下，这个算子是压缩映射，迭代最终收敛到唯一的 $V^\pi$。

<span id="332-policy-improvement"></span>

<span id="332-策略改进"></span>

#### 3.3.2 策略改进：改选估值更高的动作

已知精确 $Q^\pi$ 后，让新策略在每个状态选择一个价值最大的动作：

$$
\pi'(s)\in\arg\max_a Q^\pi(s,a).
$$

由策略改进定理，$V^{\pi'}(s)\geq V^\pi(s)$。换了走法，后续各个路口的价值也会变，所以还要用新策略再算一遍。如果策略对自己的精确价值已经是贪心的，就满足了 Bellman 最优性条件。这里依赖精确的 $Q^\pi$，用近似 Critic 选动作时，估错了也可能选得更差。

<span id="333-policy-iteration"></span>

<span id="333-策略迭代"></span>

#### 3.3.3 策略迭代：反复评估和改进

反复进行“评估当前策略 → 对当前价值作贪心改进”。固定并列最大值的选择规则，可以避免只在等价动作间来回切换。

相关推导参见：[Sutton 与 Barto 教材](https://web.stanford.edu/class/psych209/Readings/SuttonBartoIPRLBook2ndEd.pdf)。评估和改进不必每次都完全收敛，二者交替作用的思路称为 Generalized Policy Iteration。

<span id="334-value-iteration"></span>

<span id="334-价值迭代"></span>

#### 3.3.4 价值迭代：每次更新都取最大价值

Value Iteration 每轮直接使用最优 Bellman 算子：

$$
V_{k+1}(s)=\max_a\sum_{s',r}p(s',r\mid s,a)
\bigl[r+\gamma V_k(s')\bigr].
$$

它把一次价值更新与贪心选择合在一起。在标准折扣表格条件下收敛到 $V^*$，再由该价值提取贪心策略。

相关推导参见：[Sutton 与 Barto 教材](https://web.stanford.edu/class/psych209/Readings/SuttonBartoIPRLBook2ndEd.pdf)。

<span id="335-dp-的边界"></span>

<span id="335-动态规划对环境模型的要求"></span>

#### 3.3.5 不知道环境模型时怎么办

DP 要用环境模型计算各种后续情况的期望；状态太多或不知道模型时，这一步可能很难做。接下来的 MC 和 TD 可以直接从实际采到的经历中学习。

相关推导参见：[Monte Carlo Methods 课程](https://www.youtube.com/watch?v=P0ZvxeQqv0A)。

<span id="34-monte-carlo-based"></span>

### 3.4 Monte Carlo 方法

#### 3.4.1 从完整回报估计状态价值

MC 的想法是：先把这一局走完，再用实际观察到的折扣回报 $G_t$ 更新估值。无需知道环境模型，也无需用另一个价值估计补齐后半段。

对某状态的第 $n$ 次回报样本 $G^{(n)}$，样本均值可以递推为：

$$
V_n(s)=V_{n-1}(s)+\frac1n\bigl(G^{(n)}-V_{n-1}(s)\bigr).
$$

或者用固定步长 $\alpha$，得到指数加权的估计。First-visit MC 每局对一个状态只用首次访问；every-visit MC 使用每次访问。无需从每个状态专门启动一局，可以从同一完整 episode 中取出访问该状态后的回报。

相关推导参见：[Sutton 与 Barto 教材](https://web.stanford.edu/class/psych209/Readings/SuttonBartoIPRLBook2ndEd.pdf)、[Monte Carlo Methods 课程](https://www.youtube.com/watch?v=P0ZvxeQqv0A)。

#### 3.4.2 动作价值与探索

同样可以用访问 $(s_t,a_t)$ 后的 $G_t$ 更新 $Q(s_t,a_t)$，再改善策略。只选当前最高估值的动作会漏掉尚未尝试的动作。

一个简单办法是 $\epsilon$-greedy。以概率 $1-\epsilon$ 选择贪心动作，以概率 $\epsilon$ 在全部动作中均匀采样。随机探索也可能恰好挑中贪心动作。所以当 $m$ 个动作里只有一个估值最高时，它被选中的总概率是 $1-\epsilon+\epsilon/m$，其余动作各为 $\epsilon/m$。这里 $\epsilon$ 控制探索概率，PPO 里同名字母控制裁剪宽度。

相关推导参见：[Sutton 与 Barto 教材](https://web.stanford.edu/class/psych209/Readings/SuttonBartoIPRLBook2ndEd.pdf)。

<span id="35-temporal-difference-based"></span>

### 3.5 时序差分方法

#### 3.5.1 从完整回报改成一步目标

MC 要等一局结束，才能拿到完整回报。TD 不必等那么久：走一步、收到 $r_t$ 后，就用当前对下一状态的价值估计补上未来的部分。这种用已有估计来更新估计的做法叫 bootstrap（自举）。

这些更新都可以理解为让旧估计向目标靠近一小步。区别在于目标：MC 使用实际回报 $G_t$；TD(0) 使用 $r_t+\gamma V(s_{t+1})$。

<span id="352-td-prediction"></span>

#### 3.5.2 TD 状态价值预测

对于固定策略，Bellman 方程描述的是条件期望：

$$
V^\pi(s)=\mathbb E_\pi[r_t+\gamma V^\pi(S_{t+1})\mid S_t=s].
$$

只走一步，我们就拿到了上式中括号里的一次采样。用它和当前估值的差来修正 $V$，这就是 TD 误差 $\delta_t$。记 $d_t$ 为终止标记，游戏结束取 1，仍在继续取 0。

$$
\delta_t=r_t+\gamma(1-d_t)V(s_{t+1})-V(s_t),
\qquad
V(s_t)\leftarrow V(s_t)+\alpha\delta_t.
$$

例如当前 $V(s_t)=2$，收到奖励 1，下一状态估值为 4，游戏还没结束。取 $\gamma=0.9$，TD 目标为 $1+0.9\times4=4.6$，比原先估的 2 高了 2.6。步长 $\alpha=0.1$ 意味着这次只补上差距的 10%，得到 $2+0.1\times2.6=2.26$。

和 MC 相比，TD 只等一步就能更新，后面一连串随机事件带来的波动也小了。代价是下一状态的估值一旦偏高或偏低，当前这一步的目标会跟着偏。

给神经网络 $V_\phi$ 训练时，可以最小化 $\tfrac12(V_\phi(s_t)-y_t)^2$，其中 $y_t=r_t+\gamma(1-d_t)V_{\bar\phi}(s_{t+1})$。把 $y_t$ 当作固定的目标，反向传播时只对预测这一侧求导，这就是 semi-gradient TD。$\bar\phi$ 可以取网络参数的一份快照。

相关推导参见 [DRL Lecture 3: Q-learning](https://youtu.be/o_g9JUMw1Oc?t=924)。

<span id="353-sarsa-on-policy-td-control"></span>

#### 3.5.3 SARSA：同策略 TD 控制

SARSA 用当前行为策略实际选出的下一动作 $a_{t+1}$ 构造目标：

$$
Q(s_t,a_t)\leftarrow Q(s_t,a_t)+\alpha
\bigl[r_t+\gamma(1-d_t)Q(s_{t+1},a_{t+1})-Q(s_t,a_t)\bigr].
$$

SARSA 这个名字来自五个量：State、Action、Reward、下一 State、下一 Action。它是 on-policy 方法：计算目标和实际采样动作使用同一个策略，例如同一个 $\epsilon$-greedy 策略。如果任务真正终止，就不需要再采样 $a_{t+1}$，目标只剩 $r_t$。

相关推导参见：[Sutton 与 Barto 教材](https://web.stanford.edu/class/psych209/Readings/SuttonBartoIPRLBook2ndEd.pdf)。

#### 3.5.4 Q-Learning、DQN 与 Double DQN

Q-Learning 仍可用带探索的行为策略采样，但下一步目标使用当前 Q 的贪心价值：

$$
Q(s_t,a_t)\leftarrow Q(s_t,a_t)+\alpha
\left[r_t+\gamma(1-d_t)\max_{a'}Q(s_{t+1},a')-Q(s_t,a_t)\right].
$$

例如，采样时为了探索往右拐，计算目标时仍然可以取估值更高的左转。这就是 off-policy 的含义。表格型 Q-Learning 在每个状态动作对都得到充分访问、步长适当递减等条件下收敛到 $Q^*$。换成神经网络，收敛性还得另行分析。

相关推导参见：[DRL Lecture 3: Q-learning](https://youtu.be/o_g9JUMw1Oc?t=924)。

DQN 用 online 网络 $Q_\theta$ 学习，用更新较慢的 target 网络 $Q_{\bar\theta}$ 提供目标，并从 replay buffer（保存旧转移的经验回放池）抽取一小批“状态、动作、奖励、下一状态、是否终止”样本：

$$
y_t^{\rm DQN}=r_t+\gamma(1-d_t)\max_{a'}Q_{\bar\theta}(s_{t+1},a'),
\qquad
\mathcal L_Q(\theta)=\frac1B\sum_{i=1}^{B}
\frac12\bigl(Q_\theta(s_i,a_i)-\operatorname{stopgrad}(y_i)\bigr)^2.
$$

每批抽取 $B$ 条转移样本，损失可以用上式的均方误差，也可以用 Huber loss。采样时通常用 $\epsilon$-greedy 探索，每隔若干步再把 online 网络的参数复制给 target 网络，即 $\bar\theta\leftarrow\theta$。

如果用同一组有误差的估值，既挑出价值最大的动作，又给这个动作打分，max 操作就容易选中被高估的值。[Double DQN](https://arxiv.org/abs/1509.06461) 把选动作和给动作打分分成两步：

$$
a_t^{\rm sel}\in\arg\max_{a'}Q_\theta(s_{t+1},a'),
\qquad
y_t^{\rm DDQN}=r_t+\gamma(1-d_t)
Q_{\bar\theta}(s_{t+1},a_t^{\rm sel}).
$$

**Online 网络选动作，target 网络给该动作一个标量分数。** 例如下一状态的 online Q 为 $(5,4)$、target Q 为 $(3,6)$，$r=1$、$\gamma=0.9$ 且未终止：DQN 目标是 $1+0.9\times6=6.4$；Double DQN 先选第一个动作，再得到 $1+0.9\times3=3.7$。真正终止时两者都等于 $1$。

把选择和评分分开，可以减轻因取最大值带来的高估。具体能减轻多少，还要看两个网络的估计误差有多相关。

<span id="355-sarsa-与-q-learning-的取舍"></span>

#### 3.5.5 为什么 SARSA 可能选一条更远离悬崖的路

在 cliff-walking 中，如果一直保留随机探索，SARSA 的目标会把未来探索时掉下悬崖的风险计入，往往学到离悬崖更远的路线。Q-Learning 的目标评估未来按贪心动作行动的价值，即使采样时还在探索，也可能偏好贴边的短路线。

这也解释了为什么测评时开不开探索会影响结果。开着探索，绕路能少掉几次悬崖。关掉探索，只按估值最高的动作走，贴边的短路线可能更快。详见 [Sutton 与 Barto 教材](https://web.stanford.edu/class/psych209/Readings/SuttonBartoIPRLBook2ndEd.pdf)。

<span id="356-dpmc-与-td"></span>

#### 3.5.6 DP、MC 和 TD 分别用什么来更新估值

| 方法 | 下一步会怎样 | 剩下的路怎么算 |
|---|---|---|
| DP | 根据环境模型对各种结果求期望 | 用后继状态的估值 |
| MC | 实际走一局 | 用一路拿到的奖励 |
| TD(0) | 实际走一步 | 用后继状态的估值 |

<span id="357-forward-view-of-td-λ"></span>

<span id="357-tdλ-的前向视角"></span>

#### 3.5.7 TD(λ) 前向视角：混合不同步数的回报

一步 TD 只走一步，剩下的全靠估。MC 则要把整局走完。中间还有很多选择，比如先走 $n$ 步，再用价值估计补上剩余部分。下面我们固定一个策略，用它采样，也用这些样本估计它的状态价值。

设同一局在 $T$ 真正终止，$h=T-t$，计算本轮目标时价值快照 $V$ 固定，且 $V(s_T)=0$。$n$ 步回报是：

$$
G_t^{(n)}=\sum_{j=0}^{n-1}\gamma^j r_{t+j}
+\gamma^n V(s_{t+n}),\qquad 1\leq n\leq h.
$$

例如：

$$
\begin{aligned}
G_t^{(1)}&=r_t+\gamma V(s_{t+1}),\\
G_t^{(2)}&=r_t+\gamma r_{t+1}+\gamma^2V(s_{t+2}),\\
G_t^{(3)}&=r_t+\gamma r_{t+1}+\gamma^2r_{t+2}+\gamma^3V(s_{t+3}).
\end{aligned}
$$

中间奖励也要逐项折扣。将各个长度的回报加权，有限 episode 的 λ-return 定义为：

$$
G_t^\lambda=(1-\lambda)\sum_{n=1}^{h-1}\lambda^{n-1}G_t^{(n)}
+\lambda^{h-1}G_t^{(h)},\qquad 0\leq\lambda\leq1.
$$

最后一项接收尚未分配完的全部权重；权重之和为 $(1-\lambda)\sum_{n=1}^{h-1}\lambda^{n-1}+\lambda^{h-1}=1$。当只剩一步时求和为空，唯一目标就是 $G_t^{(1)}$。

- $\lambda=0$：只保留一步 TD 目标。
- $\lambda=1$：全部权重都给走到终点的完整回报，得到 MC 目标。
- $0<\lambda<1$：在不同 bootstrap 长度间折中。

比如还剩 3 步，取 $\lambda=0.8$，一步、两步、三步回报的权重依次为 $0.2$、$0.16$、$0.64$。最后一项拿走所有剩余权重，所以最长的回报反而占了大头。

对持续任务，当 $\lambda<1$ 且级数收敛时，可以写成 $(1-\lambda)\sum_{n=1}^{\infty}\lambda^{n-1}G_t^{(n)}$。相关推导见 [Sutton 与 Barto 教材](https://web.stanford.edu/class/psych209/Readings/SuttonBartoIPRLBook2ndEd.pdf)。

<span id="358-backward-view-of-td-λ"></span>

<span id="358-tdλ-的后向视角"></span>

#### 3.5.8 TD(λ) 后向视角：用新误差更新之前的状态

前向视角（forward view）从当前位置往后看，把未来几步的回报组合起来。后向视角（backward view）反过来：每当新的 TD error 到来，就把它分配给之前访问过的状态。Eligibility trace（资格迹）记录每个状态还应该分到多少更新。

表格型 accumulating trace 初始化 $e_{-1}(s)=0$，每步先更新 trace，再更新所有状态：

$$
\begin{aligned}
e_t(s)&=\gamma\lambda e_{t-1}(s)+\mathbb 1\{s_t=s\},\\
\delta_t&=r_t+\gamma(1-d_t)V(s_{t+1})-V(s_t),\\
V(s)&\leftarrow V(s)+\alpha\delta_t e_t(s)\quad\text{对每个状态 }s.
\end{aligned}
$$

当前走到的状态，trace 增加 1，之前积累的部分每步乘一次 $\gamma\lambda$。同一个状态来过好几次，就会留下好几份贡献。每一步，各个状态都按自己的 trace 分到一部分更新。到终点完成最后一次更新后，下一局从零开始记录。

例如 $\gamma\lambda=0.72$，先访问 A 再访问 B。第一步 $e(A)=1$，第二步 $e(A)=0.72,e(B)=1$。若第二步 $\delta=2$、$\alpha=0.1$，B 的估值增加 $0.1\times2=0.2$，前一步经过的 A 也会增加 $0.2\times0.72=0.144$。式中的 $\mathbb{1}\{s_t=s\}$ 是指示函数，条件成立取 1，否则取 0。

这种“衰减后加一”的记法叫 accumulating trace。换成 replacing trace，每次访问就把当前状态的 trace 直接设为 1。后面还会提到 Dutch trace，它根据步长和特征修正了累积方式。

对应的 on-policy 价值预测推导见 [Sutton 与 Barto 教材](https://web.stanford.edu/class/psych209/Readings/SuttonBartoIPRLBook2ndEd.pdf)。如果采样策略和待估计的策略不同，沿途积累的贡献往往还需要校正或截断。

<span id="359-forward-与-backward-何时等价"></span>

<span id="359-前向与后向视角的等价条件"></span>

#### 3.5.9 前向和后向更新什么时候相同

先固定整局内用于算目标和 TD error 的价值函数 $V$。在未终止的中间步骤写 $\delta_k=r_k+\gamma V(s_{k+1})-V(s_k)$，终点取 $V(s_T)=0$。连续相加时，中间价值项会抵消：

$$
\begin{aligned}
\sum_{j=0}^{n-1}\gamma^j\delta_{t+j}
&=\sum_{j=0}^{n-1}\gamma^j
\bigl[r_{t+j}+\gamma V(s_{t+j+1})-V(s_{t+j})\bigr]\\
&=G_t^{(n)}-V(s_t).
\end{aligned}
$$

以两步为例，前一步的目标里有 $+\gamma V(s_{t+1})$，后一步的误差乘上 $\gamma$ 后，刚好有一项 $-\gamma V(s_{t+1})$。两项一消，就剩下 $r_t+\gamma r_{t+1}+\gamma^2 V(s_{t+2})-V(s_t)$。

将其代入有限 λ-return，$\delta_{t+j}$ 所对应的剩余混合权重为 $\lambda^j$，因而：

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

因此，只要整局沿用同一份估值，等走完再一次性更新这张表，用 accumulating trace 往回分配误差，和向前看不同步数的回报，算出的总更新量就一样。

当 $\lambda=1$，$\sum_{j=0}^{T-t-1}\gamma^j\delta_{t+j}=G_t-V(s_t)$，每次访问都用完整回报来更新，对应 every-visit MC。当 $\lambda=0$，两种视角都只剩一步 TD。

如果每走一步立刻修改 $V$，同一个状态前后两次用到的估值就可能不同，中间项也就没法像刚才那样抵消。[True Online TD(λ)](https://proceedings.mlr.press/v32/seijen14.html) 把估值的变化纳入前向定义，再用 Dutch trace 和修正后的更新式实现它。论文在表格和线性函数近似下证明了两种视角的等价性。

#### 3.5.10 从 TD error 到 GAE

回到 Actor–Critic，这里要估计的是动作比平均选择好多少，不需要重新定义价值函数。

采样来自当前评估策略 $\pi$，若 $V=V^\pi$，则条件期望满足：

$$
\mathbb E[\delta_t\mid s_t,a_t]
=Q^\pi(s_t,a_t)-V^\pi(s_t)=A^\pi(s_t,a_t).
$$

因此，单步 TD error 就可以用来估计 advantage；如果 Critic 是近似的，这个估计会有误差。多看几步，就得到第 3.5.9 节中的 $G_t^{(n)}-V(s_t)$。把不同步数的估计按 λ 加权混合，就是 [Generalized Advantage Estimation](https://arxiv.org/abs/1506.02438)，简称 GAE：

$$
\widehat A_t^{\rm GAE}=\sum_{j=0}^{T-t-1}(\gamma\lambda)^j\delta_{t+j}
=G_t^\lambda-V(s_t).
$$

这里使用同一份 Critic 快照、同一局完整数据，终点是真正终止状态。

对照[LLM 对齐篇的 token 级 GAE](/posts/2025-12-05-a-series-on-llm-training-i/#32-序列奖励与-token-优势估计)时，状态对应问题和已经生成的前缀，动作对应下一个 token。那篇把首个 token 编为 $t=1$、最后一个编为 $t=T$，这里则从 $t=0$ 到 $T-1$；终止后的位置分别是 $T+1$ 和 $T$。两篇递推公式相同，只是对齐篇的例子取 $\gamma=1$，所以没有写出 $\gamma$。

- $\lambda=0$：$\widehat A_t=\delta_t$，只用一步信息。
- $\lambda=1$：走到终点后，$\widehat A_t=G_t-V(s_t)$。如果 $V$ 估得偏高，算出的优势就会偏低。不过按第 2.2.3 节的做法，把这个与当前动作无关的基准值当常数，策略梯度的期望仍然正确。
- $0<\lambda<1$：$\lambda$ 越大，长步数回报的权重越高，对近期估值的依赖就越小，后续奖励的波动也更容易传到当前这一步。

为了计算高效，通常从后往前递推：

$$
\widehat A_t=\delta_t+\gamma\lambda\widehat A_{t+1},\qquad\widehat A_T=0.
$$

如果采集器走到 $H$ 就停了，游戏却还在继续，就得用 $V(s_H)$ 估计余下路程的回报。此时取 $\lambda=1$，优势是 $\sum_{j=0}^{H-t-1}\gamma^j r_{t+j}+\gamma^{H-t}V(s_H)-V(s_t)$。反过来，如果任务规定只能走 $H$ 步，步数耗尽就是游戏结束，后续价值为零，剩余步数也要包含在状态里。

实践中可分开记录两个 mask：$b_t$ 表示下一状态的价值是否应保留，$c_t$ 表示下一条已存储 advantage 是否仍属于当前连续片段：

$$
\delta_t=r_t+\gamma b_t V(s_{t+1})-V(s_t),\qquad
\widehat A_t=\delta_t+\gamma\lambda c_t\widehat A_{t+1}.
$$

| 当前位置 | 保留下一状态的估值 $b_t$ | 接着累加后面的优势 $c_t$ |
|---|---:|---:|
| 片段内部 | 1 | 1 |
| 游戏结束 | 0 | 0 |
| 采集器提前停下，游戏还可以继续 | 1 | 0 |

若环境自动重置，最后一行用到的是重置前的状态。换成新一局的起点，就会把两局游戏的回报接到一起。

例如奖励为 $(1,2,3)$，价值快照为 $(0.5,1,1.5,0)$，第三步游戏结束。取 $\gamma=0.9$、$\lambda=0.8$，得到 TD 误差 $(1.4,2.35,1.5)$。从最后一步往回算，$\widehat A_2=1.5$，$\widehat A_1=2.35+0.72\times1.5=3.43$，$\widehat A_0=1.4+0.72\times3.43=3.8696$。改用 $\lambda=1$ 时得到 $(4.73,3.7,1.5)$，正好等于折扣 MC 回报减去各步的基准值。

<span id="4-一个可以直接验算的例子"></span>

## 4. GAE 与 Double DQN 的 Python 算例

下面的 Python 只需要标准库，展示单条连续 rollout 的 GAE 和 Double DQN 标量目标。输入使用已经固定、停止梯度后的数值；若要接入训练器，还需补上环境采样、网络前向和参数更新。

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

GAE 估计一个动作比平均表现好多少，PPO-Clip 用这个估计调整动作概率；DQN/Double DQN 则先学习动作价值，再据此选动作。写训练代码时，先分清自己在更新策略还是价值，再检查目标怎么算、样本由哪个策略采集。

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
