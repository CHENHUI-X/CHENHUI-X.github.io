---
title: 大语言模型对齐入门：RLHF 中的奖励建模、PPO 与直接偏好优化（DPO）
published: 2025-12-05
description: 以同一组偏好标注为例，推导奖励模型的损失与 KL 正则化目标，说明 PPO 如何利用完整回答的评分更新各个 token 的概率，以及 DPO 如何直接从偏好对训练语言模型。
category: Deep Learning
tags:
- reinforcement learning
- deep learning
- nlp
- llm
draft: false
---

<span id="0-从示范答案到偏好学习"></span>

<span id="0-模型学会回答后怎样让回答更合适"></span>

## 0. 从示范回答到偏好学习

假设我们请语言模型「用一句话解释雨是怎么形成的」，得到两条回答：

- 回答 A：水汽遇冷凝结成水滴，水滴变大后落下来。
- 回答 B：云掉下来就是雨。

用 A 做监督微调（SFT）时，模型学习的是如何逐个生成 A 中的 token。如果请标注者比较这两条回答，我们还能得到另一种信息，即面对同一个问题，标注者认为 A 的解释比 B 更准确。即使不要求模型将来逐字复现 A，这条偏好也能用于训练。

从这条偏好标注出发，有两种常见的训练方式。经典的基于人类反馈的强化学习（RLHF）先训练一个奖励模型，让它代替标注者为新回答评分，再通过 PPO 等算法更新语言模型。直接偏好优化（DPO）则根据语言模型生成 A 和 B 的相对概率计算损失，直接使用已有的偏好对训练。

| 比较项 | 基于 PPO 的 RLHF | 离线 DPO |
|---|---|---|
| 「A 优于 B」用于训练谁 | 奖励模型 | 语言模型 |
| 更新语言模型时用哪些回答 | 当前策略新生成的回答 | 已标注的 A 和 B |
| 如何使用固定参考模型 | 衡量新回答的生成概率偏离参考策略的程度 | 比较当前策略与参考策略对 A、B 的相对偏好 |

两种方法有一个共同的计算问题。标注者比较的是完整回答，语言模型每次却只给出下一个 token 的概率。我们先算出模型生成整条回答的概率，再用这组例子推导两种训练目标。

关于策略梯度与 GAE 的推导，可以参考[通用强化学习](/posts/2024-04-30-deep-reinforcement-learning/)。数据整理、LoRA、packing 和训练显存的相关内容收录在 [SFT 训练实战](/posts/2026-06-16-llm-mem-opt-5-sft/)，系列目录见 [LLM 知识体系导航](/posts/2026-06-03-llm-knowledge-map/)。

下文用 $x$ 表示问题（prompt），$y=(y_1,\ldots,y_T)$ 表示回答，$\pi_\theta$ 表示参数为 $\theta$ 的语言模型。所有 $\log$ 都取自然对数。

<span id="1-sft先学会模仿示范答案"></span>

<span id="1-sft-与回答的序列概率"></span>

<span id="1-从单个-token-的概率算到整条回答"></span>

## 1. 从 token 的条件概率推导完整回答的生成概率

在 SFT 中，模型根据问题和示范回答的前缀预测下一个 token。比如，预测「遇」时，模型看到的前缀来自示范答案中的「水汽」，即使它自己生成时可能会写成「空气中的水蒸气」。这种使用真实前缀的训练方式称为 teacher forcing。为便于说明，这里暂时把「遇」和「水」各视为一个 token。

模型在每个位置为词表中的候选 token 输出一组分数（logits），经过 softmax 得到概率分布。假设模型在回答开头给「水」分配的概率为 $0.2$，这个位置的损失就是 $-\log0.2\approx1.609$。当概率提高到 $0.8$ 时，损失降至约 $0.223$。训练时，反向传播计算损失对参数的梯度，优化器据此更新模型。

如果要计算模型生成整条回答的概率，就要将每一步的条件概率相乘。第 $t$ 步的条件包括问题 $x$ 和回答前缀 $y_{<t}$。长序列中的概率连乘容易导致数值下溢，实际计算时通常先取对数，将乘法转为加法：

$$
\log\pi_\theta(y\mid x)
=\sum_{t=1}^{T}\log\pi_\theta(y_t\mid x,y_{<t}).
$$

为了让后面的 PPO 和 DPO 算例能直接对照，我们将回答 A 简化为两个 token，第一个代表回答内容，第二个是结束标记。假设模型生成第一个 token 的概率是 0.4，随后生成结束标记的条件概率是 0.3，那么完整回答的概率就是 $0.4\times0.3=0.12$，对数概率为 $\log0.4+\log0.3=\log0.12$。

问题 $x$ 作为条件参与预测，我们只累加回答部分的对数概率。下面的例子将结束标记计入回答，用于补齐序列的 padding 则不参与计算。具体做法见 [SFT 数据与损失范围](/posts/2026-06-16-llm-mem-opt-5-sft/#13-shiftpadding-mask-和-response-mask-各管什么)。

<span id="11-从-logits-取出正确的-token-log-probability"></span>

### 1.1 从 logits 计算目标 token 的对数概率

实现时最容易出错的是预测结果与标签的对应关系。**位置 $i$ 的 logits 预测的是位置 $i+1$ 的 token**。因此，预测回答内容要用问题末尾的输出，预测结束标记才用回答内容所在位置的输出。

以上面的两步回答为例，假设问题占两个位置，序列末尾还有一个补齐位置。下表按模型输入的位置排列，最后一行标明每个位置的输出是否参与计算。

| 位置 | 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| 输入 | 问题开头 | 问题末尾 | 回答内容 | 结束标记 | 补齐 |
| 当前位置的标签 | `-100` | `-100` | 内容 ID | 结束 ID | `-100` |
| 该位置的输出用于计算 | 忽略 | 内容概率 0.4 | 结束概率 0.3 | 忽略 | 忽略 |

对一个包含 $B$ 条样本的批次，设序列补齐后的长度为 $L$，词表大小为 $V$，则 logits 的形状为 $[B,L,V]$，标签的形状为 $[B,L]$。代码去掉最后一个位置的 logits 和第一个位置的标签，使二者逐项对齐。

```python
import torch
import torch.nn.functional as F

def response_token_logps(logits, labels):
    # logits: [B, L, V]; labels: [B, L]
    targets = labels[:, 1:]
    mask = targets.ne(-100)
    safe_targets = targets.masked_fill(~mask, 0)
    logps = F.log_softmax(logits[:, :-1, :].float(), dim=-1)
    selected = logps.gather(-1, safe_targets.unsqueeze(-1)).squeeze(-1)
    return selected.masked_fill(~mask, 0.0), mask
```

函数返回两个形状为 $[B,L-1]$ 的张量。对应上面的样本，对数概率为 $(0,\log0.4,\log0.3,0)$，有效位置掩码为 $(0,1,1,0)$。由于 `-100` 不能作为词表索引，代码先用合法 ID 替换被忽略的标签，调用 `gather` 后再将这些位置的结果清零。

注意表中位置 1 的标签虽然被忽略，但它的输出用来预测回答的第一个 token。**忽略问题部分的损失，仍然要让模型读取问题。** 因此，前向计算使用正常的输入 token 和 attention mask。截断时要为首个回答 token 保留前一个输入位置，可以是问题末尾或起始标记（BOS），并确保截断后仍有有效的回答。

PPO 需要分别计算两个位置的新旧概率比，因此保留 $\log0.4$ 和 $\log0.3$。原始 DPO 比较完整回答的概率，需要将两者相加得到 $\log0.12$。若改成取均值，就会额外按回答长度归一化，改变训练目标。

<span id="2-奖励模型把偏好变成可优化的分数"></span>

<span id="2-奖励模型与-kl-正则"></span>

## 2. 从偏好标注到带 KL 正则的奖励目标

<span id="21-偏好对与奖励损失"></span>

<span id="21-用两条回答的偏好训练奖励模型"></span>

### 2.1 利用成对偏好训练奖励模型

回到开头的两条回答。标注者认为 A 对降雨过程的解释比 B 更准确，于是这条偏好记录为 $(x,\text{A},\text{B})$。一般地，我们将偏好的回答记为 $y_w$（chosen），另一条记为 $y_l$（rejected）。每条训练数据 $(x,y_w,y_l)$ 只提供两个回答的相对顺序，未给出任何一个回答的绝对分数。

奖励模型 $r_\phi$ 分别读取问题和两条回答，给 $(x,\text{A})$ 和 $(x,\text{B})$ 各打一个分数。为了用「A 优于 B」这样的标注训练它，Bradley–Terry 模型将两个分数之差映射为标注者选择 A 的概率：

$$
\begin{aligned}
d_\phi&=r_\phi(x,y_w)-r_\phi(x,y_l),\\
P_\phi(y_w\succ y_l\mid x)&=\sigma(d_\phi),\\
\sigma(z)&=\frac{1}{1+e^{-z}}.
\end{aligned}
$$

例如，假设奖励模型给 A 打 2 分、给 B 打 1 分，分差为 1，模型预测标注者选择 A 的概率就是 $\sigma(1)\approx0.731$。如果两者同分，该概率就是 0.5。

由于标注者实际选择了 A，我们希望模型给这个选择分配更高的概率。与预测下一个 token 的做法类似，对实际选择的概率取负对数，再对数据集 $\mathcal D$ 求平均，就得到奖励模型的损失：

$$
\mathcal L_{\mathrm{RM}}=-\mathbb E_{(x,y_w,y_l)\sim\mathcal D}[\log\sigma(d_\phi)].
$$

两条回答同分时，这条标注的损失为 $\log2\approx0.693$。当 A 领先 1 分时，损失降为 $-\log\sigma(1)\approx0.313$。实现时用 `-F.logsigmoid(chosen_reward - rejected_reward).mean()`，比先计算 sigmoid 再取对数更稳定。

要理解这个损失如何影响评分，可以暂时把两个分数当作独立变量。在 A 领先 1 分时，这条样本的损失对两个分数的偏导数分别为

$$
\begin{aligned}
\frac{\partial\mathcal L_{\mathrm{RM}}}{\partial r_\phi(x,\text{A})}
&=\sigma(1)-1\approx-0.269,\\

\frac{\partial\mathcal L_{\mathrm{RM}}}{\partial r_\phi(x,\text{B})}
&=1-\sigma(1)\approx0.269.
\end{aligned}
$$

增大 A 的分数或者降低 B 的分数都可以减小损失。实际更新的是两次前向计算共享的模型参数 $\phi$，所以这两个分数也可能同时下降。假设更新后 A 得 1.8 分、B 得 0.5 分，两者分差从 1 增至 1.3，损失仍会从 0.313 降至约 0.241。

这一点对理解 DPO 很重要。**偏好标注约束的是同一个问题下的分差。** 给这个问题的所有回答同时加上一个常数，损失保持不变。第 4 节将利用这个性质消去一个难以直接计算的归一化项。

实现时，通常在 Transformer 的序列表示上接一个输出标量的预测头（scalar head）。训练完成后冻结奖励模型，就可以用它为策略新生成的回答评分，省去逐条请人比较的成本。各阶段的分工可以参阅 [InstructGPT 原论文 §3.1](https://arxiv.org/abs/2203.02155)。

<span id="22-为什么还需要固定参考模型"></span>

### 2.2 利用固定参考模型约束策略偏移

假设训练数据中，解释较准确的回答也普遍较长。奖励模型可能把长度当成质量的线索，语言模型为了获得高分，就可能在原本只需一句话的回答中添加大段无关内容。

为了控制优化过程中策略的变化，常用的做法是保留一份冻结的 SFT 模型作为参考策略 $\pi_{\mathrm{ref}}$。语言模型一方面要提高期望奖励，另一方面要为偏离参考策略付出代价。用 KL 散度衡量这种偏移，就得到

$$
\begin{aligned}
K_\theta(x)&=D_{\mathrm{KL}}\!\left(\pi_\theta(\cdot\mid x)\,\|\,\pi_{\mathrm{ref}}(\cdot\mid x)\right),\\
J_x(\pi_\theta)&=\mathbb E_{y\sim\pi_\theta(\cdot\mid x)}[r_\phi(x,y)]-\beta K_\theta(x),\\
J(\theta)&=\mathbb E_{x\sim\mathcal D_x}[J_x(\pi_\theta)].
\end{aligned}
$$

其中，$\mathcal D_x$ 是问题的分布，$\beta>0$ 是惩罚系数。奖励尺度固定时，$\beta$ 越大，偏离参考策略的代价越高。给定同一个问题，KL 散度可以写成**当前策略生成的回答**在两个模型下的对数概率差的期望：

$$
K_\theta(x)=\mathbb E_{y\sim\pi_\theta}\left[\log\frac{\pi_\theta(y\mid x)}{\pi_{\mathrm{ref}}(y\mid x)}\right].
$$

例如，设某条回答在当前策略下的概率为 0.03，在参考模型下为 0.06。对这条回答，两个模型的对数概率差是 $\log(0.03/0.06)=\log(1/2)<0$。若当前策略给出的概率更高，这个差值就为正。将所有回答的差值按当前策略的概率加权平均，得到的 KL 散度才具有非负性。

这里还要求当前策略可能生成的回答在参考模型下也有正概率，否则对应的 KL 散度为无穷大。相关推导见 [KL 散度](/posts/2024-04-19-kullback-leibler-divergence/)。

<span id="3-ppo让奖励影响逐-token-的生成"></span>

## 3. PPO 的 token 级策略更新

<span id="31-四种角色和一次-rollout"></span>

<span id="31-策略参考模型奖励模型与-critic"></span>

### 3.1 PPO 训练中各个模型的分工

语言模型每生成一个 token，就做出一次决策。比如回答已经写到「水汽遇冷」时，问题与这段前缀构成状态 $s_t=(x,y_{<t})$，接下来生成的 token 是动作 $a_t=y_t$，而策略 $\pi_\theta$ 就是给出各个候选 token 概率的语言模型。这个对应关系与[通用强化学习篇](/posts/2024-04-30-deep-reinforcement-learning/#12-状态动作和一段经历)中的路径选择相同。

沿用第 1 节的两步回答，下面把同一次生成中四个模型的计算结果放在一起。先看上半部分的奖励是怎么得到的，再看下半部分如何判断这次选择是否优于预期。

![PPO 两步算例：回答内容和结束标记的奖励分别为 −0.1386 和 2.1386，两步的累计回报分别为 2 和 2.1386，优势估计分别为 1.5 和 1.3386](/images/llm-series/rlhfbook-overview-annotated.svg)

上半部分的两行概率来自策略模型（Actor）和固定参考模型。只有策略模型生成回答，参考模型在相同前缀下计算**同一个 token** 的条件概率。由此得到蓝色的偏移项。奖励模型在生成结束后评价完整回答，图中橙色的 2 分只加在最后一步。

下半部分的 Critic 在每一步生成前估计状态价值 $V_\psi(s_t)$，即从这个位置继续生成，平均还能获得多少回报。例如，生成首个 token 前，Critic 预计回报为 0.5 分。实际回报为 2 分，比预期高出 1.5 分。虽然第一步的即时奖励为负，这一步的优势估计却为正，原因就在于后面还有完整回答的评分。

**采样时的旧策略与固定参考模型如何区分**

PPO 采集一批回答后，通常会用这批数据更新多次。为了衡量本轮参数更新的幅度，需要记录生成这批回答时的概率，记作旧策略 $\pi_{\mathrm{old}}$ 的概率。采样时还会保存参考模型的对数概率和 Critic 的估值，后面几轮更新都使用同一份记录。

例如，本轮开始时，旧策略生成首个 token 的概率为 0.4，参考模型为 0.2。假设更新结束后该 token 的概率变为 0.48，下一轮采样时，旧策略对应的概率就会更新为 0.48，参考模型的概率仍然为 0.2。奖励模型也在整个 PPO 阶段保持冻结。这里区分的是四种职责，实现时可以共享部分网络。

下文假设回答直接从 $\pi_{\mathrm{old}}$ 的原始分布中采样。若在生成时调整温度或采用 top-p 采样，就需要根据实际采样分布计算或校正概率比。例如，top-p 会将候选集之外的 token 概率置零。

<span id="32-从序列奖励到-advantage"></span>

<span id="32-序列奖励与-token-优势估计"></span>

<span id="32-回答末尾的奖励怎样影响前面的-token"></span>

### 3.2 从完整回答的评分推导各个 token 的优势估计

第 2.2 节的目标由两部分组成。完整回答的评分只需在末尾计入一次，整条回答的对数概率差则可以按第 1 节的公式拆成各个 token 的对数概率差。这样，我们就能把同一个目标分解到每一步。

本文将回答中的 token 从 $t=1$ 编号至 $T$，终止状态记为 $s_{T+1}$，比[通用强化学习篇](/posts/2024-04-30-deep-reinforcement-learning/#13-折扣回报与优化目标)的下标多 1。这里采用无折扣设定，即 $\gamma=1$。

将第 $t$ 步的对数概率差 $d_t$ 乘以 $-\beta$，再用指示函数 $\mathbf 1_{\{t=T\}}$ 控制只在最后一步加上奖励模型的评分，得到每个位置的奖励：

$$
\begin{aligned}
d_t&=\log\frac{\pi_{\mathrm{old}}(y_t\mid s_t)}{\pi_{\mathrm{ref}}(y_t\mid s_t)},\\
\widetilde r_t&=-\beta d_t+\mathbf 1_{\{t=T\}}r_\phi(x,y).
\end{aligned}
$$

根据第 1 节的链式法则，逐步累加 $d_t$ 就能得到整条回答的对数概率差。因此各步奖励之和为：

$$
\begin{aligned}
\sum_{t=1}^{T}\widetilde r_t&=r_\phi(x,y)-\beta\sum_{t=1}^{T}d_t\\
&=r_\phi(x,y)-\beta\log\frac{\pi_{\mathrm{old}}(y\mid x)}{\pi_{\mathrm{ref}}(y\mid x)}.
\end{aligned}
$$

对旧策略生成的回答求期望，最后一项中的对数概率比就对应旧策略相对于参考模型的 KL 散度。再对问题分布求期望，得到的正是第 2.2 节的目标值 $J(\theta_{\mathrm{old}})$。

具体到图中的回答 A，奖励模型给出了 2 分，$\beta=0.2$。分别计算两个位置的偏移项和奖励：

| 位置 | 旧策略概率 | 参考模型概率 | 偏移项 $-\beta\log(\pi_{\mathrm{old}}/\pi_{\mathrm{ref}})$ | 该位置的奖励 |
|---|---:|---:|---:|---:|
| 第 1 个 token | 0.4 | 0.2 | $-0.2\log 2\approx-0.1386$ | $-0.1386$ |
| 第 2 个 token | 0.3 | 0.6 | $-0.2\log(1/2)\approx0.1386$ | $0.1386+2=2.1386$ |

第一项扣去的 0.1386 分恰好由第二项补回。因为虽然两个模型在每一步给出的概率不同，生成整条回答的概率却相同，都是 $0.4\times0.3=0.2\times0.6=0.12$。因此，这条回答的总回报仍然是 2 分。

**从每步奖励到优势估计**

第一个 token 的奖励是 $-0.1386$，但选择它后还会生成结束标记，获得 $2.1386$ 的奖励。评价这次选择，要比较的是包含后续奖励的预期回报 $Q^\pi(s_t,a_t)$，以及从同一前缀出发、按当前策略选择下一个 token 的平均回报 $V^\pi(s_t)$。两者的差就是动作优势 $A^\pi(s_t,a_t)$。

在训练中，Critic 给出生成前的估值 $V_{\mathrm{old}}(s_t)$。生成一个 token 后，我们已知这一步的奖励，再加上下一位置的估值，就有了对回报的新估计。新旧两个估计之差称为时序差分（TD）误差：

$$
\delta_t=\widetilde r_t+V_{\mathrm{old}}(s_{t+1})-V_{\mathrm{old}}(s_t).
$$

如果只用当前的 TD 误差，第一步能利用的后续信息全部来自 Critic 的预测。为了让最后实际得到的评分也影响第一步，可以把后面各步的 TD 误差加权累加。这就是广义优势估计（GAE）。当 $\gamma=1$ 时，可以从末尾向前递推：

$$
\widehat A_t=\delta_t+\lambda\widehat A_{t+1},
\qquad \widehat A_{T+1}=0.
$$

假设 Critic 在两个位置的估值分别为 0.5 和 0.8。生成结束标记后，回答终止，$V_{\mathrm{old}}(s_3)=0$。取 $\lambda=1$，从最后一步开始计算：

| 位置 | TD 误差 | 优势估计 |
|---|---:|---:|
| 结束标记 | $2.1386+0-0.8=1.3386$ | $1.3386$ |
| 回答内容 | $-0.1386+0.8-0.5=0.1614$ | $0.1614+1.3386=1.5$ |

首个 token 的优势估计可以拆成两部分。生成内容后，预期回报提高了 0.1614 分。生成结束标记后，实际结果又比此前预计的高出 1.3386 分。两者相加，正好等于整条回答的实际回报减去最初的估值，即 $2-0.5=1.5$。参数 $\lambda$ 的取值范围是 $[0,1]$。若取 $\lambda=0$，第一步只使用自己的 TD 误差 0.1614。取中间值时，后续误差按距离逐步衰减。

如果任务规定达到长度上限即结束，后续价值为零。如果只是采样提前停止，就要用截断位置的估值补足未观测到的后续回报。两种情况都应在本条回答的边界停止递推，以免混入 padding 或下一条回答。

如果使用折扣因子，TD 误差中下一状态的估值要乘以 $\gamma$，递推系数则变为 $\gamma\lambda$。完整推导见[强化学习基础](/posts/2024-04-30-deep-reinforcement-learning/#3510-从-td-error-到-gae)和 [GAE 原论文](https://arxiv.org/abs/1506.02438)。

<span id="33-ppo-clipping-限制的是什么"></span>

<span id="33-ppo-概率比与裁剪目标"></span>

### 3.3 PPO 的 token 概率比与裁剪目标

首个 token 的优势估计为 1.5，说明这次选择的表现高于预期，应该提高它的概率。为了控制同一批样本被反复使用时的更新幅度，PPO 会比较当前策略与旧策略在同一前缀下生成同一个 token 的概率：

$$
\begin{aligned}
\rho_t(\theta)&=\frac{\pi_\theta(y_t\mid s_t)}{\pi_{\mathrm{old}}(y_t\mid s_t)}\\
&=\exp\!\bigl(\log\pi_\theta(y_t\mid s_t)\\
&\qquad-\log\pi_{\mathrm{old}}(y_t\mid s_t)\bigr).
\end{aligned}
$$

PPO-Clip 将原始概率比和裁剪后的概率比分别乘以优势估计，取两者中较小的结果 $u_{b,t}$。只有回答中的有效位置参与计算，记为 $m_{b,t}=1$。将这些位置的贡献相加后除以有效 token 总数 $N=\sum_{b,t}m_{b,t}$，再取负号，就得到优化器要最小化的损失。

$$
\begin{aligned}
\bar\rho_{b,t}&=\operatorname{clip}(\rho_{b,t},1-\epsilon,1+\epsilon),\\
u_{b,t}&=\min(\rho_{b,t}\widehat A_{b,t},\bar\rho_{b,t}\widehat A_{b,t}),\\
\mathcal L_{\mathrm{actor}}&=-\frac{1}{N}\sum_{b,t:m_{b,t}=1}u_{b,t}.
\end{aligned}
$$

取 $\epsilon=0.2$，裁剪区间为 $[0.8,1.2]$。固定旧策略概率 0.4 和第一步的优势估计 1.5，只改变当前策略的概率，比较该位置对目标的贡献。为了便于观察，下表暂时不取损失前面的负号。

| 当前概率 | 新旧概率比 | 未裁剪的目标 | 最终采用的目标 |
|---:|---:|---:|---:|
| 0.40 | 1.0 | $1.0\times1.5=1.5$ | 1.5 |
| 0.48 | 1.2 | $1.2\times1.5=1.8$ | 1.8 |
| 0.56 | 1.4 | $1.4\times1.5=2.1$ | 1.8 |

当概率从 0.4 提高到 0.48，这个位置对目标的贡献增大了 0.3。进一步提高到 0.56，贡献仍然是 1.8，因此这个位置不再提供继续提高概率的梯度。

若优势为负，方向恰好相反。例如 $\widehat A=-2$ 时，降低概率比有利于提高目标值。概率比降至 0.6，目标为 $\min(-1.2,-1.6)=-1.6$。如果反而升至 1.4，目标为 $\min(-2.8,-2.4)=-2.8$。取最小值保留了对错误更新方向的惩罚。

裁剪改变了这条样本给出的梯度，其他样本仍在影响同一个网络。因此实际概率比可以越过裁剪区间。分段图解和两种平均方式的换算见[通用 PPO 推导](/posts/2024-04-30-deep-reinforcement-learning/#24-ppo)，裁剪目标见 [PPO 原论文 §3](https://arxiv.org/abs/1707.06347)。

```python
def ppo_actor_loss(new_logp, old_logp, advantage, response_mask, eps=0.2):
    # All tensors: [B, L - 1], aligned with the selected next token.
    valid = response_mask.bool()
    if not valid.any():
        raise ValueError("No response tokens")
    ratio = (new_logp[valid] - old_logp.detach()[valid]).exp()
    adv = advantage.detach()[valid]
    unclipped = ratio * adv
    clipped = ratio.clamp(1.0 - eps, 1.0 + eps) * adv
    return -torch.minimum(unclipped, clipped).mean()
```

代码中的 `detach()` 将旧策略的对数概率和优势估计视为常数，只有当前策略的对数概率参与 Actor 的反向传播。Critic 另有自己的训练目标 $\widehat R_t=\widehat A_t+V_{\mathrm{old}}(s_t)$，在有效回答位置上最小化预测值与目标之间的均方误差。上例中两个位置的目标分别为 $1.5+0.5=2$ 和 $1.3386+0.8=2.1386$。

再对照首个 token 的三组概率。在新策略概率为 0.48 时，PPO 使用 $0.48/0.4=1.2$ 衡量本轮变化。计算这批数据的偏移项时，使用的却是采样时的 $0.4/0.2=2$。这两个比值的分母分别是旧策略和固定参考模型，衡量的变化也不同。通用强化学习篇中的 PPO KL 惩罚同样比较本轮新旧策略，可以单独设置系数。

## 4. DPO：直接从偏好对更新语言模型

回到最初的偏好标注 $(x,\text{A},\text{B})$。前面用了两个阶段，先学习给完整回答评分，再利用评分更新语言模型。如果能直接用语言模型的生成概率表示 A、B 之间的奖励差，就可以省去单独训练奖励模型这一步。这正是直接偏好优化（DPO）的思路。

![同一问题下，标注者更认可回答 A。左侧的 RLHF 用这条标注训练奖励模型，右侧的 DPO 直接比较当前策略与参考模型生成 A、B 的概率比。](/images/llm-series/dpo-rlhf-comparison-annotated.svg)

两边用的是同一份偏好标注，区别在于更新语言模型时用哪些回答。左侧的 PPO 需要不断生成新回答，交给训练好的奖励模型评分。右侧的离线 DPO 则始终使用标注时已有的 A 和 B。

要理解右侧的概率比为什么可以代替奖励模型，我们需要反过来思考第 2.2 节的问题。已知奖励时，最优策略会给每条回答分配多大的概率？如果知道了最优策略，能否再从这些概率还原两条回答的奖励差？

<span id="41-kl-正则目标的最优分布"></span>

<span id="41-加上-kl-正则后最优回答分布是什么"></span>

### 4.1 求解带 KL 正则的最优回答分布

对于给定的问题 $x$，固定奖励函数 $r(x,y)$ 和参考策略 $\pi_{\mathrm{ref}}$。暂时不考虑神经网络的参数限制，直接在所有允许的回答分布中求解第 2.2 节的优化问题：

$$
\max_\pi\mathbb E_{y\sim\pi(\cdot\mid x)}
\left[r(x,y)-\beta\log\frac{\pi(y\mid x)}{\pi_{\mathrm{ref}}(y\mid x)}\right].
$$

观察括号里的两项。将奖励 $r(x,y)$ 写成 $\beta\log e^{r(x,y)/\beta}$，就可以把奖励和 KL 惩罚合并到同一个对数中。整理后得到

$$
\begin{aligned}
&r(x,y)-\beta\log\frac{\pi(y\mid x)}{\pi_{\mathrm{ref}}(y\mid x)}\\
{}={}&\beta\log\frac{\pi_{\mathrm{ref}}(y\mid x)e^{r(x,y)/\beta}}{\pi(y\mid x)}.
\end{aligned}
$$

分子正是参考概率乘以奖励决定的权重。要让它成为一个概率分布，还需要除以所有回答对应的权重之和 $Z(x)$。这里假设 $\beta>0$、$Z(x)$ 有限，且策略只在参考模型赋予正概率的回答中分配概率。

$$
\begin{aligned}
Z(x)&=\sum_y\pi_{\mathrm{ref}}(y\mid x)e^{r(x,y)/\beta},\\
\pi^*(y\mid x)&=\frac{\pi_{\mathrm{ref}}(y\mid x)e^{r(x,y)/\beta}}{Z(x)}.
\end{aligned}
$$

例如，假设只有两个候选回答，参考概率为 $(0.5,0.5)$，奖励为 $(\log3,0)$，$\beta=1$。重新加权后得到 $(1.5,0.5)$，归一化常数 $Z=2$，所以 $\pi^*=(0.75,0.25)$。

这个分布之所以是最优解，可以从刚才合并的对数项看出来。分子现在可以写成 $Z(x)\pi^*(y\mid x)$。将它代回目标，对 $\pi$ 取期望后，与 $y$ 无关的 $\beta\log Z(x)$ 保持不变，剩余项恰好为负的 KL 散度乘以 $\beta$：

$$
J_x(\pi)=\beta\log Z(x)-\beta D_{\mathrm{KL}}(\pi\|\pi^*).
$$

对于给定的问题和奖励函数，第一项是常数。第二项至多为 0，在 $\pi=\pi^*$ 时恰好取到 0，因此 $\pi^*$ 就是使目标最大的回答分布。

<span id="42-同一-prompt-的归一化项怎样消掉"></span>

### 4.2 用奖励差推导 DPO 损失

对最优策略的表达式取对数并移项，就可以用策略与参考模型的概率比表示奖励：

$$
r(x,y)=\beta\log\frac{\pi^*(y\mid x)}{\pi_{\mathrm{ref}}(y\mid x)}+\beta\log Z(x).
$$

看起来，要恢复一个回答的奖励，仍然需要知道所有可能回答的概率和奖励，才能计算 $Z(x)$。但第 2.1 节的偏好损失只用到了**同一个问题下的奖励差**。A 和 B 的奖励都包含相同的 $\beta\log Z(x)$，两式相减后这一项就抵消了。

现在用可训练的语言模型 $\pi_\theta$ 表示待拟合的最优策略。分别计算当前策略和参考模型对 A、B 的对数概率差，再从前者中减去后者，将结果记为 $\Delta_\theta$：

$$
\begin{aligned}
&\Delta_\theta(x,y_w,y_l)\\
&=\left[\log\pi_\theta(y_w\mid x)-\log\pi_\theta(y_l\mid x)\right]\\
&\quad-\left[\log\pi_{\mathrm{ref}}(y_w\mid x)-\log\pi_{\mathrm{ref}}(y_l\mid x)\right].
\end{aligned}
$$

现在两个回答的奖励差就是 $\beta\Delta_\theta$。把它代回第 2.1 节的 Bradley–Terry 偏好模型，得到

$$
\mathcal L_{\mathrm{DPO}}
=-\mathbb E_{(x,y_w,y_l)\sim\mathcal D}
\left[\log\sigma\!\left(\beta\Delta_\theta\right)\right].
$$

这个目标只用到四个序列概率。沿用第 3.2 节的数值，假设当前策略和参考模型生成 A 的概率都是 0.12，生成 B 的概率分别为 0.03 和 0.06。按模型分行，就能直接对照公式中的两个方括号。

| 模型 | A 的概率 | B 的概率 | A 与 B 的概率比 | 对数概率差 |
|---|---:|---:|---:|---:|
| 当前策略 | 0.12 | 0.03 | $0.12/0.03=4$ | $\log4$ |
| 参考模型 | 0.12 | 0.06 | $0.12/0.06=2$ | $\log2$ |

当前策略生成 A 相对于 B 的概率比是参考模型的两倍，所以 $\Delta_\theta=\log4-\log2=\log2\approx0.6931$。取 $\beta=0.5$，得到 DPO 损失 $-\log\sigma(0.5\log2)\approx0.5348$。

实现时，两条回答在参考模型下都必须有正概率，两个模型也要使用一致的分词方式、对话模板和回答边界。推导细节见 [DPO 原论文 §4 与附录 A](https://arxiv.org/html/2305.18290v3#S4)。

这里的 $\beta$ 仍是原始目标中 KL 惩罚的系数。第 4.1 节从奖励求概率时，需要用 $r/\beta$ 计算指数权重。第 4.2 节从概率反推奖励差时，则需要乘回 $\beta$。实际训练后的 KL 散度还取决于训练数据、步数和学习率。

<span id="43-最小-dpo-损失与方向检查"></span>

<span id="43-dpo-损失实现与梯度方向"></span>

<span id="43-实现-dpo-损失检查更新方向"></span>

### 4.3 DPO 损失的实现与梯度方向验证

```python
def dpo_loss(policy_chosen, policy_rejected,
             reference_chosen, reference_rejected, beta=0.5):
    # Each input: [B], SUM of response token log-probabilities.
    policy_gap = policy_chosen - policy_rejected
    reference_gap = (reference_chosen - reference_rejected).detach()
    preference_logit = beta * (policy_gap - reference_gap)
    return -F.logsigmoid(preference_logit).mean()


# 上表中的四个概率，顺序与函数参数一致
logps = torch.tensor([[0.12], [0.03], [0.12], [0.06]]).log()
print(round(dpo_loss(*logps).item(), 4))  # 0.5348
```

代码中 `policy_gap` 和 `reference_gap` 分别对应上表的 $\log4$ 和 $\log2$。传给函数的四个输入都是完整回答的对数概率，实际训练时可用第 1.1 节的函数逐 token 计算，再沿序列维度求和。参考模型在 `torch.no_grad()` 下完成前向计算，当前策略则需要保留计算图，调用 `loss.backward()` 和 `optimizer.step()` 更新参数。

记 $z=\beta\Delta_\theta$，则一对偏好样本的损失为 $-\log\sigma(z)$，它对 $\Delta_\theta$ 的导数为

$$
\frac{\partial\mathcal L}{\partial\Delta_\theta}
=-\beta\sigma(-\beta\Delta_\theta)<0.
$$

这个导数始终为负，增大 $\Delta_\theta$ 就能降低损失。可以用上面的数据做一次检查。若当前策略与参考模型完全相同，$\Delta_\theta=0$，损失为 $\log2\approx0.6931$。表中 A 的概率仍为 0.12，只是 B 的概率从 0.06 降至 0.03，损失就降到了 0.5348。

因此，即使观察到偏好损失下降，也要进一步检查 A 和 B 各自的概率。**降低落选回答的概率，同样可以改善 DPO 的训练目标。**

<span id="44-dpo-省去了什么又没有省去什么"></span>

<span id="44-离线-dpo-的训练流程与数据要求"></span>

<span id="44-离线-dpo-怎样训练需要哪些数据"></span>

### 4.4 离线 DPO 的数据覆盖与评估

标准离线 DPO 无需在训练中反复生成新回答，但它能学到哪些区别，取决于数据里实际比较过哪些回答。假设每个负例都像「云掉下来就是雨」一样，既不准确又特别短，模型只根据长度也可能在训练集上取得很高的偏好准确率。

更有区分度的评估方法，是让模型比较长度相近、只有解释细节不同的两条回答，检验它是否仍能选出更准确的一条。整理数据时记录偏好来自人工比较还是模型判断，并按问题划分训练集和评估集。同一个问题下的所有回答都应放进同一集合，避免模型在评估时再次见到训练过的问题。

<span id="5-实现前的核对清单"></span>

<span id="5-写训练代码时要检查什么"></span>

## 5. 偏好训练中的实现与评估检查

接入训练代码时，可以先固定一个很小的批次，逐项验证上面的计算，再开始更新参数。

| 检查项 | 预期结果 |
|---|---|
| 回答边界 | 问题和 padding 不计入损失。检查首个回答 token、结束标记、多轮助手回复边界和截断后的空回答，确保 GAE 不跨样本递推 |
| PPO 概率比 | 在前向设置和采样分布一致、参数尚未更新时，新旧策略的概率比应为 1 |
| DPO 初始损失 | 当前策略与参考模型完全相同时，每条偏好对的损失都应接近 0.6931 |
| 梯度传播 | PPO 的旧策略概率、优势和回报目标不参与反向传播。DPO 只更新当前策略，固定参考模型的参数没有梯度 |

使用 `log_softmax` 和 `logsigmoid` 可以减少直接计算极小概率的数值误差。训练开始后，除了跟踪奖励、KL 散度和回答长度，还可以用相同的独立问题对照训练前后的回答，检验损失的改善是否体现在实际任务上。

关于训练配置和通用策略梯度的推导，可以分别参考 [SFT 训练实战](/posts/2026-06-16-llm-mem-opt-5-sft/) 和 [Deep Reinforcement Learning](/posts/2024-04-30-deep-reinforcement-learning/)。

## 参考资料

- Ouyang et al., [Training language models to follow instructions with human feedback](https://arxiv.org/abs/2203.02155), 2022
- Schulman et al., [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347), 2017
- Schulman et al., [High-Dimensional Continuous Control Using Generalized Advantage Estimation](https://arxiv.org/abs/1506.02438), 2015 / ICLR 2016
- Rafailov et al., [Direct Preference Optimization: Your Language Model is Secretly a Reward Model](https://arxiv.org/abs/2305.18290), 2023

学习时也参考了 [Umar Jamil 的 RLHF 课程](https://www.youtube.com/watch?v=qGyFrqc34yc)。

<details class="image-credits" data-pagefind-ignore>
<summary>配图来源与许可</summary>

两幅图均根据本文算例绘制，参考资料与原图如下。

1. Nathan Lambert，[RLHF Book：Policy Gradients](https://rlhfbook.com/c/11-policy-gradients)，基于 Hugging Face RLHF 教程的[流程图](/images/llm-series/sourced/rlhfbook-overview.png)（[CC BY-NC-SA 4.0](/images/llm-series/sourced/rlhfbook-license-chapters.txt)）。
2. [Rafailov 等，DPO 论文 Figure 1](https://arxiv.org/html/2305.18290v3#S1.F1)，[原图](/images/llm-series/sourced/dpo-rlhf-comparison.png)（[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)）。

</details>
