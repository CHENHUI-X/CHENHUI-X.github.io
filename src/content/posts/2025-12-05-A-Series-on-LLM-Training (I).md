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

同样是回答「雨是怎么形成的」，模型有时会解释水汽如何凝结成水滴，有时却只说「云掉下来就是雨」。要让模型更倾向于给出前一种回答，我们可以提供一条准确的示范答案，也可以让标注者比较两条回答，指出哪一条解释得更好。

前一种数据常用于监督微调（SFT），模型通过学习示范答案来掌握任务要求。后一种数据记录的是人对不同回答的相对偏好。在完成 SFT 后，如何利用这些比较结果进一步优化语言模型，是本文要讨论的问题。

经典的基于人类反馈的强化学习（RLHF）流程先用偏好数据训练奖励模型，再由奖励模型为新生成的回答评分，最后使用 PPO 等算法更新语言模型。直接偏好优化（DPO）则利用同一问题下的两个回答及其偏好标签，直接构造语言模型的训练损失。两种方法的数据来源和训练过程如下表所示。

| 训练环节 | 数据来源 | 主要任务 | 输出 |
|---|---|---|---|
| 监督微调（SFT） | 人工编写的示范回答 | 学习根据问题生成示范回答 | 初始语言模型 |
| 偏好标注 | 模型针对同一问题生成的多条回答 | 标注者比较回答质量 | 「A 优于 B」等偏好标签 |
| RLHF 中的奖励建模 | 已标注的偏好对 | 学习对完整回答评分 | 奖励模型 |
| RLHF 中的 PPO 训练 | 当前策略生成的新回答 | 结合奖励模型评分、参考模型概率和 Critic 估值更新策略 | 经过偏好优化的语言模型 |
| 离线 DPO 训练 | 已标注的偏好对 | 比较当前策略与参考模型对两条回答的相对偏好 | 经过偏好优化的语言模型 |

下文将以同一条「A 优于 B」的标注为例，分别推导两种方法的训练目标。由于语言模型逐个预测 token，而偏好标注针对的是完整回答，我们先从单个 token 的条件概率出发，计算整条回答的生成概率。

关于策略梯度与 GAE 的推导，可以参考[通用强化学习](/posts/2024-04-30-deep-reinforcement-learning/)。数据整理、LoRA、packing 和训练显存的相关内容收录在 [SFT 训练实战](/posts/2026-06-16-llm-mem-opt-5-sft/)，系列目录见 [LLM 知识体系导航](/posts/2026-06-03-llm-knowledge-map/)。

下文用 $x$ 表示问题（prompt），$y=(y_1,\ldots,y_T)$ 表示回答，$\pi_\theta$ 表示参数为 $\theta$ 的语言模型。所有 $\log$ 都取自然对数。

<span id="1-sft先学会模仿示范答案"></span>

<span id="1-sft-与回答的序列概率"></span>

<span id="1-从单个-token-的概率算到整条回答"></span>

## 1. 从 token 的条件概率推导完整回答的生成概率

SFT 通常采用 teacher forcing 的训练方式，即给定问题和示范回答中已有的前缀，让模型预测下一个 token。模型在每个位置为词表中的候选 token 输出一组分数（logits），经过 softmax 后得到相应的概率分布。

假设示范回答中的下一个 token 是「水」，模型预测该 token 的概率为 $0.2$，则这个位置的损失为 $-\log0.2\approx1.609$。当预测概率提高到 $0.8$ 时，损失就降至约 $0.223$。训练时，反向传播计算损失对各个参数的梯度，优化器据此调整参数。

由于每个 token 的生成概率都以问题 $x$ 和此前的回答 $y_{<t}$ 为条件，根据概率的链式法则，将这些条件概率相乘即可得到整条回答的生成概率。长序列中连续相乘容易导致数值下溢，因此实际计算时通常取对数，将乘法转化为加法：

$$
\log\pi_\theta(y\mid x)
=\sum_{t=1}^{T}\log\pi_\theta(y_t\mid x,y_{<t}).
$$

比如一条回答有两个 token，第一个的概率是 $0.5$，给定第一个 token 后，第二个的概率是 $0.2$。整条回答的概率就是 $0.5\times0.2=0.1$，对数概率是 $\log0.5+\log0.2=\log0.1$。

本文只计算回答部分的对数概率，包括数据格式中约定计入的结束标记。问题作为模型输入参与预测，问题本身和用于补齐长度的 padding 都不计入回答得分。具体做法见 [SFT 数据与损失范围](/posts/2026-06-16-llm-mem-opt-5-sft/#13-shiftpadding-mask-和-response-mask-各管什么)。

<span id="11-从-logits-取出正确的-token-log-probability"></span>

### 1.1 从 logits 计算目标 token 的对数概率

假设一个批次包含 $B$ 条样本，每条样本由问题和回答拼接而成，并统一补齐到长度 $L$。设词表大小为 $V$，则模型输出 logits 的形状为 $[B,L,V]$，标签张量 labels 的形状为 $[B,L]$。回答位置的标签保留原始 token ID，问题和 padding 对应的标签设为 `-100`。由于位置 $i$ 的 logits 预测的是位置 $i+1$ 的 token，计算时需要将预测结果与标签错开一位。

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

函数返回逐个 token 的对数概率和有效位置掩码，两个张量的形状都是 $[B,L-1]$。由于 `-100` 超出了词表的索引范围，代码先将这些标签替换为合法 ID，调用 `gather` 取出相应的对数概率，再将忽略位置的结果清零。这个替换只针对标签，模型前向计算仍使用原始输入 token 和 attention mask。

对齐标签时还要注意序列边界。模型需要利用问题末尾或起始标记（BOS）所在位置的输出来预测首个回答 token，因此回答之前至少要保留一个输入位置。截断序列后，还应检查每条样本是否仍有有效的回答 token。

PPO 需要逐个计算采样 token 的新旧概率比，因此保留各个位置的对数概率。原始 DPO 使用整条回答的对数概率，需要沿这个张量的最后一维**求和**。如果改为取均值，就会额外按回答长度归一化，从而改变训练目标。

<span id="2-奖励模型把偏好变成可优化的分数"></span>

<span id="2-奖励模型与-kl-正则"></span>

## 2. 从偏好标注到带 KL 正则的奖励目标

<span id="21-偏好对与奖励损失"></span>

<span id="21-用两条回答的偏好训练奖励模型"></span>

### 2.1 利用成对偏好训练奖励模型

对于同一个问题 $x$，将标注者更偏好的回答记为 $y_w$（chosen），另一条回答记为 $y_l$（rejected），就得到一条偏好数据 $(x,y_w,y_l)$。

例如，问题 $x$ 是「用一句话解释雨是怎么形成的」，模型给出两条回答：

- 回答 A：水汽遇冷凝结成水滴，水滴变大后落下来。
- 回答 B：云掉下来就是雨。

假设标注者认为 A 对降雨过程的解释更准确，则记录为 $(x,\text{A},\text{B})$。这条标注只给出了两条回答的相对顺序，并没有说明它们的质量相差多少。

奖励模型 $r_\phi$ 分别以 $(x,\text{A})$ 和 $(x,\text{B})$ 作为输入，输出两个标量分数。为了将分数与偏好标签联系起来，可以采用 Bradley–Terry 模型，将两个分数之差映射为标注者选择 A 的概率。训练时，先计算每条偏好标注在该模型下的负对数似然，再对偏好数据集 $\mathcal D$ 求平均，就得到奖励模型的训练损失：

$$
P_\phi(y_w\succ y_l\mid x)
=\sigma\!\left(r_\phi(x,y_w)-r_\phi(x,y_l)\right),
\qquad \sigma(z)=\frac{1}{1+e^{-z}},
$$

$$
\mathcal L_{\mathrm{RM}}
=-\mathbb E_{(x,y_w,y_l)\sim\mathcal D}
\left[\log\sigma\!\left(r_\phi(x,y_w)-r_\phi(x,y_l)\right)\right].
$$

假设奖励模型给 A 打 2 分，给 B 打 1 分。分差是 1，模型预测 A 胜出的概率为 $\sigma(1)\approx0.731$，这条样本的损失为 $-\log\sigma(1)\approx0.313$。如果两条回答同分，概率就只有 0.5，损失升到 $\log2\approx0.693$。实现时用 `-F.logsigmoid(chosen_reward - rejected_reward).mean()`，比先算 sigmoid 再取对数更稳定。

为了理解这个损失如何影响模型的评分，可以暂时将 A 和 B 的分数视为两个独立变量，分别计算这条样本的损失对两个分数的偏导数：

$$
\frac{\partial\mathcal L_{\mathrm{RM}}}{\partial r_\phi(x,\text{A})}
=\sigma(1)-1\approx-0.269,\qquad
\frac{\partial\mathcal L_{\mathrm{RM}}}{\partial r_\phi(x,\text{B})}
=1-\sigma(1)\approx0.269.
$$

两个偏导数的符号相反，沿负梯度方向更新会倾向于扩大 A 相对 B 的分差。实际训练时，两次前向计算共享同一组参数 $\phi$，因此两个分数也可能同时下降。例如，A 和 B 的得分分别从 2 分和 1 分降至 1.8 分和 0.5 分，分差却从 1 分增至 1.3 分，损失也随之下降。

由于损失只取决于分差，给同一问题下的所有回答加上相同的分数，损失完全不变。这也解释了为什么仅凭成对偏好训练出的奖励模型，通常缺少跨问题比较绝对分数的统一基准。

实现时，通常在 Transformer 的序列表示上接一个输出标量的预测头（scalar head）。奖励模型训练完成后，在 PPO 阶段冻结其参数，用它为新生成的完整回答评分。这样，即使标注者没有逐条比较这些新回答，策略也能从中获得训练信号。各阶段的分工可以参阅 [InstructGPT 原论文 §3.1](https://arxiv.org/abs/2203.02155)。

<span id="22-为什么还需要固定参考模型"></span>

### 2.2 利用固定参考模型约束策略偏移

如果只追求奖励模型给出的高分，语言模型可能逐渐学会利用评分器的偏差，例如堆砌看似专业却无助于解释问题的术语。为此，可以用 KL 散度衡量当前策略与固定参考模型之间的差异，并在期望奖励中扣除相应的惩罚。参考模型 $\pi_{\mathrm{ref}}$ 通常使用冻结的 SFT 检查点，优化目标为

$$
J(\theta)=\mathbb E_{x\sim\mathcal D_x}\left[
\mathbb E_{y\sim\pi_\theta(\cdot\mid x)}r_\phi(x,y)
-\beta D_{\mathrm{KL}}\!\left(
\pi_\theta(\cdot\mid x)\,\|\,\pi_{\mathrm{ref}}(\cdot\mid x)
\right)\right],\qquad \beta>0.
$$

其中，$\mathcal D_x$ 表示问题的分布。这里计算的是**当前策略相对于参考策略的 KL 散度**，因此在给定问题 $x$ 后，应当对当前策略生成的回答求期望：

$$
D_{\mathrm{KL}}(\pi_\theta\|\pi_{\mathrm{ref}})
=\mathbb E_{y\sim\pi_\theta}
\left[\log\pi_\theta(y\mid x)-\log\pi_{\mathrm{ref}}(y\mid x)\right].
$$

只要策略给某个回答正概率，参考模型也应给它正概率，否则这一方向的 KL 会无穷大。更多边界条件见 [KL 散度](/posts/2024-04-19-kullback-leibler-divergence/)。

对于某一条回答，如果参考模型生成它的概率更高，对应的对数概率差就是负数。KL 散度的非负性来自对所有可能回答按当前策略的概率加权求和。奖励尺度固定时，$\beta$ 越大，策略偏离参考模型的代价就越高。回答的准确性仍需通过独立评估来衡量。

<span id="3-ppo让奖励影响逐-token-的生成"></span>

## 3. PPO 的 token 级策略更新

<span id="31-四种角色和一次-rollout"></span>

<span id="31-策略参考模型奖励模型与-critic"></span>

### 3.1 PPO 训练中各个模型的分工

以「雨是怎么形成的」为例，当模型已经生成「水汽遇冷」时，选择下一个 token 就构成了一次决策。对应到[通用强化学习篇](/posts/2024-04-30-deep-reinforcement-learning/#12-状态动作和一段经历)中的状态和动作，问题与已生成的回答前缀构成状态 $s_t=(x,y_{<t})$，下一个 token 对应动作 $a_t=y_t$，而语言模型 $\pi_\theta$ 给出各个候选动作的概率分布。

![PPO 两步算例：回答内容和结束标记的奖励分别为 −0.1386 和 2.1386，两步的累计回报分别为 2 和 2.1386，优势估计分别为 1.5 和 1.3386](/images/llm-series/rlhfbook-overview-annotated.svg)

为了说明各个模型如何配合，图中将回答 A 的生成过程简化为两步，先生成回答内容，再生成结束标记。策略模型（Actor）负责生成回答，固定的参考模型则在相同前缀下计算**同一个 token** 的条件概率。两者的对数概率之差乘以 $-\beta$，就是图中蓝色的偏移项。奖励模型对完整回答给出的 2 分（橙色）只计入最后一步。

Critic 估计的是每一步生成前的状态价值 $V_\psi(s_t)$。例如，生成首个 token 前，Critic 预计这条回答的总回报为 0.5 分。虽然第一步的奖励为负，但两步奖励之和为 2 分，比预期高出 1.5 分。这就是图中 $\gamma=\lambda=1$ 时首个 token 的优势估计。第 3.2 节将推导每一步的计算过程。

每轮采样（rollout）结束后，训练程序保存各个位置的策略对数概率、参考模型对数概率和 Critic 估值，供随后几轮小批量更新使用。采集下一批数据时，旧策略 $\pi_{\mathrm{old}}$ 更新为新的采样策略，参考模型 $\pi_{\mathrm{ref}}$ 和奖励模型则在整个 PPO 阶段保持冻结。上述四个角色可以共享部分网络。

下文假设回答直接从 $\pi_{\mathrm{old}}$ 的原始分布中采样。若在生成时调整温度或采用 top-p 采样，就需要根据实际采样分布计算或校正概率比。例如，top-p 会将候选集之外的 token 概率置零。

<span id="32-从序列奖励到-advantage"></span>

<span id="32-序列奖励与-token-优势估计"></span>

<span id="32-回答末尾的奖励怎样影响前面的-token"></span>

### 3.2 从完整回答的评分推导各个 token 的优势估计

奖励模型只有在回答生成完毕后才能给出评分，而策略更新需要评价每一步选择。为此，我们先将正则化回报分解为各个位置的奖励，再从回答末尾向前递推，估计每个 token 的优势。

本文将回答中的 token 从 $t=1$ 编号至 $T$，终止状态记为 $s_{T+1}$。与[通用强化学习篇](/posts/2024-04-30-deep-reinforcement-learning/#13-折扣回报与优化目标)相比，这里的下标向后移动了一位，同时采用无折扣设定，即 $\gamma=1$。

对于第 $t$ 个 token，将旧策略与参考模型给出的对数概率之差乘以 $-\beta$，作为该位置的偏移项。只有最后一个有效 token 还要加上完整回答的评分 $r_\phi(x,y)$。下式中的指示函数 $\mathbf 1_{\{t=T\}}$ 在最后一个有效位置取 1，其余位置取 0。

$$
\widetilde r_t
=-\beta\left[
\log\pi_{\mathrm{old}}(y_t\mid s_t)
-\log\pi_{\mathrm{ref}}(y_t\mid s_t)\right]
+\mathbf 1_{\{t=T\}}r_\phi(x,y).
$$

把每一步的奖励加起来，再用第 1 节的序列概率公式合并对数项，得到

$$
\sum_{t=1}^{T}\widetilde r_t
=r_\phi(x,y)-\beta\sum_{t=1}^{T}
\left[\log\pi_{\mathrm{old}}(y_t\mid s_t)-\log\pi_{\mathrm{ref}}(y_t\mid s_t)\right]
=r_\phi(x,y)-\beta\log\frac{\pi_{\mathrm{old}}(y\mid x)}{\pi_{\mathrm{ref}}(y\mid x)}.
$$

对旧策略生成的回答求期望，最后一个对数项就对应旧策略相对于参考模型的 KL 散度。再对问题分布求期望，就得到第 2.2 节中的目标值 $J(\theta_{\mathrm{old}})$。在同一批数据的多轮更新中，PPO 固定这些奖励和由此计算出的优势估计，用新旧策略的概率比构造替代目标。

假设旧策略生成了回答 A，奖励模型给出的评分为 2 分。为了便于手算，这里将回答简化为两个 token，第一个代表回答内容，第二个是结束标记。取 $\beta=0.2$，假设两个位置的条件概率如下表所示。

| 位置 | 旧策略概率 | 参考模型概率 | 偏移项 $-\beta\log(\pi_{\mathrm{old}}/\pi_{\mathrm{ref}})$ | 该位置的奖励 |
|---|---:|---:|---:|---:|
| 第 1 个 token | 0.4 | 0.2 | $-0.2\log 2\approx-0.1386$ | $-0.1386$ |
| 第 2 个 token | 0.3 | 0.6 | $-0.2\log(1/2)\approx0.1386$ | $0.1386+2=2.1386$ |

两步的偏移项恰好抵消，因为旧策略和参考模型生成整条回答的概率相同，即 $0.4\times0.3=0.2\times0.6=0.12$。若旧策略生成这条回答的概率更高，则总偏移项为负，回报低于奖励模型的评分。反之，总偏移项为正。

为了衡量某一步选择带来的额外收益，需要比较两个预期回报。$Q^\pi(s_t,a_t)$ 表示在当前前缀下选定 token $a_t$，随后按策略 $\pi$ 继续生成的预期回报。$V^\pi(s_t)$ 则从当前这一步起就按策略 $\pi$ 选择 token。两者都包含偏移项，它们的差值就是动作优势 $A^\pi(s_t,a_t)$。

训练时，可以利用采样得到的奖励和 Critic 在各个前缀上的估值 $V_{\mathrm{old}}$ 来估计优势。将当前奖励与下一状态的估值相加，得到执行当前动作后对回报的新估计。它与原先估值之差就是时序差分（TD）误差。

$$
\delta_t=\widetilde r_t+V_{\mathrm{old}}(s_{t+1})-V_{\mathrm{old}}(s_t).
$$

广义优势估计（Generalized Advantage Estimation，GAE）将当前及后续各步的 TD 误差加权求和。在 $\gamma=1$ 时，从回答末尾向前递推即可计算各个位置的优势：

$$
\widehat A_t=\delta_t+\lambda\widehat A_{t+1},
\qquad \widehat A_{T+1}=0,\qquad 0\le\lambda\le1.
$$

沿用上表中的奖励 $(-0.1386,2.1386)$，假设采样时 Critic 对两个前缀的估值分别为 $0.5$ 和 $0.8$。由于第二步生成了结束标记，回答就此终止，因此 $V_{\mathrm{old}}(s_3)=0$。

1. 最后一步：$\delta_2=2.1386+0-0.8=1.3386$。
2. 第一步：$\delta_1=-0.1386+0.8-0.5=0.1614$。
3. 取 $\lambda=1$，由后向前递推得到 $\widehat A_2=1.3386$，$\widehat A_1=0.1614+1.3386=1.5$。

这个结果也可以直接从完整回答的回报验证。生成首个 token 前，Critic 预计回报为 0.5 分，实际回报为 2 分，两者相差 1.5 分，恰好等于 $\lambda=1$ 时首个 token 的优势估计。若取 $\lambda=0$，第一步的优势估计就只包含该步的 TD 误差 0.1614。取中间值时，后续误差的权重随间隔步数按几何级数衰减。

这里还要区分任务终止和采样截断。如果任务规定达到长度上限即结束，后续价值为零。如果只是采样提前停止，回答还可以继续生成，就要用截断位置的状态价值估计后续回报。两种情况下，递推都应在当前回答的边界停止，避免将 padding 或下一条回答的奖励计入当前样本。若显式使用折扣因子，TD 误差中下一状态的估值需乘以 $\gamma$，递推系数也相应改为 $\gamma\lambda$。完整推导见[强化学习基础](/posts/2024-04-30-deep-reinforcement-learning/#3510-从-td-error-到-gae)和 [GAE 原论文](https://arxiv.org/abs/1506.02438)。

<span id="33-ppo-clipping-限制的是什么"></span>

<span id="33-ppo-概率比与裁剪目标"></span>

### 3.3 PPO 的 token 概率比与裁剪目标

有了每个位置的优势估计，PPO 还需要衡量策略更新前后，该 token 的生成概率发生了多大变化。对于相同的前缀 $s_t$ 和同一个采样 token $y_t$，定义新旧策略的概率比为

$$
\rho_t(\theta)
=\frac{\pi_\theta(y_t\mid s_t)}{\pi_{\mathrm{old}}(y_t\mid s_t)}
=\exp\!\left(\log\pi_\theta(y_t\mid s_t)-\log\pi_{\mathrm{old}}(y_t\mid s_t)\right).
$$

PPO-Clip 分别将原始概率比与裁剪后的概率比乘以优势估计，取两者中较小的结果。本文在所有有效回答位置上对该结果取平均，再取负号作为优化器要最小化的损失。掩码 $m_{b,t}=1$ 表示第 $b$ 条样本的第 $t$ 个位置参与计算，$N$ 表示有效位置总数。

$$
\mathcal L_{\mathrm{actor}}
=-\frac{1}{N}\sum_{b,t:m_{b,t}=1}
\min\!\left(
\rho_{b,t}\widehat A_{b,t},
\operatorname{clip}(\rho_{b,t},1-\epsilon,1+\epsilon)\widehat A_{b,t}
\right),
\qquad N=\sum_{b,t}m_{b,t}.
$$

沿用前面的算例，旧策略生成第一个 token 的概率为 0.4，优势估计 $\widehat A_1=1.5$。取裁剪宽度 $\epsilon=0.2$，当新策略将该 token 的概率提高到 0.48 时，概率比为 1.2，该位置对裁剪目标的贡献为 $1.2\times1.5=1.8$。如果概率继续提高到 0.56，概率比增至 1.4，目标值仍为 $\min(2.1,1.8)=1.8$。此时继续提高该 token 的概率，已经无法进一步减小该位置的损失。

当优势为负时，裁剪限制的是降低动作概率所带来的收益。假设 $\widehat A=-2$，概率比降至 0.6 时，该位置对目标的贡献为 $\min(-1.2,-1.6)=-1.6$。若概率比反而升至 1.4，目标值就会降至 $\min(-2.8,-2.4)=-2.8$。这说明提高负优势动作的概率仍然会受到惩罚。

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

更新 Actor 时，需要重新计算当前策略的对数概率并保留梯度，同时将旧策略的对数概率和优势估计视为常数。Critic 则通过最小化有效回答位置上的均方误差，拟合固定的回报目标 $\widehat R_t=\widehat A_t+V_{\mathrm{old}}(s_t)$。上例中两个位置的目标分别为 $1.5+0.5=2$ 和 $1.3386+0.8=2.1386$。

PPO 裁剪比较本轮更新前后的动作概率，奖励里的 KL 衡量当前策略偏离固定参考模型有多远。通用强化学习篇提到的 PPO KL penalty 比较的也是本轮新旧策略，可以单独设定惩罚系数。

## 4. DPO：直接从偏好对更新语言模型

再考虑最初的偏好标注 $(x,\text{A},\text{B})$。标准离线 DPO 直接利用这条数据训练语言模型。推导这一方法的关键，是将奖励模型比较的两个回答之间的分差，改写为当前策略与参考模型的对数概率之差。

![同一问题下，标注者更认可回答 A。左侧的 RLHF 用这条标注训练奖励模型，右侧的 DPO 直接比较当前策略与参考模型生成 A、B 的概率比。](/images/llm-series/dpo-rlhf-comparison-annotated.svg)

如图所示，标注者认为回答 A 对降雨过程的解释比 B 更准确。两种方法使用同一条偏好标注，但训练语言模型时，比较的对象有所不同。

- **基于 PPO 的 RLHF**（左侧绿色流程）先用偏好数据训练奖励模型，再由策略模型生成新回答。奖励模型为新回答评分，参考模型提供计算偏移项所需的概率。PPO 根据各步奖励与 Critic 的估值更新策略，更新后的策略继续生成下一批回答。
- **离线 DPO**（右侧蓝色流程）直接使用标注时已有的回答 A 和 B。假设当前策略生成 A 的概率是生成 B 的 4 倍，参考模型中这个倍数为 2，那么两组对数概率差相减就得到 $\log 4-\log 2$。第 4.2 节将说明如何用这个差值计算 DPO 损失。

<span id="41-kl-正则目标的最优分布"></span>

<span id="41-加上-kl-正则后最优回答分布是什么"></span>

### 4.1 求解带 KL 正则的最优回答分布

对于给定的问题 $x$，固定奖励函数 $r(x,y)$ 和参考策略 $\pi_{\mathrm{ref}}$。暂时不考虑神经网络的参数限制，直接在所有允许的回答分布中求解第 2.2 节的优化问题：

$$
\max_\pi\sum_y\pi(y\mid x)
\left[r(x,y)-\beta\log\frac{\pi(y\mid x)}{\pi_{\mathrm{ref}}(y\mid x)}\right].
$$

假设 $\beta>0$，并且策略只在参考模型赋予正概率的回答集合中分配概率。将每条回答的参考概率乘以奖励决定的权重 $e^{r(x,y)/\beta}$，再除以所有权重调整后的概率之和 $Z(x)$，就得到一个新的分布 $\pi^*$。这里假设归一化常数 $Z(x)$ 有限。

$$
Z(x)=\sum_y\pi_{\mathrm{ref}}(y\mid x)e^{r(x,y)/\beta},
\qquad
\pi^*(y\mid x)=\frac{\pi_{\mathrm{ref}}(y\mid x)e^{r(x,y)/\beta}}{Z(x)}.
$$

为了验证 $\pi^*$ 的最优性，可以将上式取对数，解出奖励 $r(x,y)$，再代入原目标。由于 $\log Z(x)$ 与回答 $y$ 无关，可以将它提到期望之外，其余各项恰好构成一个 KL 散度：

$$
J_x(\pi)=\beta\log Z(x)-\beta D_{\mathrm{KL}}(\pi\|\pi^*).
$$

第一项与待优化的策略 $\pi$ 无关，第二项在 $\pi=\pi^*$ 时达到最大值 0，因此 $\pi^*$ 就是这个问题的最优解。实际训练中，语言模型利用有限的偏好数据逼近这一分布。

例如，假设只有两个候选回答，参考概率为 $(0.5,0.5)$，奖励为 $(\log3,0)$，$\beta=1$。第一个回答的权重扩大为原来的 3 倍，第二个保持不变，得到 $(1.5,0.5)$。归一化常数为 $Z=2$，因此最优分布为 $\pi^*=(0.75,0.25)$。

<span id="42-同一-prompt-的归一化项怎样消掉"></span>

### 4.2 用奖励差推导 DPO 损失

对最优策略的表达式取对数并移项，就可以用策略与参考模型的概率比表示奖励：

$$
r(x,y)=\beta\log\frac{\pi^*(y\mid x)}{\pi_{\mathrm{ref}}(y\mid x)}+\beta\log Z(x).
$$

对**同一个问题 $x$** 的两条回答计算奖励差时，$\beta\log Z(x)$ 恰好抵消。用可训练的语言模型 $\pi_\theta$ 表示待拟合的最优策略，再引入 $\Delta_\theta$，衡量当前策略对两条回答的相对偏好与参考模型有多大差异：

$$
\Delta_\theta(x,y_w,y_l)
=\left[\log\pi_\theta(y_w\mid x)-\log\pi_\theta(y_l\mid x)\right]
-\left[\log\pi_{\mathrm{ref}}(y_w\mid x)-\log\pi_{\mathrm{ref}}(y_l\mid x)\right].
$$

现在两个回答的奖励差就是 $\beta\Delta_\theta$。把它代回第 2.1 节的 Bradley–Terry 偏好模型，得到

$$
\mathcal L_{\mathrm{DPO}}
=-\mathbb E_{(x,y_w,y_l)\sim\mathcal D}
\left[\log\sigma\!\left(\beta\Delta_\theta(x,y_w,y_l)\right)\right].
$$

计算 $\Delta_\theta$ 时，先在每个模型内部计算 A 与 B 的对数概率之差，再从当前策略的结果中减去参考模型的结果。两条回答在参考模型下的概率都必须为正。实现时，两个模型还需使用一致的分词方式、对话模板和回答边界。详见 [DPO 原论文 §4 与附录 A](https://arxiv.org/html/2305.18290v3#S4)。

沿用第 3.2 节的算例，当前策略和参考模型生成完整回答 A 的概率均为 0.12。再假设两个模型生成 B 的概率分别为 0.03 和 0.06。

| 完整回答 | 当前策略概率 | 参考模型概率 |
|---|---:|---:|
| A（chosen） | 0.12 | 0.12 |
| B（rejected） | 0.03 | 0.06 |

当前策略生成 A 的概率是生成 B 的 4 倍，参考模型中对应的概率比为 2。因此，$\Delta_\theta=\log4-\log2=\log2\approx0.6931$。取 $\beta=0.5$，得到 DPO 损失 $-\log\sigma(0.5\log2)\approx0.5348$。有了偏好标签和表中的四个概率，就可以直接计算这个损失。

从第 4.1 节到这里，$\beta$ 始终是原始目标中 KL 惩罚的系数。求解最优分布时，奖励以 $r/\beta$ 的形式出现在指数中。反过来用概率比表示奖励时，就需要乘回 $\beta$，因此 DPO 损失中使用的是 $\beta\Delta_\theta$。训练后实际的 KL 散度还取决于数据、训练步数和学习率。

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

使用第 1 节的函数分别计算 A 和 B 在当前策略与参考模型下的 token 对数概率，沿序列维度求和后，将四组结果传入上面的函数。参考模型在 `torch.no_grad()` 下完成前向计算，无需保存计算图。当前策略则要保留计算图，调用 `loss.backward()` 和 `optimizer.step()` 更新参数，并按训练循环清理或累积梯度。

记 $z=\beta\Delta_\theta$，则一对偏好样本的损失为 $-\log\sigma(z)$，它对 $\Delta_\theta$ 的导数为

$$
\frac{\partial\mathcal L}{\partial\Delta_\theta}
=-\beta\sigma(-\beta\Delta_\theta)<0.
$$

由于导数为负，增大 $\Delta_\theta$ 就能降低这对样本的损失。当前策略与参考模型完全相同时，$\Delta_\theta=0$，损失为 $\log2\approx0.6931$。在上面的例子中，相对于参考模型，当前策略生成 A 的概率保持不变，生成 B 的概率减半，损失就降至 0.5348。由此可见，检查 DPO 的更新方向时，应该比较 A 相对于 B 的概率变化。

<span id="44-dpo-省去了什么又没有省去什么"></span>

<span id="44-离线-dpo-的训练流程与数据要求"></span>

<span id="44-离线-dpo-怎样训练需要哪些数据"></span>

### 4.4 离线 DPO 的数据覆盖与评估

离线 DPO 可以反复使用已经收集的偏好对，省去单独训练奖励模型和 Critic、在线生成新回答的成本。相应地，模型可以学习哪些偏好，很大程度上取决于训练集覆盖了哪些比较。例如，如果负例都是「云掉下来就是雨」这样明显错误的回答，模型就很少有机会学习如何区分两条表述相近、只有个别科学细节不同的解释。

整理数据时，应记录偏好标签来自人工比较还是模型判断。划分训练集和评估集时，将同一问题的不同回答归入同一个集合，避免同一问题同时出现在训练和评估中。这样才能在独立的问题上检验模型是否学会了标注者所依据的判断标准。

<span id="5-实现前的核对清单"></span>

<span id="5-写训练代码时要检查什么"></span>

## 5. 偏好训练中的实现与评估检查

1. **概率计算**。PPO 比较相同前缀下同一个 token 的新旧概率，DPO 则对整段有效回答的 token 对数概率求和。
2. **掩码与终止条件**。计算损失时排除问题和 padding，明确结束标记、截断、空回答及多轮对话中各段助手回复的边界，确保 GAE 的递推只在当前回答内进行。
3. **模型分工**。参考模型始终冻结，旧策略随每轮采样更新。奖励模型评价完整回答，Critic 估计从当前前缀继续生成的预期回报。
4. **梯度传播**。PPO 分别更新策略和 Critic，将旧策略的对数概率、优势估计和回报目标视为常数。DPO 只更新当前策略的参数。
5. **数值稳定性与评估**。使用 `log_softmax`、`logsigmoid` 计算概率相关的损失。除了跟踪奖励、KL 散度和回答长度，还应使用独立问题比较训练前后的回答质量。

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
