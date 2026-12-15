---
title: LLM 对齐入门：RLHF、PPO 与 DPO
published: 2025-12-05
description: 从 SFT 与偏好数据讲起，推导奖励模型、KL 正则、token 级 PPO 和 DPO 的训练目标，并给出损失计算代码和数值例子。
category: Deep Learning
tags:
- reinforcement learning
- deep learning
- nlp
- llm
draft: false
---

<span id="0-从示范答案到偏好学习"></span>

## 0. 模型学会回答后，怎样让回答更合适

问模型「雨是怎么形成的」，它给出两条回答。一条解释水汽怎样凝结成水滴，另一条说「云掉下来就是雨」。人一眼就能选出更好的那条。可训练模型时，怎么把「我更喜欢第一条」变成一次参数更新？

先用示范回答做监督微调（SFT），让模型学会按要求回答。接着请人比较同一个问题的不同回答，收集偏好数据。有了这些比较结果，就可以走两条路。

一条是经典的 RLHF（Reinforcement Learning from Human Feedback）流程，先训练一个奖励模型，给新回答打分，再用 PPO 更新语言模型。另一条叫 DPO（Direct Preference Optimization），把两条回答放在一起，直接算出训练语言模型的损失。

| 阶段 | 数据从哪里来 | 训练或计算什么 | 得到什么 |
|---|---|---|---|
| SFT | 人写的示范回答 | 让语言模型学习回答 | 一个能按示范回答的初始策略 |
| 收集偏好 | 对同一问题生成多条回答，由人比较 | 标记哪条回答更好 | 偏好数据，例如「A 优于 B」 |
| 训练奖励模型 | 上面的偏好数据 | 学习给问题和完整回答打分 | 能为新回答打分的奖励模型 |
| PPO | 当前策略新生成的回答 | 奖励模型评分，结合参考模型和 Critic 更新策略 | 经过偏好优化的语言模型 |
| DPO | 已收集的偏好数据 | 直接比较策略与参考模型对好、坏回答的概率 | 另一种偏好优化后的语言模型 |

下文用同一条「A 优于 B」的标注，算一遍两种训练方法各自的损失。两条路线都要先解决一个问题，模型每次只预测下一个 token，怎么算出它生成整条回答的概率？

策略梯度和 GAE 的推导见[通用强化学习](/posts/2024-04-30-deep-reinforcement-learning/)。数据整理、LoRA、packing 与训练显存问题见 [SFT 训练实战](/posts/2026-06-16-llm-mem-opt-5-sft/)。系列目录见 [LLM 知识体系导航](/posts/2026-06-03-llm-knowledge-map/)。

下文用 $x$ 表示问题（prompt），$y=(y_1,\ldots,y_T)$ 表示回答，$\pi_\theta$ 表示参数为 $\theta$ 的语言模型。所有 $\log$ 都取自然对数。

<span id="1-sft先学会模仿示范答案"></span>

<span id="1-sft-与回答的序列概率"></span>

## 1. 从单个 token 的概率算到整条回答

做 SFT 时，把示范答案的前缀喂给模型，让它预测下一个 token，这叫 teacher forcing。模型在每个位置为词表中的候选输出一组分数（logits），softmax 把它们变成概率。假设该写「水」，模型给它的概率是 $0.2$，这一步的损失就是 $-\log0.2\approx1.609$。概率提高到 $0.8$，损失就降到约 $0.223$。反向传播算出损失对各个参数的梯度，优化器据此调整参数。

沿着示范答案往下走，每个 token 的概率都取决于问题和前面已经写出的内容。把这些条件概率乘起来，就得到整条回答的概率。长回答的概率乘积很容易小到计算机难以表示，所以实际计算时取对数，把乘法变成加法。

$$
\log\pi_\theta(y\mid x)
=\sum_{t=1}^{T}\log\pi_\theta(y_t\mid x,y_{<t}).
$$

比如一条回答有两个 token，第一个的概率是 $0.5$，给定第一个 token 后，第二个的概率是 $0.2$。整条回答的概率就是 $0.5\times0.2=0.1$，对数概率是 $\log0.5+\log0.2=\log0.1$。

下文只给回答部分计分，包括按数据约定计入的结束标记。问题作为输入，补齐用的 padding 跳过。具体做法见 [SFT 数据与损失范围](/posts/2026-06-16-llm-mem-opt-5-sft/#13-shiftpadding-mask-和-response-mask-各管什么)。

<span id="11-从-logits-取出正确的-token-log-probability"></span>

### 1.1 从 logits 计算目标 token 的对数概率

假设一个 batch 有 $B$ 条样本，每条拼接后的 prompt 与回答补齐到长度 $L$，logits 形状为 $[B,L,V]$，labels 为 $[B,L]$，$V$ 是词表大小。labels 中 prompt 和 padding 设为 `-100`，回答位置保留 token ID。位置 $i$ 的 logits 预测位置 $i+1$ 的 label，必须错开一位：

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

输出的两个张量形状都是 $[B,L-1]$。先把忽略位置的标签换成合法 ID，方便 `gather` 取值，再把这些位置的对数概率清零。前向计算仍使用正常的输入 token 和 attention mask。回答开头前至少留一个 prompt 或 BOS 位置，用它来预测首个回答 token。截断后也要检查每条样本还有可计分的回答。

PPO 会逐个用到这些 token 的对数概率。原始 DPO 则要用整条回答的对数概率，所以沿最后一维**求和**。取均值会额外按回答长度归一化，改变训练目标。

<span id="2-奖励模型把偏好变成可优化的分数"></span>

## 2. 奖励模型与 KL 正则

<span id="21-偏好对与奖励损失"></span>

### 2.1 用两条回答的偏好训练奖励模型

把标注者更喜欢的回答记为 $y_w$（chosen），另一条记为 $y_l$（rejected）。把它们和同一个问题 $x$ 放在一起，就得到一条偏好数据 $(x,y_w,y_l)$。

例如，问题 $x$ 是「用一句话解释雨是怎么形成的」，模型给出两条回答：

- 回答 A：水汽遇冷凝结成水滴，水滴变大后落下来。
- 回答 B：云掉下来就是雨。

假设标注者认为 A 解释得更准确，选了 A。这次标注只记录 $(x,\text{A},\text{B})$。接下来用一组假设的数字看看，有了这个先后顺序，奖励模型怎样学会打分。

奖励模型 $r_\phi$ 分别读入 $(x,\text{A})$ 和 $(x,\text{B})$，各输出一个分数。Bradley–Terry 模型用两个分数的差来预测 A 胜出的概率。训练时，对标注者实际选中的结果取负对数，再对偏好数据集 $\mathcal D$ 求平均：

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

这个损失怎样推动模型学习？暂时把 A、B 的分数看作两个独立变量，对一条数据求导：

$$
\frac{\partial\mathcal L_{\mathrm{RM}}}{\partial r_\phi(x,\text{A})}
=\sigma(1)-1\approx-0.269,\qquad
\frac{\partial\mathcal L_{\mathrm{RM}}}{\partial r_\phi(x,\text{B})}
=1-\sigma(1)\approx0.269.
$$

沿负梯度方向更新，A 和 B 的分差倾向于拉大。训练实际调整的是两次前向共享的参数 $\phi$。比如两条回答从 2 分、1 分变成 1.8 分、0.5 分，虽然都降了分，A 的领先优势却从 1 分增至 1.3 分，损失也随之下降。给同一问题的所有回答加上相同分数，损失则完全不变。因此跨问题比较绝对分数时，缺少统一的基准。

一种常见做法是在 Transformer 的序列表示上接一个输出标量的预测头（scalar head）。训练好以后，冻结奖励模型，让它给新生成的完整回答打分。这样即使人还没看过这条回答，PPO 也能拿到训练信号。各阶段的分工可以参阅 [InstructGPT 原论文 §3.1](https://arxiv.org/abs/2203.02155)。

### 2.2 为什么还需要固定参考模型

如果只追求奖励模型的高分，策略可能利用评分器的盲点，例如堆砌看起来专业却没有帮助的内容。KL 正则给模型偏离参考行为增加代价。令 $\pi_{\mathrm{ref}}$ 为冻结的参考模型，通常取 SFT 检查点，考虑

$$
J(\theta)=\mathbb E_{x\sim\mathcal D_x}\left[
\mathbb E_{y\sim\pi_\theta(\cdot\mid x)}r_\phi(x,y)
-\beta D_{\mathrm{KL}}\!\left(
\pi_\theta(\cdot\mid x)\,\|\,\pi_{\mathrm{ref}}(\cdot\mid x)
\right)\right],\qquad \beta>0.
$$

这里 $\mathcal D_x$ 是 prompt 分布。KL 方向是**当前策略相对参考策略**，期望也在当前策略下：

$$
D_{\mathrm{KL}}(\pi_\theta\|\pi_{\mathrm{ref}})
=\mathbb E_{y\sim\pi_\theta}
\left[\log\pi_\theta(y\mid x)-\log\pi_{\mathrm{ref}}(y\mid x)\right].
$$

只要策略给某个回答正概率，参考模型也应给它正概率，否则这一方向的 KL 会无穷大。更多边界条件见 [KL 散度](/posts/2024-04-19-kullback-leibler-divergence/)。

一条回答在参考模型下更常见，算出来的对数概率差就是负数。把所有可能的回答按当前策略的概率加权平均，才得到非负的 KL 散度。奖励尺度固定时，$\beta$ 越大，偏离参考模型的代价越高。要看回答是否更准确，还得单独评估。

<span id="3-ppo让奖励影响逐-token-的生成"></span>

## 3. PPO 的 token 级策略更新

<span id="31-四种角色和一次-rollout"></span>

### 3.1 策略、参考模型、奖励模型与 Critic

回到「雨是怎么形成的」。回答写到「水汽遇冷」时，接下来选哪个 token，就是一次决策。把问题和已有前缀合起来，得到状态 $s_t=(x,y_{<t})$。选中的 token 是动作 $a_t=y_t$，语言模型就是策略 $\pi_\theta$。这和[通用强化学习篇](/posts/2024-04-30-deep-reinforcement-learning/#12-状态动作和一段经历)里走到路口选方向是同一个问题。

![RLHF 数据流中文定位：①策略生成、②参考概率、③奖励评分、④KL 惩罚、⑤更新策略](/images/llm-series/annotated/rlhfbook-overview-annotated.webp)

看图中这条回答的去向。中间的 Actor 生成回答，左侧的参考模型给**同一条回答**算出对数概率，右侧的奖励模型给它打分。两边的信息合在一起，告诉 Actor 这条回答得了多少分，和原来的写法又差了多远。图中的 $r_\theta$ 和 $\lambda_{\mathrm{KL}}$ 分别对应本文的 $r_\phi$ 和 $\beta$。

还有个问题要交给图外的 Critic。写到「水汽遇冷」时，如果照现在的策略继续写下去，平均能拿多少分？Critic 用 $V_\psi(s_t)$ 估计这个值。有了它，就能判断这次实际选的 token 比平常好多少。

一次采样（rollout）结束后，保存每个位置的策略对数概率、参考模型对数概率和 Critic 估值。后面几轮小批量更新都沿用这份记录。等重新采样时，旧策略 $\pi_{\mathrm{old}}$ 跟着刷新，参考模型 $\pi_{\mathrm{ref}}$ 和奖励模型则在整个 PPO 阶段保持冻结。这四种分工可以共享部分网络。

下文按 $\pi_{\mathrm{old}}$ 的原始概率采样。若用 temperature 或 top-p 改变了采样概率，计算新旧概率比时就要考虑实际采样分布，尤其是 top-p 已经把一些候选的概率降到了零。

<span id="32-从序列奖励到-advantage"></span>

<span id="32-序列奖励与-token-优势估计"></span>

### 3.2 回答末尾的奖励怎样影响前面的 token

奖励模型看完全文才打分，开头写的「水汽」怎么分到这笔奖励？先把账记在每一步，接着再倒过来算。

本篇从 $t=1$ 开始给回答中的 token 编号，最后一个是 $T$，终止状态是 $s_{T+1}$。对比[通用强化学习篇](/posts/2024-04-30-deep-reinforcement-learning/#13-折扣回报与优化目标)，这里的下标往后移了一位，折扣取 $\gamma=1$。

每写一个 token，就取旧策略和参考模型给它的对数概率差，乘以 $-\beta$ 作为这一步的偏移项。写到最后一个有效 token，再加上整条回答的得分 $r_\phi(x,y)$。下面的 $\mathbf 1_{\{t=T\}}$ 只在这一步取 1。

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

对旧策略生成的回答取期望，最后一个对数项就变成了旧策略相对参考模型的 KL。再对问题取平均，就得到了第 2.2 节的目标值 $J(\theta_{\mathrm{old}})$。更新期间这批奖励保持固定，PPO 用它们来估计下一步该往哪个方向改。

假设这次生成了回答 A，奖励模型给了 2 分。为了方便手算，把整句压成一个 token，再接一个结束标记。设 $\beta=0.2$，两步的条件概率和奖励如下。

| 位置 | old 概率 | reference 概率 | 偏移项 $-\beta\log(\pi_{\mathrm{old}}/\pi_{\mathrm{ref}})$ | 加上完整回答评分后的逐步奖励 |
|---|---:|---:|---:|---:|
| 第 1 个 token | 0.4 | 0.2 | $-0.2\log 2\approx-0.1386$ | $-0.1386$ |
| 第 2 个 token | 0.3 | 0.6 | $-0.2\log(1/2)\approx0.1386$ | $0.1386+2=2.1386$ |

两步的偏移项一负一正，恰好抵消。原因是旧策略和参考模型给这条回答的总概率一样，$0.4\times0.3=0.2\times0.6=0.12$。如果旧策略给整条回答的概率更高，总回报就会扣分，反过来则加分。

怎么判断第一个 token 选得好不好？用选它以后的预期回报 $Q^\pi(s_t,a_t)$，减去从这个前缀继续写的平均回报 $V^\pi(s_t)$，就是它的优势 $A^\pi(s_t,a_t)$。两者都把偏移项算在内。

训练时，我们有这次采样拿到的奖励，还有 Critic 在每个前缀上的估值 $V_{\mathrm{old}}$。先看写完一个 token 后，预期回报变了多少。把这一步的奖励和下个前缀的估值加起来，再减去原先的估值，就得到时序差分（TD）误差。

$$
\delta_t=\widetilde r_t+V_{\mathrm{old}}(s_{t+1})-V_{\mathrm{old}}(s_t).
$$

GAE（Generalized Advantage Estimation）把后面的误差加权传回前面，可以倒着算：

$$
\widehat A_t=\delta_t+\lambda\widehat A_{t+1},
\qquad \widehat A_{T+1}=0,\qquad 0\le\lambda\le1.
$$

沿用刚才算出的奖励 $(-0.1386,2.1386)$。假设 Critic 给两个前缀的估值分别为 $0.5$ 和 $0.8$。写完结束标记，后面就没有奖励了，所以 $V_{\mathrm{old}}(s_3)=0$。

1. 最后一步：$\delta_2=2.1386+0-0.8=1.3386$。
2. 第一步：$\delta_1=-0.1386+0.8-0.5=0.1614$。
3. 取 $\lambda=1$，从后往前算，$\widehat A_2=1.3386$，$\widehat A_1=0.1614+1.3386=1.5$。

再从整条回答看一遍。首步原本预计得 0.5 分，实际得了 2 分，比预期高 1.5 分。这正是 $\lambda=1$ 时首个 token 的优势估计。若取 $\lambda=0$，首步只看眼前的 TD 误差，得到 0.1614。取中间值，后面的误差就按距离逐步打折。

如果任务规定到长度上限就结束，按终止规则计分，后续价值记零。如果只是采样提前停了，回答还可以继续，就用截断处的估值补上后续回报。两种情况都在当前回答的边界停下递推，避免把 padding 或下一条回答算进来。显式使用折扣时，TD 中下一个估值乘 $\gamma$，递推系数改成 $\gamma\lambda$。完整推导见[强化学习基础](/posts/2024-04-30-deep-reinforcement-learning/#3510-从-td-error-到-gae)和 [GAE 原论文](https://arxiv.org/abs/1506.02438)。

<span id="33-ppo-clipping-限制的是什么"></span>

<span id="33-ppo-概率比与裁剪目标"></span>

### 3.3 PPO 的 token 概率比与裁剪目标

对同一条采样回答的同一个前缀，定义 token 概率比

$$
\rho_t(\theta)
=\frac{\pi_\theta(y_t\mid s_t)}{\pi_{\mathrm{old}}(y_t\mid s_t)}
=\exp\!\left(\log\pi_\theta(y_t\mid s_t)-\log\pi_{\mathrm{old}}(y_t\mid s_t)\right).
$$

本篇按有效回答 token 取平均。$m_{b,t}=1$ 表示第 $b$ 条样本的第 $t$ 个位置参与计算，$N$ 是这些位置的总数。把要最大化的裁剪目标取负号，就得到优化器要最小化的损失。

$$
\mathcal L_{\mathrm{actor}}
=-\frac{1}{N}\sum_{b,t:m_{b,t}=1}
\min\!\left(
\rho_{b,t}\widehat A_{b,t},
\operatorname{clip}(\rho_{b,t},1-\epsilon,1+\epsilon)\widehat A_{b,t}
\right),
\qquad N=\sum_{b,t}m_{b,t}.
$$

继续看第一个 token。旧策略给它的概率是 0.4，$\widehat A_1=1.5$。裁剪宽度取 $\epsilon=0.2$。如果新概率升到 0.48，概率比就是 1.2，括号里的目标为 $1.2\times1.5=1.8$。再升到 0.56，概率比到了 1.4，目标却停在 $\min(2.1,1.8)=1.8$。这条样本已经没有动力把概率推得更高了。

如果优势为负，降低概率比才有利。假设 $\widehat A=-2$，把概率比降到 0.6 时，取 $\min(-1.2,-1.6)=-1.6$。反过来把它升到 1.4，目标会进一步降到 $\min(-2.8,-2.4)=-2.8$。所以往错误方向改，依然要付出代价。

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

更新 Actor 时，重新计算当前策略的对数概率并保留梯度。旧策略的对数概率和优势作为常数。Critic 则拟合固定的回报目标 $\widehat R_t=\widehat A_t+V_{\mathrm{old}}(s_t)$，在有效回答位置上最小化均方误差。上例中两个位置的目标分别是 $1.5+0.5=2$ 和 $1.3386+0.8=2.1386$。

PPO 裁剪比较本轮更新前后的动作概率，奖励里的 KL 衡量当前策略偏离固定参考模型有多远。通用强化学习篇提到的 PPO KL penalty 比较的也是本轮新旧策略，可以单独设定惩罚系数。

## 4. DPO：直接从偏好对更新语言模型

回到最初那条「A 优于 B」的标注。前面这条 RLHF 路线要先训练奖励模型，再反复生成、评分、更新。标准离线 DPO 直接拿 $(x,\text{A},\text{B})$ 训练语言模型。它同时用到了 A 和 B，具体怎么用，关键在于把奖励差改写成对数概率差。

![DPO 论文图的中文阅读标注：①偏好对、②奖励模型、③采样评分循环、④直接偏好训练、⑤省略的参考模型](/images/llm-series/annotated/dpo-rlhf-comparison-annotated.webp)

图中左边的循环就是前面讲过的采样和反馈。右边的 DPO 直接比较两条已有回答。奖杯标出人选中的回答 $y_w$，对应例子里的 A，训练时要看语言模型对 A 的偏好相对参考模型提高了多少。两边都用到固定参考模型，图里省略了它。

两种方法求梯度的途径也不同。PPO 用策略梯度估计期望回报对参数的导数，DPO 的回答已固定，直接对它们的对数概率求导即可。

<span id="41-kl-正则目标的最优分布"></span>

### 4.1 加上 KL 正则后，最优回答分布是什么

固定 prompt $x$，暂时把策略看成可以自由选择的回答分布，奖励 $r(x,y)$ 和 $\pi_{\mathrm{ref}}$ 固定。求

$$
\max_\pi\sum_y\pi(y\mid x)
\left[r(x,y)-\beta\log\frac{\pi(y\mid x)}{\pi_{\mathrm{ref}}(y\mid x)}\right].
$$

假设 $\beta>0$，策略只在参考分布的支撑集上取正概率，并且下式的归一化常数有限。“支撑集”在这里就是参考模型赋予正概率的回答集合；归一化常数 $Z(x)$ 把重新加权后的数值调整到总和为 1。定义

$$
Z(x)=\sum_y\pi_{\mathrm{ref}}(y\mid x)e^{r(x,y)/\beta},
\qquad
\pi^*(y\mid x)=\frac{\pi_{\mathrm{ref}}(y\mid x)e^{r(x,y)/\beta}}{Z(x)}.
$$

为什么这是最优解？把它代入原目标，可直接整理为

$$
J_x(\pi)=\beta\log Z(x)-\beta D_{\mathrm{KL}}(\pi\|\pi^*).
$$

第一项与策略无关。KL 散度最小为零，在 $\pi=\pi^*$ 时取得，所以 $\pi^*$ 就是我们在所有允许的回答分布里要找的最优解。实际训练中，神经网络用有限的数据来逼近这个分布。

例如只有两个回答，参考概率为 $(0.5,0.5)$，奖励为 $(\log3,0)$，$\beta=1$。第一个回答的权重乘以 3，第二个保持不变，得到 $(1.5,0.5)$。两项加起来 $Z=2$，归一化后 $\pi^*=(0.75,0.25)$。

<span id="42-同一-prompt-的归一化项怎样消掉"></span>

### 4.2 用奖励差推导 DPO 损失

对最优分布的表达式取 log 并移项：

$$
r(x,y)=\beta\log\frac{\pi^*(y\mid x)}{\pi_{\mathrm{ref}}(y\mid x)}+\beta\log Z(x).
$$

对**同一个 $x$** 的两个回答取奖励差，$\beta\log Z(x)$ 抵消。将 $\pi^*$ 用可训练的 $\pi_\theta$ 参数化，记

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

计算时，对同一个问题分别求出当前模型和参考模型对 A、B 的对数概率差，再把两者相减。两条回答必须在参考模型下都有正概率，分词、对话模板和回答边界也得对齐。详见 [DPO 原论文 §4 与附录 A](https://arxiv.org/html/2305.18290v3#S4)。

继续用第 3.2 节的数字，两个模型给整条回答 A 的概率都是 0.12。再假设它们给 B 的概率分别是 0.03 和 0.06。

| 完整回答 | 当前策略概率 | reference 概率 |
|---|---:|---:|
| A（chosen） | 0.12 | 0.12 |
| B（rejected） | 0.03 | 0.06 |

当前策略生成 A 的概率是 B 的 4 倍，参考模型里这个倍数是 2。于是 $\Delta_\theta=\log4-\log2=\log2\approx0.6931$。取 $\beta=0.5$，DPO 损失为 $-\log\sigma(0.5\log2)\approx0.5348$。整个计算只用到了表里的四个概率和偏好标签。

顺着推导看，$\beta$ 在原目标里控制 KL 的代价，解出最优分布时进了指数的分母 $r/\beta$，把奖励差换回来时又变成了 $\beta\Delta_\theta$。实际训练后的 KL 还取决于数据、步数和学习率。

<span id="43-最小-dpo-损失与方向检查"></span>

<span id="43-dpo-损失实现与梯度方向"></span>

### 4.3 实现 DPO 损失，检查更新方向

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

用第 1 节的函数取出 A、B 的 token 对数概率，各自沿回答维求和，分别传入上面的函数。参考模型在 `torch.no_grad()` 下做前向，省去计算图。当前策略保留计算图，调用 `loss.backward()` 和 `optimizer.step()` 更新参数，并按训练循环清理或累积梯度。

记 $z=\beta\Delta_\theta$，一对数据的 loss 为 $-\log\sigma(z)$，其导数为

$$
\frac{\partial\mathcal L}{\partial\Delta_\theta}
=-\beta\sigma(-\beta\Delta_\theta)<0.
$$

这个导数为负，所以增大 $\Delta_\theta$ 能降低损失。当前策略与参考模型完全相同时，$\Delta_\theta=0$，损失为 $\log2\approx0.6931$。上例中 A 的概率没变，B 的概率减半，损失就降到了 0.5348。检查训练方向时，应该看 A 相对 B 的变化。

<span id="44-dpo-省去了什么又没有省去什么"></span>

<span id="44-离线-dpo-的训练流程与数据要求"></span>

### 4.4 离线 DPO 怎样训练，需要哪些数据

离线 DPO 可以反复遍历收集好的偏好对，省去单独训练奖励模型、Critic 和在线采样的成本。相应地，模型能从哪些错误里学习，取决于数据中有哪些对比。如果训练集里只有「云掉下来就是雨」这样的明显错误，模型就很少有机会学会区分两条都像模像样、只有细节不同的解释。

整理数据时，记录偏好来自人工比较还是模型判断，把同一问题的不同回答留在同一个数据划分里，再用独立的问题评估。PPO 训练时还能见到新策略刚生成的回答，离线 DPO 的比较对象则来自已有数据集，这也是两种方法实际表现可能不同的原因之一。

<span id="5-实现前的核对清单"></span>

## 5. 写训练代码时要检查什么

1. **概率计算**：PPO ratio 是相同前缀下采样 token 的新旧概率比；DPO 用整段有效回答的 log-probability 之和
2. **mask 与终止**：排除 prompt 的直接损失和 padding；明确 EOS、截断、空回答和多轮 assistant 边界；GAE 不跨样本传播
3. **模型角色**：reference 固定，old 随 rollout 刷新；奖励模型给完整回答评分，critic 估计前缀的未来回报
4. **参与梯度更新的量**：更新 policy，PPO 中另训 critic；old log-probability、advantage、reference 及固定奖励目标不反传
5. **数值与评估**：用 `log_softmax`、`logsigmoid` 计算损失，跟踪奖励、KL 和回答长度，再用独立问题检查回答质量

本文代码展示损失计算；完整训练还需接入模型前向、数据采样、优化器更新与评估，PPO 还需完整的 rollout 流程。训练配置可继续读 [SFT 训练实战](/posts/2026-06-16-llm-mem-opt-5-sft/)，通用策略梯度推导见 [Deep Reinforcement Learning](/posts/2024-04-30-deep-reinforcement-learning/)。

## 参考资料

- Ouyang et al., [Training language models to follow instructions with human feedback](https://arxiv.org/abs/2203.02155), 2022
- Schulman et al., [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347), 2017
- Schulman et al., [High-Dimensional Continuous Control Using Generalized Advantage Estimation](https://arxiv.org/abs/1506.02438), 2015 / ICLR 2016
- Rafailov et al., [Direct Preference Optimization: Your Language Model is Secretly a Reward Model](https://arxiv.org/abs/2305.18290), 2023

学习时也参考了 [Umar Jamil 的 RLHF 课程](https://www.youtube.com/watch?v=qGyFrqc34yc)；本文的关键步骤用公式展开，推导依据以上原论文。

<details class="image-credits" data-pagefind-ignore>
<summary>配图来源与许可</summary>

1. Nathan Lambert，[RLHF Book：Policy Gradients](https://rlhfbook.com/c/11-policy-gradients)，基于 Hugging Face RLHF 教程的修订图，[未改动原图](/images/llm-series/sourced/rlhfbook-overview.png)。本图添加中文定位标注，按 [CC BY-NC-SA 4.0](/images/llm-series/sourced/rlhfbook-license-chapters.txt)共享。
2. [Rafailov 等，DPO 论文 Figure 1](https://arxiv.org/html/2305.18290v3#S1.F1)，[原图](/images/llm-series/sourced/dpo-rlhf-comparison.png)，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。本图增加中文阅读标注。

</details>
