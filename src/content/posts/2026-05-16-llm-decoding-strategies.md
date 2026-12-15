---
title: 大模型怎样选下一个 token：Greedy、Top-K、Top-P 与 Beam Search
published: 2026-05-16
description: 介绍 Greedy、随机采样、Temperature、Top-K、Top-P 与 Beam Search，用例子说明组合采样的顺序、整段文本怎样评分，以及参数怎样选。
category: Deep Learning
tags:
- llm
- decoding
- deep learning
- inference
draft: false
---

<span id="0-前言"></span>

## 0. 从 Logits 得到下一个 Token 的概率

假设模型只给出三个候选，概率分别是 $4/7$、$2/7$ 和 $1/7$。每次都挑第一个，还是偶尔也给后两个机会？换一种选法，接下来整段话都可能变样。这一步就是**解码（Decoding）**。

先看这三个概率从哪儿来。语言模型会给词表中的每个候选打一个分，叫作 **logit**。分数有正有负，要把它们换成概率，可以用 softmax 先取指数，再除以所有指数值的总和。

设词表大小为 $V$，第 $t$ 步候选 $i$ 的分数为 $z_{t,i}$。把提示词固定下来，$w_{<t}$ 表示此前已生成的 token。下一个 token 取候选 $i$ 的概率为

$$
P(w_t=i\mid w_{<t})
=\frac{e^{z_{t,i}}}{\sum_{j=1}^{V}e^{z_{t,j}}}.
$$

比如 logits 是 $(\ln4,\ln2,\ln1)$，其中 $\ln$ 是自然对数。取指数得到 $(4,2,1)$，再各自除以总和 7，就得到了开头的三个概率。

选中的是词表中的 token ID。生成时，模型把这个 ID 接到已有序列后，再用新前文计算下一步概率；最后由 tokenizer 把整段 ID 解码为文字。Token、ID 和输入向量的区别见 [Tokenization](/posts/2026-05-16-llm-tokenization-guide/#0-tokentoken-id-与-embedding)，逐步生成与缓存的过程见 [Prefill、Decode 与 KV Cache](/posts/2026-06-13-llm-mem-opt-2-inference/#prefill-decode-flow)。

这些概率告诉我们，在当前前文下，模型倾向于怎样续写。比如一个人名很常见，模型就可能经常选中它。至于那个人到底有没有做过回答里说的事，还得查证。

<span id="1-最自然的想法选概率最大的"></span>

## 1. Greedy：每步选择概率最大的 Token

**Greedy Search** 每一步都选条件概率最大的 token：

$$
\hat w_t=\arg\max_w P(w\mid w_{<t}).
$$

用开头的例子，最大概率是 $4/7$，$\arg\max$ 返回的是第一个候选。$\hat w_t$ 就是这一步选中的 token。

每一步都挑第一名，会得到概率最高的整句话吗？假设第一步只能选 A 或 B，第二步可以继续写 C，也可以选结束符 EOS。

- 第一步：$P(A)=0.6$，$P(B)=0.4$
- 选择 $A$ 后：$P(\mathrm{EOS}\mid A)=0.51$，$P(C\mid A)=0.49$
- 选择 $B$ 后：$P(\mathrm{EOS}\mid B)=0.99$，$P(C\mid B)=0.01$

Greedy 第一步选了 A，第二步选 EOS，整条路径的概率是 $0.6\times0.51=0.306$。如果第一步选 B，下一步几乎肯定会遇到 EOS。两步合起来，$0.4\times0.99=0.396$，反而更高。**Greedy 在第一步就放弃了这条路径。** 第 7 节我们再来看，怎样把 B 也留到下一轮。

实际生成时，程序还会设一个长度上限。即使模型一直重复同一段话，迟迟选不到 EOS，程序也会在达到上限时停下来。

<span id="2-另一个思路按概率随机抽"></span>

## 2. Pure Sampling：按完整分布采样

**Pure Sampling** 按整个分布抽取下一个 token：

$$
\hat w_t\sim P(w\mid w_{<t}).
$$

这里的 $\sim$ 读作“按右边的分布抽样”。一种直观的采样方法是：将长度为 1 的线段按候选概率划分，再在整条线段上均匀抽取一个点，选中该点所在区间对应的 token。例如 $(0.5,0.3,0.2)$ 对应区间 $[0,0.5)$、$[0.5,0.8)$、$[0.8,1)$。

比如抽到 $0.63$ 就选第二个 token。下次换个随机数，同一句开头就可能接出另一种写法。

这里的随机抽样是在模型生成时选下一步；[困惑度评测](/posts/2024-04-10-perplexity/#1-举个例子)则给定真实文本，读取真实目标 token 的概率，不需要先从模型采样。若想看均匀随机数怎样转换成指定分布的样本，可读[逆变换采样](/posts/2024-04-11-sampling-method/#22-用广义逆同时处理连续和离散分布)。

真正值得留意的是排在后面的那一长串候选。假设有 1000 个 token，每个被抽中的概率只有 $10^{-4}$，加起来却有 $0.1$。纯采样时，每一步只要遇到这样的分布，就有 10% 的机会抽到其中一个。

想减少这种情况，可以让概率更集中，也可以直接裁掉一部分候选。代价是，碰到罕见人名、专业术语时，想要的词也可能正好排在后面。

<span id="3-temperature调节分布的尖锐程度"></span>

<span id="3-temperature调整采样概率的集中程度"></span>

## 3. Temperature：让概率更集中或更分散

Temperature 在 softmax 之前缩放 logits：

$$
P_T(i)=\frac{e^{z_i/T}}{\sum_j e^{z_j/T}},\qquad T>0.
$$

这里暂时省略步数 $t$，$z_i$ 是同一步中候选 $i$ 的 logit。仍用 $(\ln4,\ln2,\ln1)$：温度 $T=1$ 时概率是 $(4,2,1)/7$；$T=0.5$ 时，取指数得到 $(16,4,1)$，概率成为 $(16,4,1)/21$。第一名的概率从约 0.571 升到 0.762。降低温度后，候选集合不变，但概率更集中在原本排名靠前的候选上。

温度改变的是两个候选被选中的相对机会。假设 $z_i>z_j$，把它们的概率相除，分母正好约掉：

$$
\frac{P_T(i)}{P_T(j)}=e^{(z_i-z_j)/T}.
$$

- $0<T<1$ 时，这个比值变大，分布更集中
- $T=1$ 时，保留原始分布
- $T>1$ 时，比值向 1 靠近，分布更平坦

比如把 $T$ 从 1 降到 0.5，第二名和第三名的概率比从 $2:1$ 变成 $4:1$。有意思的是，这两个温度下，它们的概率之差都是 $1/7$。所以这里看的是**概率比**。只要 $T>0$，排名就保持不变，单独调整温度对 Greedy 没有影响。

当 $T$ 趋近于 0，概率会集中到最高分的候选上。只有一个第一名时，采样就越来越像 Greedy。多个候选并列第一时，极限分布会在它们之间均分。公式里要除以 $T$，所以接口如果接受 `temperature=0`，还得看它对这个值做了什么特殊处理。

往另一个方向，$T\to\infty$ 时，所有有限分数对应的候选趋于等概率。已经用 $-\infty$ 屏蔽的候选仍然排除在外。

<span id="4-top-k固定保留多少个候选"></span>

## 4. Top-K：保留概率最高的 K 个候选

**Top-K Sampling** 保留概率最高的 $K$ 个 token，其余概率置零，再重新归一化。“重新归一化”就是把留下来的每一项除以它们的总和。例如 $(0.5,0.3,0.2)$ 只留前两个，留下的总概率为 $0.8$，新概率是 $(0.625,0.375,0)$，总和重新等于 1。设原来的概率为 $p_i$，保留集合为 $C_K$，裁剪后的概率为 $q_i$；$i,j$ 都是候选编号，则：

$$
q_i=\begin{cases}
\displaystyle\frac{p_i}{\sum_{j\in C_K}p_j},&i\in C_K,\\
0,&i\notin C_K.
\end{cases}
$$

这里 $p_i$ 可以是调过温度的概率。取 $1\le K\le V$，留下的候选里至少有一个概率大于零。$K=1$ 时只留第一名，$K=V$ 时全部保留。下面的例子遇到并列就按词表顺序打破平局，确保恰好留下 $K$ 个。按第 $K$ 名的分数设门槛的实现，则会把同分者一起留下。

固定 $K$ 的局限在于，保留同样数量的候选，在不同分布下留下的总概率不同：

**情况 A：分布很集中。** 前两个 token 概率为 0.85、0.10，其余 1000 个各为 0.00005，总和为 1。Top-K=50 保留前两个和 48 个尾部 token，其总概率为：

$$
0.85+0.10+48\times0.00005=0.9524.
$$

重新归一化后，抽到这 48 个尾部候选的总概率只有 $0.0024/0.9524\approx0.252\%$。大多数时候，模型还是在前两名之间选。

**情况 B：分布很平坦。** 假设有 100 个 token，各占 0.01。Top-K=50 保留的总概率为 50%，Top-K=5 则只有 5%。此时较小的 $K$ 可能过度压缩选择范围。

同样留 50 个，前一个例子保住了 95.24% 的概率，后一个只保住了 50%。要是我们在意的是留下多少概率，能不能让候选数量自己跟着变？

<span id="5-top-pnucleus按概率质量决定候选数"></span>

## 5. Top-P：保留到累积概率达到阈值为止

**Top-P Sampling** 正是这个思路。先把概率从大到小排成 $p_{(1)},\ldots,p_{(V)}$，括号里的数字表示名次。然后从第一名开始累加，第一次达到阈值 $\rho\in(0,1]$ 就停下来。把留下的数量记为 $k$，候选集合记为 $C_\rho$。

$$
k=\min\left\{r:\sum_{i=1}^{r}p_{(i)}\ge\rho\right\},\qquad
C_\rho=\{i_{(1)},\ldots,i_{(k)}\}.
$$

这里 $i_{(r)}$ 是排在第 $r$ 位的候选 ID。**让累计概率达到阈值的那个候选也要留下**，然后对留下的概率重新归一化。比如 $(0.60,0.25,0.10,0.05)$ 取 $\rho=0.8$，第一项只有 $0.60$，加上第二项就到了 $0.85$。所以留下前两项，最终按 $(12/17,5/17,0,0)$ 采样。取 $\rho=1$ 时，所有仍有正概率的候选都会留下。

再看图里这两次预测，阈值都设为 0.92。

![Hugging Face Top-P 原图：左侧蓝框保留九个候选，右侧保留三个，阈值同为 0.92](/images/llm-series/annotated/foundation-top-p-zh.webp)

只给一个 `The`，后面能接的词很多。左图要从 `nice` 一直加到 `house`，九个词才凑到 0.94。前文换成 `The car`，右图前三个词 `drives`、`is`、`turns` 就占了 0.97。

真正抽样时，黑色柱子全部去掉，左边的蓝色柱子各除以 0.94，右边各除以 0.97。[Nucleus Sampling 论文](https://arxiv.org/abs/1904.09751)讨论了这种动态截断在开放式生成中的效果。

<span id="6-temperature--top-k--top-p顺序和归一化都重要"></span>

<span id="6-组合采样的处理顺序与归一化"></span>

## 6. Temperature、Top-K、Top-P 一起用时先做哪一步

下面按 **Temperature → Top-K → Top-P** 的顺序走一遍。最容易算错的地方，是 Top-K 之后拿哪一组概率去算 Top-P。

```text
输入：logits z，正温度 T，候选数 K，概率阈值 rho

1. z_scaled = z / T
2. p = softmax(z_scaled)
3. 只保留 p 中最高的 K 个候选，其余置零
4. 将剩余概率重新归一化，得到 q
5. 在 q 上按降序累加，保留首次达到 rho 的最小前缀
6. 再次归一化，并从最终分布中采样

输出：下一个 token
```

第 4 步需要对 Top-K 保留下来的候选重新归一化。后续 Top-P 的阈值针对这个新分布；如果仍然累加旧概率，就会改变筛选结果。

例如，Temperature 处理后的概率是 $(0.40,0.30,0.20,0.06,0.04)$，取 $K=3$、$\rho=0.75$：

1. Top-K 保留前三个，总概率为 0.90
2. 中间归一化得到 $q=(4/9,3/9,2/9,0,0)$
3. 前两个的累积概率为 $7/9\approx0.7778$，已经达到 0.75，因此只保留前两个
4. 最终分布为 $(4/7,3/7,0,0,0)$

如果直接用旧概率累加，前两个只有 0.70，就会错误地保留第三个。更明显的是，若阈值为 0.95，Top-K 后旧概率的总和只有 0.90，根本不可能达到阈值。

实际代码常把被删除的 logits 设为 $-\infty$，Top-P 处理器再对剩余 logits 做 softmax，因此这个“中间归一化”可以隐含在实现内部。Hugging Face Transformers **v4.57.1** 的[处理器顺序](https://github.com/huggingface/transformers/blob/v4.57.1/src/transformers/generation/utils.py)和 [Top-P 实现](https://github.com/huggingface/transformers/blob/v4.57.1/src/transformers/generation/logits_process.py)可用来对照这一流程。

假设已经用配套的 tokenizer 把提示词编码成 `inputs`，下面让 `model` 按这套顺序采样：

```python
# 参数语义以 transformers==4.57.1 为例
output = model.generate(
    **inputs,
    do_sample=True,
    num_beams=1,
    temperature=0.7,
    top_k=50,
    top_p=0.9,
    max_new_tokens=512,
)
```

调用 `generate` 时，先看 `do_sample` 和 `num_beams`。在这个版本的常规生成模式下，关闭采样后，`num_beams=1` 走 Greedy，`num_beams>1` 走 Beam Search。两者都用不上前面的三个采样参数。

要复现第 2 节的纯采样，可以设置 `do_sample=True, num_beams=1, temperature=1.0, top_k=0, top_p=1.0`。在这个接口里，`top_k=0` 表示关闭 Top-K。还要检查模型自带的生成配置，看有没有别的规则在改分数或屏蔽候选。详见[版本化生成文档](https://huggingface.co/docs/transformers/v4.57.1/en/generation_strategies)。

## 7. Beam Search：同时保留多条路径

<span id="71-前缀评分与结束符"></span>

### 7.1 怎样给候选路径评分，遇到 EOS 怎么办

还记得第一步就被 Greedy 放弃的 B 吗？**Beam Search** 可以同时留几条路，等多看几个 token 再比较。最多保留多少条还在续写的前缀，就叫搜索宽度（beam width），记为 $B$。

先看一个宽度为 2 的例子。

![Dive into Deep Learning 的 beam search 原图：宽度为 2，三个时间步分别保留 A 和 C、AB 和 CE、ABD 和 CED](/images/llm-series/sourced/d2l-beam-search.svg)

第一轮留下 A 和 C。第二轮各接五个字母，把十条路径放在一起按累计分数排名，留下 AB 和 CE。第三轮再从十个候选中选出 ABD 和 CED。这里每轮恰好各有一条入选，实际排名时，两条高分路径也可能来自同一个前缀。

要是中途遇到 EOS 呢？回到第 1 节的概率树，第一步同时留下 `A`（0.6）和 `B`（0.4），第二步按两步的概率乘积排序。

| 路径 | 累计概率 | 去向 |
| --- | --- | --- |
| `B EOS` | $0.4\times0.99=0.396$ | 完成 |
| `A EOS` | $0.6\times0.51=0.306$ | 完成 |
| `A C` | $0.6\times0.49=0.294$ | 可继续扩展 |
| `B C` | $0.4\times0.01=0.004$ | 可继续扩展 |

这里约定只有排进前 $B$ 名的 EOS 路径才进入完成集合。两条结束路径正好都排在前两名，`B EOS` 也超过了 Greedy 选的 `A EOS`。如果继续搜，接下来扩展的就是 `A C` 和 `B C`。

有 $B$ 条活跃前缀时，每一步要给 $B\times V$ 个扩展打分。[Transformers v4.57.1 的常规 Beam Search](https://github.com/huggingface/transformers/blob/v4.57.1/src/transformers/generation/utils.py#L3039-L3086) 分开更新活跃前缀和已完成路径。[完成集合的更新逻辑](https://github.com/huggingface/transformers/blob/v4.57.1/src/transformers/generation/utils.py#L2826-L2856) 先检查新路径的排名，再按长度调整分数，和已有结果一起择优保留。

真正计算时，我们把连乘改成对数相加。固定提示词后，生成 $L$ 个 token 的累计分数为

$$
s(w_{1:L})=\sum_{t=1}^{L}\ln P(w_t\mid w_{<t}).
$$

遇到 EOS 时，最后这个 EOS 也算一步。还没遇到 EOS 时，分数衡量的是生成这段前缀的可能性。

为什么用对数？假如 100 步的条件概率都是 0.1，连乘得到 $10^{-100}$，用 float32 保存就会下溢成 0。换成对数累加，结果约为 $-230.2585$，大小顺序也保持不变。实际计算通常直接用 log-softmax。

<span id="72-长度评分会改变搜索目标"></span>

<span id="72-长度归一化与搜索目标"></span>

### 7.2 长短不同的候选怎么比较

在同一条路径上，每多写一个 token，分数就要加上一个小于或等于 0 的数。这样比较长短不同的候选时，提前结束的路径容易占便宜。

一种常见修正是长度归一化：

$$
s_\alpha(w_{1:L})=\frac{s(w_{1:L})}{L^\alpha},\qquad\alpha\ge0.
$$

$\alpha=0$ 时仍按原始概率排名。比如两条路径，一条用两步结束，概率是 0.25，另一条用四步结束，概率是 0.24。原先第一条略胜一筹。改用 $\alpha=1$，比较的就是每步平均对数概率。第一条为 $\ln(0.25)/2\approx-0.6931$，第二条为 $\ln(0.24)/4\approx-0.3568$，这次第二条胜出。

这也影响了什么时候可以停。按原始概率，`A C` 再怎么续写都超不过 0.294，搜到 `B EOS` 就可以确定赢家。换成平均对数概率，如果后面几步的概率都接近 1，平均分还有机会升高。复现实验时，记得确认长度里算不算提示词和 EOS，以及何时提前停止。可以对照 [Transformers 的生成配置](https://huggingface.co/docs/transformers/v4.57.1/en/main_classes/text_generation) 中的 `length_penalty` 和 `early_stopping`。

<span id="73-beam-width-与适用范围"></span>

<span id="73-beam-宽度搜索开销与适用任务"></span>

### 7.3 多保留几条路径，有什么收益和代价

如果每轮只留第一名，选到 EOS 就立即停止，那么 $B=1$ 就是 Greedy。如果把已完成的路径单独存起来，又继续扩展别的前缀，最终选出的路径就可能不同。另一个容易混淆的地方是代码入口。旧的 [BeamSearchScorer 类](https://github.com/huggingface/transformers/blob/v4.57.1/src/transformers/generation/beam_search.py#L187-L191) 要求 `num_beams > 1`，它的 [process 方法](https://github.com/huggingface/transformers/blob/v4.57.1/src/transformers/generation/beam_search.py#L247-L278) 会单独收集排名靠前的 EOS 路径。`generate` 在关闭采样且 `num_beams=1` 时直接走 Greedy。

增大 $B$ 可以让更多前缀多走几步，代价是要做更多计算，还要为这些前缀保留缓存。一条前缀一旦被剪掉，后面再好的续写也找不回来了。

做翻译时，可以用小宽度的 Beam Search 比较几种译法。想让同一个故事开头写出不同走向，通常更适合采样。

<span id="8-从-softmax-再看-temperature"></span>

<span id="8-温度对-softmax-导数的影响"></span>

## 8. 选读：温度怎样影响概率对 logit 的敏感程度

如果只把第 $j$ 个候选的分数调高一点，第 $i$ 个候选的概率会变多少？令 $p_i(T)=\operatorname{softmax}(\mathbf z/T)_i$，用导数表示这个局部变化率。下面的 $\delta_{ij}$ 在 $i=j$ 时为 1，其余时候为 0。

$$
\frac{\partial p_i}{\partial z_j}
=\frac{1}{T}p_i(\delta_{ij}-p_j).
$$

看候选自己的分数，导数就是 $p_i(1-p_i)/T$。拿第 3 节的第一名来算，$T$ 从 1 降到 0.5，再降到 0.25，导数从 0.245 升到 0.363，又降回 0.234。为什么会掉头？

刚开始，$1/T$ 变大，放大了分数变化的影响。再往下降，第一名的概率已经接近 1，再给它加分也没多少上升空间了。固定 logits 且第一名唯一时，$T\to0^+$，$p_i(1-p_i)$ 以指数速度趋于 0，比 $1/T$ 增长得快，导数最终趋于 0。如果有多个第一名，它们会平分概率，对应的自身导数反而会随 $1/T$ 增长。

另一个极端是 $T\to\infty$。这时 $1/T$ 趋近于 0，导数也随之趋于 0。

<span id="9-实践指南"></span>

<span id="9-解码策略与参数的选择"></span>

## 9. 实际任务中怎样选策略和参数

调参时可以从适合任务的基本策略开始，再逐项调整参数，便于判断每项设置对结果的影响：

| 目标 | 可以从哪里开始 | 需要额外检查 |
|------|----------------|--------------|
| 稳定、可复现的短输出 | Greedy | 停止条件、重复、事实或代码正确性 |
| 翻译等候选搜索 | 小规模 Beam Search | 长度评分、EOS 与任务指标 |
| 对话、多种表述 | Temperature + Top-P | 多样性、偏题、重复 |
| 限制候选数量 | 在采样中加入 Top-K | 是否剪掉罕见但正确的 token |
| 事实或科学回答 | 先用 Greedy 建立对照 | 核对原始资料，复算关键数字 |

比如给同一批对话分别试试 $T=1$ 和 $T=0.7$，两组都设 $\rho=0.9$，固定模型版本、提示词和长度上限。每组多跑几次，记录随机种子，再比较哪一组更少重复、哪一组还能给出不同说法。要逐字复现，硬件和计算内核也值得记录，分数非常接近时，一点舍入差异就可能改变排名。

<span id="10-总结"></span>

<span id="10-各种解码策略的作用与限制"></span>

## 10. 小结：每种策略改了什么

| 策略 | 改变的对象 | 主要限制 |
|------|------------|----------------|
| Greedy | 每步只选最高概率 token | 可能过早放弃后续得分更高的路径 |
| Temperature | 调节候选的概率比 | 正温度下排名保持不变 |
| Top-K | 候选数量 | 同样的数量可能覆盖截然不同的概率 |
| Top-P | 候选的累积概率 | 在当前归一化分布上计算阈值 |
| Beam Search | 同时保留的候选路径 | 近似搜索，长度评分与停止规则很重要 |

下次看到两套服务都设了 `top_p=0.9`，输出却差得很远，可以从第 6 节的例子查起。先看温度，再看 Top-K 有没有提前筛掉一批候选，最后看 Top-P 是在哪一组概率上累加的。

### 参考资料

1. Holtzman et al., [The Curious Case of Neural Text Degeneration](https://arxiv.org/abs/1904.09751). ICLR 2020. Nucleus Sampling 与开放式生成
2. Fan et al., [Hierarchical Neural Story Generation](https://arxiv.org/abs/1805.04833). ACL 2018. Top-K Sampling 在故事生成中的应用
3. Graves, [Sequence Transduction with Recurrent Neural Networks](https://arxiv.org/abs/1211.3711). 2012. 不同模型中的 Beam Search 应用背景
4. Hinton et al., [Distilling the Knowledge in a Neural Network](https://arxiv.org/abs/1503.02531). 2015. Temperature 在知识蒸馏中的使用
5. Vaswani et al., [Attention Is All You Need](https://arxiv.org/abs/1706.03762). NeurIPS 2017
6. Hugging Face [Generation Strategies](https://huggingface.co/docs/transformers/en/generation_strategies)；本文参数说明对应 [v4.57.1](https://huggingface.co/docs/transformers/v4.57.1/en/generation_strategies)，后续版本请核对实际配置与源码

<details class="image-credits" data-pagefind-ignore>
<summary>配图来源与许可</summary>

1. Patrick von Platen / Hugging Face，[How to generate text — Top-p sampling](https://huggingface.co/blog/how-to-generate#top-p-nucleus-sampling)，添加中文标注。[原图](/images/llm-series/sourced/huggingface-top-p-sampling.png)。
2. [Zhang 等，Dive into Deep Learning，Beam Search，图 10.8.3](https://d2l.ai/chapter_recurrent-modern/beam-search.html)（[原图](https://d2l.ai/_images/beam-search.svg)，[CC BY-SA 4.0](https://github.com/d2l-ai/d2l-en/blob/master/LICENSE)）。

</details>
