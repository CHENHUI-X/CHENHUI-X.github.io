---
title: 大模型显存（二）：ZeRO 如何分摊训练显存
published: 2026-06-15
description: 8 张 24 GB 的卡，为什么装不下 112 GB 的训练状态？用 70 亿参数的模型算一遍 ZeRO 各阶段每张卡要存多少数据、传多少数据。
category: Deep Learning
tags:
- llm
- memory
- llm-memory-optimization-series
- distributed-training
- zero
- deepspeed
draft: false
---

<span id="zero-如何节省训练显存状态分片与多卡通信"></span>

[第一篇](/posts/2026-06-12-llm-mem-opt-1-fundamentals/)算过，一个 70 亿参数的模型，按那套 [Adam 存储配置](/posts/2026-06-12-llm-mem-opt-1-fundamentals/#51-一套明确的-adam-混合精度配置)做全参数训练，光模型状态就占 112 GB。现在有 8 张 24 GB 的显卡，总共 192 GB。把训练任务分给这 8 张卡，每张卡只要存 14 GB 吗？

这取决于你把什么分给了各张卡。如果只打算在单卡上做监督微调（SFT），可以直接看[第三篇：微调时怎样节省显存](/posts/2026-06-16-llm-mem-opt-5-sft/)。

<span id="0-先理解问题多卡为什么还会装不下"></span>

<span id="0-数据并行中的模型状态副本"></span>

## 0. 为什么加了 GPU，每张卡还是放不下模型

普通数据并行（Data Parallel，DP）分的是样本。比如一个批次有 16 条样本，分给 8 张卡，每张卡只处理 2 条。但为了算完这 2 条样本，每张卡都要跑完整个模型。用常规的 DistributedDataParallel（DDP）配合本地 Adam 优化器，每张卡都得存下那 112 GB 的模型状态。

和上篇一样，24 GB 按十进制算。这里一张卡对应一个训练进程。每个进程有一个编号，叫 rank。一起合并梯度的这些进程组成一个数据并行组。

跟着这 16 条样本走一遍，就能看到哪些数据重复了。

1. **前向。** 每张卡用相同的权重处理分到的两条样本，算出损失（loss），保留反向需要的中间结果（激活）。
2. **反向。** 各卡从自己的损失算出梯度。因为样本不同，这时各卡的梯度通常也不同。
3. **同步梯度。** 各卡按参数位置合并梯度，得到相同的更新依据。同步可以和反向计算交错进行。
4. **更新参数。** 各卡拿着相同的梯度和 Adam 状态，各自做一遍相同的更新。

这里还要看损失怎么平均。假如目标是让每个有效 token 的权重相同，两张卡各有 100 和 300 个有效 token，合并时两卡平均损失的权重就该是 1/4 和 3/4。直接各取一半，第一张卡上每个 token 的权重就成了第二张卡的 3 倍。

既然最后一步大家做的事一样，能不能让每张卡只更新八分之一的参数，把结果分享给其他卡？这就是 ZeRO（Zero Redundancy Optimizer）的起点。它保留每张卡跑完整个网络的方式，先分摊优化器状态，再分摊梯度，最后连计算用的参数也分开存。这三个阶段分别叫 ZeRO-1、2、3，详见 [DeepSpeed 官方教程](https://www.deepspeed.ai/tutorials/zero/)。

<span id="1-先算清楚16ψ16psi16ψ-是哪一种训练配方"></span>

<span id="1-先算清楚每参数-16-字节是哪一种训练配方"></span>

<span id="1-adam-混合精度训练的状态大小"></span>

## 1. Adam 训练需要保存哪些数据，占多少显存

### 1.1 本文符号与单位

- $\Psi$ 表示参与训练的参数个数，这里做全参数训练。
- $N$ 表示同一个数据并行组的进程数。如果还用了张量并行或流水线并行，先看这个组里有几张卡。
- 容量按十进制 GB 计算，$1\text{ GB}=10^9$ 字节，换成 GiB 时用字节数除以 $2^{30}$。
- 下面用 $\Psi=7\times10^9$、$N=8$ 算单卡占用。估算其他模型时，把 70 亿换成实际参数量。

<span id="12-为什么训练还要存-adam-状态"></span>

<span id="12-adam-状态与主权重"></span>

### 1.2 Adam 除了参数，还要保存什么

反向传播为每个可训练参数算出梯度；Adam 除了读取这次的梯度，还要保留两份跨训练步更新的统计量：

- $m$：近期梯度的指数移动平均，保留带正负号的平均方向。
- $v$：近期梯度平方的指数移动平均，用来按梯度的量级调整步长。

每次更新完，梯度就可以清理了，$m$ 和 $v$ 得留给下一步。模型有 70 亿个参数，光这两项就有 140 亿个数。具体怎么算，见[第一篇 §5.3](/posts/2026-06-12-llm-mem-opt-1-fundamentals/#53-为什么常保留-fp32-状态)的单参数例子和 [Adam 原论文](https://arxiv.org/abs/1412.6980)。

我们还留一份 FP32 主权重（master weights）。更新先写到主权重里，再转成低精度副本给下一轮计算用。这样，单次更新即便小到在低精度下会被舍掉，也能在主权重上逐步累积。下文把主权重、$m$ 和 $v$ 合称为**优化器侧状态**。

沿用[显存基础的 Adam 混合精度配置](/posts/2026-06-12-llm-mem-opt-1-fundamentals/#51-一套明确的-adam-混合精度配置)，这几份数据都留在 GPU 上。FP32 每个数占 4 字节，BF16 或 FP16 每个数占 2 字节。

| 状态类别 | 字节/参数 | 7B 占用 | 组成 |
|----------|----------|---------|------|
| 计算用参数 | 2 | 14 GB | BF16 或 FP16 参数副本 |
| 保留梯度 | 2 | 14 GB | BF16 或 FP16 梯度 |
| 优化器侧状态 | 12 | 84 GB | FP32 master weights、Adam $m$、Adam $v$，各 4 字节 |
| **合计** | **16** | **112 GB** | 仅模型状态 |

$$
M_{\text{state}}=(2+2+12)\Psi=16\Psi\text{ 字节}.
$$

112 GB 里，优化器侧状态占了 84 GB，足足四分之三。ZeRO 先从这部分下手，省下的显存最多。

<span id="13-18ψ18psi18ψ-与-autocast不要仅凭-bf16-标签猜显存"></span>

<span id="13-每参数-18-字节与-autocast不要仅凭-bf16-标签猜显存"></span>

<span id="13-fp32-梯度与-autocast-对存储的影响"></span>

### 1.3 改用 FP32 梯度或 autocast 后，显存怎么算

只把梯度换成 FP32，每个参数就多占 2 字节。总量从 $16\Psi$ 增加到 $(2+4+12)\Psi=18\Psi$ 字节，70 亿个参数多用 14 GB，合计 126 GB。

再看一种容易混淆的配置。训练脚本开了 BF16 `torch.autocast`，矩阵乘法可以用 BF16 算，模型却可能只保留一份 FP32 权重。此时优化器直接更新这份参数，预算里就可以去掉独立的主权重。[第一篇 §5.2](/posts/2026-06-12-llm-mem-opt-1-fundamentals/#52-autocast-不等于常驻两套权重)算过这个例子。套下面的公式前，先查每份张量实际用的存储类型（dtype）。

<span id="2-zero-三阶段切哪些状态没切哪些"></span>

<span id="2-zero-三个阶段的状态分片"></span>

## 2. ZeRO-1、2、3 分别把哪些数据分给各张卡

先把模型缩小到四个参数 $[w_0,w_1,w_2,w_3]$，只用两张卡。GPU 0 负责更新前两个参数，GPU 1 负责后两个。比如 $w_0$ 归 GPU 0 管，它的主权重、$m$ 和 $v$ 就都留在 GPU 0 上。两张卡各自算出 $w_0$ 的梯度后，GPU 0 拿到合并结果，就能更新 $w_0$。

把两张卡扩展到 $N$ 张卡，均分一项数据，每张卡就只需存原来的 $1/N$。下面用 $b_p,b_g,b_o$ 分别表示每个参数的计算副本、梯度和优化器侧状态占用的字节数。先按均匀分片算，忽略对齐填充和临时缓冲。

| 配置 | 计算用参数 | 保留梯度 | 优化器侧状态 | 单卡模型状态大小 |
|------|-----------|----------|---------------|------------------|
| DDP / Stage 0 | 完整 | 完整 | 完整 | $(b_p+b_g+b_o)\Psi$ |
| ZeRO-1 | 完整 | 完整 | $1/N$ | $(b_p+b_g)\Psi+b_o\Psi/N$ |
| ZeRO-2 | 完整 | $1/N$ | $1/N$ | $b_p\Psi+(b_g+b_o)\Psi/N$ |
| ZeRO-3 | $1/N$ | $1/N$ | $1/N$ | $(b_p+b_g+b_o)\Psi/N$ |

这里的“保留梯度”指各卡为更新留下的那部分梯度。反向刚算出梯度、还没来得及合并和释放时，占用会更高。

对照下图，$N_d$ 就是表里的 $N$，$K$ 对应 $b_o$。从第二行起，$P_{os}$、$P_{os+g}$、$P_{os+g+p}$ 分别对应 ZeRO 的三个阶段。

![ZeRO 原图：蓝色参数、橙色梯度、绿色优化器状态逐阶段分片](/images/llm-series/annotated/zero-partitioning-zh.webp)

盯着绿色的优化器状态看。第一行每张卡都有一整条，第二行开始，每张卡只留一小段，各卡留下的那段位置刚好错开。再往下，橙色的梯度、蓝色的计算参数也依次分开存。

图里用的是 75 亿个参数、64 张卡。按每参数 16 字节算，完整状态占 120 GB，全部均分后每张卡只占 $120/64=1.875$ GB，取一位小数就是图里的 1.9 GB。

回到开头的 70 亿参数、8 张卡。参数、梯度和优化器侧状态分别占 14、14 和 84 GB。每多分一项，就把那一项除以 8。

| 配置 | 每卡状态公式 | 代入数值（GB） | 每卡合计 |
|------|--------------|----------------|----------|
| DDP | $16\Psi$ | $14+14+84$ | 112 GB |
| ZeRO-1 | $4\Psi+12\Psi/N$ | $14+14+84/8$ | 38.5 GB |
| ZeRO-2 | $2\Psi+14\Psi/N$ | $14+14/8+84/8$ | 26.25 GB |
| ZeRO-3 | $16\Psi/N$ | $(14+14+84)/8$ | 14 GB |

如果改用 FP32 梯度，$b_g$ 由 2 变成 4。DDP 和 ZeRO-1 都要多存 14 GB，分别变成 126 GB 和 52.5 GB。ZeRO-2 和 ZeRO-3 已经分了梯度，每张卡只多存 $14/8=1.75$ GB，分别变成 28 GB 和 15.75 GB。

<span id="21-zero-1只分优化器侧状态"></span>

<span id="21-zero-1优化器状态分片"></span>

### 2.1 ZeRO-1：每张卡只更新自己负责的参数

回到两张卡、四个参数的例子。GPU 0 只更新 $w_0,w_1$，下一轮却要用到全部四个参数，怎么拿到另外两个？

1. 两张卡各自完成前向和反向，算出四个参数的梯度。
2. 把各卡同一位置的梯度合并起来，前两个结果交给 GPU 0，后两个交给 GPU 1。这个操作叫 Reduce-Scatter。
3. 每张卡更新自己负责的两个参数的主权重，再转成低精度参数。
4. 通过 All-Gather 把两段新参数拼起来，两张卡就都拿到了下一轮要用的完整权重。

这个流程里，每张卡都先存了完整的梯度，再拿其中一段去更新。能不能边算边合并，早点腾出空间？

<span id="22-zero-2梯度算出来后也只留下自己负责的一段"></span>

<span id="22-zero-2梯度和优化器状态分片"></span>

### 2.2 ZeRO-2：梯度也只保留自己负责的一段

可以。ZeRO-2 在反向传播时把陆续算出的梯度攒成一批（bucket），合并一批就释放一批不归自己负责的部分。最终每张卡只需留下和本地优化器状态配套的梯度，占用从 $b_g\Psi$ 降到 $b_g\Psi/N$。

所以，区分这两个阶段要看梯度什么时候释放。两者都可以用 Reduce-Scatter，也都要在更新后同步完整的低精度参数。

<span id="23-zero-3参数平时也只留一段用时取回"></span>

<span id="23-zero-3参数分片与按需收集"></span>

### 2.3 ZeRO-3：参数用到时再收集

ZeRO-3 把计算用的参数也分开存。轮到某个模块时，各卡通过 All-Gather 拼出这个模块的完整参数。算完就可以释放从其他卡取来的部分，反向再用时重新收集。梯度仍按第二阶段的办法合并和分发。

这里有个取舍。刚用完就释放，显存占用低，下次用时却要等通信。提前取回下一个模块，能减少等待，两个模块的参数又可能同时占用显存。[DeepSpeed ZeRO-3 文档](https://deepspeed.readthedocs.io/en/stable/zero3.html#assumptions)要求单个子模块的前向和反向都能在设备上完成。

现在能回答开头的问题了。每张卡有 24 GB，ZeRO-2 光模型状态就要 26.25 GB，已经超了。换到 ZeRO-3，按表里的理想分片计算，还剩 10 GB 给激活、临时收集的参数、通信缓冲等。能否跑完一步，取决于这些数据什么时候撞在一起。

<span id="3-通信字节相同也不代表免费"></span>

<span id="3-通信量与通信耗时"></span>

## 3. 每次更新要传多少数据，会花多少时间

还是两张卡、四个参数。假设两卡样本数相同，损失也按同一方式求平均。GPU 0 算出的梯度是 $[1,2,3,4]$，GPU 1 算出的是 $[5,6,7,8]$。逐项相加得到 $[6,8,10,12]$，再除以 2，平均梯度就是 $[3,4,5,6]$。

- **DDP** 用 All-Reduce 合并梯度，配合平均所需的缩放，让两张卡都拿到 $[3,4,5,6]$，各自更新全部参数。
- **ZeRO-1/2** 用 Reduce-Scatter 合并并分发梯度。平均后，GPU 0 拿到 $[3,4]$，GPU 1 拿到 $[5,6]$。各自更新后，用 All-Gather 把两段权重拼成 $[w'_0,w'_1,w'_2,w'_3]$。拼接时保留每个值，无需求和。
- **ZeRO-3** 也把平均梯度分给各卡，但把拼接权重的时机推迟到需要计算相应模块时。

接下来按[ZeRO 论文第 7 节](https://arxiv.org/html/1910.02054v3#S7)的思路，算一次更新中**每张卡发出多少字节**。假设每次更新只做一次前向、一次反向和一轮梯度同步，参数和梯度都用 2 字节传输。ZeRO-3 在前向和反向各收集一次参数，每次用完就释放收集来的部分。

把 $N$ 张卡排成环（$N>1$），完整参数或梯度共 $S=2\Psi$ 字节，均分为 $N$ 块。环形 All-Gather 和 Reduce-Scatter 都要走 $N-1$ 轮，每轮每张卡发出一块，所以单卡发送量为：

$$
C=\frac{N-1}{N}S.
$$

环形 All-Reduce 可以拆成一次 Reduce-Scatter 和一次 All-Gather，发送量就是 $2C$。每张卡的接收量和发送量相同，如果统计收发总量，下面各项再乘 2。

| 配置 | 一次更新的逻辑通信安排 | 理想发送量 |
|------|------------------------|------------|
| DDP | 对梯度做 All-Reduce | $2C$ |
| ZeRO-1/2 | 梯度做 Reduce-Scatter，更新后的参数做 All-Gather | $C+C=2C$ |
| ZeRO-3 | 前向和反向各收集一次参数，反向再分发一次合并后的梯度 | $C+C+C=3C$ |

代入 70 亿参数、8 张卡，$S=14$ GB，$C=14\times7/8=12.25$ GB。DDP 和 ZeRO-1/2 每张卡各发 24.5 GB。ZeRO-3 多收集一次参数，每卡发送量增至 36.75 GB，正好是 DDP 的 1.5 倍。

多传 50% 的数据，一步训练会多花多久？先看下面几件事。

1. **传输精度。** 例如梯度用 FP32 传，参数仍用 BF16 传，一次梯度归约分发的发送量就变成 24.5 GB。DDP 每卡发送 $2\times24.5=49$ GB，ZeRO-3 每卡发送 $2\times12.25+24.5=49$ GB。
2. **同步次数。** 如果累积多个小批次的梯度后才更新一次，要重新数一遍每次更新中收集参数、同步梯度各做了几次。
3. **通信能否与计算重叠。** Stage 1/2 的参数同步需要等待对应更新完成；Stage 3 的参数必须在模块计算前到位。时机变了，等待时间也可能变。
4. **bucket 大小与硬件拓扑。** 小消息多会增加延迟，大 bucket 会增加临时显存；跨节点链路、预取和通信计算重叠都会影响吞吐。

真正拖慢训练的是 GPU 等待数据的那段时间。想知道到底要多花多久，得把计算和通信放在一起，测完一次完整的参数更新。

<span id="4-真正会-oom-的是某一时刻的总占用"></span>

<span id="4-训练过程中的显存峰值"></span>

## 4. 哪些数据同时存在，决定显存峰值

假设 ZeRO-3 收集下一层参数时，上一个梯度 bucket 还没发完。这两块临时空间就会同时占用显存。要判断开头剩下的 10 GB 够不够，得把这些短暂的重叠也算进去。

在每个时刻把同时占用的显存相加，再取最大值，就是训练峰值：

$$
M_{\text{peak}}
=\max_t\left[
M_{\text{resident}}(t)+M_{\text{activation}}(t)
+M_{\text{transient}}(t)+M_{\text{other}}(t)
\right].
$$

这里 $t$ 表示时间。四项依次是当时驻留的模型状态、为反向保存的激活、临时张量，以及内核和通信库等其他占用。共享同一块存储的数据只计一次。

重点检查以下几处：

- **Backward**：新梯度、尚未释放的激活和归约 bucket 可能同时存在。
- **Stage 3 参数 gather/预取**：当前模块完整参数与下一模块预取参数可能重叠。
- **Optimizer step**：可能出现 FP32 梯度转换、更新工作区或额外张量副本。
- **初始化与保存**：先构造完整模型再分片，或导出时集中完整权重，可能触发独立于稳定训练步的峰值。

[DeepSpeed 显存估算文档](https://deepspeed.readthedocs.io/en/stable/memory.html)会额外考虑最大层及实现中的缓冲；这也是其估算值可能高于本篇理想状态表的原因。

**激活要单独算。** 如果每张卡仍处理两条同样长的样本，单靠 ZeRO 把模型状态分到 8 张卡上，各卡前向时要保存的激活依然差不多。开头把 16 条样本分成每卡 2 条，激活能变小，是因为每张卡处理的样本少了。进一步节省激活显存，可以用激活重算、卸载或专门的激活分片，原论文在 ZeRO-R 部分另有讨论。

<span id="41-怎样做可复现的对比"></span>

<span id="41-不同-zero-阶段的对比测试"></span>

### 4.1 怎样公平比较不同 ZeRO 阶段

要看省下的显存值不值得多花的通信时间，可以用同一份训练脚本做对照。先固定下面几项，再改 ZeRO 阶段。

- 模型版本与实际参数量，全参数训练还是 LoRA，参数/梯度/优化器与通信 dtype
- GPU 数量、互联拓扑，PyTorch、DeepSpeed、CUDA 与通信库版本
- 序列长度、每卡 microbatch、梯度累积次数、global batch、有效 token 数
- activation checkpointing、bucket、预取、通信重叠与 offload 设置

预热后，记录每张卡的显存峰值，按最高的那张判断容量。分开看张量实际占用（allocated）、分配器保留的空间（reserved）和设备总占用。再同步计时，比较完整更新耗时、每秒处理的有效 token 数和损失曲线。

初始化和保存 checkpoint 也各跑一次，有些训练任务跑得完好几步，却在第一次集中导出权重时耗尽显存。

<span id="5-offloadinfinity-与-zero容量和带宽一起看"></span>

<span id="5-offloadinfinity-与-zero-的容量和通信取舍"></span>

## 5. 显存还不够，或通信太慢时怎么办

### 5.1 ZeRO-Offload

[ZeRO-Offload](https://www.deepspeed.ai/tutorials/zero-offload/)把优化器相关状态与计算移到 CPU，GPU 继续承担主要前向与反向计算。这能减少 GPU 驻留状态，但会消耗 CPU RAM、CPU 计算与 CPU–GPU 传输带宽。

看图中一次更新怎样在 GPU 和 CPU 之间来回传数据。

<img src="/images/llm-series/sourced/mt-zero-offload-overview-original.png" alt="微软 ZeRO-Offload 原图：GPU保存计算参数，CPU保存梯度分片和优化器状态，下方展示前后向与更新及传输重叠" style="background: #fff;" />

上半图中，蓝色计算参数留在 GPU，橙色梯度在 GPU 上算出来后传到主机。CPU 内存中的橙色和绿色点纹块，分别存着各进程负责的梯度和优化器状态。

再看下半图。GPU 做前向和反向，CPU 更新参数。黄色和橙色的传输条与部分计算区间重叠，意味着搬数据的同时还能做别的计算。

举个例子，某条单向链路每步要传 $D=10$ GB，有效带宽 $B=20$ GB/s，传完就得 $D/B=0.5$ 秒。如果其中 0.3 秒能和计算重叠，剩下 0.2 秒才是这部分传输额外占用的时间。选 offload 时，除了主机内存，还要测 CPU 更新耗时和实际能重叠多少传输。

### 5.2 ZeRO-Infinity

如果 CPU 内存也吃紧，ZeRO-Infinity 还可以在 ZeRO-3 的基础上把部分状态放到 NVMe 固态盘。下一个模块开始计算前，参数得从存储设备一路送到 GPU。预取早了要多占缓冲区，晚了 GPU 就得等。设计细节见 [ZeRO-Infinity 论文](https://arxiv.org/abs/2104.07857)。

实测时要看固态盘的持续读取速度、CPU 到 GPU 的传输带宽，以及两者同时工作时会不会争用链路。

### 5.3 ZeRO++

[ZeRO++](https://www.deepspeed.ai/tutorials/zeropp/) 主要解决通信慢的问题。它通过量化减少参数和梯度的传输量，还可以让节点内多留一些参数，减少跨节点通信。测试时，除了看跨节点流量降了多少，也要对比显存峰值和训练的收敛情况。

<span id="6-deepspeed-配置先能解释再去调参"></span>

## 6. DeepSpeed Stage 2 配置示例

下面给出一份 8 个数据并行进程的 ZeRO-2 配置。假设训练入口已经提供模型、数据、优化器和学习率，DeepSpeed 这部分配置可以这样写：

```json
{
  "train_micro_batch_size_per_gpu": 2,
  "gradient_accumulation_steps": 4,
  "train_batch_size": 64,
  "bf16": { "enabled": true },
  "zero_optimization": {
    "stage": 2,
    "allgather_partitions": true,
    "allgather_bucket_size": 50000000,
    "overlap_comm": true,
    "reduce_scatter": true,
    "reduce_bucket_size": 50000000,
    "contiguous_gradients": true
  }
}
```

每张卡一次处理 2 条输入序列，先累积 4 次梯度再更新一次。8 张卡加在一起，一次更新共处理 $2\times4\times8=64$ 条序列，这就是 `train_batch_size`。如果把多条原始样本拼进一条序列（packing），这 64 条序列里可能装了更多样本。比较吞吐时，还要数实际参与损失计算的 token。

| 参数 | 要核对什么 |
|------|------------|
| `stage` | 设为 2，每张卡只保留自己负责的优化器状态和梯度分片 |
| `allgather_partitions` | 设为 true，用 All-Gather 同步更新后的参数 |
| `reduce_scatter` | 启用梯度的归约与分发 |
| `overlap_comm` | 尝试让梯度通信和反向计算同时进行，可能多占用缓冲空间 |
| `*_bucket_size` | 按元素个数设置。装满 5000 万个 BF16 元素的一份缓冲占 100 MB，FP32 则占 200 MB |
| `contiguous_gradients` | 用连续缓冲组织梯度；仍要计算该缓冲的实际占用 |

这些开关控制批次和通信方式，实际保留的梯度精度还要看优化器和框架实现。切换到 Stage 3 时，记得把预取和参数保留策略也算进去。各版本的参数说明见[DeepSpeed 配置文档](https://www.deepspeed.ai/docs/config-json/)。

<span id="7-怎么选-stagefsdp-又是什么关系"></span>

<span id="7-zero-阶段选择与-fsdp"></span>

## 7. 怎样选 ZeRO 阶段，FSDP 又有什么不同

从上面 8 张卡的例子出发，可以先用容量排除一批配置，再挑值得跑的实验。

1. 先看单卡模型状态。24 GB 连 ZeRO-2 的 26.25 GB 都放不下，就直接试 ZeRO-3 或 offload。只有一张卡时，$N=1$，状态没有地方分摊。
2. 如果短序列能跑，长序列却在前向或反向时 OOM，先缩小每卡批次，或者试试激活重算。
3. 如果 ZeRO-3 仍然 OOM，定位到具体步骤，看看是单个模块太大、预取太早，还是初始化时临时建了完整模型。
4. 多种方案都能跑时，固定全局批次和输入数据，比较每秒能处理多少有效 token，再看损失曲线。

PyTorch FSDP（Fully Sharded Data Parallel）的全分片模式也把参数、梯度和优化器状态分开存，计算时再收集参数，思路和 ZeRO-3 很接近。比较两者时，尤其要看模块怎么划分，前向算完后是立刻释放收集到的参数，还是留到反向复用。[PyTorch FSDP2 教程](https://docs.pytorch.org/tutorials/intermediate/FSDP_tutorial.html)展示了按模块分片的写法。

已有训练脚本如果支持其中一种，就先用它测一轮。再根据模型兼容性、并行方式和卸载需求，判断值不值得换另一套实现。

<span id="8-小结与下一篇前置知识"></span>

<span id="8-小结与回到-sft"></span>

<span id="8-小结与-sft-配置"></span>

## 8. 小结：状态大小、显存峰值和速度要分别算

开头的 8 张 24 GB 显卡，总容量足够，问题出在每张卡都要存一整份训练状态。

- 用 2 字节梯度时，ZeRO 依次分摊优化器状态、梯度、参数，每卡模型状态从 112 GB 降到 38.5 GB、26.25 GB，最后是 14 GB。
- 剩下的 10 GB 能否容纳激活、临时参数和通信缓冲，要沿着一次训练的时间线检查。
- 如果前向和反向各收集一次参数，按本文的 2 字节通信配置，ZeRO-3 每卡比 DDP 多发 12.25 GB。实际多花的时间取决于有多少传输能和计算重叠。

下一篇[《大模型显存（三）：微调时怎样节省显存》](/posts/2026-06-16-llm-mem-opt-5-sft/)会把全参数训练换成具体的 SFT 任务，先检查数据和损失，再看 LoRA、样本拼接和激活重算分别能省哪部分显存。其中第 4 节会重新计算 LoRA 需要更新多少参数。

## 参考资料

1. Rajbhandari et al. [ZeRO: Memory Optimizations Toward Training Trillion Parameter Models](https://arxiv.org/abs/1910.02054)，重点为模型状态与通信分析。
2. DeepSpeed [ZeRO 官方教程](https://www.deepspeed.ai/tutorials/zero/)、[ZeRO-3 配置与限制](https://deepspeed.readthedocs.io/en/stable/zero3.html)、[显存估算](https://deepspeed.readthedocs.io/en/stable/memory.html)。
3. PyTorch [Adam 算法](https://docs.pytorch.org/docs/2.8/generated/torch.optim.Adam.html)与 [AMP/autocast](https://docs.pytorch.org/docs/2.8/amp.html)。
4. DeepSpeed [ZeRO-Offload](https://www.deepspeed.ai/tutorials/zero-offload/)；Rajbhandari et al. [ZeRO-Infinity](https://arxiv.org/abs/2104.07857)；DeepSpeed [ZeRO++](https://www.deepspeed.ai/tutorials/zeropp/)。
5. DeepSpeed [JSON 配置](https://www.deepspeed.ai/docs/config-json/)与 PyTorch [FSDP2 教程](https://docs.pytorch.org/tutorials/intermediate/FSDP_tutorial.html)。

<details class="image-credits" data-pagefind-ignore>
<summary>配图来源与许可</summary>

1. [ZeRO 分片](https://www.microsoft.com/en-us/research/blog/zero-deepspeed-new-system-optimizations-enable-training-models-with-over-100-billion-parameters/)，Microsoft Research，图片文件来自 [Hugging Face 官方转载教程](https://huggingface.co/blog/zero-deepspeed-fairscale#the-magic-behind-zero)。添加中文标注，[查看原图](/images/llm-series/sourced/zero-partitioning.png)。
2. DeepSpeed Team，[DeepSpeed: Extreme-scale model training for everyone，Figure 7](https://www.microsoft.com/en-us/research/blog/deepspeed-extreme-scale-model-training-for-everyone/)，[原始图片](https://www.microsoft.com/en-us/research/wp-content/uploads/2020/09/DeepSpeed-3_Figure-2_section-1.png)。

</details>
