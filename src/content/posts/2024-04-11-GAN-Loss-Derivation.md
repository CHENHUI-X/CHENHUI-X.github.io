---
title: GAN 损失函数是怎么推导出来的？
published: 2024-04-11
description: 从判别器的二分类任务出发，推导 GAN 的极小极大目标，比较生成器两种损失的梯度，并解释交替训练时如何控制梯度传播。
category: Deep Learning
tags:
- deep learning
- mathematics
- gan
draft: false
---

<span id="0-前言"></span>

<span id="0-gan-的训练目标"></span>

<span id="0-生成器和判别器各自要学什么"></span>

## 0. 生成器与判别器的对抗目标

在生成对抗网络（GAN）中，生成器 $G$ 根据随机噪声生成图像，判别器 $D$ 负责判断一张图像来自真实数据集，还是来自生成器。

假设判别器收到一张生成图像，认为它只有 10% 的概率来自真实数据集。这说明判别器准确识别出了图像的来源，也说明生成器还需要改进。**两个网络对同一张生成图像有相反的优化目标**，这正是推导 GAN 损失函数的起点。

<img src="/images/llm-series/statistics-gan-annotated.svg" alt="同一个判别器分别估计生成图像和真实图像来自真实数据集的概率，训练目标标签分别为 0 和 1" width="720" height="620" loading="lazy" decoding="async" />

如图所示，判别器④接收两类图像。无论输入哪一类，判别器输出的都是它估计的“图像来自真实数据集”的概率。

- **真实图像（右侧）**。从训练集抽取图像③，记为 $x$。判别器为正确类别分配的概率就是 $D(x)$。
- **生成图像（左侧）**。将随机噪声①记为 $z$，经过生成器②得到图像 $G(z)$。这时正确类别是“生成图像”，对应的概率为 $1-D(G(z))$。

训练判别器时，要同时提高 $D(x)$ 和 $1-D(G(z))$。训练生成器时，希望生成的图像更接近真实数据，从而提高 $D(G(z))$。

### 0.1 同一张生成图像在两步训练中的目标

记判别器对生成图像的评分为 $d=D(G(z))$。对每个网络，我们都可以取它希望提高的那个概率的负对数作为损失。下表使用自然对数，比较 $d=0.1$ 和 $d=0.9$ 时，同一张生成图像分别给两个网络带来的损失。

| 训练对象 | 希望提高的概率 | $d=0.1$ 时的损失 | $d=0.9$ 时的损失 |
| --- | --- | ---: | ---: |
| 判别器 | $1-d$ | $-\log 0.9\approx0.105$ | $-\log 0.1\approx2.303$ |
| 生成器 | $d$ | $-\log 0.1\approx2.303$ | $-\log 0.9\approx0.105$ |

随着 $d$ 增大，判别器在生成样本上的损失随之增加，生成器的损失则下降。表中生成器使用的是常见的**非饱和损失**。[GAN 原始论文](https://arxiv.org/abs/1406.2661)还给出了另一种写法。两种写法都能促使 $d$ 增大，区别主要体现在训练初期的梯度上。

<span id="1-推导"></span>

<span id="1-判别器和生成器的损失函数"></span>

## 1. 从判别器的二分类任务推导两个网络的损失函数

<span id="12-discriminator"></span>

<span id="11-discriminator"></span>

<span id="11-判别器的二分类损失"></span>

<span id="11-判别器把真实样本和生成样本分开"></span>

### 1.1 判别器的二元交叉熵损失

更新判别器时固定生成器的参数，把区分图像来源当作二分类任务。用 $y=1$ 标记真实样本，$y=0$ 标记生成样本。若判别器估计当前输入来自真实数据集的概率为 $d$，单个样本的二元交叉熵为

$$
\ell(d,y)=-y\log d-(1-y)\log(1-d).
$$

对于真实样本，代入 $y=1$ 和 $d=D(x)$，损失为 $-\log D(x)$。对于生成样本，代入 $y=0$ 和 $d=D(G(z))$，损失为 $-\log(1-D(G(z)))$。这就是上表第一行的计算方法。

训练时需要同时考虑两类样本。真实图像 $x$ 来自数据分布 $p_{\mathrm{data}}$，噪声 $z$ 来自预先选定的分布 $p_z$，例如标准正态分布。分别对两类损失求期望，再相加就得到判别器的损失：

$$
\begin{aligned}
\mathcal{L}_D
&=-\mathbb{E}_{x\sim p_{\mathrm{data}}}\log D(x)\\
&\quad-\mathbb{E}_{z\sim p_z}\log(1-D(G(z))).
\end{aligned}
$$

原论文将这个损失的相反数记作 $V(D,G)$，因此最小化 $\mathcal L_D$ 等价于最大化 $V(D,G)$。

<span id="01-先把期望读成一批样本的平均"></span>

<span id="01-用样本平均近似期望"></span>

<span id="01-用小批量样本的均值估计期望"></span>

实际训练时，每个批次分别抽取 $m$ 张真实图像和 $m$ 个噪声向量，用各自的损失均值估计上式中的两个期望。两组样本可以独立抽取，无需为某个噪声向量指定一张对应的真实图像。

$$
\begin{aligned}
\widehat{\mathcal L}_D
&=-\frac1m\sum_{i=1}^{m}\log D(x_i)\\
&\quad-\frac1m\sum_{i=1}^{m}\log(1-D(G(z_i))).
\end{aligned}
$$

实现时，求平均的方式会影响损失的数值。上式先分别求平均再相加，分母都是 $m$。如果将两类样本拼接后统一求平均，分母就变成 $2m$。对于同一批预测，损失和梯度都会减半。

<span id="11-generator"></span>

<span id="12-generator"></span>

<span id="12-生成器的两种损失"></span>

<span id="12-生成器让生成样本更像真的"></span>

### 1.2 生成器的极小极大损失与非饱和损失

固定判别器的参数后，生成器希望让判别器更难识别生成图像。最直接的思路是让判别器的损失尽可能大，也就是最小化 $V(D,G)=-\mathcal L_D$。

由于真实图像直接来自训练集，$D(x)$ 与生成器的参数无关。去掉对生成器梯度没有贡献的这一项，就得到原始的极小极大损失：

$$
\mathcal{L}_{G}^{\mathrm{minimax}}
=\mathbb{E}_{z\sim p_z}\log(1-D(G(z))).
$$

这里的符号值得留意。对于同一张生成图像，判别器最小化 $-\log(1-d)$，生成器最小化 $\log(1-d)$。去掉负号之后，$d$ 越大，生成器的损失就越小。

训练初期，判别器往往很容易识别出生成图像，$d$ 接近 0。此时 $\log(1-d)$ 对判别器最后一层输入的变化很不敏感，生成器得到的梯度也会变小。为了缓解这一问题，原论文提出直接最大化 $\log d$ 的期望。改写成最小化损失的形式，就得到了第 0.1 节表格中的非饱和损失：

$$
\mathcal{L}_{G}^{\mathrm{alternative}}
=-\mathbb{E}_{z\sim p_z}\log D(G(z)).
$$

为了比较两种损失的梯度，下面固定输入与网络参数，分别对同一次前向计算的结果求导。设判别器最后一层 sigmoid 函数的输入为 $u$，输出为 $d=\sigma(u)$。由于 $\sigma'(u)=d(1-d)$，两种损失对 $u$ 的导数分别为

$$
\begin{aligned}
\frac{\mathrm d\log(1-d)}{\mathrm d u}
&=-\frac{1}{1-d}\,d(1-d)=-d,\\
\frac{\mathrm d(-\log d)}{\mathrm d u}
&=-\frac{1}{d}\,d(1-d)=d-1.
\end{aligned}
$$

两种导数都为负，说明增大 $u$、提高 $d$ 都有助于降低生成器损失。区别在于，原始损失的导数保留了因子 $d$，非饱和损失中的 $1/d$ 则恰好将它约掉。

例如，若 $d=0.01$，原始损失对 $u$ 的导数为 $-0.01$，非饱和损失的导数为 $-0.99$，后者的绝对值是前者的 99 倍。继续反向传播时，两者还需乘以相同的 $\nabla_{\theta_G}u$，得到这张图像对生成器参数 $\theta_G$ 的梯度。

**当判别器很容易识别生成样本时，非饱和损失可以避免梯度在输出层因 $d$ 接近零而大幅衰减。**

<span id="13-合起来看"></span>

<span id="13-极小极大目标与替代损失"></span>

<span id="13-换了生成器损失后总目标有什么不同"></span>

### 1.3 采用非饱和损失后两个网络的优化目标

现在可以将两个网络的原始目标合在一起。判别器希望最大化 $V(D,G)$，生成器则希望最小化同一个函数，这就得到了原论文的极小极大问题：

$$
\begin{aligned}
&\min_G\max_D\ V(D,G)\\
&=\min_G\max_D\Bigl[
\mathbb{E}_{x\sim p_{\mathrm{data}}}\log D(x)\\
&\hspace{4em}+\mathbb{E}_{z\sim p_z}\log(1-D(G(z)))\Bigr].
\end{aligned}
$$

采用非饱和损失后，判别器仍然最大化 $V(D,G)$，生成器则改为最大化 $\mathbb E_z[\log D(G(z))]$。实现时可以复用同一个二元交叉熵函数，只需明确当前更新的是哪个网络。

以同一张生成图像为例，更新判别器时使用标签 0，表示图像的实际来源。采用非饱和损失更新生成器时使用标签 1，表示生成器希望判别器给出的判断。将这两个标签分别代入二元交叉熵，就能得到第 0.1 节表格中的两行结果。

<span id="2-算法步骤"></span>

<span id="2-交替更新判别器和生成器"></span>

## 2. 交替训练时的参数更新与梯度传播

按照[原始论文中的算法 1](https://arxiv.org/pdf/1406.2661)，每轮训练先更新判别器 $k$ 次，再更新生成器一次。实际写代码时，最容易混淆的是两步训练中如何处理生成图像的梯度。

1. **更新判别器时**，生成图像与真实图像一样，都只是训练数据。可以先将生成图像从生成器的计算图中分离，再输入判别器，计算 $\mathcal L_D$ 并更新 $D$。
2. **更新生成器时**，重新采样噪声并生成图像。此时需要根据判别器的反馈调整图像，因此要保留从判别器输出到生成器参数的完整计算图。算法 1 使用原始的极小极大损失，改用非饱和损失时，梯度传播路径相同。

<img src="/images/llm-series/sourced/gan-generator-google.svg" alt="训练生成器时，梯度经过判别器反向传播到生成器。" width="900" height="418" loading="lazy" decoding="async" style="background: white;" />

图中的黄色箭头标出了梯度的传播路径。梯度从生成器损失出发，经过判别器传到生成图像，最终到达生成器参数。这个过程对应第 1.2 节中的链式法则。

**固定判别器参数时，仍需计算损失对判别器输入的梯度。** 如果在判别器的整个前向计算中关闭梯度记录，生成器就无法获得这部分梯度，换用非饱和损失也无法解决这个问题。

<span id="reference"></span>

## 参考资料

1. [Goodfellow et al., Generative Adversarial Nets，第 3 节与 Algorithm 1](https://arxiv.org/abs/1406.2661)

<details class="image-credits" data-pagefind-ignore>
<summary>配图来源与许可</summary>

1. GAN 判别器的输入与训练目标示意图由本站绘制。相关教材为[《Dive into Deep Learning》GAN 章节](https://d2l.ai/chapter_generative-adversarial-networks/gan.html)，Aston Zhang、Zachary C. Lipton、Mu Li、Alexander J. Smola，[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)。另见[教材原图](/images/llm-series/sourced/gan-d2l.svg)。
2. [Google Developers，The Generator，Figure 1](https://developers.google.com/machine-learning/gan/generator)，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。

</details>
