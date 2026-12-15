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

生成对抗网络（GAN）由生成器和判别器组成。以图像生成为例，生成器 $G$ 将随机噪声 $z$ 映射为图像 $G(z)$，判别器 $D$ 则根据输入图像判断它来自真实数据集还是生成器。对于一张图像 $x$，判别器的输出 $D(x)$ 表示它将这张图像判为真实样本的概率。

对于同一张生成图像，两个网络的优化方向恰好相反。判别器希望准确识别出图像的来源，使 $D(G(z))$ 接近 0。生成器希望生成的图像足以让判别器将其视为真实样本，使 $D(G(z))$ 接近 1。[原始论文](https://arxiv.org/abs/1406.2661)将这两个目标写成了一个极小极大问题：

$$
\min_G\max_D\left[
\mathbb{E}_{x\sim p_{\mathrm{data}}}\log D(x)
+\mathbb{E}_{z\sim p_z}\log(1-D(G(z)))\right]
$$

将方括号中的目标函数记为 $V(D,G)$。第一项衡量判别器对真实样本的识别能力，第二项衡量它对生成样本的识别能力。当 $D(x)$ 趋近于 1、$D(G(z))$ 趋近于 0 时，两项的对数值都会增大，因此判别器要最大化 $V(D,G)$。生成器只能影响第二项，最小化这一项的目标就是提高判别器对生成图像的评分。

<img src="/images/llm-series/statistics-gan-annotated.svg" alt="同一个判别器分别估计生成图像和真实图像来自真实数据集的概率，训练目标标签分别为 0 和 1" width="720" />

图中两条路径使用同一个判别器④。判别器输出的是输入图像来自真实数据集的概率，训练时则根据图像的实际来源确定目标标签。

- **生成图像（左侧蓝色路径）**。生成器②将随机噪声①转换为图像 $G(z)$，目标标签为 0。判别器为“生成图像”这一类别分配的概率为 $1-D(G(z))$，对应目标函数中的第二项。
- **真实图像（右侧绿色路径）**。从训练集抽取的图像③直接输入判别器，目标标签为 1。判别器为“真实图像”这一类别分配的概率为 $D(x)$，对应目标函数中的第一项。

<span id="01-先把期望读成一批样本的平均"></span>

<span id="01-用样本平均近似期望"></span>

### 0.1 用小批量样本的均值估计期望

式中的两个期望分别对应两种采样过程。真实图像 $x$ 来自数据分布 $p_{\mathrm{data}}$，噪声 $z$ 来自预先选定的分布 $p_z$，例如标准正态分布。训练时，我们从两种分布中各抽取 $m$ 个样本，无需为每个噪声向量指定一张对应的真实图像。

对于期望 $\mathbb E_{x\sim p}[f(x)]$，可以用样本均值 $\frac1m\sum_{i=1}^m f(x_i)$ 进行估计。分别对目标函数中的两项作这样的近似，就得到当前批次的目标函数估计值：

$$
\widehat V=\frac1m\sum_{i=1}^{m}
\left[\log D(x_i)+\log(1-D(G(z_i)))\right].
$$

这里的 $\log$ 表示自然对数。以真实图像为例，若判别器为正确类别分配的概率从 $0.1$ 提高到 $0.9$，对应的负对数损失就会从约 $2.303$ 降至 $0.105$。这个负对数损失正是二元交叉熵在真实样本上的取值。

<span id="1-推导"></span>

<span id="1-判别器和生成器的损失函数"></span>

## 1. 从判别器的二分类任务推导两个网络的损失函数

<span id="12-discriminator"></span>

<span id="11-discriminator"></span>

<span id="11-判别器的二分类损失"></span>

<span id="11-判别器把真实样本和生成样本分开"></span>

### 1.1 判别器的二元交叉熵损失

更新判别器时，生成器的参数保持不变。我们为真实样本 $x$ 指定标签 1，为生成样本 $G(z)$ 指定标签 0，这就得到了一个标准的二分类问题。

设样本标签为 $y\in\{0,1\}$，判别器预测样本为真的概率为 $d$，则单个样本的二元交叉熵为

$$
\ell(d,y)=-y\log d-(1-y)\log(1-d).
$$

对真实样本，代入 $y=1$ 得到 $-\log d$。对生成样本，代入 $y=0$ 得到 $-\log(1-d)$。分别对两类样本的损失求期望，再将两个期望相加，就得到了判别器的损失函数：

$$
\mathcal{L}_D
=-\mathbb{E}_{x\sim p_{\mathrm{data}}}\log D(x)
-\mathbb{E}_{z\sim p_z}\log(1-D(G(z))).
$$

对照第 0 节的定义可以发现，$\mathcal L_D=-V(D,G)$，因此最小化判别器损失等价于最大化原始目标函数。

实现时还要留意求平均的范围。分别对 $m$ 个真实样本和 $m$ 个生成样本计算平均损失，再将两者相加，得到的是 $-\widehat V$。若将两类样本合并后对 $2m$ 个损失统一取平均，分母就从 $m$ 变成了 $2m$，损失及其梯度也会相应减半。

<span id="11-generator"></span>

<span id="12-generator"></span>

<span id="12-生成器的两种损失"></span>

<span id="12-生成器让生成样本更像真的"></span>

### 1.2 生成器的极小极大损失与非饱和损失

更新生成器时，判别器的参数保持不变。由于真实样本的分布与生成器无关，$V(D,G)$ 的第一项对生成器参数的梯度为零。因此，生成器只需最小化第二项：

$$
\mathcal{L}_{G}^{\mathrm{minimax}}
=\mathbb{E}_{z\sim p_z}\log(1-D(G(z))).
$$

训练初期，生成图像通常与真实图像差异较大，判别器很容易识别出生成样本，此时 $D(G(z))$ 接近 0。问题在于，原始损失在这个区域会趋于饱和，生成器很难从判别器获得足够大的梯度。

原论文提出了一种替代目标，即最大化 $\log D(G(z))$ 的期望。将它写成最小化损失的形式，相当于在更新生成器时将生成样本的目标标签设为 1，再计算二元交叉熵：

$$
\mathcal{L}_{G}^{\mathrm{alternative}}
=-\mathbb{E}_{z\sim p_z}\log D(G(z)).
$$

这种损失通常称为**非饱和损失（non-saturating loss）**。两种损失都鼓励生成器提高 $D(G(z))$，但当判别器能够轻易识别生成样本时，两种损失反向传播的梯度大小差别很大。

设判别器最后一层 sigmoid 函数的输入为 $u$，输出为 $d=\sigma(u)=1/(1+\exp(-u))$。对单个生成样本，利用 $\sigma'(u)=d(1-d)$ 和链式法则，可以分别求出两种损失对 $u$ 的导数：

$$
\frac{\mathrm d\log(1-d)}{\mathrm d u}=-d,
\qquad
\frac{\mathrm d(-\log d)}{\mathrm d u}=d-1.
$$

假设判别器将某张生成图像判为真实样本的概率为 $0.01$。此时，原始损失对 $u$ 的导数为 $-0.01$，非饱和损失的导数为 $-0.99$，后者的绝对值是前者的 99 倍。

根据链式法则，要得到损失对生成器参数 $\theta_G$ 的梯度，还需将上述导数乘以 $\nabla_{\theta_G}u$。在相同的模型参数和输入下，这个因子对两种损失相同。因此，当 $d$ 接近 0 时，非饱和损失能够避免梯度因额外乘上一个接近 0 的 $d$ 而衰减。

<span id="13-合起来看"></span>

<span id="13-极小极大目标与替代损失"></span>

<span id="13-换了生成器损失后总目标有什么不同"></span>

### 1.3 采用非饱和损失后两个网络的优化目标

在原始的极小极大问题中，生成器和判别器优化的是同一个目标函数 $V(D,G)$。生成器对其求最小值，判别器对其求最大值：

$$
\min_G\max_D\ V(D,G)
=\min_G\max_D\left[
\mathbb{E}_{x\sim p_{\mathrm{data}}}\log D(x)
+\mathbb{E}_{z\sim p_z}\log(1-D(G(z)))\right].
$$

采用非饱和损失后，判别器仍然最大化 $V(D,G)$，生成器则改为最大化 $\mathbb E_z[\log D(G(z))]$。此时两个网络的优化方向仍然相互对抗，但训练代码中需要分别定义它们的目标函数。

<span id="2-算法步骤"></span>

<span id="2-交替更新判别器和生成器"></span>

## 2. 交替训练时的参数更新与梯度传播

按照[原始论文中的算法 1](https://arxiv.org/pdf/1406.2661)，每轮训练先更新判别器 $k$ 次，再更新生成器一次。两步都需要对生成图像进行判别，但反向传播的范围不同。

1. **更新判别器。** 从训练集抽取一批真实图像，同时采样噪声生成一批图像。将两类图像的标签分别设为 1 和 0，最小化 $\mathcal L_D$。由于这一步只更新 $D$，可以在将生成图像输入判别器前，将它们从生成器的计算图中分离。
2. **更新生成器。** 重新采样噪声，将生成图像输入判别器，根据生成器损失更新 $G$。原论文的算法 1 使用极小极大损失。如果采用非饱和损失，则在这一步将生成图像的目标标签设为 1。

<img src="/images/llm-series/sourced/gan-generator-google.svg" alt="训练生成器时，梯度经过判别器反向传播到生成器。" width="900" style="background: white;" />

图中的黄色箭头表示第二步的反向传播过程。生成器损失先通过判别器传回生成图像，再由生成图像传回生成器参数。**更新生成器时，需要冻结判别器的参数，同时保留损失对判别器输入的梯度。** 如果在判别器的整个前向计算中关闭梯度记录，计算图就会在这里中断，生成器也就无法根据判别器的反馈更新参数。

<span id="reference"></span>

## 参考资料

1. [Goodfellow et al., Generative Adversarial Nets，第 3 节与 Algorithm 1](https://arxiv.org/abs/1406.2661)

<details class="image-credits" data-pagefind-ignore>
<summary>配图来源与许可</summary>

1. GAN 判别器的输入与训练目标示意图由本站绘制。相关教材为[《Dive into Deep Learning》GAN 章节](https://d2l.ai/chapter_generative-adversarial-networks/gan.html)，Aston Zhang、Zachary C. Lipton、Mu Li、Alexander J. Smola，[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)。另见[教材原图](/images/llm-series/sourced/gan-d2l.svg)。
2. [Google Developers，The Generator，Figure 1](https://developers.google.com/machine-learning/gan/generator)，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。

</details>
