---
title: GAN 的损失函数是怎么推出来的
published: 2024-04-11
description: 从真假二分类推导判别器损失，再看生成器为什么常用非饱和损失，以及两个网络如何交替更新。
category: Deep Learning
tags:
- deep learning
- mathematics
- gan
draft: false
---

<span id="0-前言"></span>

<span id="0-gan-的训练目标"></span>

## 0. 生成器和判别器各自要学什么

拿生成图片来说，生成器 $G$ 负责把随机噪声 $z$ 变成图片，判别器 $D$ 负责猜一张图来自训练集，还是由 $G$ 生成的。$D(x)$ 越接近 1，它就越相信图片 $x$ 来自训练集。

两个网络看着同一张生成图，想要的结果恰好相反。判别器希望给它打低分，生成器希望它能拿高分。[原始论文](https://arxiv.org/abs/1406.2661)把这场较量写成一个极小极大问题：

$$
\min_G\max_D\left[
\mathbb{E}_{x\sim p_{\mathrm{data}}}\log D(x)
+\mathbb{E}_{z\sim p_z}\log(1-D(G(z)))\right]
$$

把括号里的整个式子记作 $V(D,G)$。判别器把真图的 $D(x)$ 往 1 推，把假图的 $D(G(z))$ 往 0 推，两个对数就都变大了。生成器只影响第二项，它把 $D(G(z))$ 往 1 推，就能让这一项变小。

<img src="/images/llm-series/annotated/statistics-gan-annotated.webp" alt="噪声经过生成器，生成样本与真实样本分别进入判别器" width="780" />

图里有两条路通向同一个判别器④。一路从噪声①出发，经过生成器②得到假图 $G(z)$。另一路是从训练集抽来的真图③，直接交给判别器。两条路分别对应公式中的生成样本项和真实样本项。

<span id="01-先把期望读成一批样本的平均"></span>

### 0.1 用样本平均近似期望

真图 $x$ 来自数据分布 $p_{\mathrm{data}}$，噪声 $z$ 来自我们选定的分布 $p_z$，比如标准正态分布。一次训练可以各抽 $m$ 个样本，真图和噪声之间无需配对。

$\mathbb E_{x\sim p}[f(x)]$ 表示按分布 $p$ 对 $f(x)$ 加权平均。实际训练通常无法遍历整个分布，因此抽取 $m$ 个样本，用 $\frac1m\sum_{i=1}^m f(x_i)$ 近似期望。于是前面的目标在一个 batch 上变成：

$$
\widehat V=\frac1m\sum_{i=1}^{m}
\left[\log D(x_i)+\log(1-D(G(z_i)))\right].
$$

这里用自然对数。判别器给正确类别的概率从 $0.1$ 提高到 $0.9$，负对数损失就从约 $2.303$ 降到 $0.105$。判错时越自信，付出的代价越高。

<span id="1-推导"></span>

## 1. 判别器和生成器的损失函数

<span id="12-discriminator"></span>

<span id="11-discriminator"></span>

<span id="11-判别器的二分类损失"></span>

### 1.1 判别器：把真实样本和生成样本分开

判别器要把真实样本 $x$ 判为真、生成样本 $G(z)$ 判为假。更新 $D$ 时固定 $G$。

设标签为 $y\in\{0,1\}$，模型认为样本为真的概率为 $d$，则二元交叉熵为

$$
\ell(d,y)=-y\log d-(1-y)\log(1-d).
$$

代入 $y=1$，只剩 $-\log d$；代入 $y=0$，只剩 $-\log(1-d)$。因此，真实样本标签为 1、生成样本标签为 0 时，分别求平均再相加就得到判别器损失：

$$
\mathcal{L}_D
=-\mathbb{E}_{x\sim p_{\mathrm{data}}}\log D(x)
-\mathbb{E}_{z\sim p_z}\log(1-D(G(z))).
$$

这正好是开头目标的相反数，即 $\mathcal L_D=-V(D,G)$。实际计算时，分别对 $m$ 张真图和 $m$ 张假图取平均再相加，就得到 $-\widehat V$。如果代码对这 $2m$ 个损失统一取平均，损失和梯度都会缩小一半。

<span id="11-generator"></span>

<span id="12-generator"></span>

<span id="12-生成器的两种损失"></span>

### 1.2 生成器：让生成样本更像真的

轮到生成器时，先固定判别器的参数。真图项里没有 $G$，所以只剩下这一项需要最小化：

$$
\mathcal{L}_{G}^{\mathrm{minimax}}
=\mathbb{E}_{z\sim p_z}\log(1-D(G(z))).
$$

问题出在训练初期。假图很容易被认出来，$D(G(z))$ 接近 0，原始损失传回的梯度也容易接近 0。生成器明明最需要改进，这时却很难学到东西。论文给出另一种办法，直接把假图的目标标签设为 1，用下面的交叉熵来训练生成器：

$$
\mathcal{L}_{G}^{\mathrm{alternative}}
=-\mathbb{E}_{z\sim p_z}\log D(G(z)).
$$

这种写法通常称为**非饱和损失（non-saturating loss）**。两种损失都鼓励生成器提高 $D(G(z))$，为什么第二种在训练初期更好用？

设判别器最后一层 sigmoid 的输入为 $u$，输出为 $d=\sigma(u)=1/(1+\exp(-u))$。利用 $\sigma'(u)=d(1-d)$，可以算出两种损失对 $u$ 的导数：

$$
\frac{\mathrm d\log(1-d)}{\mathrm d u}=-d,
\qquad
\frac{\mathrm d(-\log d)}{\mathrm d u}=d-1.
$$

假设判别器只给一张假图打了 $0.01$ 分。原始损失对 $u$ 的导数是 $-0.01$，非饱和损失则是 $-0.99$，后者的绝对值是前者的 99 倍。沿着同一次前向计算往回传，两者还要乘上同一个 $\nabla_{\theta_G}u$，才能得到这张图对生成器参数 $\theta_G$ 的梯度。

<span id="13-合起来看"></span>

<span id="13-极小极大目标与替代损失"></span>

### 1.3 换了生成器损失后，总目标有什么不同

采用原始极小极大目标时，生成器最小化、判别器最大化同一个 $V(D,G)$：

$$
\min_G\max_D\ V(D,G)
=\min_G\max_D\left[
\mathbb{E}_{x\sim p_{\mathrm{data}}}\log D(x)
+\mathbb{E}_{z\sim p_z}\log(1-D(G(z)))\right].
$$

换成非饱和损失后，判别器依旧最大化 $V$。生成器则改为最大化 $\mathbb E_z[\log D(G(z))]$。这时两个网络各有自己的目标函数。

<span id="2-算法步骤"></span>

## 2. 交替更新判别器和生成器

[原始论文 Algorithm 1](https://arxiv.org/pdf/1406.2661) 每轮先更新判别器 $k$ 次，再更新生成器一次。两步的区别在于梯度要传到哪里。

1. **训练判别器。** 抽一批真图，再让生成器画一批假图。把真图标为 1、假图标为 0，最小化 $\mathcal L_D$。这一步只更新 $D$，可以把假图从生成器的计算图中分离。
2. **训练生成器。** 重新抽噪声生成假图，送进判别器，按选定的生成器损失更新 $G$。算法框里用的是原始损失，换成非饱和损失时，就把同一类假图的目标标签改成 1。

<img src="/images/llm-series/sourced/gan-generator-google.svg" alt="Google 教程原图：生成器训练时，反向传播经过判别器回到生成器" width="900" style="background: white;" />

图中的黄色箭头从损失出发，穿过判别器，一直回到生成器。**训练生成器时，冻结的是判别器的参数，仍然要算损失对输入图片的梯度。** 如果把判别器的整个前向过程放进不记录梯度的区域，这条路就断了。

<span id="reference"></span>

## 参考资料

1. [Goodfellow et al., Generative Adversarial Nets，第 3 节与 Algorithm 1](https://arxiv.org/abs/1406.2661)

<details class="image-credits" data-pagefind-ignore>
<summary>配图来源与许可</summary>

1. [《Dive into Deep Learning》GAN 章节](https://d2l.ai/chapter_generative-adversarial-networks/gan.html)，Aston Zhang、Zachary C. Lipton、Mu Li、Alexander J. Smola，[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)。中文标注版沿用 [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)，[查看原始图片](/images/llm-series/sourced/gan-d2l.svg)。
2. [Google Developers，The Generator，Figure 1](https://developers.google.com/machine-learning/gan/generator)，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。

</details>
