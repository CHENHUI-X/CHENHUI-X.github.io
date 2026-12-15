---
title: 分类模型的概率准不准，怎么校准
published: 2024-04-10
description: 预测概率为 80% 的样本，真的有约 80% 是正例吗？用校准曲线检查概率，再用 sigmoid 或 isotonic 方法校准。
category: Machine Learning
tags:
- machine learning
- calibration
draft: false
---

<span id="0-前言"></span>

<span id="0-概率校准要解决什么问题"></span>

## 0. 预测 80% 到底是什么意思

模型预测用户有 80% 的概率会点开一件商品，结果用户直接滑过去了。这个 80% 报高了吗？

单看这一次曝光还判断不了。把模型预测点击率在 80% 左右的曝光都找出来，如果每 100 次里大约有 80 次点击，这个分数就报得挺准。如果长期只有 60 次点击，模型就太乐观了。**预测概率和实际发生频率能不能对上，说的就是概率校准。**

这和 [AUC 衡量的排序能力](/posts/2024-04-12-auc-gauc/#31-算法1)是两回事。比如把所有曝光的预测概率都平方，80% 变成 64%，商品之间的高低顺序和 AUC 却原封不动。

<span id="1-校准曲线"></span>

## 1. 用校准曲线检查预测概率

在独立评估集上，按预测概率把样本分组。可以每 10 个百分点分一组，也可以把样本排好序，分成数量接近的几组。每组画一个点，横坐标是组内平均预测概率，纵坐标是实际正例比例。

假设一组有 10 次曝光，平均预测概率为 0.8，实际有 6 次点击，这个点就画在 $(0.8,0.6)$。它落在对角线下方，说明模型在这组样本里预测偏高。反过来，点落在对角线上方，说明预测偏低。不过 10 次曝光里多一次点击，纵坐标就会变动 0.1，所以看曲线还得看每组有多少样本。

![四种分类器的校准曲线与预测分布](/images/llm-series/sourced/calibration-official.png)

上图是 scikit-learn 在同一份二分类数据上比较四种模型的结果。上半张图里，离黑色虚线越近，预测概率就越接近实际正例比例。下方每根柱子告诉我们，这个区间里有多少样本。

- **逻辑回归（绿）** 的曲线大体贴着对角线。它直接用对数损失拟合概率，模型假设和数据吻合时，给出的概率往往比较准。
- **高斯朴素贝叶斯（橙）** 把大量样本推到了 0 和 1 附近。看橙线最左端，预测概率接近 0，实际仍有一成左右是正例。这种模型假定给定类别后各特征相互独立。遇到重复或高度相关的特征，同一份证据就可能被算好几次，让预测过于自信。
- **线性 SVC（紫）** 的分数大多挤在中间。示例用训练集上的最大、最小分数做线性缩放，再把越界值截到 $[0,1]$。这个操作只用到了分数范围，没用到各组的正例比例。看紫线上横坐标约 0.75 的点，实际正例比例已超过 0.9。
- **随机森林（粉）** 取多棵树预测概率的平均值。当真实概率接近 0 时，有些树给出 0，有些树因抽样波动给出稍大的值，平均值就会被往上拉。靠近 1 时情况反过来。所以图中的粉色柱子在两端往里收了一些。

<span id="2-calibrating-a-classifier"></span>

## 2. 如何校准分类器

把分类器给出的分数记作 $f(x)$。校准器要学一个函数 $g$，把这个分数换成概率 $g(f(x))$。比如模型经常报 0.8，而这批样本长期只有六成是正例，校准器就该把预测往 0.6 附近调。

最简单的做法是把数据分成三份。训练集用来训练分类器，校准集用来学习分数和实际频率的关系，最后用测试集比较校准前后的曲线。分类器往往在自己见过的样本上表现更好，拿这些分数去拟合校准器，容易高估它在新样本上的把握。

<span id="21-函数介绍"></span>

<span id="21-calibratedclassifiercv-的数据划分与预测"></span>

### 2.1 CalibratedClassifierCV 怎么划分数据

如果舍不得单独划一块数据做校准，可以用 [CalibratedClassifierCV](https://scikit-learn.org/stable/modules/generated/sklearn.calibration.CalibratedClassifierCV.html) 做交叉验证。

<img src="/images/llm-series/sourced/calibration-cv-sklearn-original.png" alt="先留出最终测试集，再在训练数据内部轮换五个折" style="background: white; padding: 0.5rem;" />

图右侧的测试集先放到一边。把左侧训练数据分成五份，每轮用绿色的四份训练分类器，再给蓝色的那份打分。轮换五次，每个样本都拿到了一个分数，给它打分的模型恰好没用它训练过。这叫**折外预测**。

有了折外分数和对应的真实标签，接下来有两种用法。

- `ensemble=True` 时，每轮用蓝色那一折单独拟合一个校准器，和当轮分类器配成一组。预测新样本时，五组各给一个校准后的概率，最后取平均。
- `ensemble=False` 时，把五折的分数合在一起拟合一个校准器，再用左侧全部训练数据重新训练一个分类器。预测时只用这一组。

拟合好的组合保存在 `calibrated_classifiers_` 中。[predict_proba](https://scikit-learn.org/stable/glossary.html#term-predict_proba) 返回各类别的概率，[predict](https://scikit-learn.org/stable/glossary.html#term-predict) 选择概率最高的类别。

从 scikit-learn 1.6 起，`ensemble` 默认是 `"auto"`。普通分类器默认走第一种流程。如果手里已有训练好的模型，可以用 `FrozenEstimator` 包起来，再传入独立的校准集。此时默认关闭集成，模型参数保持不变，所有传入的样本都用来校准。

### 2.2 校准方法

<span id="221-sigmoid-方法"></span>

#### 2.2.1 sigmoid 校准

设第 $i$ 个样本的分数为 $f_i$，真实标签为 $y_i\in\{0,1\}$。sigmoid 校准用一条 S 形曲线把分数映射为正例概率 $\hat p_i$。

$$
\hat p_i=\frac{1}{1+\exp(Af_i+B)}.
$$

这里沿用 Platt 的写法，指数前没有负号，所以当分数越高越像正例时，拟合出来的 $A$ 通常为负。比如 $A=-1,B=0$ 时，分数 0 对应的概率是 0.5，分数 2 对应的概率约为 0.881。

训练时通过最小化对数损失来拟合 $A$ 和 $B$。$|A|$ 越大，曲线越陡。若 $A\ne0$，曲线在 $f_i=-B/A$ 处经过 0.5。这种方法只需估计两个参数，校准样本少时往往比较稳，但遇到一条 S 形曲线拟合不好的关系，就可以试试下面的保序回归。

<span id="222-isotonic-方法"></span>

#### 2.2.2 isotonic 保序回归

保序回归允许曲线自由弯曲，只要求分数更高的样本得到的概率至少和低分样本一样高。对于 $n$ 个等权样本，目标是让校准概率 $\hat p_i$ 尽量接近标签 $y_i$，同时满足这个顺序约束。

$$
\min_{\hat p_1,\ldots,\hat p_n}\sum_{i=1}^n(y_i-\hat p_i)^2,
\qquad f_i\le f_j\ \Longrightarrow\ \hat p_i\le\hat p_j.
$$

假如三个样本的分数依次为 0.2、0.4、0.6，标签依次为 0、1、0。直接照着标签输出，后两个点就从 1 掉到了 0。把这两个点合在一起，取它们的正例比例 0.5，最终输出就是 0、0.5、0.5。对落在拟合节点之间的新分数，[scikit-learn 的保序回归](https://scikit-learn.org/stable/modules/isotonic.html)用线性插值计算概率。例如分数 0.3 介于 0.2 和 0.4 正中间，得到的概率是 0.25。相关接口见 [sklearn.isotonic](https://scikit-learn.org/stable/modules/classes.html#module-sklearn.isotonic)。

这种灵活性也有代价。某个区间如果只有几个样本，一两个标签就能改变整段曲线。scikit-learn 建议在校准样本远少于 1000 个时谨慎使用保序回归。用五折集成时，要看每个校准器实际分到多少样本，还要看各个分数段里有多少正负例。

最后，回到开头的排序问题。对同一批分数做一次严格递增的变换，AUC 会保持不变。保序回归却可能让原本一高一低的两个分数打平，就像刚才的 0.4 和 0.6。例子里 0.4 对应正例，0.6 对应负例。原来这一对排反了，得 0 分，打平后就能拿到半分。多个模型各自校准再取平均，同样可能改变排序。所以在测试集上比较校准曲线时，也值得顺手重算一次 AUC。

<span id="references"></span>

## 参考资料

[1] [Sklearn-calibration](https://scikit-learn.org/stable/modules/calibration.html)

[2] [模型校准(Calibration of Models)技术](https://zhuanlan.zhihu.com/p/502959226)

<details class="image-credits" data-pagefind-ignore>
<summary>配图来源与许可</summary>

1. [scikit-learn 四模型校准比较](https://scikit-learn.org/stable/auto_examples/calibration/plot_compare_calibration.html)，scikit-learn developers，[BSD 许可](/images/llm-series/sourced/scikit-learn-license.txt)。
2. [scikit-learn，Cross-validation](https://scikit-learn.org/stable/modules/cross_validation.html)，scikit-learn developers，BSD-3-Clause，[原图链接](https://scikit-learn.org/stable/_images/grid_search_cross_validation.png)。

</details>
