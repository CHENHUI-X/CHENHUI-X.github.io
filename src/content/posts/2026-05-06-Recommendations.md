---
title: 机场与大模型 API 中转服务推荐
published: 2026-05-06
description: 介绍 XMRth 机场和 PackyAPI 大模型 API 中转服务，包括套餐、计费方式与使用前需要了解的事项。
category: Recommendations
tags:
- vpn
- llm
- api
- recommendations
draft: false
pin: true
---

XMRth 和 PackyAPI 解决的是两个问题。想给电脑或手机选一条代理线路，可以看 XMRth。想让代码里的请求转到大模型 API，可以看 PackyAPI。后者按调用扣费，ChatGPT 和 Claude 的网页会员要单独订阅。

文中有推广链接。套餐、价格和优惠是我写这篇文章时的记录，付款前记得看一眼结算页。

<span id="一机场服务推荐"></span>

<span id="一代理网络服务xmrth"></span>

### 一、XMRth 机场

#### [XMRth 机场](https://www.xmrth.lol/auth/register?code=nw2q)

写这篇文章时，我已经用了四年多 XMRth。选套餐时，建议先看常用地区有没有合适的节点，再看每月流量和同时在线的设备数。不同地区、时段的连接速度会有差别。

**套餐价格**

| 套餐 | 月付 | 季付 | 半年付 | 年付 |
| --- | :--: | :--: | :--: | :--: |
| V5 中继版 | ¥16 | ¥48 | ¥96 | ¥192 |
| V8 专线版 | ¥25 | ¥75 | ¥150 | ¥300 |

优惠码是 `XMRTH`。按表里的价格算，两档套餐年付都和连付 12 个月一样，区别在于一次付多久。

**怎么看线路说明**

- 客户端里能选的连接入口叫**节点**。节点标的地区、实际出口 IP 和目标平台对账号的地区要求，都可能影响访问。
- **中继**会先把流量转到中间服务器，再送往下一段线路。看套餐时留意不同线路怎么扣流量。
- **IPLC** 指国际私有租用线路（International Private Leased Circuit）。看到“专线”两个字，还可以再查一下哪一段走专线、出口在哪里。

**当时的套餐说明**

- 美港节点及 IPLC 线路，支持访问 ChatGPT、Claude、Gemini
- Netflix、YouTube、Disney+ 等流媒体访问支持
- 标称速率 300–1000 Mbps，最多 8 台设备同时在线

[注册 XMRth（推广链接）](https://www.xmrth.lol/auth/register?code=nw2q)

<span id="二大模型-api-中转站"></span>

<span id="二大模型-api-中转服务packyapi"></span>

### 二、PackyAPI 大模型 API 中转站

#### [PackyAPI](https://www.packyapi.com/register?aff=sIjX)

我写这篇文章时，PackyAPI 支持人民币充值，提供了 Claude Code、Codex、Gemini CLI 等工具的接入教程。

**一条请求会经过谁？**

你的应用 → PackyAPI 中转服务 → 它所连接的模型渠道 → 返回结果。

提示词、代码片段和上传的文件都会经过中转服务。拿它接编程工具之前，先看看工具会自动带上哪些文件、服务商会保留哪些日志。涉及公司或客户资料时，还要确认这些内容能否发给第三方。

**一次调用要花多少钱？**

- 当时充 1 元人民币，平台会记入 1 美元额度。这里的美元额度是平台内部的计费单位。
- 部分分组标到 0.2 折。算一笔请求的费用，要看模型的输入价、输出价、实际用量和分组倍率。
- 新用户当时可领 `$1` 体验额度，首次充值打 9 折。

同一个模型可能出现在多个分组里，走的渠道和计费规则也跟着变。当时平台有 27 个以上的分组，涉及 Claude、OpenAI Codex、Gemini、Azure GPT 等，页面上还会看到“官方”“AWS”“AWS-Q”这些渠道标签。

在“模型广场”左侧选一个令牌分组，右侧就会列出能用的模型和各自的输入、输出单价。

<img src="/images/llm-series/sourced/packy-model-groups.webp" alt="PackyAPI 官方文档截图，左侧红框是可用令牌分组，右侧是模型卡片与输入输出计费信息" width="980" />

比如让模型读一篇长文，只回一句摘要，费用可能主要花在输入上。换成根据一句提示写一篇长文，输出单价就更值得看了。

**接入时我建议先做三件事**

- 确认你使用的工具版本、接口地址、模型名称和认证方式与其当前教程相符
- 用实际会用到的功能各试一次，比如流式输出、工具调用或图片输入
- 先用不含敏感信息的小请求检查结果与实际扣费，再决定是否继续使用

[注册 PackyAPI（推广链接）](https://www.packyapi.com/register?aff=sIjX)

推广码为 `sIjX`。

<details class="image-credits" data-pagefind-ignore>
<summary>配图来源与许可</summary>

1. [PackyAPI 官方文档仓库，令牌分组查看](https://github.com/packyme/packy-docs/blob/main/src/docs/token/1-intro.md)，截图原样保留。[仓库 README](https://github.com/packyme/packy-docs#readme) 声明 MIT，界面与商标归各自权利人。

</details>
