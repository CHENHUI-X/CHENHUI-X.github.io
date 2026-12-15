---
title: XMRth 机场与 PackyAPI 大模型 API 中转服务推荐
published: 2026-05-06
description: 结合我使用 XMRth 的经历，介绍机场套餐的价格和线路选择，并说明 PackyAPI 的请求转发流程、令牌分组和调用费用。
category: Recommendations
tags:
- vpn
- llm
- api
- recommendations
draft: false
pin: true
---

XMRth 为电脑和手机提供网络代理线路，PackyAPI 则负责将应用程序发出的请求转发到相应的大模型 API，并按调用量计费。使用 ChatGPT 或 Claude 网页版的会员功能，仍需单独订阅对应的服务。

文中含有推广链接。套餐、价格和优惠均为写作时的记录，购买前请以结算页面显示的信息为准。

<span id="一机场服务推荐"></span>

<span id="一代理网络服务xmrth"></span>

<span id="一xmrth-机场"></span>

### 一、XMRth 机场的套餐与线路选择

<span id="xmrth-机场"></span>

#### [XMRth 套餐价格与注册入口](https://www.xmrth.lol/auth/register?code=nw2q)

写这篇文章时，我已经使用 XMRth 四年多了。不同地区、不同时间段的连接速度会有差异，因此我建议先确认常用地区是否有合适的节点，再根据每月流量需求和同时在线的设备数量选择套餐。

**写作时的套餐价格**

| 套餐 | 月付 | 季付 | 半年付 | 年付 |
| --- | :--: | :--: | :--: | :--: |
| V5 中继版 | ¥16 | ¥48 | ¥96 | ¥192 |
| V8 专线版 | ¥25 | ¥75 | ¥150 | ¥300 |

当时的优惠码为 `XMRTH`。按上表的标价计算，V5 中继版连续月付 12 个月共需 192 元，V8 专线版则需 300 元，两者都与各自的年付价格相同。两种付款方式的区别主要在于预付周期。

**线路说明中的几个常见术语**

- **节点**是客户端中可供选择的连接入口。判断某个节点是否适用时，除了节点标注的地区，还需考虑实际出口 IP 所在地，以及目标平台对账号地区的要求。
- **中继**是指流量先经过一台中间服务器，再由这台服务器转发至下一段线路。比较套餐时，还应留意各条线路的流量扣费规则。
- **IPLC** 指国际私有租用线路（International Private Leased Circuit）。如果套餐标注了“专线”，建议进一步确认线路中哪一段使用 IPLC，以及出口位于哪个地区。

**套餐标注的服务范围**

- 提供美国、香港节点及 IPLC 线路，支持访问 ChatGPT、Claude 和 Gemini。
- 支持访问 Netflix、YouTube 和 Disney+ 等流媒体平台。
- 标称速率为 300–1000 Mbps，最多支持 8 台设备同时在线。

[注册 XMRth（推广链接）](https://www.xmrth.lol/auth/register?code=nw2q)

<span id="二大模型-api-中转站"></span>

<span id="二大模型-api-中转服务packyapi"></span>

<span id="二packyapi-大模型-api-中转站"></span>

### 二、PackyAPI 的请求转发与计费方式

<span id="packyapi"></span>

#### [PackyAPI 中转服务与注册入口](https://www.packyapi.com/register?aff=sIjX)

写作时，PackyAPI 支持人民币充值，并提供了在 Claude Code、Codex 和 Gemini CLI 等工具中接入中转服务的教程。

**请求转发流程与数据隐私**

应用程序将请求发送给 PackyAPI，PackyAPI 再将请求转发至相应的模型渠道，并把模型的响应返回给应用程序。

这意味着请求中的提示词、代码片段以及上传的文件都会经过中转服务。接入编程工具前，我建议先了解工具会自动附带哪些文件、服务商会保留哪些日志。如果请求涉及公司或客户资料，还需要确认是否允许将这些内容发送给第三方。

**充值额度与模型调用费用**

- 当时每充值 1 元人民币，平台会记入 1 美元额度。这里的“美元”是平台内部的计费单位。
- 部分分组标注的折扣低至 0.2 折。单次请求的实际费用取决于模型的输入和输出单价、相应的用量以及分组倍率。
- 新用户可领取 `$1` 体验额度，首次充值享受 9 折优惠。

PackyAPI 当时提供了 27 个以上的令牌分组，涉及 Claude、OpenAI Codex、Gemini、Azure GPT 等，页面上还标有“官方”“AWS”和“AWS-Q”等渠道名称。同一个模型可能出现在多个分组中，不同分组对应的渠道和计费规则也可能不同。

如下图所示，在“模型广场”左侧的红框内选择令牌分组后，右侧的模型卡片会列出该分组支持的模型，以及各个模型的输入和输出单价。

<img src="/images/llm-series/sourced/packy-model-groups.webp" alt="PackyAPI 官方文档截图，左侧红框是可用令牌分组，右侧是模型卡片与输入输出计费信息" width="980" />

我建议结合实际任务中输入和输出的长度来比较价格。例如，让模型将一篇长文概括为一句话时，输入费用可能占总费用的大部分。如果任务是根据一句提示撰写长文，输出单价对总费用的影响往往更大。

**接入前的配置与计费验证**

- 对照服务商当前的接入教程，核对工具版本、接口地址、模型名称和认证方式。
- 根据实际使用场景，分别测试流式输出、工具调用或图片输入等功能。
- 用一条不含敏感信息的简短请求核对返回结果和实际扣费，再决定是否继续使用。

[注册 PackyAPI（推广链接）](https://www.packyapi.com/register?aff=sIjX)

推广码为 `sIjX`。

<details class="image-credits" data-pagefind-ignore>
<summary>配图来源与许可</summary>

1. [PackyAPI 官方文档仓库，令牌分组查看](https://github.com/packyme/packy-docs/blob/main/src/docs/token/1-intro.md)，截图原样保留。[仓库 README](https://github.com/packyme/packy-docs#readme) 声明 MIT，界面与商标归各自权利人。

</details>
