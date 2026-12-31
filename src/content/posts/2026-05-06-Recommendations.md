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
---

给电脑或手机选择代理线路，主要看节点、流量和同时在线的设备数。给编程工具接入大模型 API，我更关心它支持哪些模型、每次请求如何计费，以及代码和文件会经过哪些服务。这篇文章分别介绍我推荐的 XMRth 机场和 PackyAPI 中转服务。

两项服务的费用各自独立。XMRth 按套餐收费，PackyAPI 按 API 调用量计费。如果要使用 ChatGPT 或 Claude 网页版的会员功能，还需要单独订阅。

文中含有推广链接。以下套餐、价格和优惠均为写作时的记录，购买前请以结算页面显示的信息为准。

<span id="一机场服务推荐"></span>

<span id="一代理网络服务xmrth"></span>

<span id="一xmrth-机场"></span>

### 一、XMRth 机场的套餐与线路选择

<span id="xmrth-机场"></span>

#### [XMRth 套餐价格与注册入口](https://www.xmrth.lol/auth/register?code=nw2q)

写这篇文章时，我已经使用 XMRth 四年多了。选择套餐时，我会先确认常用地区有哪些节点，再根据每月的流量需求和同时在线的设备数量比较不同套餐。即使使用同一条线路，不同地区、不同时段的连接速度也会有差异。

下表列出了当时 V5 中继版和 V8 专线版的套餐价格，优惠码为 `XMRTH`。

| 套餐 | 月付 | 季付 | 半年付 | 年付 |
| --- | :--: | :--: | :--: | :--: |
| V5 中继版 | ¥16 | ¥48 | ¥96 | ¥192 |
| V8 专线版 | ¥25 | ¥75 | ¥150 | ¥300 |

按表中的标价折算，无论按月、按季、按半年还是按年付款，V5 中继版平均每月都是 16 元，V8 专线版都是 25 元。例如，V5 连续月付 12 个月共需 192 元，与年付价格相同，因此可以根据自己的预付习惯选择付款周期。

**比较中继版和专线版时，我会核对以下三项信息。**

- **节点与出口地区**。节点是客户端中可供选择的连接入口。除了节点标注的地区，还要核对实际出口 IP 所在地和目标平台对账号地区的要求。
- **中继线路的流量计算方式**。中继线路会先将流量转发到中间服务器，再由它转发至下一段线路。估算每月需要多少流量时，应按常用线路的扣费规则计算。
- **专线覆盖的范围**。IPLC 指国际私有租用线路（International Private Leased Circuit）。比较标注为“专线”的套餐时，可以进一步确认哪一段使用 IPLC，以及线路最终从哪个地区接入互联网。

按当时的套餐说明，XMRth 提供美国、香港节点及 IPLC 线路，标称速率为 300–1000 Mbps，最多支持 8 台设备同时在线。支持访问的服务包括 ChatGPT、Claude、Gemini，以及 Netflix、YouTube 和 Disney+ 等流媒体平台。

[注册 XMRth（推广链接）](https://www.xmrth.lol/auth/register?code=nw2q)

<span id="二大模型-api-中转站"></span>

<span id="二大模型-api-中转服务packyapi"></span>

<span id="二packyapi-大模型-api-中转站"></span>

### 二、PackyAPI 的请求转发与计费方式

<span id="packyapi"></span>

#### [PackyAPI 中转服务与注册入口](https://www.packyapi.com/register?aff=sIjX)

写作时，PackyAPI 支持人民币充值，并提供了 Claude Code、Codex 和 Gemini CLI 等编程工具的接入教程。使用这类中转服务时，我建议在配置接口之前，先确认请求会携带哪些数据，再比较不同渠道的实际调用费用。

**请求转发与数据隐私**

应用程序将请求发送给 PackyAPI，由它转发至相应的模型渠道，再将模型的响应返回给应用程序。因此，请求中的提示词、代码片段和上传的文件都会经过中转服务。

对编程工具来说，尤其需要留意工具自动附带的文件和服务商保留的日志。如果请求中涉及公司或客户资料，还需要确认这些内容是否允许发送给第三方。

**充值额度与调用费用如何计算**

当时每充值 1 元人民币，PackyAPI 会记入 1 美元额度，这里的“美元”是平台内部的计费单位。新用户可领取 `$1` 体验额度，首次充值享受 9 折优惠。

每次调用扣除多少额度取决于所选的令牌分组、模型的输入和输出单价，以及两部分的实际用量。

PackyAPI 当时提供了 27 个以上的令牌分组，涉及 Claude、OpenAI Codex、Gemini、Azure GPT 等，部分分组标注的折扣低至 0.2 折。页面上的“官方”“AWS”和“AWS-Q”等名称表示不同的模型渠道。同一个模型可能出现在多个分组里，各组的渠道和计费倍率也可能不同。

如下图所示，在“模型广场”左侧选择令牌分组时，可以看到分组名称旁标注的倍率。右侧的模型卡片则列出了该组支持的模型，以及每个模型的输入和输出单价。

<img src="/images/llm-series/sourced/packy-model-groups.webp" srcset="/images/_responsive/llm-series/sourced/packy-model-groups-480.webp 480w, /images/_responsive/llm-series/sourced/packy-model-groups-720.webp 720w, /images/_responsive/llm-series/sourced/packy-model-groups-1080.webp 1080w, /images/_responsive/llm-series/sourced/packy-model-groups-1440.webp 1440w" sizes="(max-width: 767px) calc(100vw - 3.75rem), 744px" alt="PackyAPI 官方文档截图，左侧红框是可用令牌分组，右侧是模型卡片与输入输出计费信息" width="980" height="727" loading="lazy" decoding="async" />

以截图中的 `gpt-5-codex-low` 为例，每百万个输入 Token 的标价为 `$0.3750`，每百万个输出 Token 的标价为 `$3.0000`，输出单价是输入单价的 8 倍。按这个模型的标价，输入 8 个 Token 和输出 1 个 Token 的费用相同。

因此，比较调用费用时，我会结合具体任务估算输入和输出的比例。如果让模型将一篇长文概括为一句话，输入量可能远超输出量的 8 倍，费用主要来自输入。反过来，如果只提供一句提示，让模型生成一篇长文，输出单价对总费用的影响就更大。

**接入编程工具后如何验证**

我建议先对照服务商当前的接入教程，核对工具版本、接口地址、模型名称和认证方式。随后发送一条不含敏感信息的简短请求，检查返回结果与实际扣费是否符合预期。若日常工作依赖流式输出、工具调用或图片输入，还应分别验证这些功能，再决定是否继续使用。

[注册 PackyAPI（推广链接）](https://www.packyapi.com/register?aff=sIjX)，推广码为 `sIjX`。

<details class="image-credits" data-pagefind-ignore>
<summary>配图来源与许可</summary>

1. [PackyAPI 官方文档仓库，令牌分组查看](https://github.com/packyme/packy-docs/blob/main/src/docs/token/1-intro.md)，截图原样保留。[仓库 README](https://github.com/packyme/packy-docs#readme) 声明 MIT，界面与商标归各自权利人。

</details>
