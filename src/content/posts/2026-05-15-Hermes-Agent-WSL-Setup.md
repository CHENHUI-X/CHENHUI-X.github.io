---
title: 在 WSL2 上部署 Hermes Agent：接入微信、配置浏览器和后台服务
published: 2026-05-15
description: 以微信发起的网页阅读任务为例，介绍如何在 WSL2 中安装 Hermes Agent、配置微信网关和 Camofox 浏览器服务，并通过 systemd 与 Windows 计划任务恢复服务。
category: Technical
tags:
- llm
- agent
- devops
- tool
draft: false
---

<span id="0-前言"></span>

<span id="0-部署环境与使用场景"></span>

<span id="0-让手机发来的消息得到回复需要配置什么"></span>

## 0. 部署目标与运行环境

我希望在手机上给 Hermes 发一篇文章的链接，让它打开网页，把文中的小标题整理好发回微信。平时不必一直开着终端，电脑重启后，只要重新登录 Windows，就能继续使用。

我把 Hermes Agent 装在 Windows 11 的 WSL2 里，Linux 发行版选用 Ubuntu。这样既能沿用熟悉的 Linux 工具和路径，也可以直接在 Windows 上管理启动任务。关于 Agent 如何选择工具，可以参考[LangChain 应用开发篇](/posts/2024-04-24-lang-chain-series/)。

这次部署参考的是 2026 年 10 月 7 日的文档。此后，Hermes 将微信和 Camofox 浏览器的接入功能移到了插件中，第 3 节和第 5 节会分别介绍相应的配置。如果平时习惯使用 PowerShell，Hermes 也提供了[原生 Windows 版本](https://github.com/NousResearch/hermes-agent)。

<span id="1-hermes-agent-是什么"></span>

## 1. Hermes Agent 如何处理微信发来的网页阅读请求

[Hermes Agent](https://github.com/NousResearch/hermes-agent) 是 Nous Research 开源的智能助手。为了区分聊天、消息收发和网页读取这三部分功能，我们可以对同一篇文章做两次测试。

| 测试 | 在微信中发送的内容 | 验证的功能 |
|---|---|---|
| 根据正文提取小标题 | 粘贴一篇短文的正文，请 Hermes 按顺序列出小标题 | 微信收发、用户权限和模型调用 |
| 根据链接提取小标题 | 只发送同一篇文章的链接，请 Hermes 用浏览器打开网页，按顺序列出小标题 | 在第一项的基础上增加浏览器调用与网页读取 |

两次请求都会经过**网关（Gateway）**。网关接收微信消息，核对发送者权限，再将允许执行的请求交给 Agent。对于第一条消息，模型可以直接根据正文作答。对于第二条消息，Agent 需要根据模型给出的工具调用参数打开链接，将浏览器读到的网页内容返回给模型，再由模型整理小标题。两次回复最终都通过网关发回微信。

测试时，建议分别在两个新会话中发送正文和链接，并核对第二次请求的工具调用记录。否则，模型可能直接沿用上一轮的答案，即使小标题全部正确，也无法确认它是否实际读取了网页。

如果还启用了终端工具，获准发起任务的用户就可能通过 Agent 在这台电脑上执行命令。接入微信前，请按照 [Hermes 安全文档](https://hermes-agent.nousresearch.com/docs/user-guide/security)限定允许访问的用户、可调用的工具和工作目录。

<span id="2-在-wsl-上安装"></span>

## 2. 在 WSL2 的 Ubuntu 发行版中安装 Hermes Agent

<span id="21-先记环境再装软件"></span>

<span id="21-wsl-环境检查与版本记录"></span>

<span id="21-检查-wsl并记下安装版本"></span>

### 2.1 确认 WSL 版本、发行版名称和运行状态

![Windows 进程通过 WSL 服务与运行在虚拟机中的 Linux 发行版通信。](/images/llm-series/sourced/microsoft-wsl-architecture.png)

如图所示，Windows 是宿主系统，Ubuntu 运行在 WSL2 的 Linux 虚拟机中，两者通过 hvsocket 等机制通信。下文的 `powershell` 命令在 Windows 中执行，用于管理 WSL 实例。`bash` 命令则在 Ubuntu 中执行，用于安装和运行 Hermes。启动和通信过程可参考 [Microsoft 对 WSL2 启动过程的说明](https://github.com/microsoft/WSL/blob/master/doc/docs/technical-documentation/boot-process.md)。

在 PowerShell 中执行以下命令，分别查询 WSL 组件版本和已安装的 Linux 发行版。

```powershell
wsl --version
wsl --list --verbose
```

要确认 Ubuntu 是否使用 WSL2，请查看第二条命令输出中该发行版对应的 `VERSION` 列，预期值为 `2`。`STATE` 列显示它当前是否正在运行。如果列表为空，先按照 [Microsoft 安装指南](https://learn.microsoft.com/en-us/windows/wsl/install)安装发行版。

我安装的发行版叫 `Ubuntu`，因此用 `wsl -d Ubuntu` 进入。如果你的列表中显示 `Ubuntu-24.04`，命令就改为 `wsl -d Ubuntu-24.04`。第 4 节创建计划任务时，也要使用这个名称。

进入 Ubuntu 后，用 `whoami` 和 `pwd` 确认用户名与工作目录。输入 `exit` 可返回 PowerShell，其他参数见 [WSL 命令说明](https://learn.microsoft.com/en-us/windows/wsl/basic-commands)。

为了方便日后排查升级引起的兼容性问题，建议记录 Windows、WSL、Ubuntu、Hermes 的版本以及模型供应商和浏览器后端。密钥、令牌和 cookie 单独保存在本机的凭证配置中。

<span id="22-安装与基本配置"></span>

### 2.2 安装 Hermes 并配置模型供应商

按照[官方 WSL 指南](https://hermesagent.com/docs/user-guide/windows-wsl-quickstart)，在 Ubuntu 中以普通用户身份下载安装脚本。用 `less` 阅读脚本后按 `q` 退出，确认安装内容后再执行最后一条命令。

```bash
curl -fsSL https://hermesagent.com/install.sh -o /tmp/hermes-install.sh
less /tmp/hermes-install.sh
# 阅读并确认安装内容后再执行
bash /tmp/hermes-install.sh
```

如果脚本启动失败，先检查路径和换行符。Windows 的 `C:\` 在 WSL 中通常挂载到 `/mnt/c/`，Ubuntu 普通用户的主目录通常位于 `/home/` 下。若报错中同时出现 `bad interpreter` 和 `^M`，应检查脚本是否使用了 Windows 的 CRLF 换行符。

安装完成后，按安装器的提示加载环境变量，运行 `hermes setup` 配置模型，再用后两条命令查看当前版本支持的 Hermes 命令和网关子命令。

```bash
hermes setup
hermes --help
hermes gateway --help
```

我在配置向导中选择了 OpenRouter。使用其他供应商时，选择对应的模型并配置密钥即可。

这里有两个容易混淆的参数。我曾将单个任务的上限设为 100 轮，将单条命令的超时时间设为 600 秒。即使任务只执行了一轮，其中某条命令也可能因为耗时超过 600 秒而超时。反过来，如果 Agent 在反复执行同一个动作，应先从日志中查明重试原因，再判断是否需要调整这两个参数。

<span id="23-先在前台跑通"></span>

<span id="23-前台聊天与网关测试"></span>

<span id="23-先在终端测试聊天和网关"></span>

### 2.3 在前台分别验证模型调用与网关收发

在 Ubuntu 终端运行 `hermes`，直接粘贴第 1 节选好的正文，请它列出小标题。将回答与原文逐项对照。若终端中已经无法正常作答，先检查模型配置和网络连接。

模型调用正常后，再配置微信网关。首次测试建议用[前台运行方式](https://hermesagent.com/docs/user-guide/messaging#gateway-commands)，这样从手机发出消息时，就能同时观察网关日志。完成下一节的扫码和权限配置后，再执行 `hermes gateway`。

<span id="3-微信网关配置"></span>

## 3. 配置个人微信网关与发送者权限

这里接入的是个人微信，在向导中应选择 Weixin，企业微信对应的选项是 WeCom。根据[官方 Weixin 指南](https://hermesagent.com/docs/user-guide/messaging/weixin)，新版 Hermes 会自动安装 `weixin` 插件。执行下面的命令后，选择 Weixin，用手机扫码确认登录。

```bash
hermes gateway setup
```

向导会保存 iLink 机器人的凭证。接下来要决定谁可以通过这个机器人发起任务。下面的 `.env` 示例只允许指定用户私聊机器人，并关闭群聊入口。使用时需要将两处中文占位符换成实际 ID。

```text
WEIXIN_ACCOUNT_ID=向导返回的机器人账号ID
WEIXIN_DM_POLICY=allowlist
WEIXIN_ALLOWED_USERS=已核实的发送者ID
WEIXIN_GROUP_POLICY=disabled
```

配置中，`WEIXIN_ACCOUNT_ID` 是接收消息的机器人账号，`WEIXIN_ALLOWED_USERS` 列出允许发送指令的用户。两者分别对应同一条消息的接收方和发送方。若从旧配置迁移，注意按当前向导核对旧变量 `WEIXIN_ACCOUNT` 的名称。

保存配置后，在 Ubuntu 终端运行 `hermes gateway`。如果网关已经以服务方式运行，重启原有服务让它读取新配置即可，避免同一账号同时连接两个网关实例。

**验证消息收发时，保持测试内容不变，只更换发送渠道。** 用名单内的微信账号发送刚才在 Ubuntu 终端中测试过的正文和指令。对照网关日志中的发送者 ID，确认任务由预期的 Hermes 实例处理，并检查微信收到的小标题是否与原文一致。

接着，用名单外的测试账号发送同样的消息。此时预期结果是网关拒绝请求、Agent 没有开始执行任务。需要开放群聊时，要先确认日志中出现了 iLink 转发的群消息事件，再调整本地群聊策略。

测试通过后，按 Ctrl+C 停止前台网关，再安装后台服务。若其中一步失败，第 6 节列出了各个环节对应的检查项。

<span id="4-保活机制"></span>

<span id="4-网关服务管理与故障恢复"></span>

<span id="4-让网关在后台运行并在出错后恢复"></span>

## 4. 配置网关后台服务与故障恢复

关闭终端后，网关需要继续运行。电脑重启后，WSL 和网关都需要重新启动。这两个问题分别由不同的系统负责。

| 运行条件 | 由谁负责 | 对应操作 |
|---|---|---|
| Ubuntu 正在运行，网关进程异常退出 | Ubuntu 的 systemd | 启动或重启网关用户服务 |
| Windows 重启后，用户重新登录 | Windows 任务计划程序 | 启动指定的 WSL 发行版并维持运行 |
| Windows 进入休眠 | 宿主机的电源管理 | 等待电脑唤醒后再恢复服务 |

对于日常使用，先完成第 4.1、4.2 节，再按第 4.5 节测试即可。第 4.3、4.4 节介绍可选的监控脚本和备用检查方案。如果希望合上笔记本后还能接收消息，需要让宿主机保持运行，或者把服务部署到持续在线的机器上。

<span id="41-优先使用受支持的服务管理"></span>

<span id="41-用-systemd-管理-gateway"></span>

### 4.1 使用 systemd 管理网关用户服务

在 Ubuntu 中执行以下命令，查看进程号为 1 的初始化进程是否为 systemd。

```bash
ps -p 1 -o comm=
```

如果输出为 `systemd`，可以直接安装网关用户服务。否则，先按照 [Microsoft 的 systemd 指南](https://learn.microsoft.com/en-us/windows/wsl/systemd)核对 WSL 版本，再在 `/etc/wsl.conf` 的 `[boot]` 节中设置 `systemd=true`，保留其他配置。

修改配置后通常需要重启 WSL。PowerShell 中的 `wsl --shutdown` 会停止所有正在运行的发行版，执行前请先保存各发行版中的工作。重新进入 Ubuntu 后，再检查一次输出。

确认前台进程已停止后，使用安装 Hermes 时的 Linux 用户执行以下命令。

```bash
hermes gateway install
hermes gateway start
hermes gateway status
journalctl --user -u hermes-gateway -n 100 --no-pager
```

前两条命令安装并启动网关，后两条分别查看服务状态和最近 100 条日志。`journalctl --user` 查询的是当前用户的服务日志。若同一台机器上有多套 Hermes 配置，记得用对应的服务名替换 `hermes-gateway`。

此时可以关闭运行 Hermes 的终端，从微信再次发送测试正文。若退出 Linux 登录会话后网关随之停止，而 WSL 仍在运行，应检查是否需要启用 linger，让用户服务在退出登录后继续运行。具体区别见[官方网关说明](https://hermesagent.com/docs/user-guide/messaging#linux-systemd)。如果 WSL 实例本身也停止了，则要解决下一节的问题。

<span id="第一层-windows-startup-启动"></span>

<span id="windows-登录时启动-wsl"></span>

### 4.2 在 Windows 用户登录时自动启动 WSL

systemd 可以管理 Ubuntu 中的网关进程，但仅有 systemd 服务无法让 WSL 实例持续运行。按照[官方 WSL 指南](https://hermesagent.com/docs/user-guide/windows-wsl-quickstart#making-wsl-itself-start-on-windows-login)，可以在 Windows 任务计划程序中创建一个登录任务。

| 任务设置 | 填写内容 |
|---|---|
| 触发条件 | 安装了该发行版的 Windows 用户登录 |
| 程序或脚本 | `C:\Windows\System32\wsl.exe` |
| 添加参数 | `-d Ubuntu --exec /bin/sh -c "sleep infinity"` |

其中，`-d Ubuntu` 指定发行版，`sleep infinity` 在该发行版中启动一个持续等待的进程。即使没有打开终端，WSL 实例也能保持运行，网关仍由 systemd 管理。

也可以在当前用户的 Startup 目录中放置 VBS 脚本，登录时由它调用 PowerShell 脚本。选择一种启动方式即可。若启动失败，优先核对执行任务的 Windows 用户、发行版名称和包含空格的路径。隐藏窗口运行的脚本还需要将错误写入日志。

<span id="第二层-powershell-自循环守护脚本"></span>

<span id="powershell-看门狗与心跳检查"></span>

### 4.3 通过 PowerShell 定期检查网关状态

为了从 Windows 侧发现 WSL 无响应的情况，我额外编写了一个 PowerShell 监控脚本，也就是看门狗。脚本每 5 分钟检查一次网关，在等待下一次检查期间，每 60 秒更新一次心跳。

这两个时间分别回答不同的问题。**心跳表明监控脚本仍在运行，检查结果才表明网关是否正常。** 如果最近一次心跳在一分钟前，而网关已经半小时没有通过检查，应查看检查命令是否超时，或者网关是否连续多次返回异常。

即使检测到网关退出，脚本也只会请求 systemd 启动服务。为避免多个检查进程重复请求重启，从查询网关状态到发出启动请求都要持有同一把互斥锁。

```text
取得只允许一个看门狗运行的锁
检查目标 WSL 是否可达，并限制检查耗时
调用服务管理器查询 Gateway 状态
  正常：记录成功检查时间
  退出：请求服务管理器启动一次，再确认结果
  状态不明或超时：记录故障，退避，不盲目再起一个进程
周期性更新看门狗心跳；退出时释放锁
```

日志中应分开记录最近一次心跳、最近一次检查成功的时间，以及每次重启的时间和原因。自行实现时，以下几种情况尤其容易导致重复启动。

| 容易误判的情况 | 处理方式 |
|---|---|
| `pgrep -f` 匹配到了外层 shell，或进程号已被复用 | 优先查询服务管理器。处于 [D 状态](https://man7.org/linux/man-pages/man5/proc_pid_stat.5.html)的进程仍然存在，此时直接启动新实例可能造成冲突 |
| 运行期间替换了锁文件 | 使用 [flock](https://man7.org/linux/man-pages/man2/flock.2.html) 时，所有检查进程必须锁定同一个文件对象，避免新旧锁分别生效 |
| 已成功恢复服务，脚本却返回非零退出码 | 将恢复经过写入日志，成功后返回成功状态，避免调度器误判失败而重试 |
| 指定路径下的程序不存在 | 报告缺失的路径。直接调用 `PATH` 中的 `hermes` 可能启动另一套环境中的实例 |

<span id="第三层-windows-计划任务兜底"></span>

<span id="windows-计划任务与备用健康检查"></span>

<span id="用-windows-计划任务补充启动和检查"></span>

### 4.4 为监控脚本配置备用检查任务

第 4.2 节的计划任务在用户登录时启动 WSL。但仅在登录时执行一次任务，无法发现监控脚本运行一段时间后意外退出的情况。因此，可以另设一个定时任务，检查主看门狗最近一次更新心跳的时间。

我的脚本将心跳过期时间设为 7 分钟。平时每 60 秒更新一次心跳，偶尔一次调度延迟不会触发备用检查。选择阈值时还要考虑检查命令的最长耗时，因为执行命令期间可能暂停更新心跳。

**心跳过期只触发一次新的检查。** 备用进程先获取与主看门狗相同的锁，再重新查询网关状态。确认网关已退出且不在人工维护期间，才请求 systemd 启动网关。如果 WSL 无响应，则让检查命令超时退出，延长后续检查的间隔，并限制重试频率。

配置任务时，执行任务的 Windows 用户需要有权访问目标发行版。使用 PowerShell 时，通过 `New-ScheduledTaskTrigger` 创建触发器，再传给 `Register-ScheduledTask` 注册任务。`-AtLogOn` 和 `-AtStartup` 分别对应用户登录和系统启动，定时执行则需要单独设置时间触发器，具体参数见 [Microsoft 文档](https://learn.microsoft.com/en-us/powershell/module/scheduledtasks/new-scheduledtasktrigger?view=windowsserver2025-ps)。

<span id="全链路故障恢复"></span>

<span id="故障恢复测试与时间记录"></span>

<span id="模拟故障记录恢复要多久"></span>

### 4.5 模拟故障并测量服务恢复时间

网关进程重新启动后，微信连接和登录状态还需要时间恢复。因此，测量恢复耗时应以**微信重新收到正确回复**为终点。请在测试环境中操作，等正在写入文件的任务结束后再模拟故障。

| 故障或操作 | 要观察的结果 |
| --- | --- |
| 在测试环境中终止网关进程 | 网关能否自动重启，恢复后是否只有一个实例，微信能否正常收发消息 |
| 终止自建看门狗 | 备用检查任务能否接管，是否会与服务管理器重复启动网关 |
| Windows 用户退出登录或重启电脑后重新登录 | 计划任务是否触发，WSL 的用户身份和运行环境是否正确 |
| 电脑从休眠中唤醒 | 网络、微信登录状态、网关和浏览器分别何时恢复 |
| 暂时断网或上游服务不可用 | 请求能否在超时后结束，重试间隔是否逐步延长，正常进程是否被误重启 |
| 登录凭证过期 | 服务能否提示重新登录并停止无效重试 |
| 依赖路径失效 | 日志能否指出缺失的文件和路径 |
| 人工停止服务进行维护 | 服务能否在维护期间保持停止状态 |

每次测试保留日志，记录故障发生、监控发现异常、网关重启和第一条微信回复到达的时间。

例如，假设网关在 10:00 退出，监控在 10:04 发现异常，10:04:10 网关重启，10:04:30 微信收到回复。总耗时为 4 分 30 秒，其中发现故障用了 4 分钟，服务恢复只用了 30 秒。此时如果希望缩短恢复时间，优先调整检查周期比优化网关的启动速度更有效。

<span id="5-camoufox-反爬浏览器"></span>

<span id="5-camoufox-浏览器与-camofox-控制服务"></span>

## 5. 为 Hermes 配置 Camoufox 浏览器与 Camofox 控制服务

第 1 节的第二次测试只提供文章链接，因此模型需要先取得网页正文。这里使用的 Camoufox 是基于 Firefox 的浏览器，[camofox-browser](https://github.com/jo-inc/camofox-browser) 则是控制浏览器的服务。Hermes 通过插件向控制服务发送 HTTP 请求，由它驱动浏览器打开页面并返回内容。

为了单独验证浏览器能否读取正文，第一次测试建议选择无需登录的公开网页。需要登录或验证码的网站，按网站要求完成验证后再测试。

<span id="安装过程"></span>

### 5.1 安装浏览器控制服务及其依赖

按照 [camofox-browser 的安装说明](https://github.com/jo-inc/camofox-browser#quick-start)克隆仓库并安装依赖。建议记录验证通过的代码提交版本、Node.js 和 Playwright 版本，便于后续排查兼容性问题。

<span id="启动服务"></span>

### 5.2 启动控制服务并检查本机连接

我将控制服务和 Hermes 部署在同一个 Ubuntu 环境中，因此只需让服务监听本机回环地址 `127.0.0.1`，端口设置为 `9377`。

```bash
# 在已安装并核对版本的 camofox-browser 目录内
CAMOFOX_BIND_HOST=127.0.0.1 CAMOFOX_PORT=9377 npm start
```

这条命令在前台运行控制服务。保持当前终端打开，在 Hermes 所在的 Ubuntu 环境中另开一个终端，向同一地址发送健康检查请求。

```bash
curl --fail --max-time 5 http://127.0.0.1:9377/health
```

如果 `/health` 在 5 秒内成功返回，就确认了 Hermes 所在的环境可以访问控制服务。至于浏览器能否打开页面、读到正文，还要等接入插件后用实际链接验证。

如果 Hermes 和控制服务分别运行在 Windows、WSL 或容器中，它们看到的 `127.0.0.1` 可能指向不同的环境。请从 Hermes 所在环境核对服务地址，并避免将未经身份验证的浏览器控制接口暴露到公网。

<span id="集成到-hermes"></span>

### 5.3 安装 Camofox 插件并配置服务地址

根据[新版 Hermes 浏览器文档](https://hermesagent.com/docs/user-guide/features/browser#camofox)，首次接入时，先运行 `hermes plugins install camofox`，再将控制服务的地址写入 Hermes 的 `.env` 文件。这里的地址和端口应与上一节健康检查通过的地址和端口一致。

```
CAMOFOX_URL=http://127.0.0.1:9377
```

如果你从旧版 Hermes 升级，可能已通过 `hermes tools` 中的 Browser Automation 选项，将 `browser.cloud_provider` 设为 `camofox`。已有该配置或 `CAMOFOX_URL` 时，Hermes 会自动迁移到插件。若原来已禁用浏览器工具，迁移后仍需检查 Camofox 插件是否启用。

<span id="效果对比"></span>

<span id="浏览器功能与重启恢复测试"></span>

<span id="检查网页操作和重启后的登录状态"></span>

### 5.4 验证网页操作和重启后的会话状态

**先验证网页读取，再验证登录状态。** 通过微信发送第 1 节选好的文章链接，请 Hermes 使用浏览器按顺序列出文中的小标题。检查调用日志，确认它使用了 Camofox，并将返回的小标题与直接发送正文时的结果对照。若任务还涉及点击操作，需核对点击后的页面状态。

对于需要登录的网站，使用独立的测试账号，避免自动化任务接触日常浏览器的 cookie。结束任务后，检查会话是否按配置关闭或保留。然后重启控制服务，再次打开同一页面。如果希望登录状态跨任务保留，应确认服务端加载了同一份浏览器用户配置（profile）。旧版 Hermes 还需要检查 `browser.camofox.managed_persistence`。

第 4 节的 systemd 服务只负责启动 Hermes 网关，第 5.2 节的 `npm start` 则只在前台运行浏览器控制服务。若希望登录 Windows 后自动恢复网页阅读功能，还需为控制服务单独配置自动启动。

我使用的 `camofoxctl.sh` 是自己编写的管理脚本。复现时可以直接查询服务状态和健康接口。如果要比较默认浏览器与 Camoufox 的表现，请保持网站、账号、网络和操作步骤一致，并记录测试时间和日志。

<a id="6-灵魂画手-架构总览"></a>

<span id="6-架构总览"></span>

<span id="6-一条手机消息怎样经过整套服务"></span>

## 6. 根据微信消息的处理流程定位故障

排查时，先在微信里发送第 1 节的两条测试消息。下图中，普通对话和网页任务共用同一条消息收发路径，网页任务多了一次对浏览器的调用。

![微信消息经网关到达 Agent。普通聊天由模型生成回复，读网页时还要调用 Camofox 取回内容，最后由网关发回微信。](/images/llm-series/hermes-message-path.svg)

**两条消息都没有回复时**，优先检查它们共用的环节。按发送时间找到对应的网关日志，从最后一个成功步骤继续排查。

| 日志中的最后一步 | 接下来检查什么 |
|---|---|
| 没有入站消息 | 微信是否仍处于登录状态，网关连接是否正常，同一账号是否有另一个实例在接收消息 |
| 网关收到消息，但没有创建任务 | 发送者 ID 是否在允许名单中，私聊或群聊策略是否允许处理该消息 |
| 任务已经开始，但模型没有返回结果 | 模型凭证和网络连接是否正常 |
| 模型已经生成答复，但手机没有收到 | 网关是否发出了回复，发送时是否有错误记录 |

**直接发送正文能得到正确回复，发送链接却失败时**，重点检查浏览器分支。先看 Agent 有没有调用预期的工具，再核对浏览器实际返回的内容。例如，HTTP 请求可能已经成功，浏览器返回的却是登录页。此时应先检查网站的登录状态。

<span id="7-总结"></span>

## 7. 部署完成后的验证

最后，重启电脑并重新登录 Windows，保持 Ubuntu 终端关闭，从微信再次分别发送同一篇短文的正文和链接。

- 两条消息都没有回复，先确认 Windows 计划任务是否启动了目标发行版，以及 systemd 是否启动了网关。
- 只有正文测试成功，优先确认 Camofox 控制服务是否自动启动，再检查浏览器会话。
- 两次都能返回与原文相符的小标题，并且日志显示第二次确实调用了浏览器，说明登录启动、微信收发和网页阅读都已恢复。

如果接下来想调整 Agent 选择工具和结束任务的条件，可以参考[应用开发篇的 Agent 部分](/posts/2024-04-24-lang-chain-series/#4-agent)。

<details class="image-credits" data-pagefind-ignore>
<summary>配图来源与许可</summary>

1. Microsoft，[WSL 开源组件总览](https://learn.microsoft.com/en-us/windows/wsl/opensource)，[官方原图](https://learn.microsoft.com/en-us/windows/wsl/media/wsl-architecture.png)。文档按 [CC BY 4.0](https://github.com/MicrosoftDocs/WSL/blob/main/LICENSE)许可。

</details>
