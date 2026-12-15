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

在 Ubuntu 终端里，Hermes 已经可以正常回答问题。接入微信之后，即使发送同一个问题，手机上也可能收不到回复。原因在于，终端测试只验证了 Agent 可以调用模型，微信对话还涉及网关接收消息、核验发送者和回传回复等环节。

我在 Windows 11 的 WSL2 环境中安装了 Ubuntu，并将 Hermes Agent 部署在这个发行版里。我的目标是让它在关闭终端后仍能接收微信消息，按需调用浏览器读取网页，并在电脑重启、用户重新登录后恢复服务。关于 Agent 如何选择工具，可以参考[LangChain 应用开发篇](/posts/2024-04-24-lang-chain-series/)。

这次部署参考了 2026 年 10 月 7 日的文档。此后，Hermes 将微信和 Camofox 的接入功能移到了插件中，第 3 节和第 5 节分别介绍对应的配置方式。WSL2 的好处是可以沿用 Linux 环境下的工具和路径。习惯使用 PowerShell 的读者也可以使用 Hermes 的[原生 Windows 版本](https://github.com/NousResearch/hermes-agent)。

<span id="1-hermes-agent-是什么"></span>

## 1. Hermes Agent 如何处理微信发来的网页阅读请求

[Hermes Agent](https://github.com/NousResearch/hermes-agent) 是 Nous Research 开源的智能助手。假设我在微信里发送一篇文章的链接，请它列出文章中的小标题，整个过程涉及三个组件。

1. **网关（Gateway）** 接收微信消息，核对发送者的权限，再将获准执行的请求交给 Agent。
2. **Agent** 将请求和可用工具的信息提交给模型，由模型选择浏览器工具，并将文章链接作为调用参数。
3. **浏览器工具** 打开网页，将读取到的内容返回给 Agent。模型根据网页内容整理出小标题，最后由网关将回复发回微信。

这三个组件的分工决定了排查故障的顺序。普通聊天正常、读取网页失败时，优先检查 Agent 是否调用了浏览器，以及浏览器返回了什么内容。如果网关日志里连入站消息都没有，就应先检查微信的登录和连接状态。

如果还启用了终端工具，获准发起任务的用户就可能通过 Agent 在这台电脑上执行命令。因此，在网关长期运行之前，要按照 [Hermes 安全文档](https://hermes-agent.nousresearch.com/docs/user-guide/security)限定允许访问的用户、可调用的工具和工作目录。

<span id="2-在-wsl-上安装"></span>

## 2. 在 WSL2 的 Ubuntu 发行版中安装 Hermes Agent

<span id="21-先记环境再装软件"></span>

<span id="21-wsl-环境检查与版本记录"></span>

<span id="21-检查-wsl并记下安装版本"></span>

### 2.1 确认 WSL 版本、发行版名称和运行状态

![Windows 进程通过 WSL 服务与运行在虚拟机中的 Linux 发行版通信。](/images/llm-series/sourced/microsoft-wsl-architecture.png)

如图所示，Windows 运行在宿主机上，Ubuntu 运行在 WSL2 的 Linux 虚拟机中，两者通过图中的 hvsocket 等机制通信。下文标记为 `powershell` 的命令在 Windows PowerShell 中执行，用于管理 WSL 实例。标记为 `bash` 的命令在 Ubuntu 终端中执行，用于安装和运行 Hermes。

这一区别在配置后台服务时尤其重要。Ubuntu 中的 systemd 可以在网关进程异常退出后重启服务，但宿主机进入休眠时，虚拟机也会暂停运行。此时要等 Windows 恢复运行后，网关才能继续处理消息。具体的启动和通信过程见 [Microsoft 对 WSL2 启动过程的说明](https://github.com/microsoft/WSL/blob/master/doc/docs/technical-documentation/boot-process.md)。

在 PowerShell 中执行以下命令，分别查询 WSL 组件版本和已安装的 Linux 发行版。

```powershell
wsl --version
wsl --list --verbose
```

在第二条命令的输出中找到目标发行版，确认 `VERSION` 列为 `2`，并通过 `STATE` 列判断它当前是否正在运行。如果列表为空，需要先按照 [Microsoft 安装指南](https://learn.microsoft.com/en-us/windows/wsl/install)安装 Linux 发行版。

我的发行版名称是 `Ubuntu`，因此使用 `wsl -d Ubuntu` 进入对应环境。如果列表中的名称为 `Ubuntu-24.04`，命令也应改为 `wsl -d Ubuntu-24.04`。进入 Ubuntu 后，可以分别用 `whoami` 和 `pwd` 确认当前用户与工作目录，用 `exit` 返回 PowerShell。其余参数见 [WSL 命令说明](https://learn.microsoft.com/en-us/windows/wsl/basic-commands)。

建议在部署过程中记录 Windows、WSL、Ubuntu 和 Hermes 的版本，以及使用的模型供应商和浏览器后端。后续升级出现兼容性问题时，可以据此比对环境变化。密钥、令牌和 cookie 应单独保存在本机的凭证配置中。

<span id="22-安装与基本配置"></span>

### 2.2 安装 Hermes 并配置模型供应商

按照[官方 WSL 指南](https://hermesagent.com/docs/user-guide/windows-wsl-quickstart)，在 Ubuntu 中以普通用户身份下载安装脚本。用 `less` 阅读脚本后按 `q` 退出，确认安装内容后再执行最后一条命令。

```bash
curl -fsSL https://hermesagent.com/install.sh -o /tmp/hermes-install.sh
less /tmp/hermes-install.sh
# 阅读并确认安装内容后再执行
bash /tmp/hermes-install.sh
```

安装完成后，按照安装器的提示加载环境变量，再运行配置向导。后两条命令分别列出当前版本支持的 Hermes 命令和网关子命令。

```bash
hermes setup
hermes --help
hermes gateway --help
```

我在配置向导中选择了 OpenRouter。使用其他供应商时，需要在向导中选择相应的模型，并配置该供应商的密钥。

我曾将单个任务的最大轮次设为 100 轮，将单条命令的超时时间设为 600 秒。这两个参数限制的对象不同。如果 Agent 在重复尝试同一个动作，应先从日志中确认重试原因。如果某条命令本身需要更长的执行时间，则可以考虑延长命令超时时间。

<span id="23-先在前台跑通"></span>

<span id="23-前台聊天与网关测试"></span>

<span id="23-先在终端测试聊天和网关"></span>

### 2.3 在前台分别验证模型调用与网关收发

在 Ubuntu 终端运行 `hermes`，发送一个普通问题，确认 Agent 能够调用模型并返回答案。随后按第 3 节配置微信，并在前台运行 `hermes gateway`。这样，从手机发送消息时，就可以在终端中观察网关的接收、处理和回复过程。测试结束后按 Ctrl+C 停止前台进程，再按第 4 节安装后台服务。相关命令见[官方 Gateway 命令表](https://hermesagent.com/docs/user-guide/messaging#gateway-commands)。

如果安装脚本无法启动，常见原因是路径或换行格式有误。Windows 的 `C:\` 在 WSL 中通常挂载到 `/mnt/c/`，Ubuntu 普通用户的主目录通常位于 `/home/` 下。如果报错中同时出现 `bad interpreter` 和 `^M`，应检查脚本是否使用了 Windows 的 CRLF 换行符。

<span id="3-微信网关配置"></span>

## 3. 配置个人微信网关与发送者权限

Hermes 分别通过 Weixin 和 WeCom 接入个人微信与企业微信。本文使用个人微信。根据[官方 Weixin 指南](https://hermesagent.com/docs/user-guide/messaging/weixin)，新版 Hermes 会自动安装 `weixin` 插件。执行以下命令后，在向导中选择 Weixin，并用手机扫码确认登录。

```bash
hermes gateway setup
```

登录成功后，向导会保存 iLink 机器人的凭证。下面的 `.env` 配置只允许指定用户通过私聊发起任务，同时关闭群聊入口。使用时需要将两处中文占位符替换为实际 ID。

```text
WEIXIN_ACCOUNT_ID=向导返回的机器人账号ID
WEIXIN_DM_POLICY=allowlist
WEIXIN_ALLOWED_USERS=已核实的发送者ID
WEIXIN_GROUP_POLICY=disabled
```

这两处 ID 分别对应消息的接收方和发送方。`WEIXIN_ACCOUNT_ID` 指定接收消息的机器人账号，`WEIXIN_ALLOWED_USERS` 列出有权发起任务的用户。如果旧配置使用了 `WEIXIN_ACCOUNT`，迁移时请对照当前版本的向导核实变量名。已运行的网关需要重启才能读取新配置。

如果需要接入群聊，应先确认网关日志中出现了 iLink 转发的群消息事件。只有网关收到事件后，本地群聊策略才会决定是否处理这条消息。

首次接入时，建议分别验证正常请求和越权请求的处理结果。

1. 用名单内的微信账号私聊机器人，发送一个普通问题，对照网关日志核实发送者 ID。
2. 确认回复来自预期的 Hermes 实例，再发起一个只需读取信息的工具调用，验证工具权限。
3. 用名单外的测试账号发送消息，确认网关拒绝该请求，Agent 没有开始执行任务。

如果扫码登录后仍然收不到回复，可以根据日志中最后一个成功的步骤缩小排查范围。网关没有收到消息时，应检查登录状态以及是否有另一个实例在使用同一账号。网关收到消息却没有创建任务时，应核对发送者权限。如果任务已经开始，但模型迟迟没有返回结果，再检查模型凭证和网络连接。

<span id="4-保活机制"></span>

<span id="4-网关服务管理与故障恢复"></span>

<span id="4-让网关在后台运行并在出错后恢复"></span>

## 4. 配置网关后台服务与故障恢复

网关进程退出和 WSL 实例停止是两种不同的故障。只要 Ubuntu 仍在运行，systemd 就可以重启异常退出的网关。电脑重启后，则需要由 Windows 计划任务在用户登录时启动 WSL。如果希望合上笔记本后仍能通过微信发起任务，还需要确保宿主机保持运行，或者将服务迁移到持续在线的机器上。

<span id="41-优先使用受支持的服务管理"></span>

<span id="41-用-systemd-管理-gateway"></span>

### 4.1 使用 systemd 管理网关用户服务

在 Ubuntu 中执行以下命令，查看进程号为 1 的初始化进程是否为 systemd。

```bash
ps -p 1 -o comm=
```

如果输出不是 `systemd`，请按 [Microsoft 的 systemd 指南](https://learn.microsoft.com/en-us/windows/wsl/systemd)核对 WSL 版本，并在 `/etc/wsl.conf` 的 `[boot]` 节中设置 `systemd=true`，保留文件中的其他配置。修改后通常需要重启 WSL。在 PowerShell 中执行 `wsl --shutdown` 会停止所有正在运行的发行版，因此要提前保存工作。

确认 systemd 已启用、前台网关测试通过且前台进程已经停止后，用安装 Hermes 时的 Linux 用户执行以下命令。

```bash
hermes gateway install
hermes gateway start
hermes gateway status
journalctl --user -u hermes-gateway -n 100 --no-pager
```

前两条命令安装并启动网关服务，后两条分别查询服务状态和最近 100 条日志。`journalctl --user` 读取的是当前用户的服务日志。如果同一台机器上有多套 Hermes 配置，请将 `hermes-gateway` 替换为对应的服务名。

如果退出 Linux 登录会话后网关随之停止，请检查是否需要为该用户启用 linger，让用户服务在退出登录后继续运行。有关用户服务和系统服务的区别，见[官方网关说明](https://hermesagent.com/docs/user-guide/messaging#linux-systemd)。

<span id="第一层-windows-startup-启动"></span>

<span id="windows-登录时启动-wsl"></span>

### 4.2 在 Windows 用户登录时自动启动 WSL

systemd 管理的服务本身无法保证 WSL 实例持续运行。按照[官方 WSL 指南](https://hermesagent.com/docs/user-guide/windows-wsl-quickstart#making-wsl-itself-start-on-windows-login)，可以在 Windows 任务计划程序中将触发条件设为当前用户登录，执行程序设为 `C:\Windows\System32\wsl.exe`，参数设为 `-d Ubuntu --exec /bin/sh -c "sleep infinity"`。这样，即使没有打开终端，Ubuntu 中仍有一个常驻进程维持 WSL 实例运行。

另一种方式是在当前用户的 Startup 目录中放置 VBS 脚本，登录后由它调用 PowerShell 脚本。两种方式选择其一即可。测试时要核对执行任务的 Windows 用户、发行版名称和包含空格的路径。若脚本在隐藏窗口中运行，还应将错误写入日志，以便排查启动失败的原因。

<span id="第二层-powershell-自循环守护脚本"></span>

<span id="powershell-看门狗与心跳检查"></span>

### 4.3 通过 PowerShell 定期检查网关状态

为了从 Windows 侧发现 WSL 无响应的情况，我额外编写了一个 PowerShell 监控脚本，也就是通常所说的看门狗。脚本每 5 分钟检查一次网关，在等待下一次检查期间，每 60 秒更新一次心跳时间。

看门狗负责检查状态，网关仍由 systemd 启动。为避免多个检查进程同时发现网关退出并重复请求重启，每个进程从查询状态到发出重启请求都要持有同一把互斥锁。脚本的处理流程如下。

```text
取得只允许一个看门狗运行的锁
检查目标 WSL 是否可达，并限制检查耗时
调用服务管理器查询 Gateway 状态
  正常：记录成功检查时间
  退出：请求服务管理器启动一次，再确认结果
  状态不明或超时：记录故障，退避，不盲目再起一个进程
周期性更新看门狗心跳；退出时释放锁
```

看门狗的心跳反映脚本是否仍在运行，网关检查结果则反映服务是否正常。假如一分钟前还有心跳，网关最近一次通过检查却已是半小时前，就需要排查检查命令是否超时，或者网关是否连续多次未通过检查。因此，日志应分别记录最近一次心跳时间、检查成功时间、重启时间及原因。

自行编写监控脚本时，以下几处容易引起误判或重复重启。

- **进程识别** `pgrep -f` 可能匹配到外层 shell，进程号也可能被复用。应优先查询服务管理器记录的状态。处于 [D 状态](https://man7.org/linux/man-pages/man5/proc_pid_stat.5.html)的进程仍然存在，此时直接启动新实例可能造成冲突。
- **锁的作用范围** 使用 [flock](https://man7.org/linux/man-pages/man2/flock.2.html) 时，所有检查进程必须锁定同一个文件对象。如果运行期间替换了锁文件，后续进程可能锁定新文件，原有的互斥机制就会失效。
- **退出码的含义** 调度器通常将非零退出码视为执行失败。脚本成功恢复服务后应返回成功状态，将重启原因和经过写入日志，以免调度器再次触发重试。
- **可执行文件的路径** 如果找不到指定的程序，脚本应报告缺失的路径。直接调用 `PATH` 中的 `hermes` 可能会启动另一套环境中的实例。

<span id="第三层-windows-计划任务兜底"></span>

<span id="windows-计划任务与备用健康检查"></span>

<span id="用-windows-计划任务补充启动和检查"></span>

### 4.4 为监控脚本配置备用检查任务

Windows 任务计划程序支持在用户登录、系统启动或指定时间触发任务。使用 PowerShell 配置时，先通过 `New-ScheduledTaskTrigger` 创建触发器，再将它传给 `Register-ScheduledTask` 注册任务。`-AtLogOn` 和 `-AtStartup` 分别对应用户登录和系统启动，具体参数见 [Microsoft 文档](https://learn.microsoft.com/en-us/powershell/module/scheduledtasks/new-scheduledtasktrigger?view=windowsserver2025-ps)。

除了登录时启动 WSL，还可以配置定时任务，在主看门狗不再更新心跳时接管检查。两套检查流程并存时，需要确认以下几点。

1. 执行计划任务的 Windows 用户能够访问目标 WSL 发行版和所需环境。
2. 主看门狗和备用检查进程针对同一个网关实例使用同一把锁。
3. 检查进程在获得锁后重新判断网关状态，直到发出启动请求才释放锁。
4. WSL 无响应时，检查命令能够超时退出，后续重试有时间间隔和频率限制。
5. 人工停止服务进行维护时，主、备检查进程都能识别维护状态，避免自动重启服务。

我的脚本将心跳过期时间设为 7 分钟。正常等待时，脚本每分钟都会更新一次心跳。将阈值设得比心跳间隔长，可以容纳偶发的调度延迟。由于检查命令执行期间也可能暂停心跳更新，选择阈值时还需考虑单次检查的最长耗时。

<span id="全链路故障恢复"></span>

<span id="故障恢复测试与时间记录"></span>

<span id="模拟故障记录恢复要多久"></span>

### 4.5 模拟故障并测量服务恢复时间

故障恢复时间可以分为两段，分别是从故障发生到监控程序发现异常的时间，以及从发现异常到微信再次收到正常回复的时间。分别记录这两段时间，就能判断延迟主要来自检查周期，还是来自服务本身的恢复过程。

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

测试前要等正在写入文件的任务结束，以免中途打断。每次测试应保留日志，记录故障发生、发现异常、服务重启和第一条消息成功往返的时间。最后两个时间点之间的间隔，可以用来衡量网关进程启动后还需要多久才能真正恢复对话。

<span id="5-camoufox-反爬浏览器"></span>

<span id="5-camoufox-浏览器与-camofox-控制服务"></span>

## 5. 为 Hermes 配置 Camoufox 浏览器与 Camofox 控制服务

Camoufox 是基于 Firefox 的浏览器，[camofox-browser](https://github.com/jo-inc/camofox-browser) 则将打开网页、读取内容等浏览器操作封装成 HTTP 接口。Hermes 通过这些接口调用浏览器，因此除了安装 Camoufox，还需要启动 Camofox 控制服务。

遇到需要登录、验证码或访问受限的网页，按网站要求完成验证。

<span id="安装过程"></span>

### 5.1 安装浏览器控制服务及其依赖

按照 [camofox-browser 的安装说明](https://github.com/jo-inc/camofox-browser#quick-start)克隆仓库并安装依赖。建议一并记录验证通过的代码提交版本、Node.js 版本和 Playwright 版本，便于后续排查兼容性问题。

<span id="启动服务"></span>

### 5.2 启动控制服务并检查本机连接

我将控制服务和 Hermes 部署在同一个 Ubuntu 环境中，因此只需让服务监听本机回环地址 `127.0.0.1`，端口设置为 `9377`。

```bash
# 在已安装并核对版本的 camofox-browser 目录内
CAMOFOX_BIND_HOST=127.0.0.1 CAMOFOX_PORT=9377 npm start
```

这条命令只在当前终端的前台运行控制服务。如果希望重启后自动恢复网页阅读功能，还需要为控制服务单独配置开机启动。测试时保持当前终端运行，在同一 Ubuntu 环境中打开另一个终端，请求健康检查接口。

```bash
curl --fail --max-time 5 http://127.0.0.1:9377/health
```

`/health` 请求成功，说明控制服务能够响应 HTTP 请求。要验证浏览器本身能否工作，还需要通过 Hermes 打开网页并读取标题。如果两者分别部署在 Windows、WSL 或容器中，要从 Hermes 所在的环境确认服务地址是否可达，并避免将未经身份验证的浏览器控制接口暴露到公网。

<span id="集成到-hermes"></span>

### 5.3 安装 Camofox 插件并配置服务地址

按照[新版 Hermes 浏览器文档](https://hermesagent.com/docs/user-guide/features/browser#camofox)，首次接入时，先运行 `hermes plugins install camofox` 安装插件，再将以下配置写入 Hermes 的 `.env` 文件。

```
CAMOFOX_URL=http://127.0.0.1:9377
```

旧版 Hermes 通过 `hermes tools` 中的 Browser Automation 选项，将 `browser.cloud_provider` 设置为 `camofox`。升级时，如果已有 `CAMOFOX_URL` 或上述配置，Hermes 会自动迁移到插件。若原来已禁用浏览器工具，迁移后仍需检查 Camofox 插件是否启用。

如果任务之间需要沿用登录状态，应确认控制服务是否保留了同一个浏览器用户配置（profile）。使用旧版 Hermes 时，还要检查 `browser.camofox.managed_persistence`。测试时建议单独使用一个账号，将自动化任务的登录凭证与日常浏览器的 cookie 隔离。

<span id="效果对比"></span>

<span id="浏览器功能与重启恢复测试"></span>

<span id="检查网页操作和重启后的登录状态"></span>

### 5.4 验证网页操作和重启后的会话状态

可以选择一个标题和页面内容已知的测试网页，让 Hermes 完成一次读取任务，并按以下顺序验证结果。

1. 从 Hermes 所在环境访问健康检查接口，确认控制服务可达。
2. 检查工具调用日志，确认 Hermes 选择了预期的浏览器后端。
3. 将读取到的标题和正文与页面内容对照。如果任务包含点击操作，还要核实点击后的页面状态。
4. 结束任务后，确认浏览器会话按配置关闭或保留。
5. 重启服务并重复测试，核实浏览器是否加载了预期的 profile，登录状态是否得到保留。

如果要比较默认浏览器与 Camoufox 的表现，应使用相同的网站、账号、网络和操作步骤，并记录测试时间和日志。我使用的 `camofoxctl.sh` 是自行编写的管理脚本。复现上述测试时，可以直接查询服务状态和健康接口，无需依赖这个脚本。

<a id="6-灵魂画手-架构总览"></a>

<span id="6-架构总览"></span>

<span id="6-一条手机消息怎样经过整套服务"></span>

## 6. 根据微信消息的处理流程定位故障

以开头列出网页小标题的请求为例，可以先发送一条普通聊天消息，再发送带有文章链接的阅读请求。如下图所示，两类任务共用网关和模型，只有网页阅读任务需要额外调用浏览器。

![微信消息经网关到达 Agent。普通聊天由模型生成回复，读网页时还要调用 Camofox 取回内容，最后由网关发回微信。](/images/llm-series/hermes-message-path.svg)

如果普通聊天正常，而网页任务失败，可以沿图中的浏览器分支，依次核对工具调用记录和返回内容。浏览器返回登录页时，Agent 无法从中提取文章标题。如果浏览器已经返回了完整正文，则继续检查模型是否生成了答复、网关是否成功发送。按同一条消息的时间顺序核对日志，通常能定位到第一个未完成的环节。

<span id="7-总结"></span>

## 7. 部署完成后的验证

最后一次验证应在电脑重启并重新登录 Windows 后进行。此时不要手动打开 Ubuntu 终端或启动网关，直接从微信发出普通聊天和网页阅读两条请求。如果只能收到普通聊天的回复，说明网关已经恢复，但还需要检查第 5 节的浏览器控制服务是否随系统启动。两条请求都能得到正确回复，才说明这套部署可以在无人手动启动服务的情况下恢复使用。

如果接下来想调整 Agent 选择工具和结束任务的条件，可以参考[应用开发篇的 Agent 部分](/posts/2024-04-24-lang-chain-series/#4-agent)。

<details class="image-credits" data-pagefind-ignore>
<summary>配图来源与许可</summary>

1. Microsoft，[WSL 开源组件总览](https://learn.microsoft.com/en-us/windows/wsl/opensource)，[官方原图](https://learn.microsoft.com/en-us/windows/wsl/media/wsl-architecture.png)。文档按 [CC BY 4.0](https://github.com/MicrosoftDocs/WSL/blob/main/LICENSE)许可。

</details>
