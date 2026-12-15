---
title: 在 WSL 上部署 Hermes Agent：接入微信、配置后台服务和浏览器
published: 2026-05-15
description: 记录 Windows 11 与 WSL2 上的 Hermes Agent 部署，介绍微信接入、systemd 服务管理、故障检查和 Camofox 浏览器配置，并区分官方功能与自建脚本。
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

## 0. 让手机发来的消息得到回复，需要配置什么

在 Ubuntu 终端里问 Hermes 一个问题，能正常收到回复。换到微信上，同一句话发出去却可能没动静。消息有没有到电脑？模型有没有回答？还是答案已经生成，卡在了发回手机这一步？

我把 Hermes Agent 装在 **Windows 11 的 WSL2（Ubuntu）** 里。下面就按一条微信消息经过的顺序，先让它能收能回，再解决关掉终端、重启电脑之后怎么继续用的问题。想了解 Agent 如何选择工具，可以先读[LangChain 应用开发篇](/posts/2024-04-24-lang-chain-series/)。

这次部署参考的是 2026 年 10 月 7 日的文档。后来 Hermes 把微信和 Camofox 接入移到了插件里，第 3、5 节分别写了新版的用法。如果你平时就在 Linux 环境下开发，WSL 可以沿用原来的工具和路径。直接在 PowerShell 里用 Hermes 也有[原生 Windows 版本](https://github.com/NousResearch/hermes-agent)。

## 1. Hermes Agent 是什么

[Hermes Agent](https://github.com/NousResearch/hermes-agent) 是 Nous Research 开源的智能助手。比如你在微信里让它「打开一篇文章，告诉我小标题有哪些」，这句话要经过三处。

1. **Gateway（网关）** 从微信收消息，检查谁发的，再把任务交给 Agent。
2. **Agent** 调用模型，决定用哪个工具、传入什么参数。
3. **浏览器工具** 打开网页，把读到的内容交回 Agent。模型整理出小标题后，网关把回复发回微信。

假如普通聊天有回复，只有读网页失败，就从浏览器查起。要是网关日志里压根找不到这条消息，先看微信登录状态和发送者名单。

如果还给 Agent 开了终端工具，能发起任务的人就可能让它在电脑上执行命令。常驻运行之前，先按[Hermes 安全文档](https://hermes-agent.nousresearch.com/docs/user-guide/security)限制使用者、可用工具和工作目录。

## 2. 在 WSL 上安装

<span id="21-先记环境再装软件"></span>

<span id="21-wsl-环境检查与版本记录"></span>

### 2.1 检查 WSL，并记下安装版本

![Microsoft 官方 WSL 架构原图：上方 Windows 进程通过 WSL 服务连接下方 Linux 虚拟机和发行版](/images/llm-series/sourced/microsoft-wsl-architecture.png)

图上方是 Windows，下方是运行 Ubuntu 的 Linux 虚拟机。两边通过图中的 hvsocket 等机制通信。**PowerShell 负责启动和停止 WSL，Ubuntu 终端负责运行 Hermes。** 下文标成 `powershell` 和 `bash` 的命令分别在这两个窗口里执行。

这个分工在排错时很有用。Ubuntu 里的 systemd 可以重启网关，但如果 Windows 已经休眠，得先让电脑醒过来。想看两个系统怎么启动和通信，可以读 [Microsoft 对 WSL2 启动过程的说明](https://github.com/microsoft/WSL/blob/master/doc/docs/technical-documentation/boot-process.md)。

在 Windows PowerShell 中检查：

```powershell
wsl --version
wsl --list --verbose
```

找到发行版名称，确认 `VERSION` 为 `2`，`STATE` 会显示当前是否运行。列表为空时，先按 [Microsoft 安装指南](https://learn.microsoft.com/en-us/windows/wsl/install)装好发行版。

这里的发行版叫 `Ubuntu`，输入 `wsl -d Ubuntu` 就能进入。如果列表里写的是 `Ubuntu-24.04`，把命令里的名字也换成它。进去后用 `whoami` 和 `pwd` 检查用户和目录，输入 `exit` 可返回 PowerShell。其他参数见 [WSL 命令说明](https://learn.microsoft.com/en-us/windows/wsl/basic-commands)。

建议顺手记下 Windows、WSL、Ubuntu 和 Hermes 的版本，以及模型供应商和浏览器后端。以后升级出问题，有了这份记录就能比对前后变化。密钥、令牌和 cookie 留在本机的凭证配置里。

### 2.2 安装与基本配置

进入 Ubuntu 后，用普通用户按[官方 WSL 指南](https://hermesagent.com/docs/user-guide/windows-wsl-quickstart)安装。先把安装脚本下载到本地，用 `less` 看完后按 `q` 退出，确认内容再执行最后一行。

```bash
curl -fsSL https://hermesagent.com/install.sh -o /tmp/hermes-install.sh
less /tmp/hermes-install.sh
# 阅读并确认安装内容后再执行
bash /tmp/hermes-install.sh
```

按安装器提示加载环境，运行配置向导，再看看本机版本有哪些命令。

```bash
hermes setup
hermes --help
hermes gateway --help
```

我在向导里选了 OpenRouter。选择其他供应商时，按向导配置对应的模型和密钥。

有两个设置容易混。任务轮次管 Agent 一次最多能跑多少轮，命令超时管单次命令能等多久。我用过 100 轮和 600 秒。遇到超时，先看日志里是同一个动作反复重试，还是某条命令确实需要更长时间，再调对应的参数。

<span id="23-先在前台跑通"></span>

<span id="23-前台聊天与网关测试"></span>

### 2.3 先在终端测试聊天和网关

先在 Ubuntu 终端运行 `hermes`，发一句普通问题。能收到回答，再按第 3 节配置微信，运行 `hermes gateway`。这时让网关占着当前窗口，在手机上发消息，终端里就能直接看到报错。测试完按 Ctrl+C 停下来，再装后台服务。命令见[官方 Gateway 命令表](https://hermesagent.com/docs/user-guide/messaging#gateway-commands)。

如果脚本启动失败，先看路径和换行符。Windows 的 `C:\` 在 WSL 里通常对应 `/mnt/c/`，Ubuntu 用户自己的文件在 `/home/` 下。报错里同时出现 `bad interpreter` 和 `^M`，优先检查脚本是否用了 Windows 的 CRLF 换行。

## 3. 微信网关配置

个人微信选 Weixin，企业微信选 WeCom。按[官方 Weixin 指南](https://hermesagent.com/docs/user-guide/messaging/weixin)，新版 Hermes 会自动安装 `weixin` 插件。运行向导，选 Weixin，用手机扫码确认。

```bash
hermes gateway setup
```

扫码后，向导会保存 iLink 机器人的凭证。下面这份配置只让名单里的人私聊机器人，并关闭群聊。把两个中文占位值换成实际 ID，再填进 Hermes 的 `.env`。

```text
WEIXIN_ACCOUNT_ID=向导返回的机器人账号ID
WEIXIN_DM_POLICY=allowlist
WEIXIN_ALLOWED_USERS=已核实的发送者ID
WEIXIN_GROUP_POLICY=disabled
```

`WEIXIN_ACCOUNT_ID` 填机器人的 ID，`WEIXIN_ALLOWED_USERS` 填允许发起任务的人的 ID。旧配置中如果还写着 `WEIXIN_ACCOUNT`，迁移时按向导核对变量名。保存后重启网关，让后台进程重新读取配置。

要接群聊，先看 iLink 有没有把群事件送到网关。日志里收到了群事件，再检查本地群策略。

首次测试按三步走：

1. 在自己的私聊中发送一条普通问题，核对网关收到了哪个发送者 ID
2. 核对回复是否来自预期的 Hermes 配置，再测试一个只读工具
3. 确认名单外的用户发消息时，网关会拒绝请求

扫码后仍然没回复，先看网关日志。没有入站消息时，查登录状态、访问策略和同一账号是否还跑着第二个实例。能看到任务开始，却等不到模型返回，再查模型凭证和网络。

<span id="4-保活机制"></span>

<span id="4-网关服务管理与故障恢复"></span>

## 4. 让网关在后台运行，并在出错后恢复

**网关退出，交给 Ubuntu 里的 systemd 重启。电脑重启，交给 Windows 计划任务在登录时拉起 WSL。** 如果希望合上笔记本之后还能从微信用它，就得保证宿主机持续运行，或者把服务搬到常开的机器上。

<span id="41-优先使用受支持的服务管理"></span>

### 4.1 用 systemd 管理 Gateway

先在 Ubuntu 里查 1 号进程的名字，确认这套发行版是否已经启用 systemd。

```bash
ps -p 1 -o comm=
```

如果不是 `systemd`，按 [Microsoft 的 systemd 指南](https://learn.microsoft.com/en-us/windows/wsl/systemd)检查 WSL 版本，并在现有 `/etc/wsl.conf` 中合并所需的 `[boot]` / `systemd=true` 配置，不要覆盖文件里其他设置。应用配置可能需要重启 WSL；`wsl --shutdown` 会停止运行中的发行版，执行前先保存其他工作。

确认 systemd 可用且前台测试通过后，再安装用户服务：

```bash
hermes gateway install
hermes gateway start
hermes gateway status
journalctl --user -u hermes-gateway -n 100 --no-pager
```

前两条命令安装并启动网关，后两条查看状态和最近 100 条日志。用安装 Hermes 时的 Linux 用户执行，`--user` 查的就是这个用户的服务。多套配置并存时，把 `hermes-gateway` 换成本机生成的服务名。

如果一退出登录服务就停了，检查用户服务是否需要启用 linger。用户服务和系统服务的区别见[官方网关说明](https://hermesagent.com/docs/user-guide/messaging#linux-systemd)。

<span id="第一层-windows-startup-启动"></span>

### Windows 登录时启动 WSL

推荐按[官方 WSL 指南](https://hermesagent.com/docs/user-guide/windows-wsl-quickstart#making-wsl-itself-start-on-windows-login)，用 Windows 计划任务在登录时启动一个常驻进程，让 WSL 持续运行。

也可以在用户的 Startup 目录放 VBS，登录后调用 PowerShell 脚本。两种入口选一个就好。测试时检查登录用户、发行版名称和带空格的路径，尤其是隐藏窗口运行时，要把错误写进日志。

<span id="第二层-powershell-自循环守护脚本"></span>

### PowerShell 看门狗与心跳检查

如果还想从 Windows 侧知道 WSL 有没有卡住，可以加一个定期检查服务的脚本，也就是看门狗。我的脚本每 5 分钟查一次网关，等待期间每 60 秒写一次心跳。下面是它的工作流程。

网关仍由 systemd 启动。为了避免两个检查脚本同时发现服务退出、各自重启一次，脚本从检查到发起重启都持有同一把锁。

```text
取得只允许一个看门狗运行的锁
检查目标 WSL 是否可达，并限制检查耗时
调用服务管理器查询 Gateway 状态
  正常：记录成功检查时间
  退出：请求服务管理器启动一次，再确认结果
  状态不明或超时：记录故障，退避，不盲目再起一个进程
周期性更新看门狗心跳；退出时释放锁
```

假如心跳一分钟前还在刷新，上次成功查到网关状态却是半小时前，就要看检查命令卡在了哪里。把**最近一次心跳、最近一次检查成功、最近一次重启及原因**分开记录，才能看出这种差别。

自己写脚本时，有几个地方容易出错。

- **认错进程。** `pgrep -f` 可能匹配到外层 shell，PID 也会复用。优先查服务管理器的状态。进程处于 [D 状态](https://man7.org/linux/man-pages/man5/proc_pid_stat.5.html)时还活着，别急着再起一个。
- **锁失效。** 用 [flock](https://man7.org/linux/man-pages/man2/flock.2.html) 时，所有检查者要锁住同一个文件对象。运行期间替换锁文件，另一个进程就可能拿到一把新锁。
- **恢复成功却触发重试。** 调度器通常把非零退出码当作失败。重启成功就返回成功，把重启经过写进日志。
- **跑错版本。** 指定的可执行文件找不到时，报出缺失路径。直接回退到 PATH 里的 `hermes`，可能会拉起另一套环境。

<span id="第三层-windows-计划任务兜底"></span>

<span id="windows-计划任务与备用健康检查"></span>

### 用 Windows 计划任务补充启动和检查

在任务计划程序里，用户登录、系统启动和定时检查是三种触发条件。用 `Register-ScheduledTask` 注册任务时，按需要选择 `-AtLogOn`、`-AtStartup` 或定时触发器，具体参数见 [Microsoft 文档](https://learn.microsoft.com/en-us/powershell/module/scheduledtasks/new-scheduledtasktrigger?view=windowsserver2025-ps)。

如果自行实现备用恢复流程，需要检查：

1. 它运行的 Windows 用户是否拥有目标 WSL 发行版与所需环境
2. 主看门狗与备用进程是否使用同一锁、同一实例范围
3. 从判断服务状态到发出启动请求，是否一直持有这把锁
4. WSL 卡住时能否超时退出，是否有重试退避和频率限制
5. 故意停止服务维护时，是否会被恢复程序误判为故障而重新启动

我把心跳过期时间设为 7 分钟。正常等待时每分钟就有一条心跳，偶尔一次调度晚了也来得及补上。选阈值时还要算上检查命令本身可能阻塞的时间。

<span id="全链路故障恢复"></span>

<span id="故障恢复测试与时间记录"></span>

### 模拟故障，记录恢复要多久

配置好以后，分别测试进程退出、电脑重启、休眠、断网和凭证失效，记录程序多久发现问题、多久恢复。可以按下表逐项检查：

| 故障或操作 | 要观察的结果 |
| --- | --- |
| 在测试环境终止 Gateway 进程 | 服务是否重启；是否只有一个实例；消息是否能再次往返 |
| 终止自建看门狗 | 兜底是否生效；不会与服务管理器重复启动 |
| Windows 退出登录或重启后再登录 | 启动触发是否执行；WSL 用户与环境是否正确 |
| 休眠后唤醒 | 网络、登录状态、Gateway 与浏览器分别何时恢复 |
| 暂时断网或上游服务不可用 | 是否有超时和退避；避免不断重启正常进程 |
| 登录凭证过期 | 是否提示重新登录并停止重试 |
| 依赖路径失效 | 日志能否指出缺失的文件和路径 |
| 人工停止服务维护 | 服务是否保持停止，维护模式是否有效 |

每次测试保留日志，记下故障发生、发现故障、服务重启和第一条消息成功往返的时间。最后两个时间点之间的差，就是网关起来之后用户还得等多久。测试前等正在写文件的任务结束，避免中途打断。

<span id="5-camoufox-反爬浏览器"></span>

## 5. Camoufox 浏览器与 Camofox 控制服务

这两个名字只差一个字母。Camoufox 是基于 Firefox 的浏览器，[camofox-browser](https://github.com/jo-inc/camofox-browser) 把浏览器操作封装成 HTTP 接口。Hermes 要调用的是后者，所以装好浏览器之后还要启动控制服务。

遇到需要登录、验证码或访问受限的网页，按网站要求完成验证。

### 安装过程

按 [camofox-browser 的安装说明](https://github.com/jo-inc/camofox-browser#quick-start)克隆仓库、安装依赖。把跑通的 commit、Node.js 和 Playwright 版本记在一起，方便以后排查兼容性问题。

### 启动服务

我把控制服务和 Hermes 放在同一个 Ubuntu 环境里。让服务只监听本机的 `127.0.0.1`，端口用 `9377`。

```bash
# 在已安装并核对版本的 camofox-browser 目录内
CAMOFOX_BIND_HOST=127.0.0.1 CAMOFOX_PORT=9377 npm start
```

另开一个同环境终端检查：

```bash
curl --fail --max-time 5 http://127.0.0.1:9377/health
```

`/health` 返回成功，说明控制服务能应答。接下来还要让 Hermes 实际打开一个网页，看看能否读到标题。若两者分装在 Windows、WSL 或容器里，需要从 Hermes 所在环境核对访问地址。别把没有鉴权的浏览器控制接口直接暴露到公网。

### 集成到 Hermes

按照[新版 Hermes 浏览器文档](https://hermesagent.com/docs/user-guide/features/browser#camofox)，新接入时先运行 `hermes plugins install camofox`，再把下面这一行写进 Hermes 的 `.env` 文件。

```
CAMOFOX_URL=http://127.0.0.1:9377
```

旧版的入口是 `hermes tools` 里的 Browser Automation 选项，它会把 `browser.cloud_provider` 设为 `camofox`。从已有 `CAMOFOX_URL` 或上述配置的版本升级时，Hermes 会自动迁移插件。若之前禁用了浏览器工具，迁移后也要检查工具是否启用。

需要跨任务保持登录时，检查浏览器服务端是否保留同一个 profile。旧版还要看 `browser.camofox.managed_persistence`。测试时用一个单独的账号，避免把日常浏览器的 cookie 一起交给自动化任务。

<span id="效果对比"></span>

<span id="浏览器功能与重启恢复测试"></span>

### 检查网页操作和重启后的登录状态

沿着一次真实的网页任务，依次检查下面五件事。

1. 服务健康接口可达
2. Hermes 实际选中了预期浏览器后端
3. 测试页面能打开并读取，点击等动作结果可核对
4. 结束任务后会话按预期关闭或保留
5. 重启后再次验证，确认登录、profile 和服务恢复的行为

如果还要比较默认浏览器和 Camoufox，保持网站、账号、网络和操作步骤一致，记下时间与日志。我用的 `camofoxctl.sh` 是自己写的管理脚本，安装包里没有这个文件。复现时直接查服务状态和健康接口就行。

<a id="6-灵魂画手-架构总览"></a>

<span id="6-架构总览"></span>

## 6. 一条手机消息怎样经过整套服务

回到开头那个「读出网页小标题」的请求。先让 Hermes 在微信里回一句普通消息，再发网页任务。如果只有后者失败，就去看它有没有调用浏览器、浏览器拿到的是正文还是登录页。

![微信消息经网关到达 Agent。普通聊天由模型生成回复，读网页时还要调用 Camofox 取回内容，最后由网关发回微信。](/images/llm-series/hermes-message-path.svg)

如果浏览器已经拿到了小标题，手机却没收到，继续看模型有没有生成答复、网关有没有成功发出去。按同一条消息的时间顺序查日志，比同时重启三个服务更容易找到原因。

## 7. 总结

第一次部署，先把普通聊天和网页任务分别跑通，再把网关交给 systemd 管理。最后重启一次电脑，登录后从手机发同样的两条消息。能在不开终端的情况下收到回复，才算把登录启动、后台运行和消息收发都测到了。

想继续调整 Agent 什么时候调用工具、什么时候结束任务，可以回到[应用开发篇的 Agent 部分](/posts/2024-04-24-lang-chain-series/#4-agent)。

<details class="image-credits" data-pagefind-ignore>
<summary>配图来源与许可</summary>

1. Microsoft，[WSL 开源组件总览](https://learn.microsoft.com/en-us/windows/wsl/opensource)，[官方原图](https://learn.microsoft.com/en-us/windows/wsl/media/wsl-architecture.png)。文档按 [CC BY 4.0](https://github.com/MicrosoftDocs/WSL/blob/main/LICENSE)许可。

</details>
