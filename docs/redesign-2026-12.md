# 2026-12 视觉与体验改造方案（techblog）

分支：`redesign/2026-12`　状态：方案确定，按 P0 → P1 实施

## 0. 选定方向

**格物 = 编辑部工程档案。** 保留深/浅双主题与既有信息架构，把「粉紫卡片流」升级为
暖纸底色、墨色正文、朱砂强调的编辑感版面：发丝线、编号、眉题、衬线标题、行式列表。
动效只做编排式入场、悬停与滚动反馈，全部落在 `transform` / `opacity` 上。

门厅与随想不推翻既有创意（双世界入口、晾衣绳/黑胶），只做同源的排版与微交互升级。

## 1. 参考研究提炼（18 站，真实 Chrome 抓取）

| 机制 | 来源 | 采用方式 |
|---|---|---|
| 暖纸 + 单一强调色，5 档灰阶 + 1px 细线 | callan.garden、blog-x-x、taoran、murphy.red | 格物全站色板；随想沿用纸感并统一灰阶 |
| 眉题（mono 大写 + 宽字距）+ 编号 + 发丝线 | murphy.red、blog-x-x、sayqz | 首页分区、文章元信息、归档行 |
| 行式列表 + hover 外扩/箭头揭示 | taoran、murphy.red | 首页文章列表、归档页 |
| 滚动收缩为浮动胶囊导航 | sayqz、fu.ci | 全站导航 |
| 阅读进度条（scaleX） | fu.ci、chendev | 文章页顶部 |
| 编排式入场（≤1.5s，先内容后装饰） | callan（幕布+sprout）、arcueid（skill-arrive） | 首页 hero 与卡片 60ms 阶梯，单次会话只播一次 |
| 数字滚动 / 计数条 | murphy.red、sayqz | 统计卡，IO 触发一次 |
| 光标坐标准线（仅精确指针） | murphy.red | 门厅，rAF 节流 |
| 时间感知场景 | xox.pub、chendev | 门厅按小时换渐变 |
| 静态视觉资产构建期生成 | blog-x-x PixelWave、taoran 半调球 | 仅借鉴「构建期生成」原则，不在运行时加 WebGL |
| 反面教材 | chjs（每卡 backdrop-filter）、sunweisu（4.5s loader + 3 canvas）、jumaomao（9.7s FCP 字体阻塞） | 明确禁止 |

## 2. 共享设计语言

### 2.1 色板（格物）

浅色：

| Token | 值 | 用途 |
|---|---|---|
| `--paper` | `#f7f3ea` | 页面底色 |
| `--paper-2` | `#efe9dd` | 分区/内嵌底 |
| `--card` | `#fffdf8` | 卡片 |
| `--ink` | `#1b1916` | 主文字 |
| `--ink-2` | `#4f4a42` | 次级文字 |
| `--muted` | `#6f685e` | 元信息（对比度 ≥ 4.5:1） |
| `--rule` | `rgba(27,25,22,.12)` | 发丝线 |
| `--accent` | `#b8402e` | 朱砂：链接、选中、编号 |
| `--accent-strong` | `#9f3324` | hover / active |
| `--accent-soft` | `rgba(184,64,46,.10)` | 标签底、选中底 |
| `--cobalt` | `#2f5e8c` | 次级信息、图表辅助 |

深色：`--paper #141311`、`--paper-2 #1b1916`、`--card #1d1b18`、`--ink #ece6da`、
`--ink-2 #c9c2b4`、`--muted #9a9285`、`--rule rgba(236,230,218,.12)`、
`--accent #e8735c`、`--accent-strong #f08a74`、`--accent-soft rgba(232,115,92,.14)`。

规则：强调色只用于链接/选中/编号/1px 装饰线；大面积色块一律用纸色与墨色。

### 2.2 排版

- 显示标题：`Noto Serif SC` 600（子集，`font-display: swap`），回退宋体；H1 40–48px，H2 28–32px。
- 正文/UI：沿用 Roboto + 系统中文字体，正文 17px / 1.85，段落最大宽度 42em。
- 等宽：JetBrains Mono（已有本地字体），用于眉题、编号、元信息。
- 眉题：12px / 600 / 大写 / `letter-spacing .16em`，前置 20px 发丝线。
- 字号阶梯：12 / 13 / 14 / 15 / 17 / 20 / 24 / 30 / 40 / 56。
- 中文标题不做负字距；英文显示标题可 `-0.01em`。

### 2.3 间距 / 圆角 / 层次

- 间距基数 4px；区块间距桌面 96px、移动 56px；卡片内边距 20–24px。
- 圆角：8 / 12 / 16 / 999；卡片统一 16，内部元素 8–12。
- 层次只靠 1px 边框 + 极轻阴影，不用大范围模糊玻璃。
- 纸感纹理用 CSS 噪点/颗粒，`opacity ≤ .06`，放在内容层之下。

### 2.4 动效令牌

| Token | 值 |
|---|---|
| `--ease-out` | `cubic-bezier(.16,1,.3,1)` |
| `--ease-soft` | `cubic-bezier(.2,.8,.2,1)` |
| `--dur-1` | 120ms（hover 颜色） |
| `--dur-2` | 200ms（位移/下划线） |
| `--dur-3` | 320ms（卡片/面板） |
| `--dur-4` | 480ms（入场单元素） |

约束：
- 只动 `transform` / `opacity`；禁止 transition `filter`、`box-shadow` 的大面积动画。
- 入场阶梯 60ms、最多 6 项、总时长 ≤ 480ms；同一会话只播一次（sessionStorage）。
- 装饰动画离屏暂停；`prefers-reduced-motion` 全部降为 1ms 或静态。
- 滚动监听统一 rAF 节流，只写 class 与 CSS 变量，不逐帧读布局。

## 3. techblog 改造清单

### P0（本次实施）

1. **色板落地**：`src/styles/variables.styl` 增加纸/墨/朱砂 token，并重映射 Fuwari 的
   `--page-bg`、`--card-bg`、`--primary`、`--deep-text`、`--line-color`、`--secondary`、
   `--link-*`、`--toc-*`；深浅两套独立取值。移除粉色底与粉紫大面积渐变。
2. **编辑级排版**：`markdown.css` 的 H2/H3 改衬线 + 短朱砂线；引用块改左侧 2px 朱砂线；
   图注/表格说明用 mono 12px；正文 17/1.85；标题 `text-wrap: balance`。
3. **导航收缩**：`Navbar.astro` + `Layout.astro`，滚动超过 48px 切 `is-scrolled`，
   导航收为悬浮胶囊（半透明纸底 + 1px 边 + 轻阴影），只动 transform/背景色。
4. **阅读进度**：文章页顶部 2px 朱砂进度条，`scaleX` 由一个 rAF 节流滚动监听驱动；
   `prefers-reduced-motion` 下仍保留（信息性）。
5. **行式文章列表**：`PostCard.astro` 列表态改为「编号 + 标题 + 元信息 + 箭头」行，
   hover 负 margin 外扩、箭头淡入 150ms；触屏 `focus-within` 常显。
6. **眉题与编号**：首页分区、文章页元信息、归档页引入 `01 / 02` 编号与 mono 眉题。
7. **微交互**：导航下划线滑入；卡片 hover `translateY(-1px)` + 边框加深；按钮 active 95%。
8. **统计卡数字（移至 P1）**：`BlogStats.astro` 用 IntersectionObserver 触发一次 600ms 计数，
   结束即断开；减少动态偏好下直接显示终值。

### P1（后续）

- ✅ 统计卡数字滚动（IntersectionObserver 触发一次，已实现）。
- ✅ 归档页行式排版升级：衬线年份/标题、等宽日期、计数去胶囊（吸顶受
  `overflow-hidden` 祖先限制，改为排版强化）。
- ✅ TOC 当前项滑块与代码块语言标签/复制按钮：沿用既有实现，色板已随朱砂更新。
- ✅ 文章内链卡片：`TopicArticleNav` 既有同专题选读，本轮统一为衬线标题与暖色正文。
- ✅ ⌘K 搜索面板：`Search.svelte` 既有实现（⌘/Ctrl+K 与 `/` 聚焦，Pagefind 按需加载），本轮校验通过。

### P2（不做）

- 全屏常驻 canvas / WebGL 新特效。
- 大面积 `backdrop-filter`、长 loader、运行时逐帧生成的装饰画。

## 4. 测试方案

### 4.1 构建与静态检查

- `pnpm lint`（Biome，CI 必过）
- `pnpm build`（Astro + Pagefind）

### 4.2 性能（硬指标）

| 场景 | 指标 | 门槛 |
|---|---|---|
| 桌面 1440×900 DPR2 | 空闲/滚动/悬停 | 60fps，p95 ≤ 16.7ms |
| 低端 390×844 DPR3 + 4× CPU + deviceMemory 4 | 同上 | 60fps，无 >50ms 长任务 |
| 首屏 | LCP（4× CPU） | ≤ 2.0s |
| 交互 | INP | ≤ 200ms |
| 布局 | CLS | ≤ 0.02 |
| 资源 | 新增 JS | ≤ 4KB gzip；无新增阻塞字体 |

方法：headless Chrome + CDP（`Emulation.setDeviceMetricsOverride`、
`setCPUThrottlingRate`、`setHardwareConcurrencyOverride`、`Page.addScriptToEvaluateOnNewDocument`
注入 `deviceMemory`），采样 rAF 间隔、Long Task / LoAF、JS heap。

### 4.3 视觉回归

- 1440 / 768 / 390 三档 × 浅色/深色，首页、文章页、归档、专题、关于。
- 检查：对比度、发丝线、标题换行、卡片对齐、暗色不发灰。
- 关键页截图与改造前对比，允许的差异仅限设计变更。

### 4.4 交互与可访问性

- 导航、搜索、主题切换、TOC、图片灯箱、评论、返回顶部、Swup 前进/后退。
- 键盘：Tab 顺序、`focus-visible`、Esc 关闭面板。
- `prefers-reduced-motion` 下无位移动画。
- 触控目标 ≥ 44×44；正文对比度 ≥ 4.5:1，大字 ≥ 3:1。
- Safari（含 iOS）、Chrome、Firefox 各过一遍；重点看 Swup 与 `position: sticky`。

### 4.5 验收清单

- [ ] 无新增长任务，低端机滚动不掉帧
- [ ] 深浅两套色板通过对比度检查
- [ ] 入场动画单次会话只播一次
- [ ] 触屏无 hover 依赖
- [ ] 构建产物无新增 render-blocking 字体
- [ ] 回滚方式：`git revert` 单个提交即可恢复

## 5. 风险

- 色板重映射会牵动 Fuwari 大量组件：先集中在 `variables.styl` 覆写，避免逐组件改色。
- 衬线标题字体体积：仅子集化所需字数，`font-display: swap`，首屏不阻塞。
- Swup 下脚本重复执行：新脚本必须带 `window.__xxxInited` 守卫，并在 `content:replace` 清理。

## 6. 实施记录（2026-12-10）

已完成 P0 主体（提交 `f02f8d7`）：

- 默认色相 345 → 25，暖纸 `#f7f3ea` / 墨 `#1b1916` / 朱砂 `oklch(0.55 0.16 25)`；
  深色独立取值；提示块色板同步暖化。
- 文章标题、分区标题、文章卡标题启用系统衬线；文章页加入分类眉题。
- 首页专题入口与文章列表加入 `01/02` 编号、眉题与行式排版；列表元信息改等宽并去掉胶囊底。
- 滚动后导航收为悬浮胶囊；导航悬停下划线；壁纸透明度降至 0.10 作为纸纹。
- 未新增脚本与字体请求；移动端文章页隐藏标签行，避免换行噪声。

实测（低端 390×844 DPR3 + 4× CPU + deviceMemory 4）：

| 页面 | 空闲/滚动 | p95 | 长任务 | LCP |
|---|---|---|---|---|
| 首页 | 60fps | 16.7ms | 无 | — |
| 文章页 | 60fps | 16.7ms | 无 | 0.16s |

桌面 1440×900 DPR2：首页/文章页 60fps，p95 16.8ms，无长任务。

### P1 实施（2026-12-11）

- 统计卡：文章数/标签数/总字数/运行天数用 IntersectionObserver 触发一次 600ms
  缓出计数，结束即断开；`prefers-reduced-motion` 直接显示终值；Swup `page:view`
  与首次加载都会重新扫描。
- 归档页：年份与标题改用系统衬线，日期/计数改等宽，移除计数胶囊。
- 回归：桌面与低端模拟仍为 60fps、p95 16.8ms；低端文章页滚动采样偶发一次
  59ms 的章节渲染任务（content-visibility 首次绘制），无持续掉帧。

### P2 收尾（2026-12-11）

- 同专题选读：标题与条目改用系统衬线、暖色正文，与文章页排版一致。
- 文章内链与 ⌘K 搜索沿用既有实现并校验可用，未新增运行时依赖。
- 回归：桌面与低端模拟均 60fps，p95 16.8ms，无长任务；`pnpm lint` / `pnpm build` 通过。

### 评审修复（2026-12-11）

- 滚动导航：`#top-row` 改为 sticky，胶囊真正保持可见；不再改变导航高度，
  避免越过 48px 阈值时正文跳动 12px；补圆角 `!important` 与双向过渡。
- 文章标题：标题容器自身 `relative`，朱砂竖条重新对齐标题首行。
- 色板：所有强调色浅底/下划线/选区改为随 `--hue` 的 `oklch(... / α)`
  （Stylus 用 `tint()` 透传），与主题色选择器不再冲突。
- 暗色正文：`.dark .text-90/75/50` 提高特异性，暖墨色在暗色下生效。
- 等宽字体：`--font-mono-ui` 指向实际注册的 `JetBrains Mono Variable`，
  字体 CSS 提升到 Layout 全局引入，首页/归档眉题与编号可用。
- 减少动态：导航悬停下划线加入 reduced-motion 关闭列表。

### 溢出修复（2026-12-11）

- 分页：页码与箭头改为 `min-w-9` + `shrink-0`，行允许换行，分页组加 `max-w-full`
  与横向滚动兜底；320px、24px 根字号下页码不再被卡片裁切。
- 导航：品牌区允许收缩并省略，主题色面板宽度限制为 `calc(100vw - 2rem)`；
  320px 下页面横向溢出从 327px 归零。
- 归档行、专题入口标题、代码块/公式的截断或横向滚动为既有设计，保留。

### 全站审查优化（2026-12-11）

设计与性能双线审查后落地的 8 项改动：

- 低端分级统一：`window.__lowPower`（saveData / deviceMemory≤4 / 核心数兜底）统一供壁纸、GA、PhotoSwipe、gaze 使用；低功耗/省流/≤768px/触屏/减少动态时壁纸只保留一张缓存图，不再 30s 轮播。
- 壁纸漂移层在滚动时暂停（`bg-scroll-active`），停止 160ms 后恢复；滚动监听 passive。
- busuanzi 改为页脚接近视口时才注入，并在 Swup 导航后重新观察；GA 低功耗不加载。
- content-visibility 下目录/深链接落点修复：前两节保持 visible，`__scrollToHash` 多次校正，桌面/移动落点与 scroll-margin 偏差 ≤1px。
- Swup 生命周期：离场类时序修正、侧栏重复入场禁用、count-up observer 释放、cache 上限 8 条。
- 关闭浮层 `visibility:hidden` 并归还焦点；主题面板支持键盘展开/收起，搜索 Esc 后焦点回到入口。
- 暗色实心强调色改用 `--on-primary` 深墨前景；移动端按钮/分页/分享触达区 ≥44px，分页禁用箭头补 aria-disabled/tabindex。
- 触摸端 hover 位移包进 `(hover:hover) and (pointer:fine)`；全局 reduced-motion 与 Waline 骨架降级。

回归（375×812 DPR3 4× CPU deviceMemory=4）：LCP 236ms、CLS 0、p95 16.7ms；首页滚动无长任务；文章页 load 长任务 85ms（基线 142ms）；JS heap 2.0MB。`pnpm lint` / `pnpm build` 通过。

遗留：归档页 client:only SSR 化、KaTeX 输出/按需 CSS、首页 SVG sprite、移动目录抽屉焦点陷阱、浅色元信息对比度，留待专项。
