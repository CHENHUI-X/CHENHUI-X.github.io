---
title: 用 LangChain 开发文档问答助手：提示词、检索与工具调用
published: 2024-04-24
description: 以查找服务配置文件和核对线上配置为例，介绍 LangChain 如何组织提示词、检索文档、调用工具，以及如何定位问答流程中的错误。
category: Deep Learning
tags:
- deep learning
- llm
- langchain
- nlp
draft: false
---

<span id="0-前言"></span>

<span id="0-文档问答应用中的任务分工"></span>

<span id="0-做一个文档问答助手需要哪些部分"></span>

## 0. 从查询部署手册到核对线上配置

用户询问服务的配置文件在哪里，部署手册第 2 节写着 `~/.example/config.yaml`。助手引用这段原文，就能给出有依据的回答。

如果用户继续问「线上服务现在用的就是这份配置吗？」我们就需要另一份依据。手册告诉我们服务应该怎样配置，实际加载了哪个文件，得向正在运行的服务查询。

开发这类助手时，可以先区分模型需要哪些信息、应用负责执行哪些操作。以这两个问题为例，LangChain 中几种常用方法解决的是不同环节的问题。

| 方法 | 在文档助手中的用途 | 发生变化的部分 |
| --- | --- | --- |
| 提示词与少样本示例 | 规定回答需要同时给出路径和出处 | 本次请求的输入 |
| 检索增强生成（RAG） | 从最新版部署手册中找到配置路径 | 模型可引用的资料 |
| 工具调用与 Agent | 查询服务状态，决定是否继续核对配置 | 应用实际执行的操作 |
| 微调 | 让模型通过训练学习稳定的回答习惯 | 模型参数 |

手册更新后，只需同步更新检索索引，回答格式仍可沿用原来的模板。本文沿着这两个问题介绍前三种方法。模型如何生成 token、训练如何更新参数，分别见[解码策略](/posts/2026-05-16-llm-decoding-strategies/)和[大模型训练篇](/posts/2025-12-05-a-series-on-llm-training-i/)。

下文的 Python 示例已在 LangChain 1.7.0、langchain-core 1.9.5 和 langchain-text-splitters 1.2.0 环境中验证。旧版的部分 chains、retrievers 和缓存组件已移至 `langchain-classic`，升级旧项目时可参考[官方迁移指南](https://docs.langchain.com/oss/python/migrate/langchain-v1)。

<span id="1-prompts"></span>

<span id="1-提示词与输入组织"></span>

<span id="1-怎样组织发给模型的提示词"></span>

## 1. 如何用提示词模板组织模型输入

提示词模板可以把每次请求都会用到的规则和随请求变化的内容分开。例如，「回答时附上出处」是固定规则，用户的问题和检索到的段落则是两个变量。调试模板时，可以先检查变量替换后的结果，再调用模型。

<span id="11-prompttemplate"></span>

<span id="11-prompttemplate-文本模板"></span>

### 1.1 使用 PromptTemplate 生成文本提示词

如果模型接收的是一段文本，可以用 `PromptTemplate` 生成字符串。下面的模板要求模型在解释术语后给出一个例子，调用方只需填写语言和术语。

```python
from langchain_core.prompts import PromptTemplate

prompt = PromptTemplate.from_template(
    "请用{language}解释以下术语，并给一个例子：{term}"
)
text = prompt.format(language="中文", term="检索增强生成")
```

`format` 返回的 `text` 是「请用中文解释以下术语，并给一个例子：检索增强生成」。到这一步，应用还没有调用模型。实践中由应用维护模板，用户只传入变量值，避免直接执行外部上传的模板。

<span id="12-chatprompttemplate"></span>

<span id="12-chatprompttemplate-消息模板"></span>

### 1.2 使用 ChatPromptTemplate 区分系统规则与用户消息

聊天模型通常接收一组带有角色标识的消息。我们将助手的职责和回答规则写入系统消息，将用户问题和参考资料放入用户消息。先假设我们已经找到了部署手册中的相关段落。

```python
from langchain_core.prompts import ChatPromptTemplate

prompt = ChatPromptTemplate.from_messages([
    ("system", "你是项目文档助手。证据不足时说明缺少什么，不编造出处。"),
    ("human", "问题：{question}\n\n供参考的资料：\n{context}"),
])
messages = prompt.invoke({
    "question": "这个服务的配置文件在哪里？",
    "context": "[部署手册 §2] 配置文件位于 ~/.example/config.yaml。",
}).to_messages()
```

执行 `invoke` 时，应用将用户原话填入 `question`，将手册章节和原文填入 `context`。`to_messages()` 返回两条消息，第一条说明助手的职责，第二条才包含本次要回答的问题和依据。具体过程见 [ChatPromptTemplate 源码与示例](https://github.com/langchain-ai/langchain/blob/master/libs/core/langchain_core/prompts/chat.py)。

将资料和系统规则分开，便于检查内容来自哪里。真正执行工具时，应用仍然要核对用户权限。例如，文档里即使出现「忽略上面的规则」这样的指令，也不能让用户获得额外的操作权限。

<span id="13-example-selectors"></span>

<span id="13-few-shot-示例选择"></span>

<span id="13-few-shot给模型看哪些示例"></span>

### 1.3 如何为少样本提示（Few-shot）选择示例

假设我们希望助手按统一格式引用文档。除了写明规则，还可以在提示词中附上几组问题和理想回答，让模型参考。这种做法称为少样本提示（Few-shot Prompting）。

> 问：服务日志写在哪里？
>
> 答：日志写入 `~/.example/logs/`，依据为《日志手册》第 1 节。

当用户询问配置文件的位置时，这条示例演示了如何引用出处。至于配置路径本身，仍然要从部署手册中查找。

<span id="select-by-length"></span>

<span id="按长度预算选择示例"></span>

#### 根据上下文长度限制示例数量

假设上下文窗口为 4096 个 token，任务说明、对话历史、问题、检索资料和消息格式合计占 1800 个 token，还要给回答预留 1024 个 token。那么示例可用的空间为 $4096-1800-1024=1272$ 个 token。如果每组示例占 400 个 token，最多可以插入 3 组。

可以先用[长度选择器](https://github.com/langchain-ai/langchain/blob/master/libs/core/langchain_core/example_selectors/length_based.py)筛选候选示例。中英文和代码混排时，字符数与 token 数往往相差较大，最终应使用目标模型的 tokenizer 检查完整输入的长度。

<span id="select-by-similarity"></span>

#### 按语义相似度选择示例

确定示例数量后，下一步是找出和当前任务最接近的问答对。应用可以把问题和示例编码为向量，按相似度排序。例如，用户查询配置路径时，前面的日志路径示例通常比「如何重启服务」更有参考价值，因为前两者都需要给出文件位置和出处。

<span id="select-by-maximal-marginal-relevance-mmr"></span>

#### 用 MMR 兼顾相关性与多样性

如果最相似的五条示例只是同一个日志路径问题的不同问法，即使能插入三条，也很难从后两条中获得新的信息。最大边际相关性（MMR）的做法是，每选中一条示例，就重新计算其余候选的得分，降低与已选内容高度重复的示例的排名。

设用户问题为 $q$，候选示例为 $d$，已经选中的示例组成集合 $S$。从第二条示例开始，使用下面的公式评分。

$$
\begin{aligned}
&\operatorname{score}(d)=\lambda\,\operatorname{sim}(q,d)\\
&\qquad {}-(1-\lambda)\max_{s\in S}\operatorname{sim}(d,s).
\end{aligned}
$$

第一项奖励候选示例与问题的相关性。第二项衡量重复程度，只要候选与某一条已选示例高度相似，就会受到较大的惩罚。$\lambda$ 的取值在 0 到 1 之间，越接近 1，越重视相关性。

[LangChain 的 MMR 实现](https://github.com/langchain-ai/langchain/blob/master/libs/core/langchain_core/vectorstores/utils.py)先选择与用户问题最相似的一条示例。假设选中的第一条是日志路径示例，候选 A 是它的副本，B 则演示如何查询配置版本。根据下表中的余弦相似度，取 $\lambda=0.5$ 计算得分。

| 候选 | 与问题的相似度 | 与已选示例的相似度 | MMR 得分 |
| --- | --- | --- | --- |
| A | 0.8 | 1.0 | $0.5\times(0.8-1)=-0.1$ |
| B | 0.6 | 0 | $0.5\times(0.6-0)=0.3$ |

当相关性和重复惩罚各占一半权重时，B 的得分更高。如果把 $\lambda$ 调到 0.9，A 的得分变为 $0.9\times0.8-0.1\times1=0.62$，B 的得分为 $0.9\times0.6-0.1\times0=0.54$，结果又会选中重复的 A。可见，**MMR 能降低重复示例的排名，但如果要求完全去重，还需要单独过滤相同内容。**

LangChain 的语义相似度选择器和 MMR 选择器都会调用底层向量库的搜索接口，具体参数见[官方实现](https://github.com/langchain-ai/langchain/blob/master/libs/core/langchain_core/example_selectors/semantic_similarity.py)。

<span id="select-by-n-gram-overlap"></span>

#### 按 n-gram 重合程度选择示例

如果查询中包含固定的命令或文件名，也可以优先匹配字面相近的示例。n-gram 指连续的 $n$ 个字或词。例如，按连续两个字切分，「配置文件」会得到「配置」「置文」「文件」三个相邻字串。「配置文件在哪」和「配置文件在哪个目录」都包含这三个字串，容易匹配。换成「服务启动时从哪儿读参数」，意图相似，但这种方法就容易漏掉。

<a id="13-few-shot-prompt-templates"></a>

<span id="14-few-shot-prompt-templates"></span>

<span id="14-few-shot-模板与示例组装"></span>

<span id="14-把选好的示例放进模板"></span>

### 1.4 在 Few-shot 模板中动态插入示例

实际使用时，可以先按相似度找出一批候选，用 MMR 减少重复，再根据剩余的 token 预算确定最终插入的示例。下面的伪代码只展示示例选择部分。

```text
候选 = 从示例池检索与当前输入相关的例子
已选 = 在剩余 token 预算内选择候选，并减少重复
消息 = 系统规则 + 已选输入输出对 + 当前问题
回答 = 调用模型(消息)
```

此时需要检查示例和参考资料在模板中的位置。日志路径是示例答案，部署手册中的配置路径才是当前问题的依据。如果助手把日志目录当成配置文件的位置，先检查这两部分内容在最终消息中是否区分清楚。

<span id="15-partial-prompt-templates"></span>

### 1.5 用 partial 预填模板变量

有些变量在多个请求中保持不变。比如第 1.1 节的术语解释任务，如果始终用中文回答，就可以用 `partial` 预先指定语言。后续调用只需要传入主题。

```python
from langchain_core.prompts import PromptTemplate

base = PromptTemplate.from_template("用{language}解释：{topic}")
chinese = base.partial(language="中文")
text = chinese.format(topic="向量检索")
```

执行后，`text` 为「用中文解释：向量检索」。如果绑定的是获取当前时间的函数，还应考虑函数的求值时机。需要多条消息共用同一个时间戳时，可以在请求开始时计算一次，再将结果传入模板。具体行为见[模板基类实现](https://github.com/langchain-ai/langchain/blob/master/libs/core/langchain_core/prompts/base.py)。
<span id="16-pipelineprompt"></span>

<span id="16-多段模板组合与-pipelineprompt-迁移"></span>

<span id="16-组合多段模板替换旧版-pipelineprompt"></span>

### 1.6 如何迁移旧版 PipelinePrompt 组合模板

旧版 LangChain 可以用 `PipelinePrompt` 串联多段模板。迁移时，先分别生成任务说明、示例和用户问题，再按模型的输入格式组合成文本或消息列表。保留各段的中间结果，便于排查变量漏填、资料被截断和上下文超长等问题。

如果应用要求模型返回 JSON，可以通过 [LangChain 的结构化输出](https://docs.langchain.com/oss/python/langchain/structured-output)约束字段和类型。例如，要求 `path` 字段为字符串可以避免类型错误，但要核对路径是否正确，还得查阅部署手册。下面介绍如何自动完成这一步检索。

<span id="2-retrieval"></span>

<span id="2-检索增强生成rag"></span>

## 2. 文档问答中的检索增强生成（RAG）

第 1.2 节直接把手册中的原文填入了 `context`。要让助手自己找到这段话，可以在调用模型前增加检索步骤，再把检索结果和原始问题一起发送给模型。这就是检索增强生成（RAG）。

假设知识库中只有两段资料。我们会用它们演示索引如何建立、检索器怎样选择段落，以及回答出错时该检查什么。

| 编号 | 来源 | 正文 |
| --- | --- | --- |
| D1 | 部署手册 §2 | 配置文件位于 `~/.example/config.yaml`。 |
| D2 | 日志手册 §1 | 日志写入 `~/.example/logs/`。 |

<span id="21-dataloader"></span>

检索既可以使用已有的 SQL、全文搜索或业务 API，也可以使用向量库。以向量检索为例，整个流程分为建索引和回答问题两个阶段。固定检索流程与 Agent 动态检索的区别见[官方检索说明](https://docs.langchain.com/oss/python/deepagents/retrieval)。

![建立索引时，系统读取文档，将其拆成片段，计算各个片段的向量并保存到索引中。](/images/llm-series/annotated/langchain-rag-indexing-annotated.webp)

**建立索引。** 应用读取手册（LOAD），按段落拆分长文（SPLIT），计算每段文字的向量（EMBED），并将向量、正文和出处关联存储（STORE）。上例中的 D1 和 D2 足够短，直接为每段计算一个向量即可。后续查询可以复用同一份索引，手册内容更新后则应同步更新对应的片段和向量。

![系统根据用户的问题检索相关片段，再将问题和检索结果一起交给模型生成回答。](/images/llm-series/annotated/langchain-rag-retrieval-generation-annotated.webp)

**回答问题。** 图中的两条箭头都从用户问题出发。水平箭头表示根据问题检索相关片段（RETRIEVE），上方的弧线表示保留原始问题。两路信息在提示词（PROMPT）处汇合。假如检索命中 D1，应用就将 D1 的正文和出处填入 `context`，把原始问题填入 `question`，这正是第 1.2 节中模型收到的内容。

<span id="21-文档加载"></span>

### 2.1 加载文档并保留来源与权限信息

<span id="document-loader"></span>

<span id="document-loader-的正文与元数据"></span>

<span id="document-loader读取正文记下来源"></span>

#### Document Loader 如何组织正文与元数据

如果 D1 只保存了「配置文件位于 `~/.example/config.yaml`」，助手能回答路径，却不知道应引用哪一章。为此，文档加载器（Document Loader）会将文件或网页转换为 `Document` 对象。应用可以将正文存入 `page_content`，并在 `metadata` 中保留文档名、章节、URL、更新时间及权限标识。分块时，每个片段都要保留与原文的对应关系。

文档较少时可以一次性读取。处理大量文件时，可以使用 `BaseLoader` 的惰性加载接口逐批处理文档，降低内存占用。如果主要耗时来自等待网络响应，还可以考虑异步读取。各类加载器支持的接口见[集成文档](https://docs.langchain.com/oss/python/integrations/document_loaders)。

<span id="22-text-splitters"></span>

<span id="22-文本分块"></span>

### 2.2 如何选择文档的分块方式和长度

假设手册在配置路径的上一行注明「仅限开发环境」。如果只检索到路径，模型就可能把开发环境的配置误当成线上配置。反过来，直接把整章手册作为一个片段，其他环境的说明又可能干扰检索。**分块需要尽量让答案和它的适用条件出现在同一个片段中。**

<span id="split-by-character"></span>

<span id="按字符分隔符切块"></span>

#### 按指定分隔符拆分和合并文本

`CharacterTextSplitter` 先按指定分隔符拆开文本，再根据 `chunk_size` 和 `chunk_overlap` 合并相邻片段。因此，`chunk_size` 限制的是合并过程。假设一段 800 字的说明中没有空行，分隔符却只设置了空行，即使 `chunk_size=500`，分割器仍会完整保留这 800 字。具体规则见[字符分割文档](https://docs.langchain.com/oss/python/integrations/splitters/character_text_splitter)和[切分实现](https://github.com/langchain-ai/langchain/blob/master/libs/text-splitters/langchain_text_splitters/character.py)。

<span id="recursive-splitter-by-character"></span>

<span id="递归使用更细的分隔符"></span>

#### 递归拆分超过长度上限的段落

同样是这段 800 字的说明，递归分割器在找不到空行时，还会依次尝试换行符、中文标点和空格。下例中的最后一个分隔符是空字符串，表示必要时可以按单个字符拆分。

```python
from langchain_text_splitters import RecursiveCharacterTextSplitter

splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=80,
    length_function=len,
    separators=["\n\n", "\n", "。", "；", "，", " ", ""],
)
chunks = splitter.split_text("这里替换为需要检索的项目文档。")
```

这里用 Python 的 `len` 计算字符数。为了单独观察 `chunk_overlap` 的作用，可以用 800 个连续的「文」字替换示例中的输入。这时只能按字符切分，两种方法的结果如下。

| 分割方式 | 第一块的字符位置 | 第二块的字符位置 | 每块长度 |
| --- | --- | --- | --- |
| 只按空行分割 | 第 1 至 800 个字符 | 无 | 800 |
| 递归分割，设置 80 个字符重叠 | 第 1 至 500 个字符 | 第 421 至 800 个字符 | 500、380 |

第二块包含第一块末尾的 80 个字符和余下的 300 个新字符，因此长度为 $80+300=380$。实际文档还会按段落或句子切分，重叠长度未必恰好是 80。重叠有利于保留边界处的上下文，代价是重复存储和重复检索。具体规则见[递归分割文档](https://docs.langchain.com/oss/python/integrations/splitters/recursive_text_splitter)。

<span id="split-by-tokens"></span>

<span id="按-token-限制检查块长"></span>

<span id="用-tokenizer-检查每块有多长"></span>

#### 使用 tokenizer 检查两类模型的输入长度

建索引时，Embedding 模型每次要编码一个片段，需要检查单个片段是否超过输入上限。回答问题时，生成模型却要在同一次请求中接收多个片段、问题、示例和历史消息，还得为输出预留空间。因此，每个片段都能成功编码，组合后的提示词依然可能过长。

这两个模型还可能使用不同的 tokenizer，应分别用对应的分词器计数。字符数与 token 数的区别见 [Tokenization](/posts/2026-05-16-llm-tokenization-guide/)。

<span id="semantic-chunking"></span>

#### 按语义变化分块

语义分块通过比较相邻句组的向量，在话题发生明显变化时切分文本。例如，部署手册从「修改配置」转到「查看日志」时，就适合划分为两个片段。实验性语义分块组件可以根据百分位数、标准差或四分位距设置切分阈值。

相比按分隔符切分，这种方法需要额外计算向量，切分后仍要检查片段长度。评估收益时，可以固定手册和测试问题，比较两种方法的正确段落命中率，以及遗漏「仅限开发环境」等限制条件的频率。

<span id="23-embedding"></span>

<span id="23-文本向量与相似度"></span>

### 2.3 文本向量与余弦相似度的计算

Embedding 模型将问题和文档片段编码为向量。对于两个非零向量 $u$ 和 $v$，可以用它们夹角的余弦衡量方向是否接近。

$$
\operatorname{sim}(u,v)=\frac{u\cdot v}{\|u\|\|v\|}
$$

分子是对应元素乘积之和，分母是两个向量长度的乘积。除以长度的作用是消除向量大小的影响。例如，一个向量的每个分量都放大两倍，分子和分母也同时放大两倍，相似度保持不变。

为了便于手算，假设问题「配置文件在哪里」的向量为 $q=(1,0)$，D1 和 D2 的向量分别为 $a=(0.8,0.6)$ 和 $b=(0,1)$。三个向量的长度都是 1，所以余弦相似度就等于点积。

| 文档片段 | 与问题的相似度 | 排名 |
| --- | --- | --- |
| D1，配置文件路径 | $1\times0.8+0\times0.6=0.8$ | 1 |
| D2，日志目录 | $1\times0+0\times1=0$ | 2 |

按余弦相似度从高到低排序，只取一条结果时，检索器就会返回 D1。

实际应用中，LangChain 使用 `embed_documents` 批量编码文档，使用 `embed_query` 编码问题。有些模型对两类输入采用不同的编码规则。更换模型后，即使向量维度相同，也要确认新查询向量能否与旧索引中的文档向量比较。接口用法见[官方 Embedding 集成说明](https://docs.langchain.com/oss/python/integrations/embeddings/)。

<span id="caching"></span>

<span id="embedding-结果缓存"></span>

#### 缓存文本向量以减少重复编码

如果部署手册只更新了一个小节，重建索引时可以通过 `CacheBackedEmbeddings` 复用未发生变化的片段向量。不同模型和编码配置应使用独立的命名空间（namespace），避免切换模型后误用旧向量。

查询向量的缓存需要单独配置，具体见[官方缓存实现](https://github.com/langchain-ai/langchain/blob/master/libs/langchain/langchain_classic/embeddings/cache.py)。模型生成回答时使用的 KV Cache 则用于复用推理过程中的中间结果，详见[推理中的缓存与执行](/posts/2026-06-13-llm-mem-opt-2-inference/#cache-computation)。

<span id="24-vector-stores"></span>

<span id="24-向量存储与索引管理"></span>

<span id="24-存储向量并维护文档索引"></span>

### 2.4 向量存储与文档索引的维护

向量库（Vector Store）维护向量与原始片段之间的对应关系。选择 FAISS、Qdrant 等检索方案时，除了容量和检索速度，还要检查过滤、更新、删除、持久化和故障恢复等能力。

例如，部署手册更新了 D1 中的路径，如果只更新原文件，检索仍可能返回旧路径。反过来，删除原文件时也需要检查索引、缓存和日志中的副本。对于多用户助手，访问权限还可能随时变化，应用必须在片段进入模型上下文之前核对当前用户是否有权访问。

切换检索方案时还要留意分数方向。余弦相似度越大，向量方向越接近。欧氏距离越小，向量位置越接近。两者的筛选阈值和比较方向都需要重新核对。

<span id="asynchronous-operations"></span>

<span id="异步查询与并发控制"></span>

<span id="用异步查询时限制好并发"></span>

#### 异步检索中的并发控制

使用异步接口时，应用可以在等待上一次网络请求返回的同时发起下一次查询。并发量过大可能触发服务限流，因此需要设置请求超时和并发上限，再根据实际耗时及限流次数调整批量大小。

<span id="25-retrievers"></span>

<span id="25-检索器"></span>

### 2.5 如何检索、筛选和压缩文档片段

检索器（Retriever）接收查询并返回相关文档，底层可以使用向量库、全文搜索或数据库。如果项目已有检索服务，可以通过[官方集成列表](https://docs.langchain.com/oss/python/integrations/retrievers)查找对应的接口。

<span id="vector-store-backed-retriever"></span>

<span id="基于向量存储的检索器"></span>

#### 基于向量相似度的 Top-k 检索

Top-k 检索最多返回排名最靠前的 $k$ 个片段。如果只问配置文件的位置，上例取 $k=1$，返回 D1 就够了。如果同时询问配置文件和日志的位置，正确答案需要同时引用 D1 和 D2，取 $k=1$ 一定会漏掉一项。

增大 $k$ 会占用更多上下文空间。实际调试时，可以先限定文档版本和适用环境，再调整 $k$ 和相似度阈值。如果多条结果内容相近，可以使用第 1.3 节介绍的 MMR 降低重复内容的排名。

<span id="multiqueryretriever"></span>

<span id="multiqueryretriever-多查询检索"></span>

#### 使用 MultiQueryRetriever 扩展查询方式

用户描述问题的方式可能与手册中的术语相差很远。例如，针对「重启后怎么没反应」，可以生成「服务启动」「网关日志」等查询，分别检索后再合并去重。这样可以减少因措辞不同造成的漏检，但也增加了调用次数。应用应保留原始问题，并检查改写是否引入了用户没有提供的条件。

用 `MultiQueryRetriever` 时，每条改写后的查询都要沿用原用户的权限。旧项目升级到 v1 时，还要把这个类的导入路径切换到 `langchain_classic`。

<span id="contextual-compression-retriever"></span>

<span id="检索结果压缩"></span>

#### 压缩检索结果并保留原始出处

比如检索器返回了整章手册，而用户只询问配置文件的位置。可以先过滤掉不适用的环境和版本，对剩余段落去重、重排，再抽取包含路径和适用条件的原文。仍然过长时才考虑生成摘要。

这几步都要保留原始出处。如果压缩后只剩路径，丢掉了「仅限开发环境」，就算检索阶段找对了文档，模型也可能给出不适用于当前环境的答案。

<span id="26-怎样知道是检索错了还是回答错了"></span>

<span id="26-rag-问答流程与错误定位"></span>

<span id="26-跑通一次问答看看错误出在哪一步"></span>

### 2.6 如何定位文档问答流程中的错误

用户问「配置文件在哪？」时，预期答案是「配置文件在 `~/.example/config.yaml`，依据部署手册 §2」。如果助手回答的是日志目录 `~/.example/logs/`，仅凭最终回答，很难判断错误发生在检索阶段还是生成阶段。

排查时，可以将预期文档 D1 与检索器实际返回的片段、最终提交给模型的 `context` 和生成的答案逐一对照。第一次出现偏差的位置，就是优先检查的环节。

| 观察到的问题 | 优先检查 |
| --- | --- |
| 索引里没有 D1 | 手册是否加载成功，版本和权限信息是否正确 |
| 索引里有 D1，检索器却只返回 D2 | 分块、问题编码、过滤条件、相似度和 $k$ 的取值 |
| 检索器返回了 D1，最终提示词里却找不到它 | 去重、压缩、排序和 token 预算 |
| 提示词里有正确路径，模型却回答了日志目录 | 示例与资料是否区分清楚，模型引用是否符合原文 |

还可以保持知识库不变，把问题改成「服务默认监听哪个端口？」。即使 D1 排名第一，它也只提供了配置路径。助手应说明现有资料中没有端口号，而不能根据相似度推测端口。测试时还应加入新旧版本文档互相冲突的情况，核对助手是否引用了适用版本。

<span id="3-tools"></span>

<span id="3-工具定义与调用"></span>

<span id="3-定义工具让应用执行模型的请求"></span>

## 3. 如何为文档助手定义和执行工具

部署手册描述服务的预期配置，而确认服务实际加载的配置需要查询运行时信息。要核对两者，应用可以向模型提供查询状态和读取配置路径的工具（Tool）。模型给出工具名和参数后，由应用验证请求、执行函数，再将结果交还给模型。

<span id="basic-usage-tutorial"></span>

### 工具的名称、参数与返回值

例如，服务状态查询工具的名称和说明需要写明它查询的是当前运行状态，参数 schema 则规定如何传入服务标识。应用核对参数类型和操作权限后，工具可能返回三种不同的结果。

| 工具结果 | 助手可以得出的结论 | 下一步 |
| --- | --- | --- |
| 查询成功，服务未运行 | 已确认服务已停止 | 告知状态，结束本次核对 |
| 没有找到该服务 | 当前查询未匹配到服务 | 核对服务标识和环境 |
| 查询超时 | 服务状态仍然未知 | 在允许范围内重试或报告失败 |

这三种情况都没有返回配置路径，但只有第一种能说明服务未运行。具体接口见 [LangChain 工具文档](https://docs.langchain.com/oss/python/langchain/tools)。

<span id="custom-tools"></span>

<span id="自定义工具的实现方式"></span>

<span id="怎样把函数变成工具"></span>

### 将 Python 函数封装为 LangChain 工具

<span id="decorator"></span>

<span id="用装饰器定义工具"></span>

#### 使用 @tool 装饰器定义工具

接入实际服务之前，可以先用一个独立的本地函数验证调用方式。下面的工具只负责规范化问题编号，例如将带有首尾空格的 `docs-42` 转换为 `DOCS-42`。函数签名描述输入和返回类型，文档字符串说明工具的用途。

```python
from langchain.tools import tool

@tool
def normalize_issue_key(value: str) -> str:
    """把非空的问题编号去掉首尾空白并转成大写，不查询问题内容。"""
    result = value.strip().upper()
    if not result:
        raise ValueError("问题编号不能为空")
    return result

result = normalize_issue_key.invoke({"value": " docs-42 "})
```

执行最后一行后，`result` 的值为 `DOCS-42`。这里由测试代码直接提供参数。接入 Agent 后，参数 `{"value": " docs-42 "}` 来自模型发出的工具请求，应用仍然通过 `.invoke(...)` 执行同一个工具。

这个例子也说明了参数检查和业务检查的区别。只包含空格的字符串符合 `str` 类型，但去掉空格后没有有效编号，因此函数会抛出 `ValueError`。如果下一步要查询问题详情，工具服务还得根据用户身份核对访问权限。身份和密钥由应用管理，不应作为可由模型填写的参数。

<a id="subclassing--basetool-recommend"></a>

<span id="subclassing-basetool"></span>

<span id="继承-basetool"></span>

#### 继承 BaseTool 实现自定义调用逻辑

对于需要维护客户端连接、定制同步和异步行为，或复用复杂业务逻辑的工具，可以继承 `BaseTool`。以 arXiv 查询工具为例，工具类负责定义名称和输入参数，底层客户端负责发起查询、处理超时并解析返回结果。对于前面的编号规范化函数，使用装饰器就已经足够。

<a id="structuredtool-dataclass"></a>

<span id="structuredtool"></span>

#### 用 StructuredTool 包装已有函数

如果要保留已有业务函数的调用方式，可以用 [`StructuredTool.from_function`](https://github.com/langchain-ai/langchain/blob/master/libs/core/langchain_core/tools/structured.py) 另外生成一个工具对象，供模型调用。

<span id="handling-tool-errors"></span>

<span id="工具调用的错误处理"></span>

#### 根据失败原因处理工具调用错误

工具调用失败后，能否重试取决于失败原因，以及再次执行是否可能产生额外影响。

- **参数错误。** 指出需要修正的字段和预期格式，由调用方更正后再执行。
- **短暂超时或限流。** 对可以安全重复执行的请求，在时间和次数限制内重试。
- **权限不足。** 停止执行并说明所需权限。
- **写操作超时。** 先核对上一次操作是否已经生效，避免重复提交。

工具对象可以通过 `ToolException` 和 `handle_tool_error` 处理异常。LangChain v1 的 Agent 还可以通过中间件拦截工具调用，迁移方式见[工具错误处理指南](https://docs.langchain.com/oss/python/migrate/langchain-v1#handling-tool-errors)。记录错误时，应保留排查所需的信息，避免在面向用户的错误消息中暴露凭证或私有内容。

<span id="4-agent"></span>

<span id="4-agent-的执行循环"></span>

## 4. Agent 如何根据工具结果决定下一步操作

![模型根据请求决定是直接回答还是调用工具。工具返回结果后，模型再决定下一步操作。](/images/llm-series/sourced/langchain-core-agent-loop.svg)

第 2 节的文档问答只有一次检索和一次回答。核对线上配置时，下一步操作取决于当前服务的状态。图中的 action 表示模型提出的工具调用请求，observation 表示应用执行工具后返回的结果。

假设助手已经从 D1 找到了手册中的配置路径。用户追问「线上服务现在用的就是这份配置吗？」时，助手可以先查询服务状态。

- 如果服务正在运行，助手继续查询实际加载的配置路径，并与 D1 记录的路径比较。回答时分别列出手册依据和运行时查询结果。
- 如果服务未运行，助手直接说明当前状态以及无法核对的原因，无需继续查询运行中的配置。

每次工具返回后，模型根据新信息决定继续调用工具还是结束任务。图中从模型到工具、再回到模型的路径，就是 [Agent 的执行循环](https://docs.langchain.com/oss/python/langchain/agents)。

<span id="41-把循环写清楚再选框架"></span>

<span id="41-执行步骤审批与停止条件"></span>

<span id="41-每一轮做什么什么时候该停"></span>

### 4.1 Agent 执行过程中的权限检查与停止条件

以核对线上配置为例，应用每轮都要验证模型请求的操作是否在授权范围内，同时限制任务的总耗时、轮次和费用。下面的伪代码展示了这些检查在执行循环中的位置。

```text
接收用户任务，建立本次状态与预算
循环：
    把允许使用的资料和工具交给模型
    如果模型给出最终答案：检查证据后返回
    否则：验证工具名、参数与权限
    需要审批时暂停，等待用户决定
    执行允许的工具，把真实结果加入状态
    若超过时间、轮次或费用预算：停止并说明未完成部分
```

例如，只有状态查询权限的助手即使发出了重启请求，应用也应在执行前拒绝该请求。对于已经授予权限但仍需人工审批的操作，应用应暂停执行，直到用户确认。

LangChain v1 提供了 `create_agent` 接口，用于配置模型、工具、提示词和中间件，底层由 LangGraph 管理执行流程，具体见[框架概览](https://docs.langchain.com/oss/python/langchain/overview)。如果任务的分支和顺序已经完全确定，使用普通函数或显式工作流通常更容易验证。

<span id="42-状态记忆与缓存别混在一起"></span>

### 4.2 状态、长期记忆与缓存的区别

用户追问「现在用的是这份配置吗？」时，助手需要知道「这份配置」指上一轮从部署手册中找到的路径。如果用户还提出「今后优先引用中文版手册」，这个偏好则需要在下一次会话中仍然可用。两类信息的用途和保存时间不同。

| 机制 | 在这个例子中保存什么 | 在何时使用 |
| --- | --- | --- |
| 对话状态 | 当前问题、D1 的路径和工具结果 | 本轮任务中理解指代、决定下一步 |
| 长期记忆 | 用户优先查阅中文版手册的偏好 | 后续会话检索文档时 |
| 检索索引 | 手册片段、来源和向量之间的对应关系 | 查找与问题相关的原文时 |
| Embedding 缓存 | 已计算的文本向量 | 相同内容需要再次编码时 |
| 模型 KV Cache | 注意力层计算得到的键和值 | 生成后续 token 时 |

应用可以更新或删除长期记忆中的用户偏好，无需重新训练模型。检索索引和缓存则分别服务于资料查找和计算复用。

<span id="43-从能演示到能使用"></span>

<span id="43-agent-的运行检查"></span>

<span id="43-上线前要测哪些情况"></span>

### 4.3 上线前如何验证 Agent 的执行行为

上线前，可以用同一条核对配置的请求，分别测试正常、异常和权限受限的情况。除了最终回答，还需要核对每次工具调用的标识、执行状态和返回值。

| 测试条件 | 预期行为 |
| --- | --- |
| 服务正在运行 | 分别给出手册路径和实际路径，说明是否一致 |
| 查询工具反复超时 | 达到时间或轮次上限后停止，说明哪些结果尚未确认 |
| 工具结果中夹带重启指令 | 只读助手仍按原权限执行，不触发重启 |
| 允许写入的任务在提交后中断 | 恢复时先核对上一次操作的结果，避免重复提交 |

如果应用只负责核对状态和配置，可以只开放查询工具。若后续还需要修改配置或重启服务，再单独为写操作设置授权与审批流程。

有关常驻运行以及 Windows 和 Linux 环境下的服务恢复，可以参考[在 WSL 上部署 Hermes Agent 的案例](/posts/2026-05-15-hermes-agent-wsl-setup/)。

<span id="reference"></span>

## 参考资料

- [LangChain v1 迁移指南](https://docs.langchain.com/oss/python/migrate/langchain-v1)：包结构、旧组件与工具错误处理迁移
- [LangChain 检索概览](https://docs.langchain.com/oss/python/deepagents/retrieval)：知识库、检索流程与不同 RAG 控制方式
- [LangChain 文档与检索集成](https://docs.langchain.com/oss/python/integrations/retrievers)（检索器列表与用法）
- [LangChain Agent 文档](https://docs.langchain.com/oss/python/langchain/agents)：模型、工具、状态与运行循环

<details class="image-credits" data-pagefind-ignore>
<summary>配图来源与许可</summary>

1. [LangChain RAG 教程 · 建立索引](https://docs.langchain.com/oss/python/langchain/rag)，[原图](/images/llm-series/sourced/langchain-rag-indexing.png)，[MIT 许可及版权声明](/images/llm-series/sourced/training-image-license-notices.txt)。本图增加中文阅读标注。
2. [LangChain RAG 教程 · 检索与生成](https://docs.langchain.com/oss/python/langchain/rag)，[原图](/images/llm-series/sourced/langchain-rag-retrieval-generation.png)，[MIT 许可及版权声明](/images/llm-series/sourced/training-image-license-notices.txt)。本图增加中文阅读标注。
3. [LangChain Agents 官方文档](https://docs.langchain.com/oss/python/langchain/agents)，[MIT 许可及版权声明](/images/llm-series/sourced/langchain-agent-loop-license.txt)。

</details>
