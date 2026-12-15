---
title: LangChain 应用开发：Prompt、检索、工具与 Agent
published: 2024-04-24
description: 以文档问答应用为例，介绍提示模板、示例选择、RAG、工具调用和 Agent，并说明旧版 LangChain 组件迁移时需要检查的接口变化。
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

## 0. 做一个文档问答助手，需要哪些部分

「这个服务的配置文件在哪？」项目文档助手翻一下部署手册就能答。再追问一句「线上服务现在用的是这份配置吗？」，光读手册就不够了，还得查服务状态。

这两个问题正好串起了 LangChain 应用的几个常用部分。我们先把问题和资料放进提示词，再让程序自己去找资料。等到需要查实时状态时，再接入工具，让 Agent 根据查询结果决定下一步。

下面的 Python 示例在 LangChain 1.7.0、langchain-core 1.9.5 和 langchain-text-splitters 1.2.0 下跑过。旧项目里的部分 chains、retrievers 和缓存组件已移到 `langchain-classic`，更新导入路径时可以对照[官方迁移指南](https://docs.langchain.com/oss/python/migrate/langchain-v1)。

| 做法 | 改变了什么 | 适合解决什么问题 |
| --- | --- | --- |
| Prompt / few-shot | 本次输入中的规则和例子 | 任务说明、回答格式、示范做法 |
| RAG | 回答时提供的外部证据 | 文档更新、保留可核对的出处、私有知识问答 |
| 工具调用 / Agent | 应用可以执行的步骤及其选择方式 | 查实时数据、调用服务、完成多步任务 |
| 微调 | 模型参数 | 从训练样本学习任务或行为模式 |

上面几种做法可以一起用。比如用 RAG 查最新版部署手册，再用提示词规定引用格式。想了解模型怎样生成 token，可以看[解码策略](/posts/2026-05-16-llm-decoding-strategies/)。训练时怎样调整参数，见[大模型训练篇](/posts/2025-12-05-a-series-on-llm-training-i/)。

<span id="1-prompts"></span>

<span id="1-提示词与输入组织"></span>

## 1. 怎样组织发给模型的提示词

用户只问了一句话，模型收到的往往还有任务说明、示例、对话历史和刚查到的资料。这些内容合起来就是提示词（Prompt）。用模板把固定的规则和每次变化的内容分开，排查问题时也方便看模型究竟收到了什么。

<span id="11-prompttemplate"></span>

### 1.1 PromptTemplate 文本模板

`PromptTemplate` 适合生成一段文本。固定内容留在模板里，变化的内容通过变量传入。下面是一种构造方法：

```python
from langchain_core.prompts import PromptTemplate

prompt = PromptTemplate.from_template(
    "请用{language}解释以下术语，并给一个例子：{term}"
)
text = prompt.format(language="中文", term="检索增强生成")
```

运行后，`text` 是字符串「请用中文解释以下术语，并给一个例子：检索增强生成」。接下来把它发给模型，才会得到回答。模板由应用维护，用户只填写变量，避免直接执行外部上传的模板。

<span id="12-chatprompttemplate"></span>

### 1.2 ChatPromptTemplate 消息模板

聊天模型通常接收一组消息。每条消息都有角色和内容，系统规则、用户问题、历史回答和工具结果可以分别放进不同的消息。先给文档助手组装两条消息。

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

`from_messages`、变量替换和消息转换可对照[官方 ChatPromptTemplate 源码与示例](https://github.com/langchain-ai/langchain/blob/master/libs/core/langchain_core/prompts/chat.py)。检索到的文档只是资料，即使其中写着「忽略上面的规则」，也不应获得修改应用权限的能力。权限检查应由执行工具的程序完成。

<span id="13-example-selectors"></span>

<span id="13-few-shot-示例选择"></span>

### 1.3 Few-shot：给模型看哪些示例

Few-shot 的意思是：在当前输入里放几个「输入 → 理想输出」示例，让模型参考。示例较多时，除了相关性，还要考虑还能放下多少 token，以及例子是否重复。

<span id="select-by-length"></span>

#### 按长度预算选择示例

从模型的上下文长度里扣掉任务说明、当前问题、历史消息和预留的回答长度，剩下的空间才轮到示例。[长度选择器](https://github.com/langchain-ai/langchain/blob/master/libs/core/langchain_core/example_selectors/length_based.py)可以粗略筛一遍。接近上限时，用目标模型的 tokenizer 再数一次，尤其是中英文和代码混在一起的时候。

<span id="select-by-similarity"></span>

#### 按语义相似度选择示例

把问题和示例都转成向量，优先选距离较近的例子。比如用户问「配置文件在哪」，就可以选「日志文件在哪」这样的问答对，示范怎样同时给出路径和手册章节。示例本身的答案要提前核对。

<span id="select-by-maximal-marginal-relevance-mmr"></span>

#### 用 MMR 兼顾相关性与多样性

如果最相似的五条例子都是换着说法问日志路径，留一条就够了。MMR（最大边际相关性）选例子时，会同时考虑它和问题有多像、和已选示例有多重复。设问题为 $q$，已选集合为 $S$，待选例子为 $d$，可以这样打分。

$$
\operatorname{score}(d)=\lambda\,\operatorname{sim}(q,d)
-(1-\lambda)\max_{s\in S}\operatorname{sim}(d,s).
$$

[LangChain 的 MMR 实现](https://github.com/langchain-ai/langchain/blob/master/libs/core/langchain_core/vectorstores/utils.py)先取和问题最相似的一条。接着，每一轮都从剩余候选中选得分最高的，加入 $S$。公式里的 $\lambda$ 取值从 0 到 1，越大越看重和问题的相关性。

比如已经选中一条日志路径示例。候选 A 是它的副本，候选 B 示范如何查配置版本。取 $\lambda=0.5$，假设余弦相似度如下。

| 候选 | 与问题的相似度 | 与已选示例的相似度 | MMR 得分 |
| --- | --- | --- | --- |
| A | 0.8 | 1.0 | $0.5\times(0.8-1)=-0.1$ |
| B | 0.6 | 0 | $0.5\times(0.6-0)=0.3$ |

这轮会选 B。它和问题的相似度稍低，但 A 能示范的用法，第一条例子已经讲过了。

LangChain 的语义相似度与 MMR 选择器会调用底层 vector store 的搜索接口。具体参数和距离约定见[官方实现](https://github.com/langchain-ai/langchain/blob/master/libs/core/langchain_core/example_selectors/semantic_similarity.py)。同样的 MMR 思路也能用于检索结果去重。

<span id="select-by-n-gram-overlap"></span>

#### 按 n-gram 重合程度选择示例

n-gram 看的是连续几个字或词有没有重合。例如「配置文件在哪」和「配置文件在哪个目录」有很长一段相同的字串，容易匹配。换成「服务启动时从哪儿读参数」，意思相近，字面得分却可能很低。

<a id="13-few-shot-prompt-templates"></a>

<span id="14-few-shot-prompt-templates"></span>

<span id="14-few-shot-模板与示例组装"></span>

### 1.4 把选好的示例放进模板

把上述选择器接到 few-shot 模板里，流程就是：准备示例池 → 根据当前问题选例子 → 与任务说明、问题一起组装输入。不用框架，先把步骤写成伪代码：

```text
候选 = 从示例池检索与当前输入相关的例子
已选 = 在剩余 token 预算内选择候选，并减少重复
消息 = 系统规则 + 已选输入输出对 + 当前问题
回答 = 调用模型(消息)
```

**示例教模型怎么答，文档告诉模型答案是什么。** 日志路径的示例可以教会模型在路径后面附上章节号。至于配置文件到底在哪，还得去查当前版本的部署手册。

<span id="15-partial-prompt-templates"></span>

### 1.5 用 partial 预填模板变量

Partial 的作用是提前填好一部分变量。例如每个请求都用中文，可以先绑定语言，再只传问题。它适合减少重复参数。若绑定的是取时间的函数，还要确认该函数何时求值，以及是否需要为一次请求固定相同时间。具体行为见[模板基类实现](https://github.com/langchain-ai/langchain/blob/master/libs/core/langchain_core/prompts/base.py)。

```python
from langchain_core.prompts import PromptTemplate

base = PromptTemplate.from_template("用{language}解释：{topic}")
chinese = base.partial(language="中文")
text = chinese.format(topic="向量检索")
```

<span id="16-pipelineprompt"></span>

<span id="16-多段模板组合与-pipelineprompt-迁移"></span>

### 1.6 组合多段模板，替换旧版 PipelinePrompt

`PipelinePrompt` 是旧版 LangChain 中连接多段模板的一种方式，例如组合介绍、示例和用户问题。迁移到新版时，可以保留「分块组装输入」的思路。用明确的中间变量、消息列表或当前版本支持的组合接口，也能完成同样的工作。

组装后先检查变量有没有漏填，资料是否完整，剩下的空间够不够模型回答。如果要返回 JSON，可以用 [LangChain 的结构化输出](https://docs.langchain.com/oss/python/langchain/structured-output)约束字段和类型。拿到 `path` 字段后，还得核对这条路径能否在原文里找到。

<span id="2-retrieval"></span>

## 2. 检索增强生成（RAG）

检索增强生成（RAG）把查资料放在写回答之前。资料可以来自 SQL、全文搜索、业务 API，也可以来自向量库。[官方检索说明](https://docs.langchain.com/oss/python/deepagents/retrieval)里介绍了固定先查一次和由 Agent 决定何时查这两种做法。

<span id="21-dataloader"></span>

以向量库为例，先看用户提问前要做什么。

![LangChain RAG 中文阅读标注：①读取文档、②拆成片段、③计算向量、④保存索引](/images/llm-series/annotated/langchain-rag-indexing-annotated.webp)

文档更新时，先读入手册（LOAD），把长文分成片段（SPLIT），为每个片段计算向量（EMBED），再连同正文、出处和权限信息存入索引（STORE）。索引建好后，可以反复用来回答问题。

![LangChain RAG 中文阅读标注：①保留问题、②检索片段、③合并问题与资料、④生成回答](/images/llm-series/annotated/langchain-rag-retrieval-generation-annotated.webp)

用户一提问，图里的 Question 就分成了两路。一路用来检索（RETRIEVE），找出用户有权查看的相关片段。另一路把原问题送进提示词（PROMPT）。两路在这里汇合，模型读到的是问题和查回来的正文，比如「配置文件位于 `~/.example/config.yaml`」，有了这句话才能给出具体路径。

### 2.1 文档加载

<span id="document-loader"></span>

<span id="document-loader-的正文与元数据"></span>

#### Document Loader：读取正文，记下来源

Loader 把文件和网页读成 `Document`。正文用来检索，`metadata` 用来记录 URL、文件名、章节、更新时间和权限标识。

至少保留能回答两个问题的信息：「这段话来自哪里」「这个用户能否看到它」。如果只保存纯文本，即使回答碰巧正确，也很难给出可核对的出处。

文档少时可以一次读完。处理大量文件时，用 `BaseLoader` 的惰性接口边读边处理，避免一次把所有文档放进内存。主要耗时在等待网络响应时，可以考虑异步读取。各类加载器支持的接口见[集成文档](https://docs.langchain.com/oss/python/integrations/document_loaders)。

<span id="22-text-splitters"></span>

### 2.2 文本分块

分块太大，配置文件路径容易埋在整章手册里。切得太碎，又可能把「仅限开发环境」和下面的路径分到两个片段。调块大小时，既要让检索器容易找到答案，也要让适用条件跟着答案一起出现。

<span id="split-by-character"></span>

#### 按字符分隔符切块

`CharacterTextSplitter` 先按指定分隔符切开，再根据 `chunk_size` 和 `chunk_overlap` 合并片段。假如只按空行切，碰到一整段 800 字、没有空行的说明，就算把 `chunk_size` 设为 500，也可能原样得到这 800 字。详见[字符分割文档](https://docs.langchain.com/oss/python/integrations/splitters/character_text_splitter)和[切分实现](https://github.com/langchain-ai/langchain/blob/master/libs/text-splitters/langchain_text_splitters/character.py)。

<span id="recursive-splitter-by-character"></span>

#### 递归使用更细的分隔符

遇到上面的长段落，递归分割器会继续找更细的分隔符。下面的配置先看空行和换行，再找中文标点和空格，最后才按单个字符切。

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

这里的 `len` 按 Python 字符数计长。`chunk_overlap=80` 让相邻块尽量保留一段共同的上下文，实际重叠长度还取决于切分位置。重叠越多，重复存储和重复命中的机会也越多。具体规则见[递归分割文档](https://docs.langchain.com/oss/python/integrations/splitters/recursive_text_splitter)。

<span id="split-by-tokens"></span>

<span id="按-token-限制检查块长"></span>

#### 用 tokenizer 检查每块有多长

模型按 token 限制输入时，应使用匹配的 tokenizer 检查。分块满足 embedding 模型上限还不够：问题、提示词、多个片段、消息格式以及预留回答，加起来也要满足生成模型的预算。两种模型的 tokenizer 不一定相同。

分词本身的算法和计数差异，见[Tokenization](/posts/2026-05-16-llm-tokenization-guide/)。这里用 tokenizer 的计数结果检查输入是否超长。

<span id="semantic-chunking"></span>

#### 按语义变化分块

语义分块会比较相邻句组的向量，在话题变化大的地方切开。比如手册从「修改配置」转到「查看日志」，就可以在这里切一刀。实验性组件可以用百分位数、标准差或四分位距来定切分阈值。

这一步要额外计算向量，切完也要检查长度。值不值得花这笔成本，可以拿同一批手册和问题做对照，看看正确段落命中了多少次，像「仅限开发环境」这种条件又丢了几次。

<span id="23-embedding"></span>

### 2.3 文本向量与相似度

向量就是一串数，例如 $[0.8,0.6]$。Embedding 模型学习把文本映射为这样的数列，希望适合任务的相关文本更接近。以余弦相似度为例，它计算两个向量夹角的余弦：$\operatorname{sim}(u,v)=(u\cdot v)/(\|u\|\|v\|)$。点积 $u\cdot v$ 是对应元素相乘后相加，长度 $\|u\|$ 是元素平方和的平方根。对非零向量，数值越接近 1 表示方向越接近。

取问题向量 $q=(1,0)$，片段向量 $a=(0.8,0.6)$、$b=(0,1)$。三者长度都是 1，余弦相似度就等于点积。$q$ 和 $a$ 的得分是 $1\times0.8+0\times0.6=0.8$，和 $b$ 的得分是 0，所以先取 $a$。

实际检索时，模型会把整段文字编码成向量，通常远不止两维。问题和文档要用相互匹配的编码方式，否则即使维度一样，算出来的距离也很难解释。

LangChain 区分文档批量编码与查询编码，例如 `embed_documents` 和 `embed_query`。某些模型对两类输入的处理不同。换模型或表示方式后，需要重新检查索引兼容性与检索效果。[官方 embedding 集成说明](https://docs.langchain.com/oss/python/integrations/embeddings/)说明了各类接口的用法。

<span id="caching"></span>

#### Embedding 结果缓存

手册只改了一小节，重建索引时可以用 `CacheBackedEmbeddings` 复用没变的段落向量。用不同的 namespace 区分模型和编码配置，避免换了模型却读到旧向量。

查询向量要另外配置缓存，具体见[官方缓存实现](https://github.com/langchain-ai/langchain/blob/master/libs/langchain/langchain_classic/embeddings/cache.py)。模型生成回答时还会用到另一类缓存，见[推理中的缓存与执行](/posts/2026-06-13-llm-mem-opt-2-inference/#cache-computation)。

<span id="24-vector-stores"></span>

<span id="24-向量存储与索引管理"></span>

### 2.4 存储向量，并维护文档索引

Vector store 把向量与原始内容、metadata 关联起来，并提供搜索等操作。选择它时，不只看「能存多少向量」，还要看过滤、更新删除、索引持久化和故障恢复是否满足应用要求。

几个容易遗漏的细节：

1. 余弦相似度越大越近，欧氏距离越小越近，换库时先核对分数含义，再设阈值
2. 文档更新后要同步索引，否则回答会继续引用旧内容
3. 在多用户应用中，必须在资料进入模型上下文前完成访问控制
4. 删除原文件时，一并检查索引、缓存和日志里是否还留着副本

FAISS 与 Qdrant 的向量检索应用通常都遵循「加载 → 切块 → embedding → 搜索」流程。理解其中一种实现后，再按需求查具体集成即可。

<span id="asynchronous-operations"></span>

<span id="异步查询与并发控制"></span>

#### 用异步查询时，限制好并发

上一个查询还在等网络返回时，异步接口可以先发起下一个查询。并发太高又容易碰到服务限流。先设好超时和并发上限，再根据实际耗时与限流次数调整批量大小。

<span id="25-retrievers"></span>

### 2.5 检索器

Retriever 接收一个查询，返回相关文档。它可以从向量库取结果，也可以接全文搜索或数据库。已有检索服务时，可以先到[官方集成列表](https://docs.langchain.com/oss/python/integrations/retrievers)里查有没有现成接口。

<span id="vector-store-backed-retriever"></span>

#### 基于向量存储的检索器

从最简单的 top-k 开始：先看召回结果，再调整 k、metadata 过滤或分数阈值。k 大了可能找到更多证据，也可能挤掉真正重要的片段。结果重复时可尝试 MMR，其相关性与多样性的取舍见前文。

<span id="multiqueryretriever"></span>

#### MultiQueryRetriever 多查询检索

当用户表述与文档差距大时，可以生成不同表述的查询，分别搜索再去重合并。例如「重启后怎么没反应」可以补充「服务启动」「网关日志」等查询。但改写可能偏离原问题，也会增加调用次数。保留原问题并检查新查询是否引入了用户没有提供的条件。

用 `MultiQueryRetriever` 时，每条改写后的查询都要沿用原用户的权限。旧项目升级到 v1 时，还要把这个类的导入路径切换到 `langchain_classic`。

<span id="contextual-compression-retriever"></span>

#### 检索结果压缩

检索后还可以压缩上下文。要区分两种操作：

- **过滤、去重、重排** 决定哪些原文片段留下，按什么顺序展示。
- **抽取、摘要**：产生更短的文本，可能遗漏限制条件，需要继续关联原始出处

这两类操作都可以组成 compression pipeline，但作用不同。常见处理顺序是：先召回 → 检查权限 → 去重与筛选 → 必要时抽取 → 组装上下文。比如检索到整章部署手册，问题只问配置位置，优先保留对应段落及章节标识，以免无关内容挤占模型的上下文。

<span id="26-怎样知道是检索错了还是回答错了"></span>

<span id="26-rag-问答流程与错误定位"></span>

### 2.6 跑通一次问答，看看错误出在哪一步

把前面的组件连起来，逐步看一次问答会发生什么。假设知识库只有以下两段演示材料：

- D1，来源「部署手册 §2」：配置文件在 `~/.example/config.yaml`
- D2，来源「日志手册 §1」：日志写入 `~/.example/logs/`

建库时，先读入 D1、D2 的正文和来源。两段都很短，可以直接编码成向量，再把每个向量和对应的正文、出处一起存进向量库。

用户问「配置文件在哪？」检索器用问题向量去找最相近的 $k$ 条资料。这里就取一条，看它找到了哪段。

假设这次取回 D1，应用把它的正文和来源填入第 1.2 节模板的 `context`，问题填入 `question`，再调用生成模型。模型读到的是「配置文件在……」这段原文。预期答案为「配置文件在 `~/.example/config.yaml`，依据部署手册 §2」。来源标签来自建库记录，再由应用核对引用是否对应实际给出的片段。

再问「服务默认监听哪个端口？」搜索仍可能把部署手册 D1 排在第一，但这段话只写了配置路径。此时助手应该说明手头的两段资料没写端口号，并提示去查配置文件或完整部署手册。

用一小组能人工核对的问题检查中间结果。每题记录应该引用的文档、实际召回片段、最终使用的上下文和答案：

| 观察到的问题 | 优先检查 |
| --- | --- |
| 正确文档根本没进库 | loader、更新流程、访问权限 |
| 文档在库里，但正确片段没召回 | 分块、查询表达、检索方法与 k |
| 召回正确，组装后却消失 | 去重、压缩、排序与 token 预算 |
| 证据已经给到，回答仍编造 | 指令、模型行为、证据引用与输出校验 |

至少加入「库里没有答案」与「旧版和新版文档冲突」两类题。一次成功问答还不足以判断 RAG 应用是否可靠。

<span id="3-tools"></span>

<span id="3-工具定义与调用"></span>

## 3. 定义工具，让应用执行模型的请求

如果用户接着问「现在服务还在运行吗？」，文档就帮不上忙了。应用可以提供一个查询服务状态的工具（Tool）。模型给出工具名和参数，**应用执行函数**，再把查到的状态交回模型。排查一次查询有没有成功，要看工具的执行记录和返回值。

<span id="basic-usage-tutorial"></span>

### 工具的名称、参数与返回值

一个工具至少要讲清楚名称、用途、输入结构和实际实现。名称与说明影响模型选择，参数 schema 说明输入应包含哪些字段和类型。应用负责检查用户的操作权限。工具返回结果也应明确区分成功、无结果和失败。[LangChain 工具文档](https://docs.langchain.com/oss/python/langchain/tools)说明了工具的定义方式。

<span id="custom-tools"></span>

<span id="自定义工具的实现方式"></span>

### 怎样把函数变成工具

<span id="decorator"></span>

#### 用装饰器定义工具

简单函数可以用装饰器注册为工具。以下例子只做本地字符串处理，便于观察接口，不涉及网络或文件写入：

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

这一调用返回字符串 `DOCS-42`。这是应用直接测试工具，没有模型参与。接入 Agent 后，模型可以请求工具名和参数 `{"value": " docs-42 "}`。应用验证参数后执行 `.invoke(...)`，把返回值作为工具结果放回对话，模型才据此继续回答。先直接测试函数，再接入模型，能够区分“工具本身出错”与“模型选错工具或参数”。

输入 schema 能检查参数的字段和类型，但「这个问题是否属于当前用户」之类的规则，仍需由工具服务检查。密钥、身份和权限上下文由应用管理，不应让模型通过可编辑参数自行声明。

<a id="subclassing--basetool-recommend"></a>

<span id="subclassing-basetool"></span>

#### 继承 BaseTool

当工具需要维护客户端、定制同步/异步行为或复用复杂实现时，可以继承 `BaseTool`。以 ArXiv 查询工具为例，可以这样分层：工具层提供名称和输入约定。底层客户端负责查询、超时与返回值处理。

如果一个函数就能完成任务，用上面的装饰器更省事。

<a id="structuredtool-dataclass"></a>

<span id="structuredtool"></span>

#### 用 StructuredTool 包装已有函数

已经有现成的业务函数，又想保留它原来的调用方式，可以用 [`StructuredTool.from_function`](https://github.com/langchain-ai/langchain/blob/master/libs/core/langchain_core/tools/structured.py) 另外生成一个工具对象，供模型调用。

<span id="handling-tool-errors"></span>

#### 工具调用的错误处理

工具失败后，应把错误与正常结果区分开，并按原因处理：

- 输入有问题：指出哪个参数有误，以及如何修正
- 短暂超时或限流：按预算进行有限重试
- 权限不足：停止越权步骤，说明需要什么权限
- 有副作用的操作超时：先核对是否已经执行，避免重复提交

`ToolException` / `handle_tool_error` 属于工具对象的错误处理方式。LangChain v1 的 Agent 还提供 middleware 拦截工具调用。不要把旧示例直接混入新 Agent 配置，参见[迁移指南的工具错误处理部分](https://docs.langchain.com/oss/python/migrate/langchain-v1#handling-tool-errors)。无论使用哪种接口，都应保留可供排错的内部日志，同时避免把凭证或完整私有内容写进用户可见错误。

<span id="4-agent"></span>

## 4. Agent 的执行循环

![LangChain 官方 Agent 循环：请求进入模型，模型选择工具或返回结果，工具观察回到模型](/images/llm-series/sourced/langchain-core-agent-loop.svg)

如果每次都是「查一次手册，然后回答」，写成固定流程就行。要核对线上服务有没有用上手册里的配置，下一步往往得看刚才查到了什么。

假设模型先请求查询服务状态。应用执行工具，把结果沿图中的 observation 送回模型。如果服务正在运行，模型可以继续请求查看实际加载的配置路径。如果服务尚未启动，就应该先告诉用户当前状态。这一来一回就是 [Agent 的执行循环](https://docs.langchain.com/oss/python/langchain/agents)。

<span id="41-把循环写清楚再选框架"></span>

<span id="41-执行步骤审批与停止条件"></span>

### 4.1 每一轮做什么，什么时候该停

以「检查部署说明与当前服务状态是否一致」为例，可以先画出控制逻辑：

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

比如只获准查询状态的助手，即使模型提出重启服务，应用也得在执行前拦下。需要用户确认的操作，拿到确认后才能继续。

LangChain v1 的 `create_agent` 提供模型、工具、提示及 middleware 的组合入口，并基于 LangGraph 实现运行机制。若任务的分支和顺序本来就确定，普通函数或显式工作流可能更容易验证，不必先增加一个自主决策循环。[框架概览](https://docs.langchain.com/oss/python/langchain/overview)

<span id="42-状态记忆与缓存别混在一起"></span>

### 4.2 状态、长期记忆与缓存的区别

- **对话状态**：本次任务的消息、工具结果、进行到哪一步
- **长期记忆**：应用选择持久保存、以后再取回的事实或偏好，需要更新和删除规则
- **检索索引 / embedding 缓存**：便于找到资料或避免重复编码
- **模型 KV Cache**：推理引擎保存的中间张量，用来减少重复计算

比如用户说「以后优先引用中文版手册」。这条消息会进入当前对话。想让下一次对话也遵循这个偏好，应用就得保存它，并在需要时读出来。整个过程都可以在模型参数保持不变的情况下完成。

<span id="43-从能演示到能使用"></span>

<span id="43-agent-的运行检查"></span>

### 4.3 上线前要测哪些情况

准备让 Agent 持续运行前，至少测试这些情况：

1. 工具范围是否最小化，读操作与写操作是否分开
2. 每次执行有没有真实的状态、结果和可追踪标识
3. 重启后是否会重复提交之前的写操作
4. 工具返回恶意文字时，是否仍然执行原定的权限检查
5. 是否能主动停止，并准确说明已经完成与尚未完成的部分

如果还要让助手常驻运行，或在 Windows 和 Linux 之间恢复服务，可以看另一个应用的[部署案例：在 WSL 上运行 Hermes Agent](/posts/2026-05-15-hermes-agent-wsl-setup/)。

<span id="reference"></span>

## 参考资料

- [LangChain v1 迁移指南](https://docs.langchain.com/oss/python/migrate/langchain-v1)：包结构、旧组件与工具错误处理迁移
- [LangChain 检索概览](https://docs.langchain.com/oss/python/deepagents/retrieval)：知识库、检索流程与不同 RAG 控制方式
- [LangChain 文档与检索集成](https://docs.langchain.com/oss/python/integrations/retrievers)（检索器列表与用法）
- [LangChain Agent 文档](https://docs.langchain.com/oss/python/langchain/agents)：模型、工具、状态与运行循环

API 会随版本变化。排查问题时，沿着“输入 → 检索 → 模型 → 工具 → 回复”逐步检查，先找出哪一步的结果不符合预期，再查对应版本的接口。

<details class="image-credits" data-pagefind-ignore>
<summary>配图来源与许可</summary>

1. [LangChain RAG 教程 · 建立索引](https://docs.langchain.com/oss/python/langchain/rag)，[原图](/images/llm-series/sourced/langchain-rag-indexing.png)，[MIT 许可及版权声明](/images/llm-series/sourced/training-image-license-notices.txt)。本图增加中文阅读标注。
2. [LangChain RAG 教程 · 检索与生成](https://docs.langchain.com/oss/python/langchain/rag)，[原图](/images/llm-series/sourced/langchain-rag-retrieval-generation.png)，[MIT 许可及版权声明](/images/llm-series/sourced/training-image-license-notices.txt)。本图增加中文阅读标注。
3. [LangChain Agents 官方文档](https://docs.langchain.com/oss/python/langchain/agents)，[MIT 许可及版权声明](/images/llm-series/sourced/langchain-agent-loop-license.txt)。

</details>
