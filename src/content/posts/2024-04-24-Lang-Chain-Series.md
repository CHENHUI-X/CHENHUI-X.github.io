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

用户问「这个服务的配置文件在哪里？」时，文档助手只需在部署手册中找到相应的路径，并给出出处。如果用户继续追问「线上服务现在用的是这份配置吗？」，助手就需要查询服务的运行状态，核对实际加载的配置文件。

这两个问题的区别在于，前者需要检索已有资料，后者还需要根据实时查询结果决定下一步操作。我们从最简单的提示词模板开始，逐步为助手增加文档检索和工具调用能力，最后讨论哪些操作适合交给 Agent 决定。

使用 LangChain 开发这类应用时，可以根据任务需求组合以下几种方法。

| 做法 | 改变了什么 | 适合解决什么问题 |
| --- | --- | --- |
| Prompt / few-shot | 本次输入中的规则和例子 | 任务说明、回答格式、示范做法 |
| RAG | 回答时提供的外部证据 | 文档更新、保留可核对的出处、私有知识问答 |
| 工具调用 / Agent | 应用可以执行的步骤及其选择方式 | 查实时数据、调用服务、完成多步任务 |
| 微调 | 模型参数 | 从训练样本学习任务或行为模式 |

例如，部署手册经常更新，可以通过 RAG 检索最新内容，再用提示词约定回答和引用的格式。模型生成 token 的过程见[解码策略](/posts/2026-05-16-llm-decoding-strategies/)，训练如何改变模型参数则见[大模型训练篇](/posts/2025-12-05-a-series-on-llm-training-i/)。

下文的 Python 示例已在 LangChain 1.7.0、langchain-core 1.9.5 和 langchain-text-splitters 1.2.0 环境中验证。旧版的部分 chains、retrievers 和缓存组件已移至 `langchain-classic`，升级旧项目时可参考[官方迁移指南](https://docs.langchain.com/oss/python/migrate/langchain-v1)。

<span id="1-prompts"></span>

<span id="1-提示词与输入组织"></span>

<span id="1-怎样组织发给模型的提示词"></span>

## 1. 如何用提示词模板组织模型输入

对于文档问答助手，模型接收的提示词（Prompt）通常包括任务说明、用户问题、历史消息、示例和检索到的资料。其中，回答规则相对固定，问题和参考资料则随请求变化。将两者分开定义，既能复用模板，也便于在回答出错时检查模型实际收到的内容。

<span id="11-prompttemplate"></span>

<span id="11-prompttemplate-文本模板"></span>

### 1.1 使用 PromptTemplate 生成文本提示词

以解释技术术语为例。我们希望模型在解释概念后给出一个例子，至于使用哪种语言、解释哪个术语，则由调用方决定。可以用 `PromptTemplate` 将语言和术语定义为模板变量。

```python
from langchain_core.prompts import PromptTemplate

prompt = PromptTemplate.from_template(
    "请用{language}解释以下术语，并给一个例子：{term}"
)
text = prompt.format(language="中文", term="检索增强生成")
```

调用 `format` 后，`text` 的内容是「请用中文解释以下术语，并给一个例子：检索增强生成」。这一步完成了字符串替换，生成回答还需要将这段文本发送给模型。实际应用中，模板由程序维护，用户只提供变量值，避免直接执行外部上传的模板。

<span id="12-chatprompttemplate"></span>

<span id="12-chatprompttemplate-消息模板"></span>

### 1.2 使用 ChatPromptTemplate 区分系统规则与用户消息

聊天模型通常接收一组带有角色信息的消息。对于文档助手，可以将回答规则写入系统消息，将用户问题和检索到的资料放在另一条消息中。这样，更换问题和资料时就能沿用同一套规则。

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

`from_messages` 定义了消息模板。调用 `invoke` 时，应用将问题和手册原文分别填入 `question` 和 `context`，再通过 `to_messages()` 取得消息列表。具体过程见 [ChatPromptTemplate 源码与示例](https://github.com/langchain-ai/langchain/blob/master/libs/core/langchain_core/prompts/chat.py)。

这里要区分参考资料和应用指令。即使检索到的文档中包含「忽略上面的规则」这样的文字，工具的访问权限仍由执行程序根据用户身份检查。

<span id="13-example-selectors"></span>

<span id="13-few-shot-示例选择"></span>

<span id="13-few-shot给模型看哪些示例"></span>

### 1.3 如何为少样本提示（Few-shot）选择示例

如果仅靠文字很难描述期望的回答格式，可以在提示词中提供几组问题和理想回答，让模型参考，这就是少样本提示（Few-shot Prompting）。当上下文无法容纳全部示例时，就需要在长度、相关性和多样性之间做取舍。

<span id="select-by-length"></span>

<span id="按长度预算选择示例"></span>

#### 根据上下文长度限制示例数量

从模型的上下文长度上限中扣除任务说明、用户问题、历史消息、检索资料和预留的回答长度，剩余部分就是示例可用的空间。可以先用[长度选择器](https://github.com/langchain-ai/langchain/blob/master/libs/core/langchain_core/example_selectors/length_based.py)筛选候选示例，再用目标模型的 tokenizer 计算完整输入的 token 数。对于中英文和代码混排的内容，单纯按字符数估算容易出现偏差。

<span id="select-by-similarity"></span>

#### 按语义相似度选择示例

将用户问题和候选示例编码成向量后，可以优先选择语义相近的问答对。例如，用户询问配置文件的位置时，「日志文件在哪里」的示例也有参考价值，因为两者都需要在回答中同时给出文件路径和手册章节。示例入库前应先核对答案，避免模型模仿错误的引用方式。

<span id="select-by-maximal-marginal-relevance-mmr"></span>

#### 用 MMR 兼顾相关性与多样性

如果相似度最高的五条示例只是同一个日志路径问题的不同问法，重复提供这些示例就会浪费上下文空间。最大边际相关性（MMR）在计算候选示例与问题的相关性时，还会扣除它与已选示例的重复程度。设用户问题为 $q$，已选示例集合为 $S$，候选示例为 $d$，则评分公式为

$$
\operatorname{score}(d)=\lambda\,\operatorname{sim}(q,d)
-(1-\lambda)\max_{s\in S}\operatorname{sim}(d,s).
$$

公式中的第一项衡量候选示例与问题的相似度，第二项取它与所有已选示例之间的最大相似度作为惩罚依据。$\lambda$ 的取值范围为 0 到 1，取值越大，相关性在评分中的权重越高。

由于初始集合为空，[LangChain 的 MMR 实现](https://github.com/langchain-ai/langchain/blob/master/libs/core/langchain_core/vectorstores/utils.py)会先选择与问题最相似的示例。此后，每一轮都用上式为剩余候选评分，将得分最高的示例加入 $S$，再更新下一轮的重复惩罚。

假设已选中一条关于日志路径的示例。候选 A 是这条示例的副本，候选 B 则演示如何查询配置版本。取 $\lambda=0.5$，根据下表中的余弦相似度，可以分别计算两条候选示例的 MMR 得分。

| 候选 | 与问题的相似度 | 与已选示例的相似度 | MMR 得分 |
| --- | --- | --- | --- |
| A | 0.8 | 1.0 | $0.5\times(0.8-1)=-0.1$ |
| B | 0.6 | 0 | $0.5\times(0.6-0)=0.3$ |

虽然 A 与用户问题的相似度更高，但它和已选示例完全重复，扣除重复惩罚后的得分为 −0.1。B 的得分为 0.3，因此本轮选择 B。

LangChain 的语义相似度与 MMR 选择器会调用底层向量库 的搜索接口。具体参数和距离约定见[官方实现](https://github.com/langchain-ai/langchain/blob/master/libs/core/langchain_core/example_selectors/semantic_similarity.py)。同样的 MMR 思路也能用于检索结果去重。

<span id="select-by-n-gram-overlap"></span>

#### 按 n-gram 重合程度选择示例

n-gram 是文本中连续的 $n$ 个字或词。通过比较两段文本中重合的 n-gram，可以快速找出措辞相近的示例。例如「配置文件在哪」和「配置文件在哪个目录」共享一段连续的文字，匹配得分通常较高。如果用户改问「服务启动时从哪儿读参数」，虽然意图相近，字面重合程度却很低。

<a id="13-few-shot-prompt-templates"></a>

<span id="14-few-shot-prompt-templates"></span>

<span id="14-few-shot-模板与示例组装"></span>

<span id="14-把选好的示例放进模板"></span>

### 1.4 在 Few-shot 模板中动态插入示例

接入示例选择器后，应用会根据当前问题动态选择示例，再将示例中的问答对插入系统规则与用户问题之间。下面用伪代码说明各个步骤的顺序。

```text
候选 = 从示例池检索与当前输入相关的例子
已选 = 在剩余 token 预算内选择候选，并减少重复
消息 = 系统规则 + 已选输入输出对 + 当前问题
回答 = 调用模型(消息)
```

**检索示例和检索文档的目的不同。** 日志路径的问答示例可以演示如何在路径后附上章节号，但配置文件的实际位置仍应以当前版本的部署手册为准。这也是文档助手需要在示例之外单独检索资料的原因。

<span id="15-partial-prompt-templates"></span>

### 1.5 用 partial 预填模板变量

如果每次请求都要求使用中文，可以通过 `partial` 预先绑定 `language` 参数。这样，调用方只需提供要解释的主题，即可复用同一份中文模板。

```python
from langchain_core.prompts import PromptTemplate

base = PromptTemplate.from_template("用{language}解释：{topic}")
chinese = base.partial(language="中文")
text = chinese.format(topic="向量检索")
```
上例绑定的是固定字符串。如果绑定的是获取当前时间的函数，还要考虑函数的求值时机。例如，同一请求中的多条消息需要使用同一个时间戳时，可以在请求开始时计算一次，再将结果传给模板。具体行为见[模板基类实现](https://github.com/langchain-ai/langchain/blob/master/libs/core/langchain_core/prompts/base.py)。
<span id="16-pipelineprompt"></span>

<span id="16-多段模板组合与-pipelineprompt-迁移"></span>

<span id="16-组合多段模板替换旧版-pipelineprompt"></span>

### 1.6 如何迁移旧版 PipelinePrompt 组合模板

旧版 LangChain 可以用 `PipelinePrompt` 串联多段模板。迁移时，可以保留各段模板的分工，分别生成任务说明、示例和用户问题，再按模型要求组合成文本或消息列表。显式保留中间结果，也方便检查变量是否遗漏、资料是否被截断，以及是否为回答预留了足够的空间。

如果应用要求模型返回 JSON，可以通过 [LangChain 的结构化输出](https://docs.langchain.com/oss/python/langchain/structured-output)约束字段和类型。对于配置文件路径，还需要检查 `path` 字段的值是否与部署手册原文一致。

<span id="2-retrieval"></span>

<span id="2-检索增强生成rag"></span>

## 2. 文档问答中的检索增强生成（RAG）

在第 1.2 节的示例中，我们直接将部署手册的内容填入了 `context`。当知识库中有数百份文档时，应用需要根据用户问题自动检索相关段落，再由模型依据这些段落生成回答，这个过程称为检索增强生成（RAG）。

检索可以通过 SQL、全文搜索、业务 API 或向量库完成。应用既可以在每次回答前执行固定的检索步骤，也可以由 Agent 根据任务决定何时检索，具体可参考[官方检索说明](https://docs.langchain.com/oss/python/deepagents/retrieval)。

<span id="21-dataloader"></span>

以向量检索为例，整个流程可以分为建立索引和回答问题两个阶段。建立索引通常在文档首次导入或内容更新时完成。

![建立索引时，系统读取文档，将其拆成片段，计算各个片段的向量并保存到索引中。](/images/llm-series/annotated/langchain-rag-indexing-annotated.webp)

如图所示，加载器读取手册（LOAD），分割器将长文拆成适合检索的片段（SPLIT），Embedding 模型为每个片段计算向量（EMBED）。最后，应用将向量及其对应的正文、出处和权限信息关联起来，存入向量库（STORE）。同一份索引可以供后续多次查询使用。

![系统根据用户的问题检索相关片段，再将问题和检索结果一起交给模型生成回答。](/images/llm-series/annotated/langchain-rag-retrieval-generation-annotated.webp)

在问答阶段，用户问题有两个用途。图中的水平箭头表示检索器根据问题查找用户有权访问的相关片段（RETRIEVE），上方的弧线表示原始问题也会直接进入提示词（PROMPT）。两部分内容在提示词中汇合，模型既能读到用户询问的是哪个文件，也能从「配置文件位于 `~/.example/config.yaml`」这段原文中提取路径并标明出处。

<span id="21-文档加载"></span>

### 2.1 加载文档并保留来源与权限信息

<span id="document-loader"></span>

<span id="document-loader-的正文与元数据"></span>

<span id="document-loader读取正文记下来源"></span>

#### Document Loader 如何组织正文与元数据

文档加载器（Document Loader）将文件或网页转换为 `Document` 对象。正文用于分块和检索，`metadata` 则适合记录 URL、文件名、章节、更新时间和权限标识。这样，检索命中某个片段后，应用可以核对用户是否有权查看原文，并在回答中给出可追溯的出处。

文档较少时可以一次性读取。处理大量文件时，可以使用 `BaseLoader` 的惰性加载接口逐批处理文档，降低内存占用。如果主要耗时来自等待网络响应，还可以考虑异步读取。各类加载器支持的接口见[集成文档](https://docs.langchain.com/oss/python/integrations/document_loaders)。

<span id="22-text-splitters"></span>

<span id="22-文本分块"></span>

### 2.2 如何选择文档的分块方式和长度

分块过大时，整章手册中与问题无关的内容可能会干扰检索。分块过小又容易将「仅限开发环境」和下一行的配置路径分到不同片段中。因此，选择分块长度时，既要考虑相关段落的命中率，也要检查检索结果是否保留了答案的适用条件。

<span id="split-by-character"></span>

<span id="按字符分隔符切块"></span>

#### 按指定分隔符拆分和合并文本

`CharacterTextSplitter` 先按指定分隔符拆分文本，再根据 `chunk_size` 和 `chunk_overlap` 合并片段。如果只按空行分隔，一段没有空行的 800 字说明就会被视为一个完整片段。即使将 `chunk_size` 设为 500，最终仍可能得到包含全部 800 字的文本块。具体过程见[字符分割文档](https://docs.langchain.com/oss/python/integrations/splitters/character_text_splitter)和[切分实现](https://github.com/langchain-ai/langchain/blob/master/libs/text-splitters/langchain_text_splitters/character.py)。

<span id="recursive-splitter-by-character"></span>

<span id="递归使用更细的分隔符"></span>

#### 递归拆分超过长度上限的段落

为了解决单个段落过长的问题，可以使用递归分割器。下例优先按空行和换行符拆分。如果拆分后的片段仍然过长，则依次尝试中文标点、空格，最后按单个字符拆分。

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

上述配置使用 Python 的 `len` 函数计算字符数。`chunk_overlap=80` 将相邻文本块的目标重叠长度设为 80 个字符，实际重叠长度取决于可用的切分位置。保留一部分重叠内容有助于理解段落边界附近的语句，但也会增加重复存储和重复检索的开销。具体规则见[递归分割文档](https://docs.langchain.com/oss/python/integrations/splitters/recursive_text_splitter)。

<span id="split-by-tokens"></span>

<span id="按-token-限制检查块长"></span>

<span id="用-tokenizer-检查每块有多长"></span>

#### 使用 tokenizer 检查两类模型的输入长度

建立索引时，每个片段的 token 数要符合 Embedding 模型的输入限制。生成回答时，还要将多个片段与问题、提示词、消息格式以及预留的回答长度合并计算，确保总长度没有超过生成模型的上下文窗口。

由于两个模型可能使用不同的 tokenizer，应用应分别使用对应的分词器计数。不同分词算法对计数结果的影响见 [Tokenization](/posts/2026-05-16-llm-tokenization-guide/)。

<span id="semantic-chunking"></span>

#### 按语义变化分块

语义分块通过比较相邻句组的向量，在话题发生明显变化时切分文本。例如，部署手册从「修改配置」转到「查看日志」时，就适合划分为两个片段。实验性语义分块组件可以根据百分位数、标准差或四分位距设置切分阈值。

相比按分隔符切分，这种方法需要额外计算向量，切分后仍要检查片段长度。评估收益时，可以固定手册和测试问题，比较两种方法的正确段落命中率，以及遗漏「仅限开发环境」等限制条件的频率。

<span id="23-embedding"></span>

<span id="23-文本向量与相似度"></span>

### 2.3 文本向量与余弦相似度的计算

Embedding 模型将文本映射为向量，希望语义相关的问题和文档片段在向量空间中彼此接近。以二维向量 $[0.8,0.6]$ 为例，衡量它与另一个向量的接近程度时，可以计算两个非零向量夹角的余弦，即 $\operatorname{sim}(u,v)=(u\cdot v)/(\|u\|\|v\|)$。

分子 $u\cdot v$ 是两个向量对应元素乘积之和，分母是两个向量长度的乘积，其中 $\|u\|$ 等于向量 $u$ 各元素平方和的平方根。余弦相似度越接近 1，两个向量的方向越接近。

假设问题向量为 $q=(1,0)$，两个文档片段的向量分别为 $a=(0.8,0.6)$ 和 $b=(0,1)$。由于三个向量的长度均为 1，余弦相似度可以直接用点积计算。$q$ 与 $a$ 的相似度为 $1\times0.8+0\times0.6=0.8$，与 $b$ 的相似度为 0，因此按余弦相似度排序时，片段 $a$ 排在前面。

实际检索使用的向量通常远不止两维。即使两个模型输出的向量维度相同，如果编码方式不兼容，直接比较它们的相似度也很难得到有意义的结果。

考虑到部分模型对文档和问题采用不同的编码方式，LangChain 分别提供了 `embed_documents` 和 `embed_query` 接口。更换模型或编码方式后，需要重新检查已有索引的兼容性和检索效果。各类接口的用法见[官方 Embedding 集成说明](https://docs.langchain.com/oss/python/integrations/embeddings/)。

<span id="caching"></span>

<span id="embedding-结果缓存"></span>

#### 缓存文本向量以减少重复编码

如果部署手册只更新了一个小节，重建索引时可以通过 `CacheBackedEmbeddings` 复用未发生变化的片段向量。不同模型和编码配置应使用独立的命名空间（namespace），避免切换模型后误用旧向量。

查询向量的缓存需要单独配置，具体见[官方缓存实现](https://github.com/langchain-ai/langchain/blob/master/libs/langchain/langchain_classic/embeddings/cache.py)。模型生成回答时使用的 KV Cache 则用于复用推理过程中的中间结果，详见[推理中的缓存与执行](/posts/2026-06-13-llm-mem-opt-2-inference/#cache-computation)。

<span id="24-vector-stores"></span>

<span id="24-向量存储与索引管理"></span>

<span id="24-存储向量并维护文档索引"></span>

### 2.4 向量存储与文档索引的维护

向量库（Vector Store）负责存储和检索向量，并保留向量与文档正文、元数据之间的对应关系。选择 FAISS、Qdrant 等检索方案时，除了存储容量，还要根据应用需求评估过滤、更新、删除、索引持久化和故障恢复等能力。

对于多用户文档助手，以下几个细节尤其容易影响回答的准确性和访问权限。

1. **分数含义。** 余弦相似度越大，向量方向越接近。欧氏距离则越小越近，因此切换检索方案时需要重新核对阈值及比较方向。
2. **索引更新。** 手册内容变更后，应同步更新对应的索引，否则助手仍可能引用旧版本。
3. **访问控制。** 应用必须在文档片段进入模型上下文之前核对用户权限。
4. **副本管理。** 删除原文件时，还要检查索引、缓存和日志中是否保留了相关内容。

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

Top-k 检索按相关性排序，返回排名最靠前的 $k$ 个片段。增大 $k$ 可以召回更多候选内容，但在输入长度有限时，重复或无关的段落也可能占用过多空间。实际调试时，可以结合召回结果调整 $k$、元数据过滤条件和分数阈值。如果多个结果内容相近，还可以使用第 1.3 节介绍的 MMR 减少重复。

<span id="multiqueryretriever"></span>

<span id="multiqueryretriever-多查询检索"></span>

#### 使用 MultiQueryRetriever 扩展查询方式

用户描述问题的方式可能与手册中的术语相差很远。例如，针对「重启后怎么没反应」，可以生成「服务启动」「网关日志」等查询，分别检索后再合并去重。这样可以减少因措辞不同造成的漏检，但也增加了调用次数。应用应保留原始问题，并检查改写是否引入了用户没有提供的条件。

用 `MultiQueryRetriever` 时，每条改写后的查询都要沿用原用户的权限。旧项目升级到 v1 时，还要把这个类的导入路径切换到 `langchain_classic`。

<span id="contextual-compression-retriever"></span>

<span id="检索结果压缩"></span>

#### 压缩检索结果并保留原始出处

检索结果较长时，可以先通过过滤、去重和重排确定要保留的原文片段及其顺序。如果内容仍然过长，再从片段中抽取关键语句或生成摘要。后一种方式可能遗漏原文中的适用条件，因此需要保留与原文的对应关系。

例如，用户只询问配置文件的位置，而检索器返回了整章部署手册。应用可以在核验用户权限后，提取包含路径、适用环境和章节标识的段落，再将这些内容与问题一起发送给模型。

<span id="26-怎样知道是检索错了还是回答错了"></span>

<span id="26-rag-问答流程与错误定位"></span>

<span id="26-跑通一次问答看看错误出在哪一步"></span>

### 2.6 如何定位文档问答流程中的错误

回到开头的配置文件问题。假设知识库中只有下面两段资料。

- D1，来源「部署手册 §2」：配置文件在 `~/.example/config.yaml`
- D2，来源「日志手册 §1」：日志写入 `~/.example/logs/`

建立索引时，应用读取 D1、D2 的正文和来源。由于两段内容都很短，可以分别编码为向量，并将向量与原文及出处关联存储。

用户询问「配置文件在哪？」时，检索器根据问题向量返回相似度最高的 $k$ 条资料。假设本次只返回一条，命中的是 D1。

应用将 D1 的正文和来源填入第 1.2 节模板的 `context`，将用户问题填入 `question`，再调用模型生成回答。此时预期的答案是「配置文件在 `~/.example/config.yaml`，依据部署手册 §2」。由于建库时已经记录了出处，应用还可以核对引用的章节与实际提供的片段是否一致。

如果用户改为询问服务默认监听的端口，即使 D1 仍然排在第一位，它也只提供了配置文件的路径。这时助手应当说明现有资料中没有端口号，并建议查阅配置文件或完整的部署手册。

为了区分检索和生成两个阶段的错误，可以准备一组能够人工核对的问题，逐题记录预期引用的文档、实际召回的片段、最终提交给模型的上下文和模型回答。

| 观察到的问题 | 优先检查 |
| --- | --- |
| 目标文档未进入知识库 | 文档加载器、更新流程与访问权限 |
| 目标文档已入库，但未召回相关片段 | 分块方式、查询表达、检索方法与 $k$ 的取值 |
| 检索命中正确片段，但最终上下文中缺少该片段 | 去重、压缩、排序与 token 预算 |
| 上下文已包含证据，但回答与原文不符 | 提示词、模型行为、引用关系与输出校验 |

测试集还应覆盖「知识库中没有答案」和「新旧版本文档互相冲突」两种情况，以检查助手能否识别资料缺失，并根据版本选择合适的依据。

<span id="3-tools"></span>

<span id="3-工具定义与调用"></span>

<span id="3-定义工具让应用执行模型的请求"></span>

## 3. 如何为文档助手定义和执行工具

部署手册记录的是服务的预期配置。要回答「服务现在是否还在运行」，应用需要调用查询实时状态的工具（Tool）。模型负责生成工具名称和参数，应用负责验证请求、执行函数并将结果返回给模型。判断本次查询是否成功，应以工具的执行记录和返回值为准。

<span id="basic-usage-tutorial"></span>

### 工具的名称、参数与返回值

模型依据工具名称和用途说明选择工具，并按照参数 schema 生成相应字段。应用在执行前检查参数类型和用户权限，在执行后明确区分查询成功、未找到结果和执行失败。例如，「服务未运行」是一次成功查询得到的状态，而「查询超时」意味着当前状态仍然未知。具体接口见 [LangChain 工具文档](https://docs.langchain.com/oss/python/langchain/tools)。

<span id="custom-tools"></span>

<span id="自定义工具的实现方式"></span>

<span id="怎样把函数变成工具"></span>

### 将 Python 函数封装为 LangChain 工具

<span id="decorator"></span>

<span id="用装饰器定义工具"></span>

#### 使用 @tool 装饰器定义工具

以规范化问题编号为例。下面的函数去掉输入两端的空白字符，将编号转换为大写，并通过 `@tool` 装饰器注册为工具。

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

上例直接调用工具，返回字符串 `DOCS-42`。实际接入 Agent 后，模型可以给出工具名和参数 `{"value": " docs-42 "}`，应用验证参数并调用 `.invoke(...)`，再将返回值作为工具结果加入对话。先独立测试函数，可以在接入模型后区分工具本身的错误与模型调用时的错误。

输入 schema 可以检查字段和类型。如果下一步还要查询问题详情，工具服务就需要验证当前用户是否有权访问该问题。用户身份、密钥和权限信息应当由应用管理，避免模型通过可编辑参数自行声明权限。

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

如果助手只需检索一次手册并回答问题，固定工作流就能满足需求。核对线上配置则有所不同，下一步操作取决于上一次查询的结果。

如图所示，模型收到用户请求后，可以先发起服务状态查询（action）。应用执行工具，将查询结果（observation）返回给模型。如果服务正在运行，模型可以继续请求查询实际加载的配置路径，并与手册记录的路径比较。如果服务尚未启动，助手就应告知用户当前状态，并说明暂时无法核对运行中的配置。模型根据每轮结果决定继续调用工具还是返回答案，这就构成了 [Agent 的执行循环](https://docs.langchain.com/oss/python/langchain/agents)。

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

- **对话状态**记录当前任务的消息、工具结果和执行进度，供下一轮决策使用。
- **长期记忆**保存跨会话使用的事实或偏好，应用负责管理这些内容的更新与删除。
- **检索索引与 Embedding 缓存**分别用于查找文档和复用已经计算的文本向量。
- **模型 KV Cache** 保存推理过程中的中间张量，减少重复计算。

例如，用户提出「以后优先引用中文版手册」时，这条消息首先进入当前对话。要在下一次会话中继续遵循这一偏好，应用可以将其写入长期记忆，在检索前读取偏好并据此筛选文档。整个过程无需修改模型参数。

<span id="43-从能演示到能使用"></span>

<span id="43-agent-的运行检查"></span>

<span id="43-上线前要测哪些情况"></span>

### 4.3 上线前如何验证 Agent 的执行行为

文档助手上线前，除了核对最终答案，还应检查工具的实际执行过程。

1. 助手是否只拥有任务所需的权限，查询与写入操作是否分别授权？
2. 每次工具调用是否记录了可追踪的标识、执行状态和返回结果？
3. 应用重启后，是否会重复提交已经执行过的写操作？
4. 工具返回的文本中包含越权指令时，应用能否继续按原有规则检查权限？
5. 任务达到时间或轮次上限后，助手能否及时停止，并说明已完成和未完成的步骤？

回到开头的两个问题。要确认手册中记录的配置路径，助手需要给出对应的原文和章节。要确认线上服务是否使用了同一份配置，还需要提供服务运行时的查询结果。对照这两份记录与最终回答，就能判断偏差出现在文档检索、工具执行还是回答生成环节。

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
