# 智谱 GLM 知识库问答助手

一个本地 RAG 应用：把你的 PDF / Markdown 灌进向量库，然后用自然语言问答，答案带出处。


## 能力

- 支持 PDF / Markdown / TXT 混合导入，元数据保留文件名与页码
- 多轮对话：自动把「他/它指的是什么」这类追问改写成完整问题再检索
- 流式输出，答案下方可展开查看召回片段（文件 + 页码 + 片段原文）

## 架构

```
                     ┌─────────────────────────────┐
  data/knowledge_db  │ loader.py  →  splitter.py   │  一次性：建库
  (PDF/MD/TXT)  ───► │        ↓                    │
                     │  embedding.py (embedding-3) │
                     │        ↓                    │
                     │  vectorstore.py  →  Chroma  │  持久化到 data/vector_db
                     └─────────────────────────────┘
                                     │
  用户提问 ──► rag.py（LCEL 链）  ◄───┘
                    │
                    ├─ 有历史？ ─► LLM 改写追问 ─► retriever ─► context
                    │
                    └─ qa_prompt(规则 + context + 历史) ─► ChatZhipu ─► 流式答案
```

## 快速开始

```bash
# 1. 装依赖（建议 Python 3.11 / 3.12）
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

# 2. 配置 Key：在项目根目录自己新建一个 .env 文件（仓库里不放任何 .env 系列文件）
#   Windows: notepad .env     macOS/Linux: nano .env
#   内容至少一行：ZHIPUAI_API_KEY=你的Key（https://open.bigmodel.cn/ 申请，glm-4-flash 免费）
#   其余可选项见下方「配置项（.env）」一节，不写就走默认值

# 3. 建库（data/knowledge_db 里已放了两篇示例文档，可换成自己的）
python scripts/build_index.py

# 4. 启动
streamlit run app.py
```

浏览器打开 <http://localhost:8501> 即可对话。

## 目录结构

```
work-online-1/
├─ app.py                  Streamlit 界面
├─ .env                    本地自建，存 Key，不入库
├─ src/
│  ├─ config.py            集中配置（环境变量）
│  ├─ llm.py               智谱 ChatGLM 的 LangChain 适配器（BaseChatModel）
│  ├─ embedding.py         智谱 embedding-3 适配器（Embeddings）
│  ├─ loader.py            文档加载：PDF 走 pymupdf，MD/TXT 直接读
│  ├─ splitter.py          递归字符切分 + 碎片过滤
│  ├─ vectorstore.py       Chroma 建库 / 加载 / 检索器
│  └─ rag.py               检索问答链（LCEL，含多轮改写）
├─ scripts/build_index.py  建库 CLI
├─ data/knowledge_db/      放你的语料（已有示例）
└─ data/vector_db/         向量库落盘位置（gitignore）
```

## 几个关键设计

**1. 为什么自己写 LLM 适配器，而不用 `langchain_community` 里的实现？**

`src/llm.py` 继承 `BaseChatModel`，只实现 `_generate`（非流式）和 `_stream`（流式）两个方法，再把 LangChain 的 `HumanMessage/SystemMessage` 转成智谱的 `{"role","content"}`。好处是：上层链完全不知道底层是哪家模型，换模型只改这一个类；同时省掉 `langchain-community` 这一大坨依赖，版本不会互相打架。

顺带修了参考实现里的两个坑：流式结束后 `usage_metadata` 可能未赋值（会抛 `NameError`），以及流式分支没有传 `api_key`。

**2. 为什么用 LCEL 而不是 `RetrievalQA`？**

`RetrievalQA` 是早期封装，无法流式、难以插入自定义步骤。LCEL 用 `|` 把每一步拼成 Runnable：

```python
retrieve_docs = RunnableBranch(
    (lambda x: not x.get("chat_history"), (lambda x: x["input"]) | retriever),
    condense_prompt | llm | StrOutputParser() | retriever,
)
qa_chain = RunnablePassthrough.assign(context=_combine_docs) | qa_prompt | llm | StrOutputParser()
```

每个环节都能单独替换（比如在 retriever 后面接 rerank），也能单独测。

**3. 多轮对话为什么要「改写问题」？**

用户问「它是谁？」时，检索器拿到的是「它是谁」，向量相似度基本搜不到东西。所以有历史时先用 LLM 基于上下文把追问改写成完整问题，再去检索 —— 这是 RAG 多轮的标准解法。


## 配置项（.env）

| 变量 | 默认值 | 说明 |
|---|---|---|
| `ZHIPUAI_API_KEY` | 空 | 必填，智谱开放平台的 Key |
| `LLM_MODEL` | `glm-4-flash` | 免费、够用；追求效果换 `glm-4-air` / `glm-4-plus` |
| `EMBEDDING_MODEL` | `embedding-3` | 2048 维 |
| `LLM_TEMPERATURE` | `0.01` | 问答场景要低温度，避免胡编 |
| `LLM_MAX_TOKENS` | `2048` | 单次回答上限 |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `500` / `50` | 切片长度与重叠 |
| `RETRIEVAL_K` | `4` | 每次召回几条 |

## 常见问题

**装 Chroma 报错 / 卡在 chromadb？**
`chromadb` 对 Python 3.13 的预编译轮子不全。用 3.11 或 3.12 建虚拟环境最省事。

**启动就提示「向量库不存在」**
还没建库。执行 `python scripts/build_index.py`，成功后会打印库内向量条数。


**回答总是「根据已有资料无法回答」**
三种可能：语料里确实没有；切片太大导致相关内容被稀释（调小 `CHUNK_SIZE` 重建）；`RETRIEVAL_K` 太小（调大试试）。

**重复跑 `build_index.py` 会怎样？**
会往同一个 collection 里追加，导致重复块。改参数或换了语料，用 `--rebuild`。


## 还能继续做什么

按性价比排序，做完任意两条就够在面试里讲：

1. **加评估脚本**：准备 20–30 条「问题 + 标准答案 + 出处」，算命中率（召回文档里是否含出处）和拒答率，写进 README 的表格 —— 这是最能体现工程思维的
2. **混合检索**：`BM25 + 向量` 各取 top-k 再融合，专治专有名词、型号、人名检索不准
3. **Rerank**：召回 top-20 用重排模型筛 top-3（智谱也有 rerank 接口）
4. **引用精确到句**：把 `context` 里的编号 `[1][2]` 和答案里的角标对齐，答案可点跳转
5. 换成 FastAPI 提供 `/chat` 接口，Streamlit 只做展示层




