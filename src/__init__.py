"""智谱 GLM 版 RAG 知识库助手。

模块划分：
    config       集中配置（环境变量）
    llm          智谱 ChatGLM 的 LangChain 适配器
    embedding    智谱 embedding-3 的 LangChain 适配器
    loader       文档加载（PDF / Markdown / TXT）
    splitter     文本切分
    vectorstore  Chroma 向量库构建与加载
    rag          检索问答链（LCEL，含多轮追问改写）
"""
