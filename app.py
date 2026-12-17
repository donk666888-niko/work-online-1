"""Streamlit 界面：智谱 GLM 知识库问答助手。

启动：
    streamlit run app.py

界面里做的事很薄：收集输入 → 交给 src/rag.py 的链 → 流式显示。
业务逻辑都在 src/ 里，界面替换成 FastAPI/Gradio 也不用重写。
"""

from __future__ import annotations

from typing import Dict, List

import streamlit as st

from src import config
from src.embedding import get_embeddings
from src.llm import get_llm
from src.rag import build_chain, retrieve_sources, stream_answer
from src.vectorstore import index_size, load_index

st.set_page_config(page_title="智谱 GLM 知识库助手", page_icon="📚", layout="wide")


@st.cache_resource(show_spinner="正在加载向量库与模型…")
def load_resources(k: int):
    """向量库、检索器、问答链都做成进程级缓存，避免每次对话重建。"""
    db = load_index(get_embeddings())
    retriever = db.as_retriever(search_kwargs={"k": k})
    chain = build_chain(get_llm(), retriever)
    return db, retriever, chain


def render_sidebar() -> int:
    with st.sidebar:
        st.header("⚙️ 配置")
        st.caption(f"对话模型：`{config.LLM_MODEL}`")
        st.caption(f"向量模型：`{config.EMBEDDING_MODEL}`")
        k = st.slider("检索条数 k", min_value=1, max_value=10, value=config.RETRIEVAL_K)

        st.divider()
        if st.button("🧹 清空对话", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

        st.divider()
        st.markdown("**首次使用**")
        st.code("python scripts/build_index.py", language="bash")
        st.code("streamlit run app.py", language="bash")
        st.caption("改了 CHUNK_SIZE 后需要 `--rebuild` 重新建库。")
    return k


def to_sources(docs) -> List[Dict[str, str]]:
    return [
        {
            "file": doc.metadata.get("file_name", "未知文件"),
            "page": str(doc.metadata.get("page", "-")),
            "text": doc.page_content.strip()[:300],
        }
        for doc in docs
    ]


def main() -> None:
    st.title("📚 知识库问答助手")
    st.caption("Chroma 向量检索 + LCEL 多轮问答链，底层模型：智谱 GLM")

    k = render_sidebar()

    if "messages" not in st.session_state:
        st.session_state.messages = []

    try:
        db, retriever, chain = load_resources(k)
    except Exception as exc:  # noqa: BLE001 —— 把「没建库 / 没填 Key」这类错误直接显示在页面上
        st.error(str(exc))
        st.info("如果是第一次运行，请先执行：`python scripts/build_index.py`")
        st.stop()

    st.sidebar.metric("库内向量数", index_size(db))

    # 回放历史消息
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message.get("sources"):
                with st.expander(f"参考来源（{len(message['sources'])} 条）"):
                    for i, source in enumerate(message["sources"], start=1):
                        st.markdown(f"**[{i}] {source['file']} · 第 {source['page']} 页**")
                        st.caption(source["text"])

    prompt = st.chat_input("输入你的问题，例如：这份资料讲了什么？")
    if not prompt:
        return

    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # 历史里只保留 (role, content) 二元组，LCEL 链按这个格式消费
    history = [(m["role"], m["content"]) for m in st.session_state.messages[:-1]]

    with st.chat_message("assistant"):
        try:
            text = st.write_stream(stream_answer(chain, prompt, history)) or ""
        except Exception as exc:  # noqa: BLE001
            st.error(f"调用失败：{exc}")
            st.stop()

        sources = to_sources(retrieve_sources(retriever, prompt))
        if sources:
            with st.expander(f"参考来源（{len(sources)} 条）"):
                for i, source in enumerate(sources, start=1):
                    st.markdown(f"**[{i}] {source['file']} · 第 {source['page']} 页**")
                    st.caption(source["text"])

    st.session_state.messages.append({"role": "assistant", "content": text, "sources": sources})


if __name__ == "__main__":
    main()
