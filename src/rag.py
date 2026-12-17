"""检索问答链（LCEL 写法）。

整条链的数据流：

    input ──► 是否有聊天记录？
                ├─ 没有 ──► 直接拿问题去检索
                └─ 有   ──► 先用 LLM 把「他/它」这类指代改写成完整问题，再检索
                            ↓
                    检索到的文档拼接成 context
                            ↓
              prompt(system=规则+context, 历史, 问题) ──► LLM ──► 字符串

为什么用 LCEL 而不是 RetrievalQA：
1. LCEL 是 Runnable 组合，"|" 拼装，每一步都可以单独替换、单独测试；
2. 支持 .stream()，Streamlit 里才能一个 token 一个 token 地出字；
3. 想加 rerank / 引用标注 / 兜底逻辑，插一个 RunnableLambda 就行。
"""

from __future__ import annotations

from typing import Iterable, List, Optional, Sequence, Tuple

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableBranch, RunnablePassthrough

CONDENSE_SYSTEM = (
    "请根据聊天记录，把用户最新的问题改写成一个可以独立检索的完整问句，"
    "不要回答问题本身。如果最新问题已经足够完整，就原样返回。"
)

QA_SYSTEM = (
    "你是一个严谨的知识库问答助手。请仅依据下面的参考资料回答用户问题。\n\n"
    "规则：\n"
    "1. 如果参考资料里没有答案，直接回答「根据已有资料无法回答这个问题」，不要编造；\n"
    "2. 用简洁、准确的中文回答，必要时分点说明；\n"
    "3. 只输出答案本身，不要复述规则，也不要输出「参考资料」四个字。\n\n"
    "参考资料：\n{context}"
)


def _combine_docs(payload: dict) -> str:
    """把检索到的 Document 列表拼成 prompt 里的 context 字符串。"""
    docs: List[Document] = payload.get("context") or []
    if not docs:
        return "（没有检索到相关资料）"
    return "\n\n".join(f"[{i}] {doc.page_content.strip()}" for i, doc in enumerate(docs, start=1))


def build_chain(llm, retriever):
    """组装「多轮对话 + 检索」的问答链。

    Args:
        llm: 任意 ChatModel（本项目用 ChatZhipu）
        retriever: .invoke(str) -> List[Document] 的对象（Chroma 的 as_retriever 结果）

    Returns:
        Runnable：输入 {"input": str, "chat_history": [(role, content), ...]}，
                  输出 {"context": List[Document], "answer": str}
    """
    condense_prompt = ChatPromptTemplate.from_messages(
        [
            ("system", CONDENSE_SYSTEM),
            ("placeholder", "{chat_history}"),
            ("human", "{input}"),
        ]
    )
    qa_prompt = ChatPromptTemplate.from_messages(
        [
            ("system", QA_SYSTEM),
            ("placeholder", "{chat_history}"),
            ("human", "{input}"),
        ]
    )

    # 第一分支：首次提问，没有历史，直接检索
    # 第二分支：有历史，先让 LLM 把追问改写成完整问题，再检索
    retrieve_docs = RunnableBranch(
        (lambda payload: not payload.get("chat_history"), (lambda payload: payload["input"]) | retriever),
        condense_prompt | llm | StrOutputParser() | retriever,
    )

    qa_chain = (
        RunnablePassthrough.assign(context=_combine_docs)
        | qa_prompt
        | llm
        | StrOutputParser()
    )

    return RunnablePassthrough.assign(context=retrieve_docs).assign(answer=qa_chain)


def build_chain_from_db(db, llm, k: Optional[int] = None):
    """便捷入口：从向量库直接造链。"""
    retriever = db.as_retriever(search_kwargs={"k": k or 4})
    return build_chain(llm, retriever)


def answer(chain, question: str, chat_history: Sequence[Tuple[str, str]] = ()) -> dict:
    """一次性拿完整回答（含召回的文档）。"""
    return chain.invoke({"input": question, "chat_history": list(chat_history)})


def stream_answer(chain, question: str, chat_history: Sequence[Tuple[str, str]] = ()) -> Iterable[str]:
    """流式产出答案文本片段，给 Streamlit 的 st.write_stream 用。"""
    for piece in chain.stream({"input": question, "chat_history": list(chat_history)}):
        if isinstance(piece, dict) and piece.get("answer"):
            yield piece["answer"]


def retrieve_sources(retriever, question: str) -> List[Document]:
    """单独取一次召回结果，用于界面展示「参考来源」。

    说明：这是对原问题再检索一次，和服务端链路里改写后的检索可能不同；
    生产环境更严谨的做法是把链内部的 context 一起返回（用 astream_events 或自定义 Runnable）。
    """
    try:
        return retriever.invoke(question)
    except Exception:  # noqa: BLE001 —— 展示来源失败不应该影响主流程
        return []
