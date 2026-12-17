"""文本切分。

切分是 RAG 效果的第一道分水岭：
- chunk_size 太大：检索命中一段却塞进大量无关内容，噪音高、token 贵；
- chunk_size 太小：语义被切断，模型拿到半句话，答非所问。

默认 500 字符 / 50 重叠是中文文档的稳妥起点（约等于 300~400 token）。
想验证效果，改 .env 里的 CHUNK_SIZE 重新建库，用同一批问题对比命中率。
"""

from __future__ import annotations

from typing import List, Optional

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from . import config

# 中文优先按段落、句号、问号、感叹号切，最后才退化到按空格/字符
DEFAULT_SEPARATORS = ["\n\n", "\n", "。", "！", "？", "；", "，", " ", ""]


def get_splitter(chunk_size: Optional[int] = None, chunk_overlap: Optional[int] = None) -> RecursiveCharacterTextSplitter:
    return RecursiveCharacterTextSplitter(
        chunk_size=chunk_size or config.CHUNK_SIZE,
        chunk_overlap=chunk_overlap or config.CHUNK_OVERLAP,
        separators=DEFAULT_SEPARATORS,
        add_start_index=True,  # 在 metadata 里记录 chunk 在原文中的起始位置
    )


def split_documents(
    documents: List[Document],
    chunk_size: Optional[int] = None,
    chunk_overlap: Optional[int] = None,
    min_length: int = 10,
) -> List[Document]:
    """切分文档，并丢掉过短的碎片（目录行、页眉页脚之类）。"""
    splitter = get_splitter(chunk_size, chunk_overlap)
    chunks = splitter.split_documents(documents)
    kept = [c for c in chunks if len(c.page_content.strip()) >= min_length]
    dropped = len(chunks) - len(kept)
    if dropped:
        print(f"丢弃 {dropped} 个过短碎片（< {min_length} 字符）")
    return kept


def stats(chunks: List[Document]) -> dict:
    """给建库脚本用的统计信息，方便判断切分是否合理。"""
    lengths = [len(c.page_content) for c in chunks] or [0]
    return {
        "chunks": len(chunks),
        "total_chars": sum(lengths),
        "avg_chars": round(sum(lengths) / len(lengths), 1),
        "max_chars": max(lengths),
        "min_chars": min(lengths),
    }
