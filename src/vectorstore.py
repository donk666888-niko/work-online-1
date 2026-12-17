"""Chroma 向量库的构建与加载。

Chroma 是本地嵌入式向量库：不需要额外起服务，数据落在文件目录里，
适合个人知识库这种单机场景（生产量级再考虑 Qdrant / Milvus）。
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import List, Optional

from langchain_chroma import Chroma
from langchain_core.documents import Document

from . import config

COLLECTION_NAME = "knowledge_base"


def _silence_telemetry() -> None:
    """把 chromadb 的遥测事件彻底关掉。

    chromadb 0.5.x 的 ProductTelemetryClient 会调用 posthog 的 capture()，
    而新版 posthog 改成了关键字参数，于是每次都会往 stderr 打
    `Failed to send telemetry event ...: capture() takes 1 positional argument but 3 were given`。
    这行报错出自遥测线程，不影响功能，但每个新用户都会以为自己装错了。
    直接把 capture 换成空操作，比折腾 posthog 版本省心。
    """
    try:
        from chromadb.telemetry.product import ProductTelemetryClient

        ProductTelemetryClient.capture = lambda self, event: None  # type: ignore[method-assign]
    except Exception:  # noqa: BLE001 —— chromadb 结构变化时静默跳过
        pass


_silence_telemetry()


def _quiet_settings(persist_dir):
    """构造 chromadb 客户端设置：关掉遥测 + 明确指定持久化目录。

    两个坑都在这里：
    1. 不关遥测，每次启动 stderr 刷一屏 `Failed to send telemetry event ...`
       （posthog 版本不兼容的报错，不影响功能，但很吓人）。
    2. langchain_chroma 只要传了 client_settings，就会忽略 persist_directory 参数，
       直接用设置里的配置建 client——所以目录必须在这里一起带上，
       否则会静默降级成「内存库」，表现为检索永远 0 条。
    """
    try:
        from chromadb.config import Settings

        return Settings(
            anonymized_telemetry=False,
            is_persistent=True,
            persist_directory=str(persist_dir),
        )
    except Exception:  # noqa: BLE001 —— 万一 chromadb 结构变了，退回默认，不影响主流程
        return None


def build_index(
    chunks: List[Document],
    embedding,
    persist_dir: Optional[Path] = None,
    collection_name: str = COLLECTION_NAME,
) -> Chroma:
    """用切分好的文档块建库并持久化到磁盘（已存在则追加，需重建请先 reset_index）。"""
    persist_dir = Path(persist_dir or config.PERSIST_DIR)
    persist_dir.mkdir(parents=True, exist_ok=True)

    return Chroma.from_documents(
        documents=chunks,
        embedding=embedding,
        persist_directory=str(persist_dir),
        collection_name=collection_name,
        client_settings=_quiet_settings(persist_dir),
    )


def load_index(
    embedding,
    persist_dir: Optional[Path] = None,
    collection_name: str = COLLECTION_NAME,
) -> Chroma:
    """从磁盘加载已建好的库。"""
    persist_dir = Path(persist_dir or config.PERSIST_DIR)
    if not persist_dir.exists():
        raise FileNotFoundError(
            f"向量库不存在：{persist_dir}\n"
            "请先运行：python scripts/build_index.py"
        )
    return Chroma(
        persist_directory=str(persist_dir),
        embedding_function=embedding,
        collection_name=collection_name,
        client_settings=_quiet_settings(persist_dir),
    )


def index_size(db: Chroma) -> int:
    """库里有多少个文档块。"""
    try:
        return db._collection.count()
    except Exception:  # noqa: BLE001 —— chromadb 版本差异下私有字段可能变，降级处理
        return len(db.get(include=[])["ids"])


def reset_index(persist_dir: Optional[Path] = None) -> None:
    """删掉旧库。改切片参数后必须重跑，否则新旧向量混在一起。"""
    persist_dir = Path(persist_dir or config.PERSIST_DIR)
    if persist_dir.exists():
        shutil.rmtree(persist_dir)


def get_retriever(db: Chroma, k: Optional[int] = None):
    """把向量库包装成 retriever，上层链只认 retriever 接口。"""
    return db.as_retriever(search_kwargs={"k": k or config.RETRIEVAL_K})
