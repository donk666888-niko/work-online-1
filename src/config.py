"""集中配置。

所有可变项都从环境变量读取，代码里不硬编码模型名和路径，
这样换模型 / 换语料 / 调参数只需要改 .env 或命令行参数。
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import find_dotenv, load_dotenv

# 自动向上查找 .env：在项目根目录执行 `streamlit run app.py` 或
# `python scripts/build_index.py` 时都能命中。
load_dotenv(find_dotenv(filename=".env", usecwd=True))

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = Path(os.getenv("DATA_DIR", str(PROJECT_ROOT / "data" / "knowledge_db")))
PERSIST_DIR = Path(os.getenv("PERSIST_DIR", str(PROJECT_ROOT / "data" / "vector_db" / "chroma")))

# ===== 智谱 =====
ZHIPU_API_KEY = os.getenv("ZHIPUAI_API_KEY", "").strip()
LLM_MODEL = os.getenv("LLM_MODEL", "glm-4-flash")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "embedding-3")
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.01"))
LLM_MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", "2048"))
REQUEST_TIMEOUT = int(os.getenv("REQUEST_TIMEOUT", "60"))

# ===== 切片与检索 =====
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "500"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "50"))
RETRIEVAL_K = int(os.getenv("RETRIEVAL_K", "4"))


def require_api_key() -> str:
    """没有 Key 时尽早给出可执行的提示，而不是等到调接口才报 401。"""
    if not ZHIPU_API_KEY:
        raise RuntimeError(
            "未找到环境变量 ZHIPUAI_API_KEY。\n"
            "请在项目根目录新建 .env 文件，写一行 ZHIPUAI_API_KEY=你的Key，"
            "Key 在智谱开放平台申请（https://open.bigmodel.cn/ ）。"
        )
    return ZHIPU_API_KEY
