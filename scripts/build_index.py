"""建库脚本：把 data/knowledge_db 下的文档灌进 Chroma。

用法：
    python scripts/build_index.py                # 首次建库
    python scripts/build_index.py --rebuild      # 改切片参数后重建
    python scripts/build_index.py --chunk-size 300 --chunk-overlap 30 --rebuild
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

# 允许直接 `python scripts/build_index.py`（把项目根目录加入 import 路径）
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config  # noqa: E402
from src.embedding import get_embeddings  # noqa: E402
from src.loader import load_documents  # noqa: E402
from src.splitter import split_documents, stats  # noqa: E402
from src.vectorstore import build_index, index_size, reset_index  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="构建智谱 GLM 知识库的向量索引")
    parser.add_argument("--data-dir", type=Path, default=config.DATA_DIR, help="语料目录")
    parser.add_argument("--chunk-size", type=int, default=config.CHUNK_SIZE, help="切片长度")
    parser.add_argument("--chunk-overlap", type=int, default=config.CHUNK_OVERLAP, help="切片重叠")
    parser.add_argument("--rebuild", action="store_true", help="先删除旧库再重建")
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    print(f"语料目录：{args.data_dir}")
    print(f"库目录  ：{config.PERSIST_DIR}")
    print(f"切片参数：chunk_size={args.chunk_size}, chunk_overlap={args.chunk_overlap}")
    print("-" * 56)

    if args.rebuild:
        reset_index()
        print("已删除旧库")

    started = time.time()
    print("1/3 加载文档")
    documents = load_documents(args.data_dir)

    print("2/3 切分")
    chunks = split_documents(documents, args.chunk_size, args.chunk_overlap)
    info = stats(chunks)
    print(
        f"  {info['chunks']} 个块，共 {info['total_chars']} 字符，"
        f"平均 {info['avg_chars']} 字符（最短 {info['min_chars']} / 最长 {info['max_chars']}）"
    )

    print("3/3 生成向量并写入 Chroma（会调用智谱 embedding 接口，按条计费）")
    embedding = get_embeddings()
    db = build_index(chunks, embedding)

    print("-" * 56)
    print(f"完成：库内 {index_size(db)} 条向量，耗时 {time.time() - started:.1f}s")
    print("下一步：streamlit run app.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
