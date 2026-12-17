"""文档加载。

为什么不用 langchain_community 的 UnstructuredMarkdownLoader？
- 它会连带安装 unstructured + nltk + 模型文件，首次运行还要下载，体积 1GB 起；
- Markdown/TXT 本质就是纯文本，直接读进来对 RAG 已经够用。

PDF 仍用 PyMuPDF（pymupdf）：解析速度快、按页切分天然带页码，
metadata 里保留 page，方便回答时标注「出自第几页」。
"""

from __future__ import annotations

from pathlib import Path
from typing import List

import fitz  # pymupdf
from langchain_core.documents import Document

SUPPORTED_SUFFIXES = {".pdf", ".md", ".txt"}


def _load_pdf(path: Path) -> List[Document]:
    docs: List[Document] = []
    with fitz.open(str(path)) as pdf:
        for page_number, page in enumerate(pdf, start=1):
            text = page.get_text("text").strip()
            if not text:
                continue
            docs.append(
                Document(
                    page_content=text,
                    metadata={"source": str(path), "file_name": path.name, "page": page_number},
                )
            )
    return docs


def _load_text(path: Path) -> List[Document]:
    text = path.read_text(encoding="utf-8", errors="ignore").strip()
    if not text:
        return []
    return [Document(page_content=text, metadata={"source": str(path), "file_name": path.name, "page": 0})]


def load_file(path: Path) -> List[Document]:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return _load_pdf(path)
    if suffix in {".md", ".txt"}:
        return _load_text(path)
    raise ValueError(f"暂不支持的文件类型：{path.name}（支持 {sorted(SUPPORTED_SUFFIXES)}）")


def load_documents(data_dir: Path, verbose: bool = True) -> List[Document]:
    """递归加载目录下所有支持的文档。"""
    data_dir = Path(data_dir)
    if not data_dir.exists():
        raise FileNotFoundError(f"语料目录不存在：{data_dir}")

    documents: List[Document] = []
    files = sorted(p for p in data_dir.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_SUFFIXES)
    if not files:
        raise FileNotFoundError(f"{data_dir} 下没有可加载的文件（支持 {sorted(SUPPORTED_SUFFIXES)}）")

    for file_path in files:
        loaded = load_file(file_path)
        documents.extend(loaded)
        if verbose:
            print(f"  {file_path.relative_to(data_dir)}: {len(loaded)} 个文档块")

    if verbose:
        print(f"共加载 {len(files)} 个文件、{len(documents)} 个文档块")
    return documents
