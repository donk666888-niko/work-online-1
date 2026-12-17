"""智谱 embedding-3 的 LangChain 适配器。

继承 langchain_core.embeddings.Embeddings，只需实现两个方法：
    embed_documents(texts) -> List[List[float]]
    embed_query(text)      -> List[float]

要点：
1. 智谱接口单次最多 64 条，所以按 64 分批。
2. 空字符串会导致接口报错，清洗时用空格兜底。
3. 批量接口比逐条调用快一个数量级，建库时差别很明显。
"""

from __future__ import annotations

import time
from typing import List, Optional

from langchain_core.embeddings import Embeddings
from zhipuai import ZhipuAI

from . import config


class ZhipuEmbeddings(Embeddings):
    """智谱 embedding-3 适配器，默认 64 条一批。

    实测 embedding-3 输出 2048 维（实测值，见 README「关键设计」），
    建好的库里向量维度与之绑定，换模型要重建库。
    """

    def __init__(
        self,
        model: str = config.EMBEDDING_MODEL,
        api_key: Optional[str] = None,
        batch_size: int = 64,
        max_retries: int = 3,
        timeout: int = config.REQUEST_TIMEOUT,
    ) -> None:
        self.model = model
        self.batch_size = batch_size
        self.max_retries = max_retries
        key = api_key or config.require_api_key()
        try:
            self._client = ZhipuAI(api_key=key, timeout=timeout)
        except TypeError:  # 某些 zhipuai 小版本不接受 timeout
            self._client = ZhipuAI(api_key=key)

    def _embed_batch(self, batch: List[str]) -> List[List[float]]:
        last_error: Optional[Exception] = None
        for attempt in range(1, self.max_retries + 1):
            try:
                response = self._client.embeddings.create(model=self.model, input=batch)
                return [item.embedding for item in response.data]
            except Exception as exc:  # noqa: BLE001
                last_error = exc
                if attempt == self.max_retries:
                    raise
                time.sleep(1.5 * attempt)
        raise RuntimeError(f"embedding 调用失败：{last_error}")

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        if not texts:
            return []
        cleaned = [text if text and text.strip() else " " for text in texts]
        vectors: List[List[float]] = []
        for start in range(0, len(cleaned), self.batch_size):
            vectors.extend(self._embed_batch(cleaned[start : start + self.batch_size]))
        return vectors

    def embed_query(self, text: str) -> List[float]:
        return self.embed_documents([text])[0]

    @property
    def dimension(self) -> int:
        """返回向量维度（embedding-3 为 2048），建索引时可用于校验。"""
        return len(self.embed_query("维度探测"))


def get_embeddings(**overrides) -> ZhipuEmbeddings:
    params = {"model": config.EMBEDDING_MODEL}
    params.update(overrides)
    return ZhipuEmbeddings(**params)


if __name__ == "__main__":  # python -m src.embedding
    emb = get_embeddings()
    vecs = emb.embed_documents(["西瓜书是周志华老师的《机器学习》", "南瓜书是西瓜书的公式推导版"])
    print("条数:", len(vecs), "维度:", len(vecs[0]))
