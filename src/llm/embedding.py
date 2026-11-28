"""
嵌入模型接口 - 支持 OpenAI API 和本地 sentence-transformers
用于语义相似度计算和实体合并。
"""
from __future__ import annotations

import logging
from typing import Protocol

import httpx

from ..config import EmbeddingConfig

logger = logging.getLogger(__name__)


class EmbeddingClient(Protocol):
    """嵌入模型协议接口"""
    def embed(self, texts: list[str]) -> list[list[float]]:
        ...


class OpenAIEmbedding:
    """通过 OpenAI-compatible API 获取嵌入向量"""

    def __init__(self, config: EmbeddingConfig):
        self.config = config
        self.base_url = config.base_url.rstrip("/")
        self.headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {config.api_key}",
        }
        # 本地 Ollama：绕过系统/梯子代理，否则 embedding 易 502
        local = any(h in (config.base_url or "") for h in ("localhost", "127.0.0.1", "0.0.0.0"))
        self._client = httpx.Client(timeout=60.0, trust_env=not local)

    def embed(self, texts: list[str], batch_size: int = 64) -> list[list[float]]:
        if not texts:
            return []
        url = f"{self.base_url}/embeddings"
        all_vectors: list[list[float]] = []
        for i in range(0, len(texts), batch_size):
            batch = [t[:512] if t else " " for t in texts[i:i + batch_size]]
            payload = {"model": self.config.model, "input": batch}
            resp = self._client.post(url, json=payload, headers=self.headers)
            resp.raise_for_status()
            data = resp.json()["data"]
            data.sort(key=lambda x: x["index"])
            all_vectors.extend(d["embedding"] for d in data)
        return all_vectors


class LocalEmbedding:
    """
    本地 sentence-transformers 嵌入模型 (可选依赖)。
    需要安装: pip install sentence-transformers
    """

    def __init__(self, config: EmbeddingConfig):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError:
            raise ImportError(
                "使用 local embedding 需要安装 sentence-transformers: "
                "pip install sentence-transformers"
            )
        self.model = SentenceTransformer(config.model, device=config.device)

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors = self.model.encode(texts, normalize_embeddings=True)
        return vectors.tolist()


class DummyEmbedding:
    """不使用嵌入模型时的占位实现 (基于字符串匹配)"""

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [[0.0] for _ in texts]


def get_embedding_client(config: EmbeddingConfig) -> EmbeddingClient:
    if config.provider == "openai":
        return OpenAIEmbedding(config)
    elif config.provider == "local":
        return LocalEmbedding(config)
    else:
        logger.warning("未知 embedding provider '%s'，使用 DummyEmbedding", config.provider)
        return DummyEmbedding()
