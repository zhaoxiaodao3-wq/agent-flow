"""Embedding（向量化）：把文本变成一串数字，让“语义相近”变成“距离相近”。

真实项目用 text-embedding-3-small、BGE-M3 这类模型（几百到上千维）。
这里实现一个**纯本地、零依赖、确定性**的哈希向量，用来把流程跑通：

    文本 -> 分词 -> 每个词哈希到某一维 -> 计数 -> 归一化

它捕捉的是“词面重合”，不是真正的语义，所以同义词检索会失败。
第 8 周你会用真实的 embedding 模型替换它，接口完全一致（Embeddings 协议）。
"""

from __future__ import annotations

import hashlib
import math
import re
from functools import lru_cache

from langchain_core.embeddings import Embeddings

from app.config import get_settings

_WORD_RE = re.compile(r"[a-zA-Z0-9_]+")
_CJK_RUN_RE = re.compile(r"[\u4e00-\u9fff]+")


def tokenize(text: str) -> list[str]:
    """英文按单词、中文按字 + 相邻二字词（bigram）。

    中文不用分词器也能有不错的召回：bigram 已经能表达“知识/识库”这类组合。
    """
    text = text.lower()
    tokens = _WORD_RE.findall(text)
    for run in _CJK_RUN_RE.findall(text):
        tokens.extend(run)  # 单字，权重低一些
        tokens.extend(run[i : i + 2] for i in range(len(run) - 1))  # 二字词
    return tokens


class HashingEmbeddings(Embeddings):
    """把 token 哈希到固定维度，累加后 L2 归一化。"""

    def __init__(self, dim: int = 256) -> None:
        self.dim = dim

    def _embed(self, text: str) -> list[float]:
        vector = [0.0] * self.dim
        for token in tokenize(text):
            digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
            index = int.from_bytes(digest[:4], "little") % self.dim
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            # 单字权重 0.5，多字词权重 1.0：bigram 信息量更大
            vector[index] += sign * (0.5 if len(token) == 1 else 1.0)

        norm = math.sqrt(sum(v * v for v in vector))
        return [v / norm for v in vector] if norm else vector

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


def get_embeddings() -> Embeddings:
    """按配置返回 embedding 实现。

    默认离线哈希（零依赖）；想要真实语义检索就用 local 或 openai。
    """
    settings = get_settings()

    if settings.embedding_provider == "local":
        return _get_local_embeddings()

    if settings.embedding_provider == "openai":
        from langchain_openai import OpenAIEmbeddings

        return OpenAIEmbeddings(
            model=settings.embedding_model,
            api_key=settings.llm_api_key,  # type: ignore[arg-type]
            base_url=settings.resolved_base_url,
        )

    return HashingEmbeddings(dim=settings.embedding_dim)


class LocalEmbeddings(Embeddings):
    """本地小模型（fastembed / ONNX），免费、不需要 Key、断网可用。

    首次调用会把模型下到 `embedding_cache_dir`（约 100MB），之后秒级加载。
    中文建议 `BAAI/bge-small-zh-v1.5`：512 维，体积小，检索效果对中文笔记够用。
    """

    def __init__(self, model_name: str, cache_dir: str) -> None:
        try:
            from fastembed import TextEmbedding
        except ImportError as exc:  # pragma: no cover - 只有没装依赖时才会走到
            raise RuntimeError("使用本地 embedding 需要先安装：pip install fastembed") from exc

        self.model_name = model_name
        self._model = TextEmbedding(model_name=model_name, cache_dir=cache_dir)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vectors = list(self._model.embed(list(texts)))
        return [[float(value) for value in vector] for vector in vectors]

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


@lru_cache(maxsize=2)
def _get_local_embeddings() -> LocalEmbeddings:
    """模型加载要一两秒，进程内只建一次。"""
    settings = get_settings()
    return LocalEmbeddings(settings.embedding_local_model, settings.embedding_cache_dir)
