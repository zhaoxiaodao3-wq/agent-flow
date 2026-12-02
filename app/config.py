"""全局配置：所有“可调参数”都集中在这里，避免散落在代码各处。

学习要点（第 1 周）：
1. 配置和代码分离 -> 用 .env 放密钥，用 pydantic-settings 读进类型安全的对象；
2. “没配 Key 就自动进入 Mock 模式” -> 让你零成本先跑通流程；
3. 不同厂商只要兼容 OpenAI 协议，改 base_url + model 就能切换。
"""

from __future__ import annotations

from functools import lru_cache
import os
from typing import Literal

from dotenv import load_dotenv
from pydantic_settings import BaseSettings, SettingsConfigDict

# 把 .env 也读进 os.environ：这样 LangChain / LangSmith 自己读的环境变量（如
# LANGSMITH_TRACING）也能生效，而不只是 pydantic 的配置对象能看到。
load_dotenv(override=False)

# 国内直连 huggingface.co 经常超时，默认走镜像。
# 必须在导入 huggingface_hub 之前设置，否则它会在 import 时把域名固化下来。
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

# 常见厂商的 OpenAI 兼容端点预设。换厂商 = 换这三行里的两个值。
PROVIDER_PRESETS: dict[str, dict[str, str]] = {
    "openai": {
        "base_url": "https://api.openai.com/v1",
        "model": "gpt-4o-mini",
    },
    "deepseek": {
        "base_url": "https://api.deepseek.com/v1",
        "model": "deepseek-chat",
    },
    "qwen": {
        # 阿里云百炼 / DashScope 的 OpenAI 兼容模式
        "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "model": "qwen-plus",
    },
}


class Settings(BaseSettings):
    """从环境变量 / .env 读取的配置。字段名小写，对应同名大写环境变量。"""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # ---------- 大模型 ----------
    llm_provider: Literal["openai", "deepseek", "qwen", "mock"] = "deepseek"
    llm_api_key: str = ""
    llm_base_url: str = ""  # 留空则用 provider 预设
    llm_model: str = ""     # 留空则用 provider 预设
    llm_temperature: float = 0.2
    llm_max_tokens: int = 1024

    # ---------- Embedding ----------
    # hashing = 离线哈希向量（零依赖，只懂字面重合）
    # local   = 本地小模型（fastembed + BGE，免费、无需 Key，首次会下载 ~100MB）
    # openai  = OpenAI 兼容的 embedding 接口（OpenAI / 硅基流动 / 百炼 等）
    embedding_provider: Literal["hashing", "local", "openai"] = "hashing"
    embedding_model: str = "text-embedding-3-small"
    # 本地模型：中文建议 bge-small-zh-v1.5（512 维，约 100MB）
    embedding_local_model: str = "BAAI/bge-small-zh-v1.5"
    embedding_cache_dir: str = "data/models"
    embedding_dim: int = 512  # 仅 hashing 模式使用；维度越大哈希碰撞越少

    # ---------- RAG ----------
    docs_dir: str = "data/docs"
    index_path: str = "data/index.json"
    chunk_size: int = 400
    chunk_overlap: int = 80
    retrieval_k: int = 4

    # ---------- 可观测（可选） ----------
    langsmith_tracing: bool = False
    langsmith_api_key: str = ""
    langsmith_project: str = "lang-copilot"

    # ---------- 应用 ----------
    app_host: str = "127.0.0.1"
    app_port: int = 8000

    # ---------- 会话持久化 ----------
    # LangGraph 的检查点库（多轮记忆、断点续跑）
    checkpoint_path: str = "data/checkpoints.sqlite"
    # 业务库：会话标题、使用的模型这些“人看得懂”的数据
    app_db_path: str = "data/app.sqlite"
    # 同一个 provider 下还想切换的其他模型名，逗号分隔，例如 "deepseek-reasoner,qwen-max"
    extra_models: str = ""

    # ---------- 派生属性 ----------
    @property
    def is_mock(self) -> bool:
        """没有 Key（或显式指定 mock）时，使用离线模拟模型。"""
        return self.llm_provider == "mock" or not self.llm_api_key.strip()

    @property
    def resolved_base_url(self) -> str:
        if self.llm_base_url.strip():
            return self.llm_base_url.strip()
        return PROVIDER_PRESETS.get(self.llm_provider, {}).get("base_url", "")

    @property
    def resolved_model(self) -> str:
        if self.llm_model.strip():
            return self.llm_model.strip()
        if self.is_mock:
            return "mock-llm"
        return PROVIDER_PRESETS.get(self.llm_provider, {}).get("model", "gpt-4o-mini")

    def describe(self) -> str:
        """一行话说明当前用的是哪个模型，方便每次运行时自检。"""
        if self.is_mock:
            return "MockChatModel（离线模拟，未调用任何真实 API）"
        return f"{self.llm_provider} / {self.resolved_model} @ {self.resolved_base_url}"


@lru_cache
def get_settings() -> Settings:
    """进程内只解析一次 .env。测试里可以 get_settings.cache_clear() 重置。"""
    return Settings()
