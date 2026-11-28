"""
OpenAI-compatible LLM 客户端
兼容: OpenAI API / Ollama / vLLM / LM Studio / DeepSeek / 通义千问 等
"""
from __future__ import annotations

import logging
import time
from typing import Any

import httpx

from ..config import LLMConfig
from .base import BaseLLM, LLMResponse

logger = logging.getLogger(__name__)


class OpenAILLM(BaseLLM):
    """
    通过 OpenAI Chat Completions API 调用 LLM。
    支持所有兼容 OpenAI 格式的推理后端。
    """

    def __init__(self, config: LLMConfig):
        self.config = config
        self.base_url = config.base_url.rstrip("/")
        self.headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {config.api_key}",
        }
        # 本地模型（如 Ollama）推理较慢，适当延长超时（10 分钟）
        # trust_env=False：避免系统/梯子代理劫持 localhost（常见 502）
        local = any(h in (config.base_url or "") for h in ("localhost", "127.0.0.1", "0.0.0.0"))
        timeout = 600.0 if local else 120.0
        self._client = httpx.Client(timeout=timeout, trust_env=not local)

    def chat(self, messages: list[dict[str, str]], **kwargs) -> LLMResponse:
        url = f"{self.base_url}/chat/completions"
        payload: dict[str, Any] = {
            "model": kwargs.get("model", self.config.model),
            "messages": messages,
            "temperature": kwargs.get("temperature", self.config.temperature),
            "max_tokens": kwargs.get("max_tokens", self.config.max_tokens),
        }
        # Ollama 支持 format=json 强制 JSON 输出，避免模型先输出推理（仅 extract_json 调用时启用）
        if "localhost" in (self.base_url or "") and kwargs.pop("format_json", False):
            payload["format"] = "json"

        max_retries = kwargs.get("max_retries", 2)
        for attempt in range(max_retries + 1):
            try:
                resp = self._client.post(url, json=payload, headers=self.headers)
                resp.raise_for_status()
                data = resp.json()
                choice = data["choices"][0]
                msg = choice["message"]
                content = msg.get("content") or ""
                # 部分模型（如 qwen3 系列）可能将输出放在 reasoning 字段
                if not content and isinstance(msg.get("reasoning"), str):
                    content = msg.get("reasoning", "")
                return LLMResponse(
                    content=content,
                    model=data.get("model", self.config.model),
                    usage=data.get("usage", {}),
                    raw=data,
                )
            except (httpx.HTTPStatusError, httpx.ConnectError, httpx.ReadTimeout,
                    httpx.ReadError, httpx.RemoteProtocolError, KeyError) as e:
                logger.warning("LLM 调用失败 (attempt %d/%d): %s", attempt + 1, max_retries + 1, e)
                if attempt < max_retries:
                    time.sleep(2 ** attempt)
                else:
                    raise RuntimeError(f"LLM 调用在 {max_retries + 1} 次尝试后仍然失败: {e}") from e

        raise RuntimeError("unreachable")  # type: ignore


def create_llm(config: LLMConfig) -> BaseLLM:
    """工厂函数：根据配置创建 LLM 实例"""
    if config.provider in ("openai", "anthropic"):
        return OpenAILLM(config)
    raise ValueError(f"不支持的 LLM provider: {config.provider}")
