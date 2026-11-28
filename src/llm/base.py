"""
LLM 抽象基类
所有 LLM 后端（OpenAI-compatible / Anthropic / 本地模型）都实现此接口。
"""
from __future__ import annotations

import json
import logging
from abc import ABC, abstractmethod
from typing import Any

from pydantic import BaseModel

logger = logging.getLogger(__name__)


class LLMResponse(BaseModel):
    """LLM 返回的标准化结果"""
    content: str
    model: str = ""
    usage: dict[str, int] = {}
    raw: Any = None


class BaseLLM(ABC):
    """LLM 调用的抽象接口"""

    @abstractmethod
    def chat(self, messages: list[dict[str, str]], **kwargs) -> LLMResponse:
        """发送对话请求，返回标准化结果"""
        ...

    def extract_json(self, messages: list[dict[str, str]], **kwargs) -> dict | list | None:
        """
        调用 LLM 并尝试从返回内容中解析 JSON。
        这是知识抽取的核心调用方式。
        """
        kwargs.setdefault("format_json", True)  # Ollama 等本地模型强制 JSON 输出
        resp = self.chat(messages, **kwargs)
        return self._parse_json(resp.content)

    @staticmethod
    def _parse_json(text: str | None) -> dict | list | None:
        """从 LLM 输出中提取 JSON (兼容 markdown code fence)"""
        if not text or not isinstance(text, str):
            return None
        cleaned = text.strip()
        if cleaned.startswith("```"):
            lines = cleaned.split("\n")
            start = 1
            end = len(lines)
            for i in range(1, len(lines)):
                if lines[i].strip() == "```":
                    end = i
                    break
            cleaned = "\n".join(lines[start:end])

        try:
            return json.loads(cleaned)
        except json.JSONDecodeError:
            pass
        import re
        # 尝试找到 JSON 块（兼容模型先输出推理再输出 JSON 的情况）
        best = None
        for pattern in [r'\{[\s\S]*\}', r'\[[\s\S]*\]']:
            for m in re.finditer(pattern, text):
                try:
                    obj = json.loads(m.group())
                    if isinstance(obj, dict) and ("entities" in obj or "relations" in obj):
                        return obj
                    if best is None and isinstance(obj, (dict, list)):
                        best = obj
                except json.JSONDecodeError:
                    continue
        if best is not None:
            return best
        logger.warning("无法从 LLM 输出中解析 JSON:\n%s", text[:500])
        return None
