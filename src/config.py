"""
配置加载器 - 从 YAML 读取并合并环境变量
"""
from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field


def _resolve_env(value: str) -> str:
    """将 ${VAR} 替换为环境变量值"""
    pattern = re.compile(r"\$\{(\w+)\}")
    def _repl(m: re.Match) -> str:
        return os.environ.get(m.group(1), "")
    return pattern.sub(_repl, value) if isinstance(value, str) else value


def _resolve_dict(d: dict) -> dict:
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out[k] = _resolve_dict(v)
        elif isinstance(v, str):
            out[k] = _resolve_env(v)
        elif isinstance(v, list):
            out[k] = [_resolve_env(i) if isinstance(i, str) else i for i in v]
        else:
            out[k] = v
    return out


# --------------- Pydantic 配置模型 ---------------

class LLMConfig(BaseModel):
    provider: str = "openai"
    model: str = "gpt-4o"
    api_key: str = ""
    base_url: str = "https://api.openai.com/v1"
    temperature: float = 0.1
    max_tokens: int = 8192


class EmbeddingConfig(BaseModel):
    provider: str = "openai"
    model: str = "text-embedding-3-small"
    api_key: str = ""
    base_url: str = "https://api.openai.com/v1"
    device: str = "cpu"


class SchemaConfig(BaseModel):
    schema_dir: str = "../ontology"
    files: list[str] = Field(default_factory=list)


class DocumentConfig(BaseModel):
    path: str = "../document_content.txt"
    chunk_size: int = 2000
    chunk_overlap: int = 200
    max_chunks: int | None = None  # 快速测试时限制 chunk 数，None 表示不限制


class ExtractionConfig(BaseModel):
    entity_batch_size: int = 3
    max_retries: int = 2
    merge_threshold: float = 0.85


class OutputConfig(BaseModel):
    dir: str = "./output"
    formats: list[str] = Field(default_factory=lambda: ["json", "triples"])


class AppConfig(BaseModel):
    llm: LLMConfig = Field(default_factory=LLMConfig)
    embedding: EmbeddingConfig = Field(default_factory=EmbeddingConfig)
    schema_: SchemaConfig = Field(default_factory=SchemaConfig, alias="schema")
    document: DocumentConfig = Field(default_factory=DocumentConfig)
    extraction: ExtractionConfig = Field(default_factory=ExtractionConfig)
    output: OutputConfig = Field(default_factory=OutputConfig)

    model_config = {"populate_by_name": True}


def load_config(path: str | Path = "config.yaml") -> AppConfig:
    """从 YAML 加载配置，自动解析环境变量"""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"配置文件不存在: {p}")
    raw: dict[str, Any] = yaml.safe_load(p.read_text(encoding="utf-8"))
    resolved = _resolve_dict(raw)
    return AppConfig(**resolved)
