"""
实体抽取器 - 使用 Schema-driven prompts 从文档 chunks 中抽取实体。

流程:
  1. 为每个 chunk 投影相关 Schema 子图
  2. PromptBuilder 将 Schema 子图转换为抽取 prompt
  3. LLM 执行抽取，返回 JSON
  4. 解析并验证抽取结果
  5. 跨 chunk 合并重复实体
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

from ..llm.base import BaseLLM
from ..document.chunker import Chunk
from ..schema.projector import ProjectedSchema
from .prompt_builder import PromptBuilder

logger = logging.getLogger(__name__)


@dataclass
class ExtractedEntity:
    """抽取出的实体"""
    id: str
    name: str
    type: str
    properties: dict = field(default_factory=dict)
    evidence: str = ""
    source_chunk: str = ""


class EntityExtractor:
    """Schema-driven 实体抽取器"""

    def __init__(self, llm: BaseLLM, prompt_builder: PromptBuilder, max_retries: int = 2):
        self.llm = llm
        self.prompt_builder = prompt_builder
        self.max_retries = max_retries

    def extract_from_chunk(
        self,
        chunk: Chunk,
        projected_schema: ProjectedSchema,
    ) -> list[ExtractedEntity]:
        """从单个 chunk 中抽取实体"""
        # 内容过短（如仅标题、分隔符、目录）时直接返回空，避免 LLM 困惑
        t = chunk.text.strip()
        if len(t) < 100 or (len(t) < 300 and ("目录" in t or "================" in t[:100])):
            return []
        messages = self.prompt_builder.build_entity_prompt(
            schema=projected_schema,
            chunk_text=chunk.text,
            chunk_id=chunk.id,
        )

        for attempt in range(self.max_retries + 1):
            result = self.llm.extract_json(messages)
            if result and isinstance(result, dict) and "entities" in result:
                return self._parse_entities(result["entities"], chunk.id)
            if result and isinstance(result, list):
                return self._parse_entities(result, chunk.id)
            logger.warning(
                "实体抽取返回格式异常 (chunk=%s, attempt=%d/%d)",
                chunk.id, attempt + 1, self.max_retries + 1,
            )

        logger.error("实体抽取失败: chunk=%s", chunk.id)
        return []

    def extract_from_chunks(
        self,
        chunks: list[Chunk],
        projected_schema: ProjectedSchema,
    ) -> list[ExtractedEntity]:
        """从多个 chunks 中抽取实体并合并"""
        all_entities: list[ExtractedEntity] = []

        for i, chunk in enumerate(chunks):
            logger.info("实体抽取: chunk %d/%d (%s, %d chars)",
                        i + 1, len(chunks), chunk.id, chunk.char_count)
            entities = self.extract_from_chunk(chunk, projected_schema)
            all_entities.extend(entities)
            logger.info("  → 抽取到 %d 个实体", len(entities))

        merged = self._merge_entities(all_entities)
        logger.info("实体合并: %d → %d", len(all_entities), len(merged))
        return merged

    def _parse_entities(self, raw_entities: list[dict], chunk_id: str) -> list[ExtractedEntity]:
        """将 LLM 返回的 JSON 解析为 ExtractedEntity"""
        entities: list[ExtractedEntity] = []
        for raw in raw_entities:
            if not isinstance(raw, dict):
                continue
            try:
                entities.append(ExtractedEntity(
                    id=raw.get("id", f"e_{len(entities):03d}"),
                    name=raw.get("name", ""),
                    type=raw.get("type", ""),
                    properties=raw.get("properties", {}),
                    evidence=raw.get("evidence", ""),
                    source_chunk=chunk_id,
                ))
            except Exception as e:
                logger.warning("解析实体失败: %s - %s", raw, e)
        return entities

    def _merge_entities(self, entities: list[ExtractedEntity]) -> list[ExtractedEntity]:
        """
        跨 chunk 合并重复实体。
        策略:
          1. 相同 type + 规范化名称 的实体合并属性
          2. 规范化井号型实体名称（去后缀"井"等）
          3. 属性取非空值，evidence 拼接
        """
        merged_map: dict[str, ExtractedEntity] = {}

        for e in entities:
            canon = self._canonicalize_name(e.name)
            key = f"{e.type}::{canon}"
            if key in merged_map:
                existing = merged_map[key]
                for k, v in e.properties.items():
                    if v and (k not in existing.properties or not existing.properties[k]):
                        existing.properties[k] = v
                if e.evidence and e.evidence not in existing.evidence:
                    existing.evidence += f" | {e.evidence}"
            else:
                merged_map[key] = ExtractedEntity(
                    id=e.id,
                    name=canon,
                    type=e.type,
                    properties=dict(e.properties),
                    evidence=e.evidence,
                    source_chunk=e.source_chunk,
                )

        result = list(merged_map.values())
        for i, e in enumerate(result):
            e.id = f"e_{i:03d}"
        return result

    @staticmethod
    def _canonicalize_name(name: str) -> str:
        """规范化实体名称，合并同一实体的不同表述"""
        import re
        s = name.strip()
        # 井号型实体去掉尾部"井"字
        if re.match(r'^[A-Za-z]{1,4}\d', s) and s.endswith("井"):
            s = s[:-1]
        return s
