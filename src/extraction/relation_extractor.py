"""
关系抽取器 - 基于已抽取实体和 Schema 关系定义，从文本中抽取关系。

两阶段策略:
  Stage 1: EntityExtractor 先抽取实体
  Stage 2: RelationExtractor 基于实体列表抽取关系（本模块）
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

from ..llm.base import BaseLLM
from ..document.chunker import Chunk
from ..schema.projector import ProjectedSchema
from .prompt_builder import PromptBuilder
from .entity_extractor import ExtractedEntity

logger = logging.getLogger(__name__)


@dataclass
class ExtractedRelation:
    """抽取出的关系"""
    id: str
    subject: str           # 主语实体名称
    predicate: str         # 关系名称（中文）
    predicate_en: str      # 关系英文名
    object: str            # 宾语实体名称
    evidence: str = ""
    source_chunk: str = ""


class RelationExtractor:
    """Schema-driven 关系抽取器"""

    def __init__(self, llm: BaseLLM, prompt_builder: PromptBuilder, max_retries: int = 2):
        self.llm = llm
        self.prompt_builder = prompt_builder
        self.max_retries = max_retries

    def extract_from_chunk(
        self,
        chunk: Chunk,
        entities: list[ExtractedEntity],
        projected_schema: ProjectedSchema,
    ) -> list[ExtractedRelation]:
        """从单个 chunk 中抽取关系"""
        t = chunk.text.strip()
        if len(t) < 100 or not entities:
            return []
        entities_json = [
            {"name": e.name, "type": e.type}
            for e in entities if e.name
        ]

        messages = self.prompt_builder.build_relation_prompt(
            schema=projected_schema,
            entities_json=entities_json,
            chunk_text=chunk.text,
            chunk_id=chunk.id,
        )

        for attempt in range(self.max_retries + 1):
            result = self.llm.extract_json(messages)
            if result and isinstance(result, dict) and "relations" in result:
                return self._parse_relations(result["relations"], chunk.id)
            if result and isinstance(result, list):
                return self._parse_relations(result, chunk.id)
            logger.warning(
                "关系抽取返回格式异常 (chunk=%s, attempt=%d/%d)",
                chunk.id, attempt + 1, self.max_retries + 1,
            )

        logger.error("关系抽取失败: chunk=%s", chunk.id)
        return []

    def extract_from_chunks(
        self,
        chunks: list[Chunk],
        all_entities: list[ExtractedEntity],
        projected_schema: ProjectedSchema,
    ) -> list[ExtractedRelation]:
        """从多个 chunks 中抽取关系并合并"""
        all_relations: list[ExtractedRelation] = []
        entity_names = {e.name for e in all_entities}

        for i, chunk in enumerate(chunks):
            logger.info("关系抽取: chunk %d/%d (%s)", i + 1, len(chunks), chunk.id)
            chunk_entities = [
                e for e in all_entities
                if e.source_chunk == chunk.id or e.name in chunk.text
            ]
            if not chunk_entities:
                chunk_entities = all_entities

            relations = self.extract_from_chunk(chunk, chunk_entities, projected_schema)
            all_relations.extend(relations)
            logger.info("  → 抽取到 %d 个关系", len(relations))

        merged = self._merge_relations(all_relations, entity_names)
        logger.info("关系合并: %d → %d", len(all_relations), len(merged))
        return merged

    def _parse_relations(self, raw_relations: list[dict], chunk_id: str) -> list[ExtractedRelation]:
        relations: list[ExtractedRelation] = []
        for raw in raw_relations:
            if not isinstance(raw, dict):
                continue
            try:
                relations.append(ExtractedRelation(
                    id=raw.get("id", f"r_{len(relations):03d}"),
                    subject=raw.get("subject", ""),
                    predicate=raw.get("predicate", ""),
                    predicate_en=raw.get("predicate_en", ""),
                    object=raw.get("object", ""),
                    evidence=raw.get("evidence", ""),
                    source_chunk=chunk_id,
                ))
            except Exception as e:
                logger.warning("解析关系失败: %s - %s", raw, e)
        return relations

    def _merge_relations(
        self,
        relations: list[ExtractedRelation],
        valid_entity_names: set[str],
    ) -> list[ExtractedRelation]:
        """去重、规范化实体名、验证实体引用有效性"""
        import re
        seen: set[str] = set()
        merged: list[ExtractedRelation] = []

        def canon(name: str | None) -> str:
            if not name:
                return ""
            s = name.strip()
            if re.match(r'^[A-Za-z]{1,4}\d', s) and s.endswith("\u4e95"):
                s = s[:-1]
            return s

        canon_names = {canon(n) for n in valid_entity_names}

        for r in relations:
            r.subject = canon(r.subject)
            r.object = canon(r.object)

            key = f"{r.subject}||{r.predicate}||{r.object}"
            if key in seen:
                continue
            seen.add(key)

            subj_ok = any(r.subject in name or name in r.subject for name in canon_names)
            obj_ok = any(r.object in name or name in r.object for name in canon_names)

            if not subj_ok and not obj_ok:
                logger.debug("relation skipped (entities not found): %s", key)
                continue

            r.id = f"r_{len(merged):03d}"
            merged.append(r)

        return merged
