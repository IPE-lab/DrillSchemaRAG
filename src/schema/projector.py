"""
Schema Projector - 根据文档内容选择相关的 Schema 子图。

支持两种投影模式:
  1. 文档级投影 (document-level): 对整个文档做一次投影（原有模式）
  2. Chunk 级自适应投影 (chunk-adaptive): 根据每个 chunk 的章节类型和内容
     动态选择不同的 Schema 子图。表格 chunk 投影结构类 Schema，
     风险章节投影安全类 Schema，钻井液章节投影材料类 Schema。

Chunk 级自适应投影原理:
  每个 chunk 携带元数据 (section, chunk_type)，Projector 根据：
  (1) 章节名 → 预定义的 Schema 分区映射
  (2) chunk 内关键词 → 动态补充
  (3) 领域嵌入相似度 → 精细排序（可选）
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Protocol

from ..llm.base import BaseLLM
from .models import OntologySchema, EntityType, Relation, Constraint

logger = logging.getLogger(__name__)


class EmbeddingFunc(Protocol):
    def embed(self, texts: list[str]) -> list[list[float]]:
        ...


@dataclass
class ProjectedSchema:
    """投影后的局部 Schema 子图"""
    entity_types: list[EntityType] = field(default_factory=list)
    relations: list[Relation] = field(default_factory=list)
    constraints: list[Constraint] = field(default_factory=list)
    projection_mode: str = "document"   # document | chunk_adaptive

    def summary(self) -> str:
        return (
            f"ProjectedSchema[{self.projection_mode}]: "
            f"{len(self.entity_types)} entity types, "
            f"{len(self.relations)} relations, "
            f"{len(self.constraints)} constraints"
        )


# ================================================================
# 章节名 → Schema 分区映射表 (Chunk-Adaptive 投影的核心)
# ================================================================

SECTION_SCHEMA_MAP: dict[str, set[str]] = {
    # 基本数据
    "基本数据": {"Well", "Platform", "Organization"},
    "井名": {"Well"},
    # 地质
    "地质": {"Formation", "Fault", "Structure", "PressureSystem", "Fluid", "Reservoir"},
    "构造": {"Structure", "Formation"},
    "地层": {"Formation"},
    "压力": {"PressureSystem", "Formation"},
    "断层": {"Fault"},
    # 井身结构 + 套管
    "井身结构": {"WellSection", "Casing", "Borehole", "Well"},
    "套管": {"Casing", "WellSection", "CasingAccessory"},
    "井眼": {"WellSection", "Borehole", "Casing"},
    # 钻头 + 钻具
    "钻头": {"DrillBit", "WellSection"},
    "钻具": {"DrillString", "WellSection"},
    # 钻井液
    "钻井液": {"DrillingFluid", "DrillingFluidAdditive", "WellSection"},
    # 固井
    "固井": {"CementingOperation", "CementSlurry", "Casing", "WellSection"},
    # 水力参数 / 摩阻
    "水力参数": {"HydraulicParameter", "WellSection"},
    "摩阻": {"WellSection", "Parameter"},
    # 井控
    "井控": {"BOPStack", "Wellhead", "WellControlEquipment", "PressureTest"},
    "防喷器": {"BOPStack", "Wellhead"},
    "试压": {"PressureTest", "BOPStack", "Casing"},
    # 地漏试验
    "地漏": {"LOTTest", "WellSection"},
    # 作业程序
    "钻井作业": {"Operation", "WellSection", "DrillingOperation"},
    "一开": {"WellSection", "Casing", "Operation"},
    "二开": {"WellSection", "Casing", "Operation"},
    "三开": {"WellSection", "Casing", "Operation"},
    "四开": {"WellSection", "Casing", "Operation"},
    "五开": {"WellSection", "Operation"},
    "弃井": {"AbandonmentOperation", "Operation"},
    # 质量
    "质量": {"QualityRequirement", "WellSection"},
    # 进度
    "进度": {"Operation"},
    # 材料
    "材料": {"Material", "WellSection"},
    # 风险
    "风险": {"Risk", "SafetyMeasure", "Operation"},
    # 安全 / HSE
    "安全": {"SafetyMeasure", "Risk", "PPERequirement"},
    "环保": {"SafetyMeasure"},
    "防卡": {"SafetyMeasure", "Risk"},
    "防漏": {"SafetyMeasure", "Risk"},
    "防塌": {"SafetyMeasure", "Risk"},
    "H2S": {"SafetyMeasure", "Risk", "EmergencyProcedure"},
    "硫化氢": {"SafetyMeasure", "Risk", "EmergencyProcedure"},
    # 应急
    "应急": {"EmergencyProcedure", "Risk"},
    "井喷": {"EmergencyProcedure", "Risk"},
    "溢油": {"EmergencyProcedure"},
    # 测井
    "测井": {"LoggingOperation", "WellSection"},
    "录井": {"LoggingOperation", "WellSection"},
}

CORE_TYPES = {"Well", "WellSection"}

PROJECTION_PROMPT = """你是一名钻井工程本体专家。下面给出一段钻井设计文档的片段和一份 ontology schema 实体类型列表。

请判断这段文档中涉及哪些实体类型，只返回相关的实体类型名称列表（JSON 数组格式）。

## 可选的实体类型
{entity_list}

## 文档片段
{text_snippet}

## 输出要求
请以 JSON 数组格式返回相关的实体类型英文名称，例如:
["Well", "WellSection", "Casing"]

只返回 JSON 数组，不要其他内容。"""


class SchemaProjector:
    """
    Schema 投影器，支持文档级和 Chunk 级自适应投影。

    chunk_adaptive 模式利用 chunk 的元数据（章节名、类型）
    动态投影不同的 Schema 子图，使每个 chunk 获得最相关的
    Schema 约束，减少 prompt 噪音，提高抽取精度。
    """

    def __init__(
        self,
        full_schema: OntologySchema,
        llm: BaseLLM | None = None,
        embedding_fn: EmbeddingFunc | None = None,
        mode: str = "chunk_adaptive",  # document | chunk_adaptive | llm
    ):
        self.full_schema = full_schema
        self.llm = llm
        self.embedding_fn = embedding_fn
        self.mode = mode
        self._cache: dict[str, ProjectedSchema] = {}

    def project_for_chunk(
        self,
        chunk_text: str,
        section: str = "",
        chunk_type: str = "",
    ) -> ProjectedSchema:
        """为单个 chunk 投影相关 Schema"""
        if self.mode == "chunk_adaptive":
            return self._adaptive_project(chunk_text, section, chunk_type)
        elif self.mode == "llm" and self.llm:
            return self._llm_project(chunk_text)
        return self._keyword_project(chunk_text)

    def project_for_document(self, doc_text: str) -> ProjectedSchema:
        """为整个文档投影（兼容旧接口）"""
        snippet = doc_text[:3000]
        if self.mode == "llm" and self.llm:
            return self._llm_project(snippet)
        return self._keyword_project(snippet)

    # ================================================================
    # Chunk 级自适应投影 (核心创新)
    # ================================================================

    def _adaptive_project(
        self,
        chunk_text: str,
        section: str,
        chunk_type: str,
    ) -> ProjectedSchema:
        """
        Chunk 级自适应投影:
        1. 章节名匹配 → 获取预定义的 Schema 分区
        2. 文本关键词 → 动态补充遗漏的类型
        3. 合并核心类型
        """
        cache_key = f"{section}::{chunk_type}"
        if cache_key in self._cache:
            return self._cache[cache_key]

        selected: set[str] = set(CORE_TYPES)

        # Step 1: 章节名匹配
        section_lower = section.lower() if section else ""
        for pattern, types in SECTION_SCHEMA_MAP.items():
            if pattern in section_lower or pattern in chunk_text[:200]:
                selected.update(types)

        # Step 2: 文本关键词补充
        keyword_types = self._keyword_scan(chunk_text)
        selected.update(keyword_types)

        # Step 3: 如果是表格类型，倾向于结构类实体
        if chunk_type == "table":
            table_boost = {"WellSection", "Casing", "Formation", "DrillingFluid", "DrillBit", "Parameter"}
            text_sample = chunk_text[:300]
            for t in table_boost:
                entity_type = self.full_schema.get_entity_type(t)
                if entity_type:
                    if entity_type.name in text_sample or t in text_sample:
                        selected.add(t)

        proj = self._build_projected(selected)
        proj.projection_mode = "chunk_adaptive"
        self._cache[cache_key] = proj
        return proj

    def _keyword_scan(self, text: str) -> set[str]:
        """快速关键词扫描，补充章节映射可能遗漏的类型"""
        found: set[str] = set()
        sample = text[:500]

        keyword_map = {
            "套管": "Casing", "钢级": "Casing", "扣型": "Casing",
            "钻井液": "DrillingFluid", "密度": "DrillingFluid", "粘度": "DrillingFluid",
            "PDC": "DrillBit", "牙轮": "DrillBit", "钻头": "DrillBit",
            "水泥": "CementSlurry", "固井": "CementingOperation",
            "防喷器": "BOPStack", "闸板": "BOPStack",
            "风险": "Risk", "安全措施": "SafetyMeasure",
            "应急": "EmergencyProcedure",
            "断层": "Fault", "地层": "Formation",
            "压力系数": "PressureSystem",
            "试压": "PressureTest",
        }

        for kw, etype in keyword_map.items():
            if kw in sample:
                found.add(etype)

        return found

    # ================================================================
    # 原有投影模式
    # ================================================================

    def _llm_project(self, text: str) -> ProjectedSchema:
        entity_list = "\n".join(
            f"- {et.name_en} ({et.name})" for et in self.full_schema.entity_types
        )
        prompt = PROJECTION_PROMPT.format(entity_list=entity_list, text_snippet=text[:2000])
        messages = [{"role": "user", "content": prompt}]

        result = self.llm.extract_json(messages)
        if not isinstance(result, list):
            logger.warning("Schema Projection LLM 返回非数组，回退到关键词投影")
            return self._keyword_project(text)

        selected_names = set(result)
        return self._build_projected(selected_names)

    def _keyword_project(self, text: str) -> ProjectedSchema:
        selected_names: set[str] = set()
        for et in self.full_schema.entity_types:
            keywords = [et.name, et.name_en]
            for kw in keywords:
                if kw and len(kw) > 1 and kw in text:
                    selected_names.add(et.name_en)
                    break

        core = {"Well", "WellSection", "Casing", "Formation", "DrillingFluid", "Operation", "Risk"}
        selected_names.update(core)
        return self._build_projected(selected_names)

    def _build_projected(self, selected_names: set[str]) -> ProjectedSchema:
        sel_entities = [
            et for et in self.full_schema.entity_types
            if et.name_en in selected_names or et.name in selected_names
        ]
        sel_entity_uris = {et.uri for et in sel_entities}

        sel_relations = [
            r for r in self.full_schema.relations
            if r.domain in sel_entity_uris or r.range in sel_entity_uris
        ]

        sel_constraints = [
            c for c in self.full_schema.constraints
            if c.target_class in sel_entity_uris
        ]

        return ProjectedSchema(
            entity_types=sel_entities,
            relations=sel_relations,
            constraints=sel_constraints,
        )
