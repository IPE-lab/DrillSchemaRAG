"""
跨 Chunk 关系补全器 (Schema-Guided Cross-Chunk Relation Completion)

解决的问题:
  单 chunk 内抽取会遗漏两端实体分布在不同 chunk 中的关系。
  例如: chunk_A 提到 "四开井段(8-1/2″)"，chunk_B 提到 "PEM钻井液，密度1.40-1.54"
  两个 chunk 之间的关系 (四开井段, 使用钻井液, PEM钻井液) 无法被单 chunk 抽取器发现。

方法:
  Phase 1: 收集所有已抽取的实体（来自 EntityExtractor）
  Phase 2: 遍历 Schema 中的关系定义，找出所有 "可能但尚未抽取" 的关系
  Phase 3: 对候选关系，用属性匹配 + LLM 验证来确认

属性匹配规则 (Schema-Driven):
  - WellSection ↔ DrillingFluid: 通过井段范围/井眼尺寸匹配
  - WellSection ↔ DrillBit: 通过井眼尺寸匹配
  - WellSection ↔ Formation: 通过深度范围匹配
  - WellSection ↔ Casing: 通过井眼尺寸/套管尺寸匹配
  - Risk ↔ SafetyMeasure: 通过风险描述中提及的措施匹配
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass

from ..llm.base import BaseLLM
from ..schema.models import Relation
from ..schema.projector import ProjectedSchema
from .entity_extractor import ExtractedEntity
from .relation_extractor import ExtractedRelation

logger = logging.getLogger(__name__)


@dataclass
class CandidateRelation:
    """候选跨 chunk 关系"""
    subject: ExtractedEntity
    predicate: Relation
    object: ExtractedEntity
    confidence: float           # 匹配置信度 [0, 1]
    match_reason: str           # 匹配依据


# 井眼尺寸到开次的映射
BOREHOLE_TO_SECTION = {
    "30": "一开", "16": "二开", "12-1/4": "三开", "12.25": "三开",
    "8-1/2": "四开", "8.5": "四开", "6": "五开",
}

SECTION_TO_BOREHOLE = {
    "一开": "30", "二开": "16", "三开": "12-1/4",
    "四开": "8-1/2", "五开": "6",
    "FirstSection": "30", "SecondSection": "16", "ThirdSection": "12-1/4",
    "FourthSection": "8-1/2", "FifthSection": "6",
}


class CrossChunkLinker:
    """
    跨 Chunk 关系补全器。

    在实体抽取和 chunk 内关系抽取完成后运行，
    基于 Schema 关系定义和属性匹配规则补全跨 chunk 的关系。
    """

    def __init__(self, llm: BaseLLM | None = None, confidence_threshold: float = 0.6):
        self.llm = llm
        self.confidence_threshold = confidence_threshold

    def complete_relations(
        self,
        entities: list[ExtractedEntity],
        existing_relations: list[ExtractedRelation],
        schema: ProjectedSchema,
    ) -> list[ExtractedRelation]:
        """
        补全跨 chunk 关系。返回新发现的关系列表。
        """
        existing_keys = {
            f"{r.subject}||{r.predicate}||{r.object}" for r in existing_relations
        }
        for r in existing_relations:
            existing_keys.add(f"{r.subject}||{r.predicate_en}||{r.object}")

        self._main_well = self._detect_main_well(entities)

        entity_by_type: dict[str, list[ExtractedEntity]] = {}
        for e in entities:
            if e.type not in entity_by_type:
                entity_by_type[e.type] = []
            entity_by_type[e.type].append(e)

        candidates: list[CandidateRelation] = []

        for rel in schema.relations:
            domain_type = rel.domain.replace("dro:", "")
            range_type = rel.range.replace("dro:", "")

            domain_entities = entity_by_type.get(domain_type, [])
            range_entities = entity_by_type.get(range_type, [])

            if not domain_entities or not range_entities:
                continue

            for de in domain_entities:
                for re_ in range_entities:
                    key1 = f"{de.name}||{rel.name}||{re_.name}"
                    key2 = f"{de.name}||{rel.uri.replace('dro:', '')}||{re_.name}"
                    if key1 in existing_keys or key2 in existing_keys:
                        continue

                    confidence, reason = self._compute_match_confidence(de, re_, rel)
                    if confidence >= self.confidence_threshold:
                        candidates.append(CandidateRelation(
                            subject=de, predicate=rel, object=re_,
                            confidence=confidence, match_reason=reason,
                        ))

        candidates.sort(key=lambda c: c.confidence, reverse=True)

        if self.llm and candidates:
            candidates = self._llm_verify(candidates)

        new_relations: list[ExtractedRelation] = []
        for i, cand in enumerate(candidates):
            new_relations.append(ExtractedRelation(
                id=f"xr_{i:03d}",
                subject=cand.subject.name,
                predicate=cand.predicate.name,
                predicate_en=cand.predicate.uri.replace("dro:", ""),
                object=cand.object.name,
                evidence=f"[cross-chunk, confidence={cand.confidence:.2f}] {cand.match_reason}",
                source_chunk="cross_chunk",
            ))

        logger.info(
            "跨 Chunk 关系补全: %d 候选 → %d 新关系 (阈值 %.2f)",
            len(candidates), len(new_relations), self.confidence_threshold,
        )
        return new_relations

    def _compute_match_confidence(
        self,
        subject: ExtractedEntity,
        obj: ExtractedEntity,
        relation: Relation,
    ) -> tuple[float, str]:
        """
        计算两个实体之间存在指定关系的置信度。
        基于属性匹配规则。
        """
        rel_name = relation.uri.replace("dro:", "")

        # WellSection ↔ Casing: 通过命名中的尺寸匹配
        if rel_name in ("hasCasing", "包含套管"):
            return self._match_section_casing(subject, obj)

        # WellSection ↔ DrillingFluid: 通过井段范围匹配
        if rel_name in ("usesDrillingFluid", "使用钻井液"):
            return self._match_section_fluid(subject, obj)

        # WellSection ↔ DrillBit: 通过井眼尺寸匹配
        if rel_name in ("usesDrillBit", "使用钻头"):
            return self._match_section_bit(subject, obj)

        # WellSection ↔ Formation: 通过深度范围匹配
        if rel_name in ("hasFormation", "钻遇地层"):
            return self._match_section_formation(subject, obj)

        # Risk ↔ SafetyMeasure: 通过文本关联匹配
        if rel_name in ("hasMitigation", "具有缓解措施"):
            return self._match_risk_measure(subject, obj)

        # Well ↔ WellSection: 只关联主体井
        if rel_name in ("hasSection", "包含井段"):
            if self._main_well and subject.name == self._main_well:
                return (0.9, f"主体井{subject.name}与井段关联")
            return (0.0, "")

        return (0.0, "")

    def _match_section_casing(self, section: ExtractedEntity, casing: ExtractedEntity) -> tuple[float, str]:
        section_size = self._extract_borehole_size(section)
        casing_size = self._extract_casing_size(casing)

        size_pairs = {
            "30": "24", "16": "13-3/8", "12-1/4": "9-5/8", "8-1/2": "7",
        }

        if section_size and casing_size:
            expected_casing = size_pairs.get(section_size, "")
            if expected_casing and expected_casing in casing_size:
                return (0.95, f"井眼{section_size}\"对应套管{casing_size}")
        return (0.0, "")

    def _match_section_fluid(self, section: ExtractedEntity, fluid: ExtractedEntity) -> tuple[float, str]:
        section_name = section.name
        fluid_props = fluid.properties

        section_borehole = self._extract_borehole_size(section)
        fluid_section = fluid_props.get("适用井段", "") or fluid_props.get("井段", "")

        if section_borehole and section_borehole in fluid_section:
            return (0.9, f"钻井液适用井段包含{section_borehole}\"")

        for key in SECTION_TO_BOREHOLE:
            if key in section_name:
                bh = SECTION_TO_BOREHOLE[key]
                if bh in fluid_section or bh in str(fluid_props):
                    return (0.8, f"{key}匹配到钻井液中的{bh}\"")

        return (0.0, "")

    def _match_section_bit(self, section: ExtractedEntity, bit: ExtractedEntity) -> tuple[float, str]:
        section_borehole = self._extract_borehole_size(section)
        bit_name = bit.name

        if section_borehole and section_borehole in bit_name:
            return (0.9, f"钻头尺寸{section_borehole}\"匹配井眼")

        return (0.0, "")

    def _match_section_formation(self, section: ExtractedEntity, formation: ExtractedEntity) -> tuple[float, str]:
        section_td = self._extract_depth(section.properties.get("井段终深", ""))
        section_top = self._extract_depth(section.properties.get("井段起始深度", "0"))

        fm_top = self._extract_depth(formation.properties.get("地层顶深", formation.properties.get("预测顶深", "")))
        fm_bottom = self._extract_depth(formation.properties.get("地层底深", formation.properties.get("预测底深", "")))

        if section_td > 0 and fm_bottom > 0:
            if fm_top <= section_td and fm_bottom >= section_top:
                return (0.8, f"地层深度{fm_top}-{fm_bottom}m在井段范围内")

        return (0.0, "")

    def _match_risk_measure(self, risk: ExtractedEntity, measure: ExtractedEntity) -> tuple[float, str]:
        risk_desc = risk.properties.get("风险描述", "") + risk.name
        measure_desc = measure.properties.get("措施描述", "") + measure.name

        keywords_overlap = 0
        risk_words = set(re.findall(r'[\u4e00-\u9fff]+', risk_desc))
        measure_words = set(re.findall(r'[\u4e00-\u9fff]+', measure_desc))

        common = risk_words & measure_words
        if len(common) >= 2:
            return (0.7, f"风险与措施共享关键词: {','.join(list(common)[:3])}")

        if any(kw in measure_desc for kw in ["漏", "涌", "H2S", "卡钻", "井塌"]):
            if any(kw in risk_desc for kw in ["漏", "涌", "H2S", "卡钻", "井塌"]):
                return (0.65, "风险类型与措施类型匹配")

        return (0.0, "")

    @staticmethod
    def _detect_main_well(entities: list[ExtractedEntity]) -> str:
        """找到文档的主体 Well（属性最多的 Well 实体）"""
        wells = [e for e in entities if e.type == "Well"]
        if not wells:
            return ""
        best = max(wells, key=lambda e: len(e.properties))
        return best.name

    @staticmethod
    def _extract_borehole_size(entity: ExtractedEntity) -> str:
        size_str = entity.properties.get("井眼尺寸", "") or entity.properties.get("井眼", "")
        for name_key, bh in SECTION_TO_BOREHOLE.items():
            if name_key in entity.name:
                return bh
        match = re.search(r'(\d+(?:-\d+/\d+)?)\s*(?:in|inch|")', size_str)
        return match.group(1) if match else ""

    @staticmethod
    def _extract_casing_size(entity: ExtractedEntity) -> str:
        size_str = entity.properties.get("套管尺寸", "") or entity.name
        match = re.search(r'(\d+(?:-\d+/\d+)?)', size_str)
        return match.group(1) if match else ""

    @staticmethod
    def _extract_depth(depth_str: str) -> float:
        if not depth_str:
            return 0.0
        match = re.search(r'([\d.]+)', str(depth_str))
        return float(match.group(1)) if match else 0.0

    def _llm_verify(self, candidates: list[CandidateRelation]) -> list[CandidateRelation]:
        """用 LLM 验证候选关系的合理性"""
        if not self.llm:
            return candidates

        batch_text = "请判断以下候选关系是否合理，返回合理关系的序号列表(JSON数组):\n\n"
        for i, c in enumerate(candidates[:20]):
            batch_text += (
                f"{i+1}. ({c.subject.name}[{c.subject.type}], "
                f"{c.predicate.name}, "
                f"{c.object.name}[{c.object.type}]) "
                f"- 依据: {c.match_reason}\n"
            )
        batch_text += "\n只返回合理关系的序号JSON数组，如 [1, 3, 5]:"

        messages = [
            {"role": "system", "content": "你是钻井工程知识图谱专家，请判断关系的合理性。"},
            {"role": "user", "content": batch_text},
        ]

        result = self.llm.extract_json(messages)
        if isinstance(result, list):
            valid_indices = {int(x) - 1 for x in result if isinstance(x, (int, float))}
            return [c for i, c in enumerate(candidates) if i in valid_indices]

        return candidates
