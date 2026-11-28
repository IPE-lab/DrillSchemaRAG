"""
图谱后处理器 - 在 SHACL 验证前对知识图谱进行规则化修复。

三层后处理:
  Layer 1: 垃圾实体过滤 + 共指消解 + domain/range 自动重映射
  Layer 2: 置信度评分
  Layer 3: 标记 validation_status（由 validator 填充）

设计原则:
  - 不丢弃任何数据，只做标记（confidence, validation_status）
  - 可修复的自动修复（subject/object 交换、共指替换）
  - 不可修复的降低 confidence 并标注 issue
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field

from .models import KnowledgeGraph, Entity, Triple

logger = logging.getLogger(__name__)

GARBAGE_PATTERNS: list[re.Pattern] = [
    re.compile(r'^\d[\d\-/]{6,}$'),                    # 纯数字/电话号码
    re.compile(r'总监|经理|工程师|技术员|施工队'),       # 人员角色
    re.compile(r'^-?\d+\.?\d*m?～-?\d+\.?\d*m?$'),      # 深度区间
    re.compile(r'^\d+\.?\d*$'),                         # 纯数字
    re.compile(r'^\d+m$'),                              # 纯深度值
    re.compile(r'^(钻井工程|完钻井深|地层底深|设计井深|井身质量|钻井液密度|开次序号)$'),
    re.compile(r'^(通井|中完|固井作业|钻进作业|起下钻|短起下|循环)$'),
    re.compile(r'^(井段\(m\)|高压层)$'),
]

COREFERENCE_PRONOUNS = {"本井", "该井", "目标井", "设计井"}

FORMATION_NAMES: set[str] = set()  # No corpus-specific formation lexicon is distributed.

RELATION_DOMAIN_RANGE: dict[str, tuple[set[str], set[str]]] = {
    "包含井段":     ({"Well"}, {"WellSection"}),
    "包含套管":     ({"WellSection"}, {"Casing"}),
    "钻遇地层":     ({"WellSection"}, {"Formation"}),
    "钻遇断层":     ({"WellSection"}, {"Fault"}),
    "使用钻井液":   ({"WellSection"}, {"DrillingFluid"}),
    "使用钻头":     ({"WellSection"}, {"DrillBit"}),
    "目的层":       ({"Well"}, {"Formation"}),
    "具有缓解措施": ({"Risk"}, {"SafetyMeasure"}),
    "具有应急程序": ({"Risk"}, {"EmergencyProcedure"}),
    "存在风险":     ({"Operation", "WellSection"}, {"Risk"}),
    "hasSection":            ({"Well"}, {"WellSection"}),
    "hasCasing":             ({"WellSection"}, {"Casing"}),
    "hasFormation":          ({"WellSection"}, {"Formation"}),
    "encountersFault":       ({"WellSection"}, {"Fault"}),
    "usesDrillingFluid":     ({"WellSection"}, {"DrillingFluid"}),
    "hasMitigation":         ({"Risk"}, {"SafetyMeasure"}),
    "hasEmergencyProcedure": ({"Risk"}, {"EmergencyProcedure"}),
}


@dataclass
class PostProcessReport:
    garbage_filtered: int = 0
    type_corrected: int = 0
    coreference_resolved: int = 0
    domain_range_remapped: int = 0
    swapped_triples: int = 0
    confidence_degraded: int = 0

    def summary(self) -> str:
        return (
            f"PostProcess: {self.garbage_filtered} garbage, "
            f"{self.type_corrected} type-fix, "
            f"{self.coreference_resolved} coref, "
            f"{self.domain_range_remapped} remap, "
            f"{self.swapped_triples} swapped, "
            f"{self.confidence_degraded} degraded"
        )


class PostProcessor:
    """图谱后处理器，在 validator 之前执行"""

    def process(self, kg: KnowledgeGraph) -> PostProcessReport:
        report = PostProcessReport()

        main_well = self._detect_main_well(kg)

        self._filter_garbage_entities(kg, report)
        self._fix_entity_types(kg, report)
        if main_well:
            self._resolve_coreference(kg, main_well, report)

        entity_type_map = {e.name: e.type for e in kg.entities}
        self._remap_domain_range(kg, entity_type_map, report)
        self._score_confidence(kg, entity_type_map, report)

        logger.info("后处理完成: %s", report.summary())
        return report

    # ----------------------------------------------------------------
    # 主体井检测
    # ----------------------------------------------------------------

    @staticmethod
    def _detect_main_well(kg: KnowledgeGraph) -> str | None:
        """找到文档的主体 Well (属性最多 / 三元组最多的 Well)"""
        wells = [e for e in kg.entities if e.type == "Well"]
        if not wells:
            return None

        triple_count = {}
        for t in kg.triples:
            for name in (t.subject, t.object):
                triple_count[name] = triple_count.get(name, 0) + 1

        def well_score(e: Entity) -> float:
            return len(e.properties) * 2 + triple_count.get(e.name, 0)

        best = max(wells, key=well_score)
        logger.info("主体井检测: %s (props=%d, triples=%d)",
                     best.name, len(best.properties), triple_count.get(best.name, 0))
        return best.name

    # ----------------------------------------------------------------
    # Layer 1a: 垃圾实体过滤
    # ----------------------------------------------------------------

    def _filter_garbage_entities(self, kg: KnowledgeGraph, report: PostProcessReport) -> None:
        for entity in kg.entities:
            if self._is_garbage(entity):
                entity.confidence = 0.1
                entity.validation_status = "error"
                entity.validation_issues.append("garbage_entity")
                report.garbage_filtered += 1
                logger.debug("垃圾实体: %s (%s)", entity.name, entity.type)

    @staticmethod
    def _is_garbage(entity: Entity) -> bool:
        name = entity.name.strip()
        if not name or len(name) < 2:
            return True
        for pat in GARBAGE_PATTERNS:
            if pat.search(name):
                return True
        if entity.type == "Well" and not re.search(r'[A-Z]', name) and name not in COREFERENCE_PRONOUNS:
            if not entity.properties.get("井名"):
                return True
        return False

    # ----------------------------------------------------------------
    # Layer 1a-2: 实体类型纠正
    # ----------------------------------------------------------------

    def _fix_entity_types(self, kg: KnowledgeGraph, report: PostProcessReport) -> None:
        """纠正常见的实体类型错误（如地层名被识别为WellSection）"""
        for entity in kg.entities:
            if entity.validation_status == "error":
                continue

            old_type = entity.type

            # 地层名被误识别为 WellSection
            if entity.type == "WellSection":
                for fm_name in FORMATION_NAMES:
                    if fm_name in entity.name:
                        entity.type = "Formation"
                        break
                if entity.type == "Formation":
                    entity.validation_status = "remapped"
                    entity.validation_issues.append(f"type_fix:{old_type}→Formation")
                    report.type_corrected += 1
                    continue

            # 固井作业被识别为 Casing
            if entity.type == "Casing" and "固井" in entity.name:
                entity.type = "CementingOperation"
                entity.validation_status = "remapped"
                entity.validation_issues.append(f"type_fix:{old_type}→CementingOperation")
                report.type_corrected += 1

    # ----------------------------------------------------------------
    # Layer 1b: 共指消解
    # ----------------------------------------------------------------

    def _resolve_coreference(
        self, kg: KnowledgeGraph, main_well: str, report: PostProcessReport
    ) -> None:
        coref_map: dict[str, str] = {}
        for entity in kg.entities:
            if entity.name in COREFERENCE_PRONOUNS and entity.type == "Well":
                coref_map[entity.name] = main_well
                entity.validation_status = "remapped"
                entity.validation_issues.append(f"coreference→{main_well}")

        if not coref_map:
            return

        remove_ids = set()
        for entity in kg.entities:
            if entity.name in coref_map:
                target = coref_map[entity.name]
                main_entity = kg.get_entity(target)
                if main_entity:
                    for k, v in entity.properties.items():
                        if v and (k not in main_entity.properties or not main_entity.properties[k]):
                            main_entity.properties[k] = v
                    remove_ids.add(entity.id)
                    report.coreference_resolved += 1

        kg.entities = [e for e in kg.entities if e.id not in remove_ids]

        for triple in kg.triples:
            if triple.subject in coref_map:
                old = triple.subject
                triple.subject = coref_map[old]
                triple.validation_issues.append(f"coref_subject:{old}→{triple.subject}")
            if triple.object in coref_map:
                old = triple.object
                triple.object = coref_map[old]
                triple.validation_issues.append(f"coref_object:{old}→{triple.object}")

    # ----------------------------------------------------------------
    # Layer 1c: Domain/Range 自动重映射
    # ----------------------------------------------------------------

    def _remap_domain_range(
        self,
        kg: KnowledgeGraph,
        entity_type_map: dict[str, str],
        report: PostProcessReport,
    ) -> None:
        section_entities = [
            e for e in kg.entities if e.type == "WellSection" and e.confidence > 0.3
        ]

        for triple in kg.relation_triples:
            constraint = RELATION_DOMAIN_RANGE.get(triple.predicate)
            if not constraint:
                constraint = RELATION_DOMAIN_RANGE.get(triple.predicate_en)
            if not constraint:
                continue

            valid_domains, valid_ranges = constraint
            subj_type = entity_type_map.get(triple.subject, "")
            obj_type = entity_type_map.get(triple.object, "")

            if subj_type and obj_type:
                if (subj_type in valid_ranges and obj_type in valid_domains
                        and subj_type not in valid_domains and obj_type not in valid_ranges):
                    triple.subject, triple.object = triple.object, triple.subject
                    triple.validation_status = "remapped"
                    triple.validation_issues.append("swapped_subject_object")
                    report.swapped_triples += 1
                    continue

            if subj_type and subj_type not in valid_domains:
                if subj_type == "Well" and "WellSection" in valid_domains and section_entities:
                    best_section = self._find_best_section(
                        triple, section_entities, kg
                    )
                    if best_section:
                        old_subj = triple.subject
                        triple.subject = best_section.name
                        triple.validation_status = "remapped"
                        triple.validation_issues.append(
                            f"domain_remap:{old_subj}({subj_type})→{best_section.name}(WellSection)"
                        )
                        report.domain_range_remapped += 1
                        continue

                triple.confidence *= 0.5
                triple.validation_issues.append(
                    f"domain_violation:{triple.subject}({subj_type}) not in {valid_domains}"
                )
                report.confidence_degraded += 1

            if obj_type and obj_type not in valid_ranges:
                triple.confidence *= 0.5
                triple.validation_issues.append(
                    f"range_violation:{triple.object}({obj_type}) not in {valid_ranges}"
                )
                report.confidence_degraded += 1

    def _find_best_section(
        self, triple: Triple, sections: list[Entity], kg: KnowledgeGraph
    ) -> Entity | None:
        """为一个 domain 违规三元组找到最合适的 WellSection 替代主语"""
        obj_name = triple.object
        evidence = triple.evidence or ""

        for sec in sections:
            sec_name = sec.name
            if sec_name in evidence:
                return sec
            phase = sec.phase or ""
            if phase and phase in evidence:
                return sec

        for sec in sections:
            for t in kg.triples:
                if t.subject == sec.name and t.object == obj_name:
                    return sec
                if t.object == sec.name and t.subject == obj_name:
                    return sec

        return sections[0] if len(sections) == 1 else None

    # ----------------------------------------------------------------
    # Layer 2: 置信度评分
    # ----------------------------------------------------------------

    def _score_confidence(
        self,
        kg: KnowledgeGraph,
        entity_type_map: dict[str, str],
        report: PostProcessReport,
    ) -> None:
        entity_name_set = {e.name for e in kg.entities}

        for entity in kg.entities:
            if entity.validation_status == "error":
                continue
            score = 1.0
            if not entity.properties:
                score *= 0.7
            if not entity.evidence or len(entity.evidence) < 10:
                score *= 0.8
            entity.confidence = round(score, 2)

        for triple in kg.triples:
            if triple.validation_status in ("error",):
                continue
            score = triple.confidence
            if triple.subject not in entity_name_set:
                score *= 0.3
                triple.validation_issues.append("subject_not_in_entities")
            if triple.triple_type == "relation" and triple.object not in entity_name_set:
                score *= 0.3
                triple.validation_issues.append("object_not_in_entities")
            if not triple.evidence:
                score *= 0.8
            triple.confidence = round(score, 2)
