"""
SHACL 深度验证器 + Triple Reflection + 自动修复

五级验证体系:
  Level 1: 类型合法性     — 实体类型/关系名是否在 Schema 中
  Level 2: 结构一致性     — 关系的 domain/range 是否匹配 Schema 定义
  Level 3: 数值约束验证   — 属性值是否满足 SHACL 数值范围约束
  Level 4: Triple Reflection — LLM 判断每条三元组是否由原文证据支持 (DEG-RAG)
  Level 5: 自动修复       — 对违规项调用 LLM 回查原文并修正

核心指标:
  SCR = (通过验证的三元组数) / (总三元组数) × 100%
  Hallucination Rate = (Level 4 标记为幻觉的三元组) / (总关系三元组) × 100%
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field

from ..llm.base import BaseLLM
from ..schema.models import OntologySchema, Relation, Constraint
from .models import KnowledgeGraph, Entity, Triple

logger = logging.getLogger(__name__)


@dataclass
class ValidationIssue:
    severity: str          # error | warning | info
    level: int             # 1-4
    category: str
    message: str
    entity_name: str = ""
    triple: Triple | None = None
    auto_fixed: bool = False
    fix_detail: str = ""


@dataclass
class ValidationReport:
    issues: list[ValidationIssue] = field(default_factory=list)
    total_entities: int = 0
    total_triples: int = 0
    total_relation_triples: int = 0
    passed_entities: int = 0
    passed_triples: int = 0
    auto_fixed_count: int = 0
    hallucination_count: int = 0       # Triple Reflection 标记的幻觉数
    reflected_count: int = 0           # 经过 Reflection 检查的三元组数

    @property
    def error_count(self) -> int:
        return sum(1 for i in self.issues if i.severity == "error")

    @property
    def warning_count(self) -> int:
        return sum(1 for i in self.issues if i.severity == "warning")

    @property
    def schema_conformance_rate(self) -> float:
        """Schema Conformance Rate — 论文核心指标"""
        if self.total_triples == 0:
            return 100.0
        return (self.passed_triples / self.total_triples) * 100.0

    @property
    def entity_conformance_rate(self) -> float:
        if self.total_entities == 0:
            return 100.0
        return (self.passed_entities / self.total_entities) * 100.0

    @property
    def hallucination_rate(self) -> float:
        """Hallucination Rate — 幻觉率指标"""
        if self.total_relation_triples == 0:
            return 0.0
        return (self.hallucination_count / self.total_relation_triples) * 100.0

    def summary(self) -> str:
        parts = [
            f"SCR={self.schema_conformance_rate:.1f}%",
            f"Halluc={self.hallucination_rate:.1f}%",
            f"{self.error_count} errors",
            f"{self.warning_count} warnings",
        ]
        if self.auto_fixed_count:
            parts.append(f"{self.auto_fixed_count} auto-fixed")
        if self.reflected_count:
            parts.append(f"{self.reflected_count} reflected")
        return f"ValidationReport: {', '.join(parts)}"

    def to_dict(self) -> dict:
        return {
            "summary": self.summary(),
            "schema_conformance_rate": round(self.schema_conformance_rate, 2),
            "entity_conformance_rate": round(self.entity_conformance_rate, 2),
            "hallucination_rate": round(self.hallucination_rate, 2),
            "total_entities": self.total_entities,
            "total_triples": self.total_triples,
            "total_relation_triples": self.total_relation_triples,
            "passed_entities": self.passed_entities,
            "passed_triples": self.passed_triples,
            "hallucination_count": self.hallucination_count,
            "reflected_count": self.reflected_count,
            "auto_fixed_count": self.auto_fixed_count,
            "error_count": self.error_count,
            "warning_count": self.warning_count,
            "issues": [
                {
                    "severity": i.severity,
                    "level": i.level,
                    "category": i.category,
                    "message": i.message,
                    "auto_fixed": i.auto_fixed,
                    "fix_detail": i.fix_detail,
                }
                for i in self.issues
            ],
        }


class GraphValidator:
    """
    四级 SHACL 深度验证器。

    Level 1: 类型合法性检查
    Level 2: 关系 domain/range + 基数约束检查
    Level 3: 数值范围约束检查
    Level 4: LLM 辅助自动修复
    """

    def __init__(self, schema: OntologySchema, llm: BaseLLM | None = None):
        self.schema = schema
        self.llm = llm
        self._valid_types = (
            {et.name_en for et in schema.entity_types}
            | {et.name for et in schema.entity_types}
        )
        self._valid_relations = (
            {r.name for r in schema.relations}
            | {r.uri.replace("dro:", "") for r in schema.relations}
        )
        self._entity_type_map: dict[str, str] = {}
        self._relation_constraints: dict[str, tuple[set[str], set[str]]] = {}
        for rel in schema.relations:
            allowed = ({rel.domain.replace("dro:", "")}, {rel.range.replace("dro:", "")})
            for key in (rel.name, rel.name_en, rel.uri.replace("dro:", "")):
                if key:
                    self._relation_constraints[key] = allowed
        self._cardinality_constraints: list[dict] = []
        self._numeric_constraints: list[dict] = []
        for constraint in schema.constraints:
            prop_uri = constraint.property_path
            target = constraint.target_class.replace("dro:", "")
            relation = next((r for r in schema.relations if r.uri == prop_uri), None)
            if constraint.constraint_type in {"minCount", "maxCount"} and relation:
                self._cardinality_constraints.append({
                    "relation": relation.name, "relation_uri": relation.uri.replace("dro:", ""),
                    "subject_type": target,
                    "min" if constraint.constraint_type == "minCount" else "max": int(constraint.value),
                    "shacl_id": constraint.id,
                })
            elif constraint.constraint_type in {"minInclusive", "maxInclusive"}:
                prop_name = prop_uri.replace("dro:", "")
                for entity_type in schema.entity_types:
                    if entity_type.name_en == target:
                        prop_name = next((p.name for p in entity_type.properties if p.uri == prop_uri), prop_name)
                        break
                self._numeric_constraints.append({
                    "entity_type": target, "property": prop_name,
                    "min" if constraint.constraint_type == "minInclusive" else "max_str": float(constraint.value),
                    "shacl_id": constraint.id,
                })

    def validate(
        self,
        kg: KnowledgeGraph,
        auto_fix: bool = False,
        triple_reflection: bool = True,
    ) -> ValidationReport:
        report = ValidationReport(
            total_entities=kg.entity_count,
            total_triples=kg.triple_count,
            total_relation_triples=len(kg.relation_triples),
        )

        self._entity_type_map = {e.name: e.type for e in kg.entities}

        # Level 1: 类型合法性
        failed_entities = self._check_entity_types(kg, report)
        failed_triples_l1 = self._check_relation_types(kg, report)

        # Level 2: 结构一致性
        failed_triples_l2 = self._check_domain_range(kg, report)
        self._check_cardinality(kg, report)

        # Level 3: 数值约束
        failed_triples_l3 = self._check_numeric_constraints(kg, report)

        # Level 4: Triple Reflection (LLM 语义验证)
        failed_triples_l4: set[tuple] = set()
        if triple_reflection and self.llm:
            failed_triples_l4 = self._triple_reflection(kg, report)

        # Level 5: 自动修复
        if auto_fix and self.llm:
            self._auto_fix(kg, report)

        # 计算通过数
        all_failed_triples = failed_triples_l1 | failed_triples_l2 | failed_triples_l3 | failed_triples_l4
        report.passed_entities = report.total_entities - len(failed_entities)
        report.passed_triples = report.total_triples - len(all_failed_triples)

        logger.info("验证完成: %s", report.summary())
        return report

    # ================================================================
    # Level 1: 类型合法性
    # ================================================================

    def _check_entity_types(self, kg: KnowledgeGraph, report: ValidationReport) -> set[str]:
        failed: set[str] = set()
        for entity in kg.entities:
            if entity.type and entity.type not in self._valid_types:
                report.issues.append(ValidationIssue(
                    severity="warning", level=1, category="entity_type",
                    message=f"实体 '{entity.name}' 的类型 '{entity.type}' 不在 Schema 定义中",
                    entity_name=entity.name,
                ))
                entity.validation_status = "warning"
                entity.validation_issues.append(f"unknown_type:{entity.type}")
                entity.confidence *= 0.5
                failed.add(entity.name)
        return failed

    def _check_relation_types(self, kg: KnowledgeGraph, report: ValidationReport) -> set[tuple]:
        failed: set[tuple] = set()
        for triple in kg.relation_triples:
            if (triple.predicate not in self._valid_relations
                    and triple.predicate_en not in self._valid_relations):
                report.issues.append(ValidationIssue(
                    severity="warning", level=1, category="relation_type",
                    message=f"关系 '{triple.predicate}' 不在 Schema 定义中",
                    triple=triple,
                ))
                triple.validation_status = "warning"
                triple.validation_issues.append(f"unknown_relation:{triple.predicate}")
                triple.confidence *= 0.5
                failed.add(triple.to_tuple())
        return failed

    # ================================================================
    # Level 2: 结构一致性
    # ================================================================

    def _check_domain_range(self, kg: KnowledgeGraph, report: ValidationReport) -> set[tuple]:
        failed: set[tuple] = set()
        for triple in kg.relation_triples:
            pred = triple.predicate
            pred_en = triple.predicate_en

            constraint = self._relation_constraints.get(pred) or self._relation_constraints.get(pred_en)
            if not constraint:
                continue

            valid_domains, valid_ranges = constraint
            subj_type = self._entity_type_map.get(triple.subject, "")
            obj_type = self._entity_type_map.get(triple.object, "")

            if subj_type and subj_type not in valid_domains:
                if triple.validation_status != "remapped":
                    report.issues.append(ValidationIssue(
                        severity="error", level=2, category="domain_range",
                        message=(
                            f"关系 '{pred}' 的主语 '{triple.subject}'({subj_type}) "
                            f"不在合法 domain {valid_domains} 中"
                        ),
                        triple=triple,
                    ))
                    triple.validation_status = "error"
                    failed.add(triple.to_tuple())

            if obj_type and obj_type not in valid_ranges:
                if triple.validation_status != "remapped":
                    report.issues.append(ValidationIssue(
                        severity="error", level=2, category="domain_range",
                        message=(
                            f"关系 '{pred}' 的宾语 '{triple.object}'({obj_type}) "
                            f"不在合法 range {valid_ranges} 中"
                        ),
                        triple=triple,
                    ))
                    triple.validation_status = "error"
                    failed.add(triple.to_tuple())

        return failed

    def _check_cardinality(self, kg: KnowledgeGraph, report: ValidationReport) -> None:
        for cc in self._cardinality_constraints:
            rel = cc["relation"]
            subj_type = cc["subject_type"]

            subjects = [
                e.name for e in kg.entities
                if e.type == subj_type and e.confidence > 0.3
            ]
            for subj in subjects:
                count = sum(
                    1 for t in kg.relation_triples
                    if t.subject == subj and (rel == t.predicate or cc["relation_uri"] == t.predicate_en)
                )
                if "min" in cc and count < cc["min"]:
                    report.issues.append(ValidationIssue(
                        severity="error", level=2, category="cardinality",
                        message=(
                            f"[{cc.get('shacl_id', '')}] "
                            f"'{subj}' 的 '{rel}' 关系数量 {count} < 最小值 {cc['min']}"
                        ),
                        entity_name=subj,
                    ))
                if "max" in cc and count > cc["max"]:
                    report.issues.append(ValidationIssue(
                        severity="error", level=2, category="cardinality",
                        message=(
                            f"[{cc.get('shacl_id', '')}] "
                            f"'{subj}' 的 '{rel}' 关系数量 {count} > 最大值 {cc['max']}"
                        ),
                        entity_name=subj,
                    ))

    # ================================================================
    # Level 3: 数值约束
    # ================================================================

    def _check_numeric_constraints(self, kg: KnowledgeGraph, report: ValidationReport) -> set[tuple]:
        failed: set[tuple] = set()

        for nc in self._numeric_constraints:
            target_type = nc["entity_type"]
            prop_name = nc["property"]

            for entity in kg.entities:
                if entity.type != target_type:
                    continue

                value_str = entity.properties.get(prop_name, "")
                if not value_str:
                    continue

                num_val = self._parse_number(str(value_str))
                if num_val is None:
                    continue

                if "min" in nc and num_val < nc["min"]:
                    issue = ValidationIssue(
                        severity="error", level=3, category="numeric_constraint",
                        message=(
                            f"[{nc.get('shacl_id', '')}] "
                            f"'{entity.name}'.{prop_name} = {num_val} < 最小值 {nc['min']}"
                        ),
                        entity_name=entity.name,
                    )
                    report.issues.append(issue)
                    failed.add((entity.name, prop_name, str(value_str)))

                if "max_str" in nc:
                    max_val = float(nc["max_str"])
                    if num_val > max_val:
                        issue = ValidationIssue(
                            severity="error", level=3, category="numeric_constraint",
                            message=(
                                f"[{nc.get('shacl_id', '')}] "
                                f"'{entity.name}'.{prop_name} = {num_val} > 最大值 {max_val}"
                            ),
                            entity_name=entity.name,
                        )
                        report.issues.append(issue)
                        failed.add((entity.name, prop_name, str(value_str)))

        return failed

    @staticmethod
    def _parse_number(s: str) -> float | None:
        match = re.search(r'[-+]?(\d+\.?\d*)', s)
        return float(match.group(1)) if match else None

    # ================================================================
    # Level 4: 自动修复
    # ================================================================

    def _auto_fix(self, kg: KnowledgeGraph, report: ValidationReport) -> None:
        """对违规项尝试自动修复"""
        if not self.llm:
            return

        fixable = [
            i for i in report.issues
            if i.severity == "error" and i.level == 3 and not i.auto_fixed
        ]

        if not fixable:
            return

        batch_desc = "以下属性值违反了 SHACL 约束，请判断是否为抽取错误，如是则给出修正值:\n\n"
        for i, issue in enumerate(fixable[:10]):
            batch_desc += f"{i+1}. {issue.message}\n"

        batch_desc += (
            "\n请返回 JSON 数组，每项包含 {index, corrected_value, reason}。"
            "如果原值正确（是文档真实数据），corrected_value 设为 null。"
        )

        messages = [
            {"role": "system", "content": "你是钻井工程数据校验专家。"},
            {"role": "user", "content": batch_desc},
        ]

        result = self.llm.extract_json(messages)
        if not isinstance(result, list):
            return

        for fix in result:
            if not isinstance(fix, dict):
                continue
            try:
                idx = int(fix.get("index", 0)) - 1
            except (TypeError, ValueError):
                continue
            corrected = fix.get("corrected_value")
            reason = fix.get("reason", "")

            if 0 <= idx < len(fixable) and corrected is not None:
                issue = fixable[idx]
                issue.auto_fixed = True
                issue.fix_detail = f"修正为 {corrected} ({reason})"
                report.auto_fixed_count += 1

                # 实际修改 KG 中的属性值
                if issue.entity_name:
                    for entity in kg.entities:
                        if entity.name == issue.entity_name:
                            for prop_name in entity.properties:
                                if prop_name in issue.message:
                                    entity.properties[prop_name] = str(corrected)
                                    break
                            break

        logger.info("自动修复完成: %d/%d 项", report.auto_fixed_count, len(fixable))

    # ================================================================
    # Level 4: Triple Reflection (DEG-RAG 思路)
    # ================================================================

    def _triple_reflection(self, kg: KnowledgeGraph, report: ValidationReport) -> set[tuple]:
        """
        Triple Reflection: 让 LLM 判断每条关系三元组是否由原文证据真正支持。

        灵感来源: DEG-RAG (Less is More) — 指出 LLM 建图常带来幻觉关系，
        通过 triple reflection 可有效剔除无证据支持的错误三元组。

        对每条关系三元组，LLM 回答:
          - supported: 原文明确支持
          - inferred:  原文可合理推断（保留但标记）
          - hallucination: 原文不支持（标记为幻觉）
        """
        if not self.llm:
            return set()

        relation_triples = kg.relation_triples
        if not relation_triples:
            return set()

        failed: set[tuple] = set()
        batch_size = 15

        for batch_start in range(0, len(relation_triples), batch_size):
            batch = relation_triples[batch_start:batch_start + batch_size]

            triple_list = ""
            for i, t in enumerate(batch):
                evidence_str = t.evidence[:150] if t.evidence else "(无证据)"
                triple_list += (
                    f"{i+1}. ({t.subject}, {t.predicate}, {t.object})\n"
                    f"   证据: {evidence_str}\n"
                )

            prompt = f"""请判断以下关系三元组是否由证据文本真正支持。

{triple_list}

对每条三元组返回判断，JSON数组格式:
[
  {{"index": 1, "verdict": "supported|inferred|hallucination", "reason": "简述理由"}}
]

verdict 说明:
- supported: 证据明确描述了这个关系
- inferred: 证据没有直接说，但可以合理推断
- hallucination: 证据不支持这个关系，或证据为空且关系不合常理

只返回JSON数组:"""

            messages = [
                {"role": "system", "content": "你是钻井工程知识图谱质量审核专家。严格基于证据判断。"},
                {"role": "user", "content": prompt},
            ]

            result = self.llm.extract_json(messages)
            if not isinstance(result, list):
                continue

            for item in result:
                if not isinstance(item, dict):
                    continue
                try:
                    idx = int(item.get("index", 0)) - 1
                except (TypeError, ValueError):
                    continue
                verdict = item.get("verdict", "")
                reason = item.get("reason", "")

                if 0 <= idx < len(batch):
                    t = batch[idx]
                    report.reflected_count += 1

                    if verdict == "hallucination":
                        report.hallucination_count += 1
                        failed.add(t.to_tuple())
                        report.issues.append(ValidationIssue(
                            severity="error", level=4,
                            category="triple_reflection",
                            message=f"幻觉三元组: ({t.subject}, {t.predicate}, {t.object}) — {reason}",
                            triple=t,
                        ))
                    elif verdict == "inferred":
                        report.issues.append(ValidationIssue(
                            severity="info", level=4,
                            category="triple_reflection",
                            message=f"推断三元组: ({t.subject}, {t.predicate}, {t.object}) — {reason}",
                            triple=t,
                        ))

        logger.info(
            "Triple Reflection 完成: %d 条检查, %d 幻觉, %d 推断",
            report.reflected_count, report.hallucination_count,
            sum(1 for i in report.issues if i.level == 4 and i.severity == "info"),
        )
        return failed
