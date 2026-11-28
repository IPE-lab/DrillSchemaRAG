"""
知识图谱数据模型
"""
from __future__ import annotations

from dataclasses import dataclass, field


"""
工序阶段定义 (Phase-Aware, 灵感来自 STAR-RAG 时序感知)
钻井作业具有天然时序: 一开→二开→三开→四开→五开
"""

PHASE_ORDER: dict[str, int] = {
    "一开": 1, "二开": 2, "三开": 3, "四开": 4, "五开": 5,
    "钻前准备": 0, "弃井": 6,
    "FirstSection": 1, "SecondSection": 2, "ThirdSection": 3,
    "FourthSection": 4, "FifthSection": 5,
}

BOREHOLE_TO_PHASE: dict[str, str] = {}


def detect_phase(entity_name: str, entity_type: str, properties: dict) -> str:
    """自动检测实体所属的工序阶段"""
    for phase_key in PHASE_ORDER:
        if phase_key in entity_name:
            return phase_key

    borehole = properties.get("井眼尺寸", "") or properties.get("适用井段", "")
    for bh, phase in BOREHOLE_TO_PHASE.items():
        if bh in str(borehole):
            return phase

    return ""


@dataclass
class Entity:
    """知识图谱中的实体节点"""
    id: str
    name: str
    type: str
    properties: dict = field(default_factory=dict)
    evidence: str = ""
    phase: str = ""            # 工序阶段: 一开~五开
    phase_order: int = 0       # 阶段序号: 0~6
    confidence: float = 1.0    # 置信度 0.0~1.0
    validation_status: str = "valid"  # valid | warning | error
    validation_issues: list = field(default_factory=list)
    doc_source: str = ""       # 来源文档名

    def __post_init__(self):
        if not self.phase:
            self.phase = detect_phase(self.name, self.type, self.properties)
        if self.phase and not self.phase_order:
            self.phase_order = PHASE_ORDER.get(self.phase, 0)

    def to_dict(self) -> dict:
        d = {
            "id": self.id,
            "name": self.name,
            "type": self.type,
            "properties": self.properties,
            "evidence": self.evidence,
            "confidence": self.confidence,
            "validation_status": self.validation_status,
        }
        if self.phase:
            d["phase"] = self.phase
            d["phase_order"] = self.phase_order
        if self.validation_issues:
            d["validation_issues"] = self.validation_issues
        return d


@dataclass
class Triple:
    """知识图谱中的三元组 (subject, predicate, object)"""
    subject: str           # 主语实体名称
    predicate: str         # 关系名称
    object: str            # 宾语实体名称/属性值
    predicate_en: str = ""
    triple_type: str = "relation"  # relation | attribute
    evidence: str = ""
    phase: str = ""        # 所属工序阶段
    confidence: float = 1.0    # 置信度 0.0~1.0
    validation_status: str = "valid"  # valid | warning | error | remapped
    validation_issues: list = field(default_factory=list)
    doc_source: str = ""       # 来源文档名

    def to_tuple(self) -> tuple[str, str, str]:
        return (self.subject, self.predicate, self.object)

    def to_dict(self) -> dict:
        d = {
            "subject": self.subject,
            "predicate": self.predicate,
            "object": self.object,
            "predicate_en": self.predicate_en,
            "type": self.triple_type,
            "evidence": self.evidence,
            "confidence": self.confidence,
            "validation_status": self.validation_status,
        }
        if self.phase:
            d["phase"] = self.phase
        if self.validation_issues:
            d["validation_issues"] = self.validation_issues
        return d


@dataclass
class KnowledgeGraph:
    """完整的知识图谱"""
    entities: list[Entity] = field(default_factory=list)
    triples: list[Triple] = field(default_factory=list)

    @property
    def entity_count(self) -> int:
        return len(self.entities)

    @property
    def triple_count(self) -> int:
        return len(self.triples)

    @property
    def relation_triples(self) -> list[Triple]:
        return [t for t in self.triples if t.triple_type == "relation"]

    @property
    def attribute_triples(self) -> list[Triple]:
        return [t for t in self.triples if t.triple_type == "attribute"]

    def get_entity(self, name: str) -> Entity | None:
        for e in self.entities:
            if e.name == name:
                return e
        return None

    def get_triples_for(self, entity_name: str) -> list[Triple]:
        return [
            t for t in self.triples
            if t.subject == entity_name or t.object == entity_name
        ]

    def summary(self) -> str:
        types = {}
        for e in self.entities:
            types[e.type] = types.get(e.type, 0) + 1
        type_str = ", ".join(f"{t}: {c}" for t, c in sorted(types.items()))
        return (
            f"KnowledgeGraph: {self.entity_count} entities ({type_str}), "
            f"{self.triple_count} triples "
            f"({len(self.relation_triples)} relations, "
            f"{len(self.attribute_triples)} attributes)"
        )

    def to_dict(self) -> dict:
        return {
            "entities": [e.to_dict() for e in self.entities],
            "triples": [t.to_dict() for t in self.triples],
            "statistics": {
                "entity_count": self.entity_count,
                "triple_count": self.triple_count,
                "relation_count": len(self.relation_triples),
                "attribute_count": len(self.attribute_triples),
            },
        }
