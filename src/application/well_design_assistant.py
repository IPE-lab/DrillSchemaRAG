"""
新井辅助设计系统

输入: 区块名 + 目标深度 + 目的层 + 井型
输出: 基于邻井经验的初步设计方案 + 风险预警

推理流程:
  1. 邻井匹配: 同区块优先 → 共同地层排序 → Top-K
  2. 参数聚合: 按开次收集邻井的套管/钻头/钻井液/水泥浆
  3. 推荐生成: 取众数/范围生成各开次推荐
  4. 风险预警: 目的层相关风险 + 已有应对措施
  5. 报告生成: 结构化 JSON + 可选 LLM 自然语言建议书
"""
from __future__ import annotations

import json
import logging
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from ..graph.models import KnowledgeGraph, Entity, Triple
from ..graph.multi_doc import MultiDocKnowledgeGraph, DocumentGraph
from ..llm.base import BaseLLM

logger = logging.getLogger(__name__)


# Generic block identifier recognized only when explicitly labeled.
_BLOCK_PATTERN = re.compile(
    r'(?:block|区块)\s*[:：]\s*([A-Za-z0-9_-]+)', re.IGNORECASE
)

_WELL_NAME_GARBAGE_PATTERNS = [
    re.compile(r'[\d.]+,\s*[\d.]+'),      # coordinate pairs
    re.compile(r'[°′″´]+'),               # lat/lon with degree symbols
    re.compile(r'[NEWS]\s*\d'),            # directional coordinate notation
    re.compile(r'F/J|JAR|DC\d'),           # drill collar / BHA component names
    re.compile(r'核心对象|钻井工程的'),    # LLM hallucinated descriptions
    re.compile(r'(/).*(/)', re.S),         # batch well lists like A/B/C/D (>2 slashes)
]


def _is_garbage_well_name(name: str) -> bool:
    if not name or len(name) < 2:
        return True
    for pat in _WELL_NAME_GARBAGE_PATTERNS:
        if pat.search(name):
            return True
    if name.count("/") >= 3 or name.count(",") >= 2:
        return True
    return False


def _pick_best_well_name(entities: list, doc_name: str = "") -> str:
    """Select the best Well entity name, filtering garbage and preferring
    names that match the document's block prefix."""
    block_m = _BLOCK_PATTERN.search(doc_name)
    block_prefix = block_m.group(1) if block_m else ""

    candidates: list[tuple[str, int]] = []
    for e in entities:
        if not isinstance(e, dict):
            etype = getattr(e, "type", "")
            ename = getattr(e, "name", "")
            props = getattr(e, "properties", {}) or {}
        else:
            etype = e.get("type", "")
            ename = e.get("name", "")
            props = e.get("properties", {}) or {}

        if etype != "Well":
            continue

        wn = props.get("井名", "") or ename
        if _is_garbage_well_name(wn):
            continue

        score = 0
        if block_prefix and block_prefix.lower() in wn.lower():
            score += 10
        if re.match(r'^[A-Z]{2}\d', wn):
            score += 5
        if 3 <= len(wn) <= 20:
            score += 3
        candidates.append((wn, score))

    if not candidates:
        for e in entities:
            if not isinstance(e, dict):
                etype = getattr(e, "type", "")
                ename = getattr(e, "name", "")
            else:
                etype = e.get("type", "")
                ename = e.get("name", "")
            if etype == "Well" and ename and not _is_garbage_well_name(ename):
                return ename
        return ""

    candidates.sort(key=lambda x: x[1], reverse=True)
    return candidates[0][0]


# ================================================================
# 数据模型
# ================================================================

@dataclass
class NeighborWellSummary:
    """邻井概况"""
    well_name: str
    block_name: str = ""
    depth: str = ""
    well_type: str = ""
    formations: list[str] = field(default_factory=list)
    common_formation_count: int = 0
    section_count: int = 0
    same_block: bool = False

    def to_dict(self) -> dict:
        return {
            "well_name": self.well_name,
            "block_name": self.block_name,
            "depth": self.depth,
            "well_type": self.well_type,
            "formations": self.formations,
            "common_formations": self.common_formation_count,
            "section_count": self.section_count,
            "same_block": self.same_block,
        }


@dataclass
class SectionRecommendation:
    """单个开次的推荐方案"""
    section_order: int
    section_name: str = ""
    borehole_size: str = ""
    depth_range: str = ""
    casing: dict = field(default_factory=dict)
    drill_bit: str = ""
    drilling_fluid: dict = field(default_factory=dict)
    cement_slurry: str = ""
    source_wells: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "section_order": self.section_order,
            "section_name": self.section_name,
            "borehole_size": self.borehole_size,
            "depth_range": self.depth_range,
            "casing": self.casing,
            "drill_bit": self.drill_bit,
            "drilling_fluid": self.drilling_fluid,
            "cement_slurry": self.cement_slurry,
            "source_wells": self.source_wells,
        }


@dataclass
class RiskWarning:
    """风险预警项"""
    risk_name: str
    risk_level: str = ""
    risk_description: str = ""
    related_formation: str = ""
    source_wells: list[str] = field(default_factory=list)
    mitigation: str = ""

    def to_dict(self) -> dict:
        return {
            "risk_name": self.risk_name,
            "risk_level": self.risk_level,
            "risk_description": self.risk_description,
            "related_formation": self.related_formation,
            "source_wells": self.source_wells,
            "mitigation": self.mitigation,
        }


@dataclass
class DesignReport:
    """完整的辅助设计报告"""
    target_block: str
    target_depth: float
    target_formations: list[str]
    well_type: str = "直井"
    neighbor_wells: list[NeighborWellSummary] = field(default_factory=list)
    section_recommendations: list[SectionRecommendation] = field(default_factory=list)
    risk_warnings: list[RiskWarning] = field(default_factory=list)
    generated_text: str = ""

    def to_dict(self) -> dict:
        return {
            "target": {
                "block": self.target_block,
                "depth_m": self.target_depth,
                "formations": self.target_formations,
                "well_type": self.well_type,
            },
            "neighbor_wells": [w.to_dict() for w in self.neighbor_wells],
            "recommendations": {
                "total_sections": len(self.section_recommendations),
                "sections": [s.to_dict() for s in self.section_recommendations],
            },
            "risk_warnings": [r.to_dict() for r in self.risk_warnings],
        }

    def summary(self) -> str:
        return (
            f"DesignReport: 区块={self.target_block}, 目标深度={self.target_depth}m, "
            f"邻井={len(self.neighbor_wells)}, 推荐开次={len(self.section_recommendations)}, "
            f"风险预警={len(self.risk_warnings)}"
        )


# ================================================================
# 辅助函数
# ================================================================

PHASE_NAMES = {1: "一开", 2: "二开", 3: "三开", 4: "四开", 5: "五开"}

_CN_EN_BLOCK_MAP = {}
_EN_CN_BLOCK_MAP = {v: k for k, v in _CN_EN_BLOCK_MAP.items()}


def _normalize_block(s: str) -> str:
    """Normalize an explicitly provided block identifier."""
    if not s:
        return ""
    for cn, en in _CN_EN_BLOCK_MAP.items():
        s = s.replace(cn, en)
    return re.sub(r'[^A-Z0-9\-/]', '', s.upper())


def _blocks_same_field(a: str, b: str) -> bool:
    """Check whether two block identifiers refer to the same oil field."""
    na, nb = _normalize_block(a), _normalize_block(b)
    if not na or not nb:
        return False
    if na == nb:
        return True
    prefix_a = re.match(r'([A-Z]+\d+[\-/]?\d*)', na)
    prefix_b = re.match(r'([A-Z]+\d+[\-/]?\d*)', nb)
    if prefix_a and prefix_b and prefix_a.group(1) == prefix_b.group(1):
        return True
    return False

BOREHOLE_ORDER: list[tuple[str, int]] = []


def _extract_depth_num(s: str) -> float:
    """从深度字符串中提取数值"""
    m = re.search(r'(\d+(?:\.\d+)?)', str(s))
    return float(m.group(1)) if m else 0.0


def _most_common(items: list[str], default: str = "") -> str:
    """取列表中出现最多的元素"""
    if not items:
        return default
    filtered = [x for x in items if x and x.strip()]
    if not filtered:
        return default
    return Counter(filtered).most_common(1)[0][0]


def _detect_section_order(name: str, properties: dict) -> int:
    """从井段名称或属性推断开次序号"""
    order_str = properties.get("开次序号", "")
    if order_str:
        m = re.search(r'(\d)', str(order_str))
        if m:
            return int(m.group(1))

    for key in ["一开", "二开", "三开", "四开", "五开"]:
        if key in name:
            return {"一开": 1, "二开": 2, "三开": 3, "四开": 4, "五开": 5}[key]

    borehole = properties.get("井眼尺寸(in)", "") or name
    for pattern, order in BOREHOLE_ORDER:
        if pattern in str(borehole):
            return order

    return 0


# ================================================================
# 核心类
# ================================================================

class WellDesignAssistant:
    """
    新井辅助设计系统。

    基于多文档知识图谱的邻井经验，为新井提供初步设计方案推荐。
    """

    def __init__(
        self,
        multi_kg: MultiDocKnowledgeGraph,
        llm: BaseLLM | None = None,
        top_k_neighbors: int = 5,
    ):
        self.multi_kg = multi_kg
        self.llm = llm
        self.top_k = top_k_neighbors

    @classmethod
    def from_kg_dir(
        cls,
        kg_dir: str | Path,
        llm: BaseLLM | None = None,
        top_k: int = 5,
    ) -> WellDesignAssistant:
        """从批量输出目录加载图谱并构建辅助设计器"""
        kg_dir = Path(kg_dir)
        multi_kg = MultiDocKnowledgeGraph()

        for doc_dir in sorted(kg_dir.iterdir()):
            kg_file = doc_dir / "knowledge_graph.json"
            if not kg_file.exists():
                continue
            data = json.loads(kg_file.read_text(encoding="utf-8"))

            entities = []
            for raw_e in data.get("entities", []):
                entities.append(Entity(
                    id=raw_e.get("id", ""),
                    name=raw_e["name"],
                    type=raw_e["type"],
                    properties=raw_e.get("properties", {}),
                    evidence=raw_e.get("evidence", ""),
                    phase=raw_e.get("phase", ""),
                    confidence=raw_e.get("confidence", 1.0),
                ))

            triples = []
            for raw_t in data.get("triples", []):
                triples.append(Triple(
                    subject=raw_t["subject"],
                    predicate=raw_t["predicate"],
                    object=raw_t["object"],
                    predicate_en=raw_t.get("predicate_en", ""),
                    triple_type=raw_t.get("type", "relation"),
                    evidence=raw_t.get("evidence", ""),
                    phase=raw_t.get("phase", ""),
                    confidence=raw_t.get("confidence", 1.0),
                ))

            kg = KnowledgeGraph(entities=entities, triples=triples)

            well_name = _pick_best_well_name(entities, doc_dir.name)
            block_match = _BLOCK_PATTERN.search(doc_dir.name)
            block_name = block_match.group(1) if block_match else ""

            dg = DocumentGraph(
                doc_id=doc_dir.name,
                doc_name=doc_dir.name,
                well_name=well_name,
                block_name=block_name,
                kg=kg,
            )
            multi_kg.add_document_graph(dg)

        logger.info(
            "加载 %d 份文档图谱, 总实体 %d, 总三元组 %d",
            len(multi_kg.doc_graphs),
            sum(dg.kg.entity_count for dg in multi_kg.doc_graphs.values()),
            sum(dg.kg.triple_count for dg in multi_kg.doc_graphs.values()),
        )
        return cls(multi_kg, llm=llm, top_k_neighbors=top_k)

    # ================================================================
    # 主入口
    # ================================================================

    def analyze(
        self,
        block: str,
        target_depth: float,
        target_formations: list[str],
        well_type: str = "直井",
    ) -> DesignReport:
        """执行新井辅助设计分析"""
        logger.info(
            "新井辅助设计: 区块=%s, 目标深度=%.0fm, 目的层=%s, 井型=%s",
            block, target_depth, target_formations, well_type,
        )

        report = DesignReport(
            target_block=block,
            target_depth=target_depth,
            target_formations=target_formations,
            well_type=well_type,
        )

        # Step 1: 邻井匹配
        report.neighbor_wells = self._match_neighbor_wells(
            block, target_formations,
        )
        logger.info("匹配到 %d 口邻井", len(report.neighbor_wells))

        if not report.neighbor_wells:
            logger.warning("未匹配到邻井，无法生成设计推荐")
            return report

        # Step 2+3: 参数聚合 + 推荐生成
        report.section_recommendations = self._recommend_sections(
            report.neighbor_wells, target_depth,
        )
        logger.info("推荐 %d 个开次", len(report.section_recommendations))

        # Step 4: 风险预警
        report.risk_warnings = self._aggregate_risks(
            report.neighbor_wells, target_formations,
        )
        logger.info("风险预警 %d 条", len(report.risk_warnings))

        # Step 5: LLM 生成自然语言报告
        if self.llm:
            report.generated_text = self._generate_report_text(report)

        return report

    # ================================================================
    # Step 1: 邻井匹配
    # ================================================================

    def _match_neighbor_wells(
        self,
        block: str,
        target_formations: list[str],
    ) -> list[NeighborWellSummary]:
        """同区块优先，按共同地层数排序"""
        candidates: list[NeighborWellSummary] = []
        target_fm_set = set(target_formations)

        for doc_id, dg in self.multi_kg.doc_graphs.items():
            if not dg.well_name:
                continue

            well_formations = set()
            for t in dg.kg.relation_triples:
                if "钻遇地层" in t.predicate or "目的层" in t.predicate:
                    well_formations.add(t.object)
            for e in dg.kg.entities:
                if e.type == "Formation":
                    well_formations.add(e.name)

            common = len(target_fm_set & well_formations)
            blk = dg.block_name or ""
            same_block = (
                block in blk or blk in block
                or block in dg.doc_name
                or _blocks_same_field(block, blk)
            )

            if common == 0 and not same_block:
                continue

            well_entity = next(
                (e for e in dg.kg.entities if e.type == "Well" and e.name == dg.well_name),
                None,
            )
            depth = ""
            wtype = ""
            if well_entity:
                depth = well_entity.properties.get("设计井深(m)", "")
                wtype = well_entity.properties.get("井别", "")

            section_count = sum(
                1 for e in dg.kg.entities if e.type == "WellSection"
            )

            candidates.append(NeighborWellSummary(
                well_name=dg.well_name,
                block_name=dg.block_name or "",
                depth=depth,
                well_type=wtype,
                formations=sorted(well_formations),
                common_formation_count=common,
                section_count=section_count,
                same_block=same_block,
            ))

        candidates.sort(
            key=lambda w: (w.same_block, w.common_formation_count),
            reverse=True,
        )
        return candidates[:self.top_k]

    # ================================================================
    # Step 2+3: 参数聚合 + 推荐生成
    # ================================================================

    def _recommend_sections(
        self,
        neighbors: list[NeighborWellSummary],
        target_depth: float,
    ) -> list[SectionRecommendation]:
        """聚合邻井开次方案，生成推荐。

        Uses consensus filtering: only keep section orders that appear in
        >= 40% of contributing neighbors to avoid over-recommendation.
        """
        section_data: dict[int, dict[str, list]] = defaultdict(
            lambda: {
                "borehole": [], "depth": [], "casing_od": [], "casing_grade": [],
                "casing_weight": [], "drill_bit": [], "fluid_system": [],
                "fluid_density": [], "cement": [], "wells": [],
            }
        )

        contributing_wells = 0

        for nw in neighbors:
            well_data = self.multi_kg.get_full_well_data(nw.well_name)
            if not well_data:
                continue
            contributing_wells += 1

            well_triples = []
            doc_id = self.multi_kg._well_to_doc.get(nw.well_name)
            if doc_id and doc_id in self.multi_kg.doc_graphs:
                dg = self.multi_kg.doc_graphs[doc_id]
                well_triples = [
                    {"subject": t.subject, "predicate": t.predicate, "object": t.object}
                    for t in dg.kg.triples
                ]

            for sec in well_data.get("sections", []):
                order = _detect_section_order(sec.get("name", ""), sec)
                if order == 0:
                    continue
                sd = section_data[order]
                sd["wells"].append(nw.well_name)
                bh = sec.get("井眼尺寸(in)", "")
                if bh:
                    sd["borehole"].append(str(bh))
                depth_val = sec.get("井段终深(m)", "")
                if depth_val:
                    sd["depth"].append(str(depth_val))

            for casing in well_data.get("casings", []):
                order = self._infer_casing_section(casing)
                if order == 0:
                    continue
                sd = section_data[order]
                od = casing.get("套管外径(in)", "")
                if od:
                    sd["casing_od"].append(str(od))
                grade = casing.get("钢级", "")
                if grade:
                    sd["casing_grade"].append(str(grade))
                weight = casing.get("公称重量(lb/ft)", "")
                if weight:
                    sd["casing_weight"].append(str(weight))

            for bit in well_data.get("drill_bits", []):
                order = self._infer_bit_section(bit)
                if order == 0:
                    continue
                section_data[order]["drill_bit"].append(bit.get("name", ""))

            for fluid in well_data.get("drilling_fluids", []):
                order = self._infer_fluid_section(fluid, well_triples)
                if order > 0:
                    sd = section_data[order]
                else:
                    continue
                fl_name = fluid.get("name", "")
                if fl_name:
                    sd["fluid_system"].append(fl_name)
                density = fluid.get("密度上限(g/cm³)", "") or fluid.get("密度下限(g/cm³)", "")
                if density:
                    sd["fluid_density"].append(str(density))

            for cement in well_data.get("cement_slurries", []):
                for order in list(section_data.keys()):
                    section_data[order]["cement"].append(cement.get("name", ""))

        min_support = max(1, math.ceil(contributing_wells * 0.4))

        recommendations: list[SectionRecommendation] = []
        for order in sorted(section_data.keys()):
            sd = section_data[order]
            unique_wells = set(sd["wells"])
            if len(unique_wells) < min_support:
                continue

            depth_vals = [_extract_depth_num(d) for d in sd["depth"] if _extract_depth_num(d) > 0]
            depth_range = ""
            if depth_vals:
                avg_d = sum(depth_vals) / len(depth_vals)
                depth_range = f"约{avg_d:.0f}m"

            fluid_info: dict = {}
            fs = _most_common(sd["fluid_system"])
            if fs:
                fluid_info["system"] = fs
            if sd["fluid_density"]:
                densities = [_extract_depth_num(d) for d in sd["fluid_density"] if _extract_depth_num(d) > 0]
                if densities:
                    fluid_info["density_range"] = f"{min(densities):.2f}~{max(densities):.2f} g/cm³"

            recommendations.append(SectionRecommendation(
                section_order=order,
                section_name=PHASE_NAMES.get(order, f"第{order}开"),
                borehole_size=_most_common(sd["borehole"]),
                depth_range=depth_range,
                casing={
                    "od": _most_common(sd["casing_od"]),
                    "grade": _most_common(sd["casing_grade"]),
                    "weight": _most_common(sd["casing_weight"]),
                },
                drill_bit=_most_common(sd["drill_bit"]),
                drilling_fluid=fluid_info,
                cement_slurry=_most_common(sd["cement"]),
                source_wells=sorted(unique_wells),
            ))

        return recommendations

    def _infer_casing_section(self, casing: dict) -> int:
        """Use an explicit stage label; public code has no size-to-stage assumptions."""
        return _detect_section_order(casing.get("name", ""), casing)

    def _infer_bit_section(self, bit: dict) -> int:
        return _detect_section_order(bit.get("name", ""), bit)

    def _infer_fluid_section(self, fluid: dict, well_triples: list | None = None) -> int:
        """从钻井液信息推断所属开次 — 优先 phase 字段, 其次关系中的井段尺寸"""
        phase = fluid.get("phase", "")
        name = fluid.get("name", "")
        phase_map = {"一开": 1, "二开": 2, "三开": 3, "四开": 4, "五开": 5}
        for key, order in phase_map.items():
            if key in phase or key in name:
                return order

        fluid_name = name
        if well_triples and fluid_name:
            for t in well_triples:
                subj = t.get("subject", "") if isinstance(t, dict) else t.subject
                pred = t.get("predicate", "") if isinstance(t, dict) else t.predicate
                obj = t.get("object", "") if isinstance(t, dict) else t.object
                if "钻井液" in pred and (obj == fluid_name or subj == fluid_name):
                    section_ref = subj if obj == fluid_name else obj
                    for pattern, order in BOREHOLE_ORDER:
                        if pattern in section_ref:
                            return order
        return 0

    # ================================================================
    # Step 4: 风险预警
    # ================================================================

    def _aggregate_risks(
        self,
        neighbors: list[NeighborWellSummary],
        target_formations: list[str],
    ) -> list[RiskWarning]:
        """聚合邻井风险信息"""
        risk_map: dict[str, RiskWarning] = {}

        for nw in neighbors:
            well_data = self.multi_kg.get_full_well_data(nw.well_name)
            if not well_data:
                continue

            for risk in well_data.get("risks", []):
                risk_name = risk.get("name", "")
                if not risk_name or len(risk_name) < 3:
                    continue

                risk_key = risk_name[:20]
                if risk_key not in risk_map:
                    related_fm = ""
                    for fm in target_formations:
                        if fm in risk_name or fm in risk.get("风险描述", ""):
                            related_fm = fm
                            break

                    risk_map[risk_key] = RiskWarning(
                        risk_name=risk_name,
                        risk_level=risk.get("风险级别", risk.get("风险概率大小", "")),
                        risk_description=risk.get("风险描述", ""),
                        related_formation=related_fm,
                        mitigation=risk.get("缓解措施", ""),
                    )

                if nw.well_name not in risk_map[risk_key].source_wells:
                    risk_map[risk_key].source_wells.append(nw.well_name)

        for nw in neighbors:
            for fm in target_formations:
                exp = self.multi_kg.get_neighbor_well_experience(fm, target_well="")
                for risk_item in exp.get("risks", []):
                    rn = risk_item.get("name", "")
                    rk = rn[:20]
                    if rk and rk not in risk_map:
                        risk_map[rk] = RiskWarning(
                            risk_name=rn,
                            risk_level=risk_item.get("风险级别", ""),
                            risk_description=risk_item.get("风险描述", ""),
                            related_formation=fm,
                            source_wells=[risk_item.get("well", "")],
                        )

        warnings = sorted(
            risk_map.values(),
            key=lambda r: (len(r.source_wells), str(r.risk_level)),
            reverse=True,
        )
        return warnings

    # ================================================================
    # Step 5: LLM 自然语言报告
    # ================================================================

    def _generate_report_text(self, report: DesignReport) -> str:
        """调用 LLM 将结构化报告转为自然语言设计建议书"""
        if not self.llm:
            return ""

        context = self._serialize_report_for_llm(report)

        system_prompt = (
            "你是一名资深钻井工程设计顾问。根据提供的邻井经验数据，"
            "为新井撰写一份初步钻井设计建议书。\n\n"
            "要求：\n"
            "1. 分章节组织（邻井概况、开次方案、套管设计、钻头选型、钻井液方案、风险预警）\n"
            "2. 保留具体数值和单位\n"
            "3. 对每项推荐说明依据（来自哪些邻井的经验）\n"
            "4. 风险预警要具体，给出应对建议\n"
            "5. 语言正式、专业"
        )

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": context},
        ]

        try:
            resp = self.llm.chat(messages)
            return resp.content
        except Exception as e:
            logger.error("LLM 报告生成失败: %s", e)
            return ""

    def _serialize_report_for_llm(self, report: DesignReport) -> str:
        """将结构化报告序列化为 LLM 上下文"""
        lines = [
            f"# 新井设计条件",
            f"- 区块: {report.target_block}",
            f"- 目标深度: {report.target_depth}m",
            f"- 目的层: {', '.join(report.target_formations)}",
            f"- 井型: {report.well_type}",
            "",
            f"# 匹配到的邻井 ({len(report.neighbor_wells)} 口)",
        ]

        for nw in report.neighbor_wells:
            lines.append(
                f"- {nw.well_name} | 区块={nw.block_name} | 井深={nw.depth} | "
                f"共同地层={nw.common_formation_count} | 开次={nw.section_count} | "
                f"{'同区块' if nw.same_block else '跨区块'}"
            )

        lines.append(f"\n# 各开次推荐方案 ({len(report.section_recommendations)} 开)")
        for sec in report.section_recommendations:
            lines.append(f"\n## {sec.section_name} (第{sec.section_order}开)")
            lines.append(f"- 井眼尺寸: {sec.borehole_size}")
            lines.append(f"- 深度: {sec.depth_range}")
            if sec.casing:
                lines.append(f"- 套管: 外径={sec.casing.get('od','')}, "
                             f"钢级={sec.casing.get('grade','')}, "
                             f"壁厚={sec.casing.get('weight','')}")
            lines.append(f"- 钻头: {sec.drill_bit}")
            if sec.drilling_fluid:
                lines.append(f"- 钻井液: 体系={sec.drilling_fluid.get('system','')}, "
                             f"密度={sec.drilling_fluid.get('density_range','')}")
            if sec.cement_slurry:
                lines.append(f"- 水泥浆: {sec.cement_slurry}")
            lines.append(f"- 来源井: {', '.join(sec.source_wells)}")

        lines.append(f"\n# 风险预警 ({len(report.risk_warnings)} 条)")
        for rw in report.risk_warnings:
            lines.append(f"- 【{rw.risk_level or '未知'}】{rw.risk_name}")
            if rw.related_formation:
                lines.append(f"  关联地层: {rw.related_formation}")
            lines.append(f"  来源井: {', '.join(rw.source_wells)}")
            if rw.mitigation:
                lines.append(f"  已有措施: {rw.mitigation}")

        lines.append("\n请基于以上邻井经验数据，撰写一份新井初步钻井设计建议书。")

        return "\n".join(lines)

    # ================================================================
    # 导出
    # ================================================================

    @staticmethod
    def save_report(report: DesignReport, output_dir: str | Path) -> None:
        """保存设计报告到文件"""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        json_path = output_dir / "design_report.json"
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(report.to_dict(), f, ensure_ascii=False, indent=2)
        logger.info("结构化报告已保存: %s", json_path)

        if report.generated_text:
            md_path = output_dir / "design_report.md"
            with open(md_path, "w", encoding="utf-8") as f:
                f.write(f"# 新井辅助设计建议书\n\n")
                f.write(f"> 区块: {report.target_block} | "
                        f"目标深度: {report.target_depth}m | "
                        f"目的层: {', '.join(report.target_formations)} | "
                        f"井型: {report.well_type}\n\n")
                f.write(report.generated_text)
            logger.info("自然语言报告已保存: %s", md_path)
