"""
Evidence Chain Reorganizer — 将散装三元组重组为推理链

灵感来源: Weak-to-Strong GraphRAG / ReG
  指出 GraphRAG 检索出的图知识通常是"非组织化"的，LLM 很难直接消费。
  应把结果整理成逻辑连贯的 evidence chains。

核心思想:
  输入: 一组散装三元组 + 实体
  输出: 按推理步骤组织的证据链，每条链是一条从起点到终点的关系路径

组织策略:
  1. 从锚点实体出发，做 DFS 构建有向推理链
  2. 按问题维度分组 (结构链 / 参数链 / 风险链)
  3. 为每条链附加属性值、来源、置信度
  4. 最终序列化为 LLM 友好的结构化文本

对比:
  散装模式: [(S,P,O), (S,P,O), ...]  → LLM 需要自己拼凑逻辑
  证据链模式: A →关系1→ B(属性) →关系2→ C(属性) → ...  → LLM 直接消费
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from collections import defaultdict

from ..graph.models import KnowledgeGraph, Entity, Triple

logger = logging.getLogger(__name__)


@dataclass
class EvidenceStep:
    """证据链中的一步"""
    entity: str
    entity_type: str = ""
    relation_from_prev: str = ""
    properties: dict = field(default_factory=dict)


@dataclass
class EvidenceChain:
    """一条完整的证据链 (从起点到终点的推理路径)"""
    chain_id: str
    category: str              # structural | parameter | risk | temporal
    steps: list[EvidenceStep] = field(default_factory=list)
    confidence: float = 1.0

    @property
    def depth(self) -> int:
        return len(self.steps)

    @property
    def start_entity(self) -> str:
        return self.steps[0].entity if self.steps else ""

    @property
    def end_entity(self) -> str:
        return self.steps[-1].entity if self.steps else ""

    def to_text(self, indent: int = 0) -> str:
        """序列化为层级缩进文本"""
        lines: list[str] = []
        prefix = "  " * indent

        for i, step in enumerate(self.steps):
            if i == 0:
                props_str = self._format_props(step.properties)
                lines.append(f"{prefix}{step.entity} [{step.entity_type}]{props_str}")
            else:
                props_str = self._format_props(step.properties)
                lines.append(f"{prefix}{'  ' * i}-> {step.relation_from_prev} -> {step.entity} [{step.entity_type}]{props_str}")

        return "\n".join(lines)

    @staticmethod
    def _format_props(props: dict) -> str:
        if not props:
            return ""
        items = [f"{k}={v}" for k, v in props.items() if v and k[0] != "_"]
        return f" ({', '.join(items[:5])})" if items else ""


@dataclass
class OrganizedEvidence:
    """按维度组织的证据包"""
    query: str
    chains: list[EvidenceChain] = field(default_factory=list)
    summary_stats: dict = field(default_factory=dict)

    def to_text(self) -> str:
        """生成 LLM 友好的结构化上下文"""
        lines: list[str] = []

        # 按类别分组
        by_category: dict[str, list[EvidenceChain]] = defaultdict(list)
        for chain in self.chains:
            by_category[chain.category].append(chain)

        category_labels = {
            "structural": "结构关系链",
            "parameter": "参数属性链",
            "risk": "风险措施链",
            "temporal": "工序时序链",
            "general": "其他关系链",
        }

        for cat, cat_chains in by_category.items():
            label = category_labels.get(cat, cat)
            lines.append(f"\n## {label}")
            for chain in cat_chains:
                lines.append(chain.to_text(indent=1))
                lines.append("")

        return "\n".join(lines)

    @property
    def total_chains(self) -> int:
        return len(self.chains)

    @property
    def total_steps(self) -> int:
        return sum(c.depth for c in self.chains)


# 关系到类别的映射
RELATION_CATEGORY_MAP: dict[str, str] = {
    "包含井段": "structural", "包含套管": "structural",
    "具有井口": "structural", "具有防喷器组": "structural",
    "hasSection": "structural", "hasCasing": "structural",
    "钻遇地层": "structural", "钻遇断层": "structural",
    "目的层": "structural", "穿越": "structural",
    "使用钻井液": "parameter", "使用钻头": "parameter",
    "使用钻具组合": "parameter",
    "存在风险": "risk", "具有缓解措施": "risk",
    "具有应急程序": "risk", "hasRisk": "risk",
    "hasMitigation": "risk", "hasEmergencyProcedure": "risk",
    "下一作业": "temporal", "上一作业": "temporal",
    "属于井段": "temporal", "包含作业": "temporal",
    "属于区块": "structural", "同区块邻井": "structural",
}


class EvidenceChainBuilder:
    """
    证据链构建器。

    将散装三元组重组为结构化的推理链，按维度分组，
    生成 LLM 友好的上下文格式。
    """

    def __init__(self, kg: KnowledgeGraph):
        self.kg = kg
        self._entity_map = {e.name: e for e in kg.entities}
        self._outgoing: dict[str, list[Triple]] = defaultdict(list)
        for t in kg.relation_triples:
            self._outgoing[t.subject].append(t)

    def build_chains(
        self,
        anchor: str,
        relevant_triples: list[Triple],
        query: str = "",
        max_depth: int = 4,
    ) -> OrganizedEvidence:
        """
        从锚点实体出发，沿关系边构建证据链。

        Args:
            anchor: 起始实体名称
            relevant_triples: 检索返回的相关三元组
            query: 原始问题（用于匹配类别）
            max_depth: 最大链深度
        """
        # 构建局部邻接表
        local_adj: dict[str, list[Triple]] = defaultdict(list)
        for t in relevant_triples:
            if t.triple_type == "relation":
                local_adj[t.subject].append(t)

        chains: list[EvidenceChain] = []
        visited: set[str] = set()

        # DFS 建链
        self._dfs_build_chains(
            anchor, local_adj, visited, [], chains,
            max_depth=max_depth, chain_counter=[0],
        )

        # 为没被 DFS 覆盖的关系创建独立短链
        covered = set()
        for chain in chains:
            for step in chain.steps:
                covered.add(step.entity)

        for t in relevant_triples:
            if t.triple_type == "relation" and t.subject not in covered:
                cat = RELATION_CATEGORY_MAP.get(t.predicate, "general")
                chains.append(EvidenceChain(
                    chain_id=f"chain_{len(chains):03d}",
                    category=cat,
                    steps=[
                        self._make_step(t.subject),
                        self._make_step(t.object, relation=t.predicate),
                    ],
                ))

        # 补充属性三元组到相关实体
        attr_map: dict[str, dict] = defaultdict(dict)
        for t in relevant_triples:
            if t.triple_type == "attribute":
                attr_map[t.subject][t.predicate] = t.object

        for chain in chains:
            for step in chain.steps:
                if step.entity in attr_map:
                    step.properties.update(attr_map[step.entity])

        evidence = OrganizedEvidence(
            query=query,
            chains=chains,
            summary_stats={
                "total_chains": len(chains),
                "total_steps": sum(c.depth for c in chains),
                "categories": dict(defaultdict(int, {
                    c.category: 1 for c in chains
                })),
            },
        )

        logger.info("证据链构建: %d chains, %d steps from anchor '%s'",
                     evidence.total_chains, evidence.total_steps, anchor)
        return evidence

    def _dfs_build_chains(
        self,
        current: str,
        adj: dict[str, list[Triple]],
        visited: set[str],
        path: list[EvidenceStep],
        chains: list[EvidenceChain],
        max_depth: int,
        chain_counter: list[int],
        incoming_relation: str = "",
    ) -> None:
        """DFS 构建推理链"""
        if current in visited or len(path) >= max_depth:
            if len(path) >= 2:
                cat = self._infer_category(path)
                chains.append(EvidenceChain(
                    chain_id=f"chain_{chain_counter[0]:03d}",
                    category=cat,
                    steps=list(path),
                ))
                chain_counter[0] += 1
            return

        visited.add(current)
        step = self._make_step(current, relation=incoming_relation)
        path.append(step)

        neighbors = adj.get(current, [])
        if not neighbors:
            if len(path) >= 2:
                cat = self._infer_category(path)
                chains.append(EvidenceChain(
                    chain_id=f"chain_{chain_counter[0]:03d}",
                    category=cat,
                    steps=list(path),
                ))
                chain_counter[0] += 1
        else:
            for t in neighbors:
                if t.object in visited:
                    continue
                self._dfs_build_chains(
                    t.object, adj, visited, path, chains, max_depth, chain_counter,
                    incoming_relation=t.predicate,
                )

        path.pop()
        visited.discard(current)

    def _make_step(self, entity_name: str, relation: str = "") -> EvidenceStep:
        entity = self._entity_map.get(entity_name)
        return EvidenceStep(
            entity=entity_name,
            entity_type=entity.type if entity else "",
            relation_from_prev=relation,
            properties=dict(entity.properties) if entity else {},
        )

    @staticmethod
    def _infer_category(path: list[EvidenceStep]) -> str:
        """从路径中的关系推断链的类别"""
        relations = [s.relation_from_prev for s in path if s.relation_from_prev]
        for rel in relations:
            cat = RELATION_CATEGORY_MAP.get(rel)
            if cat:
                return cat
        return "general"
