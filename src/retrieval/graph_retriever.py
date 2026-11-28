"""
Graph Retriever - Schema-Guided 图谱结构遍历检索器

与传统向量检索不同，本检索器从锚点实体出发，
沿 Schema 定义的关系路径展开相关子图，收集回答问题所需的上下文。

检索策略:
  1. 实体锚定: 从问题中识别出涉及的实体（名称匹配 + 语义匹配）
  2. 路径展开: 从锚点实体沿关系边做 1-3 跳 BFS 遍历
  3. 子图序列化: 将收集到的子图转为自然语言描述
  4. 属性收集: 收集路径上所有实体的相关属性
"""
from __future__ import annotations

import logging
import re
from collections import deque
from dataclasses import dataclass, field

from ..graph.models import KnowledgeGraph, Entity, Triple

logger = logging.getLogger(__name__)


@dataclass
class SubgraphContext:
    """图谱检索返回的子图上下文"""
    anchor_entity: str
    entities: list[Entity] = field(default_factory=list)
    triples: list[Triple] = field(default_factory=list)
    paths: list[list[str]] = field(default_factory=list)

    def to_text(self) -> str:
        """将子图序列化为自然语言文本，供 LLM 生成答案。
        包含实体属性和三元组原文证据，提供完整上下文。"""
        lines: list[str] = []

        if self.entities:
            lines.append(f"## 相关实体 (锚点: {self.anchor_entity})")
            for e in self.entities:
                props_str = ", ".join(f"{k}={v}" for k, v in e.properties.items() if v)
                line = f"- {e.name} [{e.type}]"
                if props_str:
                    line += f": {props_str}"
                lines.append(line)

        if self.triples:
            lines.append(f"\n## 相关三元组")
            seen_evidence: set[str] = set()
            for t in self.triples:
                lines.append(f"- ({t.subject}, {t.predicate}, {t.object})")
                if t.evidence and t.evidence.strip():
                    evi_key = t.evidence.strip()[:100]
                    if evi_key not in seen_evidence:
                        seen_evidence.add(evi_key)
                        lines.append(f"  原文: {t.evidence.strip()[:300]}")

        # Deduplicated source text block from entity evidence
        if self.entities:
            ent_evidences: list[str] = []
            seen_evi: set[str] = set()
            for e in self.entities:
                if e.evidence and len(e.evidence.strip()) > 5:
                    key = e.evidence.strip()[:80]
                    if key not in seen_evi:
                        seen_evi.add(key)
                        ent_evidences.append(e.evidence.strip()[:300])
            if ent_evidences:
                lines.append("\n## 实体来源文本")
                for ev in ent_evidences[:20]:
                    lines.append(f"- {ev}")

        return "\n".join(lines)

    @property
    def triple_count(self) -> int:
        return len(self.triples)


class GraphRetriever:
    """
    Schema-Guided 图谱结构检索器。

    核心思想: 不做全图搜索，而是从锚点实体沿 Schema 定义的
    关系路径做受控遍历，收集结构化上下文。
    """

    def __init__(self, kg: KnowledgeGraph, max_hops: int = 2):
        self.kg = kg
        self.max_hops = max_hops
        self._entity_map: dict[str, Entity] = {e.name: e for e in kg.entities}
        self._adjacency: dict[str, list[Triple]] = {}
        self._build_adjacency()

    def _build_adjacency(self) -> None:
        """构建邻接表索引"""
        for t in self.kg.triples:
            if t.subject not in self._adjacency:
                self._adjacency[t.subject] = []
            self._adjacency[t.subject].append(t)
            if t.triple_type == "relation":
                if t.object not in self._adjacency:
                    self._adjacency[t.object] = []
                self._adjacency[t.object].append(t)

    def retrieve(self, query: str, top_k: int = 5) -> SubgraphContext:
        """
        从问题出发，检索相关子图。

        Step 1: 实体锚定 — 从问题中找到涉及的实体
        Step 2: 多跳展开 — 从锚点 BFS 遍历收集子图
        Step 3: 相关性过滤 — 根据问题关键词过滤无关三元组
        """
        anchors = self._find_anchors(query)

        if not anchors:
            return SubgraphContext(anchor_entity="(未找到锚点)")

        context = SubgraphContext(anchor_entity=anchors[0])

        visited_entities: set[str] = set()
        collected_triples: set[tuple] = set()

        for anchor in anchors[:top_k]:
            self._bfs_expand(
                anchor, self.max_hops,
                visited_entities, collected_triples, context,
            )

        # 过滤：只保留与问题相关的三元组
        context.triples = self._filter_by_relevance(context.triples, query)

        return context

    def retrieve_by_entity(self, entity_name: str, hops: int = 1) -> SubgraphContext:
        """直接从指定实体出发检索子图"""
        context = SubgraphContext(anchor_entity=entity_name)
        visited: set[str] = set()
        collected: set[tuple] = set()
        self._bfs_expand(entity_name, hops, visited, collected, context)
        return context

    def retrieve_by_path(
        self,
        start_entity: str,
        relation_path: list[str],
    ) -> SubgraphContext:
        """
        Schema-Guided 路径检索：沿指定的关系路径遍历。
        沿给定关系序列从起点实体查找相连的工程对象。
        """
        context = SubgraphContext(anchor_entity=start_entity)
        current_entities = {start_entity}

        for rel in relation_path:
            next_entities: set[str] = set()
            for ent in current_entities:
                for t in self._adjacency.get(ent, []):
                    if rel in t.predicate:
                        context.triples.append(t)
                        target = t.object if t.subject == ent else t.subject
                        next_entities.add(target)
                        if target in self._entity_map:
                            context.entities.append(self._entity_map[target])
            current_entities = next_entities

        return context

    def _find_anchors(self, query: str) -> list[str]:
        """从问题中识别锚点实体"""
        anchors: list[tuple[int, str]] = []

        for name in self._entity_map:
            if len(name) < 2:
                continue
            if name in query:
                anchors.append((len(name), name))

        # 模糊匹配：检查问题中的关键词片段
        query_segments = re.findall(r'[\u4e00-\u9fff]{2,}', query)
        for seg in query_segments:
            for name in self._entity_map:
                if seg in name and (len(seg), name) not in anchors:
                    anchors.append((len(seg) - 1, name))

        anchors.sort(key=lambda x: x[0], reverse=True)
        return [name for _, name in anchors]

    def _bfs_expand(
        self,
        start: str,
        max_hops: int,
        visited: set[str],
        collected: set[tuple],
        context: SubgraphContext,
    ) -> None:
        """BFS 多跳展开"""
        queue: deque[tuple[str, int]] = deque([(start, 0)])
        visited.add(start)

        if start in self._entity_map:
            context.entities.append(self._entity_map[start])

        while queue:
            current, depth = queue.popleft()
            if depth >= max_hops:
                continue

            for t in self._adjacency.get(current, []):
                key = t.to_tuple()
                if key in collected:
                    continue
                collected.add(key)
                context.triples.append(t)

                neighbor = t.object if t.subject == current else t.subject

                if neighbor not in visited and t.triple_type == "relation":
                    visited.add(neighbor)
                    queue.append((neighbor, depth + 1))
                    if neighbor in self._entity_map:
                        context.entities.append(self._entity_map[neighbor])

    def _filter_by_relevance(self, triples: list[Triple], query: str, top_k: int = 100) -> list[Triple]:
        """按与问题的相关性过滤三元组 (关键词匹配 + 动态上限)"""
        if not triples:
            return []

        query_segments = set(re.findall(r'[\u4e00-\u9fff]{2,}', query))
        query_numbers = set(re.findall(r'\d+\.?\d*', query))
        query_en = set(re.findall(r'[A-Za-z][A-Za-z0-9\-]+', query))

        scored: list[tuple[float, Triple]] = []
        for t in triples:
            score = 0.0
            triple_text = f"{t.subject} {t.predicate} {t.object}"

            for seg in query_segments:
                if seg in triple_text:
                    score += len(seg) * 0.15

            for num in query_numbers:
                if num in triple_text:
                    score += 0.3

            for en in query_en:
                if en.lower() in triple_text.lower():
                    score += 0.4

            if t.triple_type == "relation":
                score += 0.1

            scored.append((score, t))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [t for s, t in scored[:top_k] if s >= 0.05]

    # ================================================================
    # Phase-Aware 检索 (STAR-RAG 时序感知思路)
    # ================================================================

    def retrieve_by_phase(self, phase: str) -> SubgraphContext:
        """
        按工序阶段检索：返回指定阶段的所有实体和三元组。
        例如: retrieve_by_phase("四开") → 四开阶段的全部知识
        """
        from ..graph.models import PHASE_ORDER

        context = SubgraphContext(anchor_entity=f"Phase:{phase}")

        for e in self.kg.entities:
            if e.phase == phase:
                context.entities.append(e)

        for t in self.kg.triples:
            if t.phase == phase:
                context.triples.append(t)

        return context

    def retrieve_phase_sequence(self, from_phase: str, to_phase: str) -> list[SubgraphContext]:
        """
        按工序序列检索：返回从起始阶段到终止阶段的所有知识。
        例如: retrieve_phase_sequence("二开", "四开")
              → [二开知识, 三开知识, 四开知识]
        """
        from ..graph.models import PHASE_ORDER

        start = PHASE_ORDER.get(from_phase, 0)
        end = PHASE_ORDER.get(to_phase, 99)

        results: list[SubgraphContext] = []
        for phase, order in sorted(PHASE_ORDER.items(), key=lambda x: x[1]):
            if start <= order <= end:
                ctx = self.retrieve_by_phase(phase)
                if ctx.entities or ctx.triples:
                    results.append(ctx)

        return results

    def retrieve_phase_comparison(self, entity_type: str, phases: list[str]) -> dict:
        """
        跨阶段对比：对比同一类型实体在不同阶段的属性差异。
        例如: retrieve_phase_comparison("DrillingFluid", ["三开", "四开"])
              → {"三开": [PEM, 1.25-1.40], "四开": [PEM, 1.40-1.54]}
        """
        comparison: dict[str, list[dict]] = {}

        for phase in phases:
            ctx = self.retrieve_by_phase(phase)
            phase_entities = [
                {"name": e.name, "type": e.type, "properties": e.properties}
                for e in ctx.entities if e.type == entity_type
            ]
            comparison[phase] = phase_entities

        return comparison
