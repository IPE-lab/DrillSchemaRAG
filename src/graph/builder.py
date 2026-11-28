"""
Graph Builder - 将抽取结果组装为知识图谱。

职责:
  1. 将 ExtractedEntity → Entity (KG节点)
  2. 将实体属性 → Attribute Triples
  3. 将 ExtractedRelation → Relation Triples
  4. 去重和一致性检查
"""
from __future__ import annotations

import logging

from ..extraction.entity_extractor import ExtractedEntity
from ..extraction.relation_extractor import ExtractedRelation
from .models import Entity, Triple, KnowledgeGraph

logger = logging.getLogger(__name__)


class GraphBuilder:
    """将抽取结果组装为知识图谱"""

    def build(
        self,
        extracted_entities: list[ExtractedEntity],
        extracted_relations: list[ExtractedRelation],
    ) -> KnowledgeGraph:
        kg = KnowledgeGraph()

        # 1. 构建实体节点
        for ee in extracted_entities:
            entity = Entity(
                id=ee.id,
                name=ee.name,
                type=ee.type,
                properties=ee.properties,
                evidence=ee.evidence,
            )
            kg.entities.append(entity)

        # 2. 将实体属性转换为属性三元组
        for entity in kg.entities:
            for prop_name, prop_value in entity.properties.items():
                if prop_value:
                    kg.triples.append(Triple(
                        subject=entity.name,
                        predicate=prop_name,
                        object=str(prop_value),
                        triple_type="attribute",
                        evidence=entity.evidence,
                    ))

        # 3. 将关系转换为关系三元组
        entity_phase_map = {e.name: e.phase for e in kg.entities}
        for er in extracted_relations:
            phase = entity_phase_map.get(er.subject, "") or entity_phase_map.get(er.object, "")
            kg.triples.append(Triple(
                subject=er.subject,
                predicate=er.predicate,
                predicate_en=er.predicate_en,
                object=er.object,
                triple_type="relation",
                evidence=er.evidence,
                phase=phase,
            ))

        # 4. 去重
        kg.triples = self._deduplicate_triples(kg.triples)

        logger.info("知识图谱构建完成: %s", kg.summary())
        return kg

    def _deduplicate_triples(self, triples: list[Triple]) -> list[Triple]:
        seen: set[tuple] = set()
        result: list[Triple] = []
        for t in triples:
            key = t.to_tuple()
            if key not in seen:
                seen.add(key)
                result.append(t)
        return result
