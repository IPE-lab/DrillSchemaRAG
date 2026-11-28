"""
多文档分层知识图谱管理器

三层图谱架构:
  Layer 3 (区块/构造层): Block, Structure — 跨井共享的地质单元
  Layer 2 (井层):        Well — 每口井的核心实体
  Layer 1 (井内层):      WellSection, Casing, DrillingFluid... — 井内工程细节

跨文档实体对齐策略:
  - Schema-Driven 分类: 由 ontology 定义哪些实体类型是跨井共享的
  - 语义对齐: 使用领域嵌入模型判断不同文档中的同名/近名实体是否相同
  - 属性合并: 对齐后合并属性，保留来源追溯
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Protocol

from .models import Entity, Triple, KnowledgeGraph

logger = logging.getLogger(__name__)

# Schema 定义的跨井共享实体类型
SHARED_ENTITY_TYPES = {
    "Formation", "Structure", "Fault", "PressureSystem",
    "Fluid", "Standard", "Platform", "Organization",
    "Block", "Field",
    # 中文名
    "地层", "构造", "断层", "压力系统", "流体", "标准", "平台", "组织",
}

# 井私有实体类型
PRIVATE_ENTITY_TYPES = {
    "Well", "WellSection", "Casing", "DrillingFluid",
    "DrillBit", "DrillString", "CementingOperation",
    "BOPStack", "Risk", "SafetyMeasure", "EmergencyProcedure",
    "Operation",
}


class EmbeddingFunc(Protocol):
    """嵌入函数协议"""
    def embed(self, texts: list[str]) -> list[list[float]]:
        ...


@dataclass
class DocumentGraph:
    """单文档图谱 + 元数据"""
    doc_id: str
    doc_name: str = ""
    well_name: str = ""
    block_name: str = ""
    kg: KnowledgeGraph = field(default_factory=KnowledgeGraph)


@dataclass
class AlignedEntity:
    """跨文档对齐后的全局实体"""
    global_id: str
    canonical_name: str
    type: str
    scope: str                      # shared | private
    source_docs: list[str] = field(default_factory=list)
    merged_properties: dict = field(default_factory=dict)
    aliases: list[str] = field(default_factory=list)

    def to_entity(self) -> Entity:
        return Entity(
            id=self.global_id,
            name=self.canonical_name,
            type=self.type,
            properties={
                **self.merged_properties,
                "_scope": self.scope,
                "_source_docs": ",".join(self.source_docs),
            },
        )


@dataclass
class MultiDocKnowledgeGraph:
    """多文档分层知识图谱"""
    doc_graphs: dict[str, DocumentGraph] = field(default_factory=dict)
    global_entities: list[AlignedEntity] = field(default_factory=list)
    cross_doc_triples: list[Triple] = field(default_factory=list)

    # 索引
    _entity_index: dict[str, AlignedEntity] = field(default_factory=dict, repr=False)
    _well_to_doc: dict[str, str] = field(default_factory=dict, repr=False)

    def add_document_graph(self, doc_graph: DocumentGraph) -> None:
        self.doc_graphs[doc_graph.doc_id] = doc_graph
        if doc_graph.well_name:
            self._well_to_doc[doc_graph.well_name] = doc_graph.doc_id

    def get_wells_in_block(self, block_name: str) -> list[str]:
        return [
            dg.well_name for dg in self.doc_graphs.values()
            if dg.block_name == block_name and dg.well_name
        ]

    def query_across_wells(self, predicate: str, object_filter: str = "") -> list[Triple]:
        """跨井查询：收集所有井中匹配条件的三元组"""
        results: list[Triple] = []
        for dg in self.doc_graphs.values():
            for t in dg.kg.triples:
                if predicate in t.predicate:
                    if not object_filter or object_filter in t.object:
                        results.append(Triple(
                            subject=f"{dg.well_name}::{t.subject}" if dg.well_name else t.subject,
                            predicate=t.predicate,
                            object=t.object,
                            predicate_en=t.predicate_en,
                            triple_type=t.triple_type,
                            evidence=f"[{dg.doc_id}] {t.evidence}",
                        ))
        return results

    def query_entity_across_wells(self, entity_type: str, property_name: str = "") -> list[dict]:
        """跨井实体聚合查询"""
        results: list[dict] = []
        for dg in self.doc_graphs.values():
            for e in dg.kg.entities:
                if e.type == entity_type:
                    entry = {
                        "well": dg.well_name,
                        "doc_id": dg.doc_id,
                        "entity_name": e.name,
                        "type": e.type,
                    }
                    if property_name and property_name in e.properties:
                        entry["value"] = e.properties[property_name]
                    else:
                        entry["properties"] = e.properties
                    results.append(entry)
        return results

    def get_neighbor_well_experience(
        self,
        target_formation: str,
        target_well: str = "",
    ) -> dict:
        """邻井经验聚合：查找所有钻遇指定地层的井的全量工程信息"""
        experience: dict = {
            "target_formation": target_formation,
            "wells": [],
            "drilling_fluids": [],
            "risks": [],
            "casings": [],
            "drill_bits": [],
            "well_sections": [],
            "cement_slurries": [],
            "formations": [],
        }

        for dg in self.doc_graphs.values():
            if dg.well_name == target_well:
                continue

            encounters_formation = False
            for t in dg.kg.relation_triples:
                if "钻遇地层" in t.predicate and target_formation in t.object:
                    encounters_formation = True
                    break
                if "目的层" in t.predicate and target_formation in t.object:
                    encounters_formation = True
                    break

            if not encounters_formation:
                for e in dg.kg.entities:
                    if e.type == "Formation" and target_formation in e.name:
                        encounters_formation = True
                        break

            if encounters_formation:
                well_info = {
                    "well_name": dg.well_name,
                    "doc_id": dg.doc_id,
                    "block_name": dg.block_name,
                }
                well_entity = next(
                    (e for e in dg.kg.entities if e.type == "Well" and e.name == dg.well_name),
                    None,
                )
                if well_entity:
                    well_info["properties"] = well_entity.properties
                experience["wells"].append(well_info)

                _type_map = {
                    "DrillingFluid": "drilling_fluids",
                    "Risk": "risks",
                    "Casing": "casings",
                    "DrillBit": "drill_bits",
                    "WellSection": "well_sections",
                    "CementSlurry": "cement_slurries",
                    "Formation": "formations",
                }
                for e in dg.kg.entities:
                    target_list = _type_map.get(e.type)
                    if target_list:
                        experience[target_list].append({
                            "well": dg.well_name,
                            "name": e.name,
                            "phase": e.phase,
                            **e.properties,
                        })

        return experience

    def get_full_well_data(self, well_name: str) -> dict | None:
        """获取一口井的全量工程数据（用于辅助设计对比）"""
        doc_id = self._well_to_doc.get(well_name)
        if not doc_id or doc_id not in self.doc_graphs:
            for dg in self.doc_graphs.values():
                if dg.well_name == well_name:
                    doc_id = dg.doc_id
                    break
        if not doc_id:
            return None

        dg = self.doc_graphs[doc_id]
        data: dict = {
            "well_name": well_name,
            "doc_id": doc_id,
            "block_name": dg.block_name,
            "sections": [],
            "casings": [],
            "drill_bits": [],
            "drilling_fluids": [],
            "risks": [],
            "formations": [],
            "cement_slurries": [],
        }

        well_entity = next(
            (e for e in dg.kg.entities if e.type == "Well" and e.name == well_name),
            None,
        )
        if well_entity:
            data["properties"] = well_entity.properties

        _type_map = {
            "WellSection": "sections",
            "Casing": "casings",
            "DrillBit": "drill_bits",
            "DrillingFluid": "drilling_fluids",
            "Risk": "risks",
            "Formation": "formations",
            "CementSlurry": "cement_slurries",
        }
        for e in dg.kg.entities:
            target_list = _type_map.get(e.type)
            if target_list:
                data[target_list].append({
                    "name": e.name,
                    "phase": e.phase,
                    **e.properties,
                })

        return data

    def find_wells_in_block(self, block_keyword: str) -> list[str]:
        """模糊匹配区块名，返回该区块的所有井名"""
        wells = []
        for dg in self.doc_graphs.values():
            if block_keyword in (dg.block_name or "") or block_keyword in dg.doc_name:
                if dg.well_name:
                    wells.append(dg.well_name)
        return wells

    def summary(self) -> str:
        total_entities = sum(dg.kg.entity_count for dg in self.doc_graphs.values())
        total_triples = sum(dg.kg.triple_count for dg in self.doc_graphs.values())
        return (
            f"MultiDocKG: {len(self.doc_graphs)} documents, "
            f"{len(self.global_entities)} global entities, "
            f"{total_entities} total entities, "
            f"{total_triples + len(self.cross_doc_triples)} total triples "
            f"({len(self.cross_doc_triples)} cross-doc)"
        )


class CrossDocEntityAligner:
    """
    跨文档实体对齐器。

    策略:
    1. Schema-Driven 分类：按 ontology 判断实体是共享的还是私有的
    2. 精确匹配：相同 type + 相同 name → 直接对齐
    3. 语义匹配：相同 type + embedding 相似度 > 阈值 → 对齐
    4. 属性合并：对齐后合并来自不同文档的属性
    """

    def __init__(
        self,
        embedding_fn: EmbeddingFunc | None = None,
        similarity_threshold: float = 0.85,
    ):
        self.embedding_fn = embedding_fn
        self.similarity_threshold = similarity_threshold

    def align(self, multi_kg: MultiDocKnowledgeGraph) -> None:
        """执行跨文档实体对齐"""
        # 收集所有文档的实体
        all_entities: list[tuple[str, Entity]] = []
        for doc_id, dg in multi_kg.doc_graphs.items():
            for e in dg.kg.entities:
                all_entities.append((doc_id, e))

        # 按类型分组
        type_groups: dict[str, list[tuple[str, Entity]]] = {}
        for doc_id, e in all_entities:
            if e.type not in type_groups:
                type_groups[e.type] = []
            type_groups[e.type].append((doc_id, e))

        # 对每个类型做对齐
        global_id_counter = 0
        for entity_type, group in type_groups.items():
            scope = "shared" if entity_type in SHARED_ENTITY_TYPES else "private"
            clusters = self._cluster_entities(group, scope)

            for cluster in clusters:
                canonical = cluster[0][1].name
                aligned = AlignedEntity(
                    global_id=f"g_{global_id_counter:04d}",
                    canonical_name=canonical,
                    type=entity_type,
                    scope=scope,
                    source_docs=list({doc_id for doc_id, _ in cluster}),
                    aliases=list({e.name for _, e in cluster if e.name != canonical}),
                )

                for _, e in cluster:
                    for k, v in e.properties.items():
                        if k not in aligned.merged_properties or not aligned.merged_properties[k]:
                            aligned.merged_properties[k] = v

                multi_kg.global_entities.append(aligned)
                multi_kg._entity_index[canonical] = aligned
                for alias in aligned.aliases:
                    multi_kg._entity_index[alias] = aligned

                global_id_counter += 1

        # 生成跨文档关系
        self._generate_cross_doc_relations(multi_kg)

        logger.info(
            "跨文档对齐完成: %d 全局实体 (%d shared, %d private), %d 跨文档关系",
            len(multi_kg.global_entities),
            sum(1 for e in multi_kg.global_entities if e.scope == "shared"),
            sum(1 for e in multi_kg.global_entities if e.scope == "private"),
            len(multi_kg.cross_doc_triples),
        )

    def _cluster_entities(
        self,
        group: list[tuple[str, Entity]],
        scope: str,
    ) -> list[list[tuple[str, Entity]]]:
        """将同类型的实体聚类（对齐）"""
        if scope == "private":
            return [[(doc_id, e)] for doc_id, e in group]

        # 共享实体：先精确匹配
        name_clusters: dict[str, list[tuple[str, Entity]]] = {}
        unmatched: list[tuple[str, Entity]] = []

        for doc_id, e in group:
            matched = False
            for name in name_clusters:
                if self._names_match(e.name, name):
                    name_clusters[name].append((doc_id, e))
                    matched = True
                    break
            if not matched:
                if self.embedding_fn:
                    unmatched.append((doc_id, e))
                else:
                    name_clusters[e.name] = [(doc_id, e)]

        # 语义匹配未匹配的实体
        if unmatched and self.embedding_fn:
            self._semantic_cluster(unmatched, name_clusters)

        return list(name_clusters.values())

    def _names_match(self, name1: str, name2: str) -> bool:
        """判断两个实体名是否指向同一实体"""
        if name1 == name2:
            return True
        n1 = name1.replace("″", "\"").replace("'", "").replace(" ", "").lower()
        n2 = name2.replace("″", "\"").replace("'", "").replace(" ", "").lower()
        if n1 == n2:
            return True
        if n1 in n2 or n2 in n1:
            return True
        return False

    def _semantic_cluster(
        self,
        unmatched: list[tuple[str, Entity]],
        existing_clusters: dict[str, list[tuple[str, Entity]]],
    ) -> None:
        """用嵌入模型做语义聚类"""
        if not self.embedding_fn or not unmatched:
            return

        unmatched_names = [e.name for _, e in unmatched]
        cluster_names = list(existing_clusters.keys())

        if not cluster_names:
            for doc_id, e in unmatched:
                existing_clusters[e.name] = [(doc_id, e)]
            return

        all_names = unmatched_names + cluster_names
        embeddings = self.embedding_fn.embed(all_names)

        n_unmatched = len(unmatched_names)
        for i, (doc_id, e) in enumerate(unmatched):
            best_sim = -1.0
            best_cluster = ""
            for j, cname in enumerate(cluster_names):
                sim = self._cosine_sim(embeddings[i], embeddings[n_unmatched + j])
                if sim > best_sim:
                    best_sim = sim
                    best_cluster = cname

            if best_sim >= self.similarity_threshold and best_cluster:
                existing_clusters[best_cluster].append((doc_id, e))
            else:
                existing_clusters[e.name] = [(doc_id, e)]

    @staticmethod
    def _cosine_sim(a: list[float], b: list[float]) -> float:
        dot = sum(x * y for x, y in zip(a, b))
        norm_a = sum(x * x for x in a) ** 0.5
        norm_b = sum(x * x for x in b) ** 0.5
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return dot / (norm_a * norm_b)

    def _generate_cross_doc_relations(self, multi_kg: MultiDocKnowledgeGraph) -> None:
        """基于共享实体生成跨文档关系"""
        # 同构造/同区块的井之间建立关系
        block_wells: dict[str, list[str]] = {}
        for dg in multi_kg.doc_graphs.values():
            if dg.block_name:
                if dg.block_name not in block_wells:
                    block_wells[dg.block_name] = []
                block_wells[dg.block_name].append(dg.well_name)

        for block, wells in block_wells.items():
            for well in wells:
                multi_kg.cross_doc_triples.append(Triple(
                    subject=well,
                    predicate="属于区块",
                    predicate_en="belongsToBlock",
                    object=block,
                    triple_type="relation",
                ))
            for i, w1 in enumerate(wells):
                for w2 in wells[i + 1:]:
                    multi_kg.cross_doc_triples.append(Triple(
                        subject=w1,
                        predicate="同区块邻井",
                        predicate_en="sameBlockNeighbor",
                        object=w2,
                        triple_type="relation",
                    ))

        # 钻遇相同地层的井之间建立关系
        formation_wells: dict[str, list[str]] = {}
        for dg in multi_kg.doc_graphs.values():
            for t in dg.kg.relation_triples:
                if "钻遇地层" in t.predicate or "目的层" in t.predicate:
                    fm = t.object
                    if fm not in formation_wells:
                        formation_wells[fm] = []
                    if dg.well_name and dg.well_name not in formation_wells[fm]:
                        formation_wells[fm].append(dg.well_name)

        for fm, wells in formation_wells.items():
            if len(wells) > 1:
                for i, w1 in enumerate(wells):
                    for w2 in wells[i + 1:]:
                        multi_kg.cross_doc_triples.append(Triple(
                            subject=w1,
                            predicate=f"共同钻遇{fm}",
                            predicate_en=f"coEncounters_{fm}",
                            object=w2,
                            triple_type="relation",
                        ))
