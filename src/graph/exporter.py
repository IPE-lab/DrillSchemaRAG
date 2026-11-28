"""
Graph Exporter - 将知识图谱导出为多种格式。
支持: JSON / Triples 文本 / GraphML / CSV
"""
from __future__ import annotations

import csv
import json
import logging
from pathlib import Path

from .models import KnowledgeGraph

logger = logging.getLogger(__name__)


class GraphExporter:
    """知识图谱多格式导出器"""

    def __init__(self, output_dir: str | Path):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def export(self, kg: KnowledgeGraph, formats: list[str]) -> list[Path]:
        """根据格式列表导出知识图谱"""
        exported: list[Path] = []
        for fmt in formats:
            handler = {
                "json": self._export_json,
                "triples": self._export_triples,
                "graphml": self._export_graphml,
                "csv": self._export_csv,
            }.get(fmt)
            if handler:
                path = handler(kg)
                exported.append(path)
                logger.info("导出完成: %s", path)
            else:
                logger.warning("不支持的导出格式: %s", fmt)
        return exported

    def _export_json(self, kg: KnowledgeGraph) -> Path:
        path = self.output_dir / "knowledge_graph.json"
        with open(path, "w", encoding="utf-8") as f:
            json.dump(kg.to_dict(), f, ensure_ascii=False, indent=2)
        return path

    def _export_triples(self, kg: KnowledgeGraph) -> Path:
        path = self.output_dir / "triples.txt"
        with open(path, "w", encoding="utf-8") as f:
            well_name = next((e.name for e in kg.entities if e.type == "Well"), "Unknown")
            f.write(f"# {well_name} 钻井工程知识图谱三元组\n")
            f.write(f"# 实体数: {kg.entity_count}, 三元组数: {kg.triple_count}\n\n")

            f.write("# === 关系三元组 ===\n")
            for t in kg.relation_triples:
                f.write(f"({t.subject}, {t.predicate}, {t.object})\n")

            f.write(f"\n# === 属性三元组 ===\n")
            for t in kg.attribute_triples:
                f.write(f"({t.subject}, {t.predicate}, {t.object})\n")
        return path

    def _export_graphml(self, kg: KnowledgeGraph) -> Path:
        try:
            import networkx as nx
        except ImportError:
            logger.warning("导出 GraphML 需要 networkx: pip install networkx")
            return self.output_dir / "knowledge_graph.graphml"

        G = nx.DiGraph()

        for entity in kg.entities:
            G.add_node(entity.name, type=entity.type, **{
                k: str(v) for k, v in entity.properties.items() if v
            })

        for triple in kg.relation_triples:
            G.add_edge(triple.subject, triple.object, relation=triple.predicate)

        path = self.output_dir / "knowledge_graph.graphml"
        nx.write_graphml(G, str(path), encoding="utf-8")
        return path

    def _export_csv(self, kg: KnowledgeGraph) -> Path:
        # 导出实体
        entities_path = self.output_dir / "entities.csv"
        with open(entities_path, "w", encoding="utf-8-sig", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["id", "name", "type", "properties"])
            for e in kg.entities:
                writer.writerow([e.id, e.name, e.type, json.dumps(e.properties, ensure_ascii=False)])

        # 导出三元组
        triples_path = self.output_dir / "triples.csv"
        with open(triples_path, "w", encoding="utf-8-sig", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["subject", "predicate", "object", "type", "evidence"])
            for t in kg.triples:
                writer.writerow([t.subject, t.predicate, t.object, t.triple_type, t.evidence])

        return triples_path
