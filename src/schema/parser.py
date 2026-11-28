"""
Schema 解析器 - 从 ontology markdown 文件解析出结构化 Schema 对象。
核心逻辑: 解析 01_class_hierarchy.md, 02_property_dictionary.md,
          03_relation_model.md, 06_shacl_constraints.md
"""
from __future__ import annotations

import logging
import re
from pathlib import Path

from .models import EntityType, Property, Relation, Constraint, OntologySchema

logger = logging.getLogger(__name__)


class SchemaParser:
    """从 ontology markdown 文件集合解析完整 Schema"""

    def __init__(self, schema_dir: str | Path, files: list[str]):
        self.schema_dir = Path(schema_dir)
        self.files = files

    def parse(self) -> OntologySchema:
        entity_types: list[EntityType] = []
        relations: list[Relation] = []
        constraints: list[Constraint] = []

        for fname in self.files:
            fpath = self.schema_dir / fname
            if not fpath.exists():
                logger.warning("Schema 文件不存在: %s", fpath)
                continue

            content = fpath.read_text(encoding="utf-8")

            if "class_hierarchy" in fname:
                entity_types.extend(self._parse_class_hierarchy(content))
            elif "property_dictionary" in fname:
                self._enrich_properties(entity_types, content)
            elif "relation_model" in fname:
                relations.extend(self._parse_relations(content))
            elif "shacl_constraints" in fname:
                constraints.extend(self._parse_constraints(content))
            elif "risk" in fname:
                entity_types.extend(self._parse_risk_entities(content))

        schema = OntologySchema(
            entity_types=entity_types,
            relations=relations,
            constraints=constraints,
        )
        logger.info("Schema 解析完成: %s", schema.summary())
        return schema

    # -------- 类层次解析 --------

    def _parse_class_hierarchy(self, content: str) -> list[EntityType]:
        """从 01_class_hierarchy.md 解析实体类型"""
        entities: list[EntityType] = []
        # 从 markdown 表格中提取
        table_pattern = re.compile(
            r"\|\s*(\S+)\s*\|\s*(\S+)\s*\|\s*(EVD-\S+)\s*\|\s*(.+?)\s*\|"
        )
        for m in table_pattern.finditer(content):
            uri, parent, eid, desc = m.group(1), m.group(2), m.group(3), m.group(4)
            name_en = uri.replace("dro:", "")
            entities.append(EntityType(
                uri=uri, name=desc.strip(), name_en=name_en,
                parent=parent, evidence_id=eid,
            ))

        # 从代码块中的层次树解析
        tree_entities = self._parse_tree_blocks(content)
        existing_uris = {e.uri for e in entities}
        for e in tree_entities:
            if e.uri not in existing_uris:
                entities.append(e)
                existing_uris.add(e.uri)

        return entities

    def _parse_tree_blocks(self, content: str) -> list[EntityType]:
        """从缩进树结构中解析实体类型"""
        entities: list[EntityType] = []
        # 匹配 dro:ClassName  # 中文名 [EVD-xxx]
        pattern = re.compile(
            r"(?:├──|└──|│\s+(?:├──|└──))\s*(dro:\w+)\s+#\s*(.+?)(?:\s*\[(EVD-[^\]]+)\])?\s*$",
            re.MULTILINE,
        )
        for m in pattern.finditer(content):
            uri = m.group(1)
            desc = m.group(2).strip()
            eid = m.group(3) or ""
            name_en = uri.replace("dro:", "")
            # 提取中文名（取第一个中文片段）
            cn_match = re.match(r"([^\(（]+)", desc)
            cn_name = cn_match.group(1).strip() if cn_match else desc
            entities.append(EntityType(
                uri=uri, name=cn_name, name_en=name_en, evidence_id=eid,
            ))
        return entities

    # -------- 属性解析 --------

    def _enrich_properties(self, entities: list[EntityType], content: str) -> None:
        """从 02_property_dictionary.md 解析属性并关联到实体"""
        entity_map = {}
        for e in entities:
            entity_map[e.uri] = e
            entity_map[e.name_en] = e
            entity_map[e.name] = e

        # 匹配属性表格行
        prop_pattern = re.compile(
            r"\|\s*(dro:\w+)\s*\|\s*(.+?)\s*\|\s*(dro:\w+)\s*\|\s*(\S+)\s*\|\s*(.*?)\s*\|\s*(.*?)\s*\|\s*(EVD-\S+)\s*\|"
        )
        for m in prop_pattern.finditer(content):
            prop = Property(
                uri=m.group(1),
                name=m.group(2).strip(),
                domain=m.group(3),
                value_type=m.group(4),
                unit=m.group(5).strip().strip("-"),
                value_range=m.group(6).strip().strip("-"),
                evidence_id=m.group(7),
            )
            domain_key = prop.domain
            if domain_key in entity_map:
                entity_map[domain_key].properties.append(prop)

    # -------- 关系解析 --------

    def _parse_relations(self, content: str) -> list[Relation]:
        """从 03_relation_model.md 解析关系定义"""
        relations: list[Relation] = []
        rel_pattern = re.compile(
            r"\|\s*(dro:\w+)\s*\|\s*(.+?)\s*\|\s*(dro:\w+)\s*\|\s*(dro:\w+)\s*\|\s*(.*?)\s*\|\s*(.*?)\s*\|\s*(EVD-\S+)\s*\|"
        )
        for m in rel_pattern.finditer(content):
            relations.append(Relation(
                uri=m.group(1),
                name=m.group(2).strip(),
                domain=m.group(3),
                range=m.group(4),
                cardinality=m.group(5).strip(),
                inverse=m.group(6).strip(),
                evidence_id=m.group(7),
            ))
        return relations

    # -------- 约束解析 --------

    def _parse_constraints(self, content: str) -> list[Constraint]:
        """从 06_shacl_constraints.md 解析 SHACL 约束"""
        constraints: list[Constraint] = []
        # 匹配约束注释块
        block_pattern = re.compile(
            r"#\s*(SHACL-\w+-\d+):\s*(.+?)(?:\[([^\]]+)\])?\s*\n"
            r"(.*?)(?=\n#\s*SHACL-|\Z)",
            re.DOTALL,
        )
        for m in block_pattern.finditer(content):
            cid = m.group(1)
            message = m.group(2).strip()
            eid = m.group(3) or ""
            body = m.group(4)

            target_match = re.search(r"sh:targetClass\s+(dro:\w+)", body)
            target = target_match.group(1) if target_match else ""
            path_match = re.search(r"sh:path\s+(dro:\w+)", body)
            value_match = re.search(
                r"sh:(minCount|maxCount|minInclusive|maxInclusive)\s+([\d.]+)", body,
            )

            category = cid.rsplit("-", 1)[0] if "-" in cid else ""

            constraints.append(Constraint(
                id=cid,
                category=category,
                target_class=target,
                property_path=path_match.group(1) if path_match else "",
                constraint_type=value_match.group(1) if value_match else "",
                value=value_match.group(2) if value_match else "",
                message=message,
                evidence_id=eid,
            ))

        return constraints

    # -------- 风险实体解析 --------

    def _parse_risk_entities(self, content: str) -> list[EntityType]:
        """从 05_risk_hse_emergency_model.md 解析风险相关实体"""
        return self._parse_tree_blocks(content)
