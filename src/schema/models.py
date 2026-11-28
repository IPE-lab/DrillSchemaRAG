"""
Schema 数据模型 - 将 ontology markdown 解析为结构化对象
这些模型是 Schema → LLM Prompt 转换的中间表示。
"""
from __future__ import annotations

from pydantic import BaseModel, Field


class Property(BaseModel):
    """实体属性定义"""
    uri: str = ""
    name: str                      # 中文属性名
    domain: str = ""               # 所属实体类型
    value_type: str = "string"     # xsd:string, xsd:decimal, ...
    unit: str = ""                 # 单位
    value_range: str = ""          # 取值范围
    evidence_id: str = ""          # 溯源 ID


class EntityType(BaseModel):
    """实体类型定义"""
    uri: str = ""
    name: str                      # 中文名称
    name_en: str = ""              # 英文名称
    parent: str = ""               # 父类
    description: str = ""
    properties: list[Property] = Field(default_factory=list)
    evidence_id: str = ""


class Relation(BaseModel):
    """关系定义"""
    uri: str = ""
    name: str                      # 中文关系名
    name_en: str = ""
    domain: str                    # 主语实体类型
    range: str                     # 宾语实体类型
    cardinality: str = ""          # 基数约束
    inverse: str = ""              # 逆关系
    evidence_id: str = ""


class Constraint(BaseModel):
    """SHACL 约束规则"""
    id: str
    category: str = ""             # SHACL-WL, SHACL-CS, ...
    target_class: str = ""
    property_path: str = ""
    constraint_type: str = ""      # minInclusive, maxInclusive, minCount, ...
    value: str = ""
    message: str = ""
    evidence_id: str = ""


class OntologySchema(BaseModel):
    """完整的 Ontology Schema"""
    entity_types: list[EntityType] = Field(default_factory=list)
    relations: list[Relation] = Field(default_factory=list)
    constraints: list[Constraint] = Field(default_factory=list)

    def get_entity_type(self, name: str) -> EntityType | None:
        for et in self.entity_types:
            if et.name == name or et.name_en == name or et.uri == name:
                return et
        return None

    def get_relations_for(self, entity_name: str) -> list[Relation]:
        return [r for r in self.relations if r.domain == entity_name or r.range == entity_name]

    def summary(self) -> str:
        return (
            f"OntologySchema: {len(self.entity_types)} entity types, "
            f"{len(self.relations)} relations, "
            f"{len(self.constraints)} constraints"
        )
