"""
Prompt Builder - Schema → LLM Extraction Intent 的核心转换引擎

这是整个框架的关键模块。它将 ontology schema 的结构化定义
（实体类型、属性、关系、约束）转换为 LLM 能理解的抽取指令，
从而约束和引导 LLM 产生规范化的知识抽取结果。

转换流程:
  Schema (实体类型 + 属性 + 关系 + 约束)
     ↓
  Extraction Intent (JSON 结构的 prompt)
     ↓
  LLM 执行抽取
     ↓
  结构化 JSON 输出
"""
from __future__ import annotations

import json
from pathlib import Path

from ..schema.models import OntologySchema, EntityType, Relation, Constraint
from ..schema.projector import ProjectedSchema


class PromptBuilder:
    """
    将 Schema 转换为 LLM 可理解的抽取提示词。

    设计原则:
    1. Schema-Driven: 提示词完全由 Schema 驱动生成，不硬编码领域知识
    2. Constrained: 在提示词中嵌入约束规则，防止 LLM 幻觉
    3. Structured Output: 要求 LLM 输出严格的 JSON 格式
    4. Evidence-Linked: 要求 LLM 标注证据来源
    """

    def __init__(self, prompts_dir: str | Path | None = None):
        self.prompts_dir = Path(prompts_dir) if prompts_dir else None

    # ================================================================
    # 实体抽取 Prompt 生成
    # ================================================================

    def build_entity_prompt(
        self,
        schema: ProjectedSchema | OntologySchema,
        chunk_text: str,
        chunk_id: str = "",
    ) -> list[dict[str, str]]:
        """
        生成实体抽取的完整 prompt (messages 格式)。

        Schema → Intent 转换逻辑:
        - 每个 EntityType → 一个可抽取的实体类型描述
        - 每个 Property → 该实体类型下需要抽取的属性字段
        - 每个 Constraint → 抽取时需遵守的规则
        """
        entity_types = (
            schema.entity_types if isinstance(schema, ProjectedSchema)
            else schema.entity_types
        )
        constraints = (
            schema.constraints if isinstance(schema, ProjectedSchema)
            else schema.constraints
        )

        type_descriptions = self._format_entity_types(entity_types)
        constraint_text = self._format_constraints(constraints) if constraints else ""

        system_prompt = self._get_entity_system_prompt()
        user_prompt = self._get_entity_user_prompt(
            type_descriptions=type_descriptions,
            constraint_rules=constraint_text,
            chunk_text=chunk_text,
            chunk_id=chunk_id,
        )

        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

    # ================================================================
    # 关系抽取 Prompt 生成
    # ================================================================

    def build_relation_prompt(
        self,
        schema: ProjectedSchema | OntologySchema,
        entities_json: list[dict],
        chunk_text: str,
        chunk_id: str = "",
    ) -> list[dict[str, str]]:
        """
        生成关系抽取的完整 prompt。

        Schema → Intent 转换逻辑:
        - 每个 Relation → 一个可抽取的关系类型 (domain→range)
        - 已抽取的 entities → 限定候选实体集合
        """
        relations = (
            schema.relations if isinstance(schema, ProjectedSchema)
            else schema.relations
        )

        relation_descriptions = self._format_relations(relations)

        system_prompt = self._get_relation_system_prompt()
        user_prompt = self._get_relation_user_prompt(
            relation_descriptions=relation_descriptions,
            entities_json=json.dumps(entities_json, ensure_ascii=False, indent=2),
            chunk_text=chunk_text,
            chunk_id=chunk_id,
        )

        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

    # ================================================================
    # Schema → Intent 格式化方法
    # ================================================================

    def _format_entity_types(self, entity_types: list[EntityType]) -> str:
        """将实体类型列表转换为 LLM 可读的结构化描述，包含属性的单位和值类型"""
        lines: list[str] = []
        for et in entity_types:
            prop_parts = []
            for p in et.properties[:12]:
                desc = p.name
                if p.unit:
                    desc += f"({p.unit})"
                if p.value_type and p.value_type not in ("xsd:string", "string"):
                    desc += f"[{p.value_type}]"
                prop_parts.append(desc)
            props_str = ", ".join(prop_parts) if prop_parts else "无特定属性"
            line = f"- type=\"{et.name_en}\" 中文名=\"{et.name}\" 属性=[{props_str}]"
            if et.description and et.description != et.name:
                line += f" 说明: {et.description[:60]}"
            lines.append(line)
        return "\n".join(lines)

    def _format_relations(self, relations: list[Relation]) -> str:
        """将关系列表转换为 LLM 可读的结构化描述"""
        lines: list[str] = []
        for i, r in enumerate(relations, 1):
            lines.append(
                f"- predicate=\"{r.name}\" predicate_en=\"{r.name_en}\" "
                f"subject类型={r.domain} object类型={r.range}"
            )
        return "\n".join(lines)

    def _format_constraints(self, constraints: list[Constraint]) -> str:
        """将约束规则转换为 LLM 可理解的规则描述"""
        if not constraints:
            return ""
        lines: list[str] = ["\n## 约束规则（抽取时需遵守）\n"]
        for c in constraints[:15]:
            lines.append(f"- [{c.id}] {c.message}")
        return "\n".join(lines)

    # ================================================================
    # Prompt 模板
    # ================================================================

    def _get_entity_system_prompt(self) -> str:
        if self.prompts_dir and (self.prompts_dir / "entity_system.md").exists():
            return (self.prompts_dir / "entity_system.md").read_text(encoding="utf-8")

        return """你是一名钻井工程知识图谱抽取助手。你的任务是从钻井设计文档中精确抽取结构化实体和属性。

**核心规则**:
1. 只抽取 Schema 中定义的实体类型，不创造新类型
2. 只抽取 Schema 中定义的属性字段，不添加额外属性
3. 属性值必须保持原文中的数值和单位，不做转换
4. 实体名称使用中文
5. 如果文本中没有某类型的实体，该类型返回空数组
6. 每个抽取结果必须标注来源文本片段 (evidence)"""

    def _get_entity_user_prompt(
        self,
        type_descriptions: str,
        constraint_rules: str,
        chunk_text: str,
        chunk_id: str,
    ) -> str:
        if self.prompts_dir and (self.prompts_dir / "entity_user.md").exists():
            template = (self.prompts_dir / "entity_user.md").read_text(encoding="utf-8")
            return template.format(
                type_descriptions=type_descriptions,
                constraint_rules=constraint_rules,
                chunk_text=chunk_text,
                chunk_id=chunk_id,
            )

        return f"""## Schema 定义的可抽取实体类型

{type_descriptions}

## 约束规则

{constraint_rules}

## 待抽取文本 (chunk_id: {chunk_id})

{chunk_text}

## 输出格式

请严格按以下 JSON 格式输出，不要添加任何解释文字:

```json
{{
  "chunk_id": "{chunk_id}",
  "entities": [
    {{
      "id": "e_001",
      "name": "实体名称（中文）",
      "type": "实体类型英文名",
      "properties": {{
        "属性名1": "属性值1",
        "属性名2": "属性值2"
      }},
      "evidence": "原文支持片段"
    }}
  ]
}}
```"""

    def _get_relation_system_prompt(self) -> str:
        if self.prompts_dir and (self.prompts_dir / "relation_system.md").exists():
            return (self.prompts_dir / "relation_system.md").read_text(encoding="utf-8")

        return """你是一名钻井工程知识图谱抽取助手。你的任务是根据已抽取的实体，从文本中抽取实体间的关系。

**核心规则**:
1. 只抽取 Schema 中定义的关系类型，不创造新关系
2. 关系的主语和宾语必须来自已抽取的实体列表
3. 关系名称使用中文
4. 注意关系的方向性 (domain → range)
5. 每个关系必须标注来源证据 (evidence)"""

    def _get_relation_user_prompt(
        self,
        relation_descriptions: str,
        entities_json: str,
        chunk_text: str,
        chunk_id: str,
    ) -> str:
        if self.prompts_dir and (self.prompts_dir / "relation_user.md").exists():
            template = (self.prompts_dir / "relation_user.md").read_text(encoding="utf-8")
            return template.format(
                relation_descriptions=relation_descriptions,
                entities_json=entities_json,
                chunk_text=chunk_text,
                chunk_id=chunk_id,
            )

        return f"""## Schema 定义的可抽取关系类型

{relation_descriptions}

## 已抽取的实体

{entities_json}

## 原文 (chunk_id: {chunk_id})

{chunk_text}

## 输出格式

请严格按以下 JSON 格式输出:

```json
{{
  "chunk_id": "{chunk_id}",
  "relations": [
    {{
      "id": "r_001",
      "subject": "主语实体名称",
      "predicate": "关系名称（中文）",
      "predicate_en": "关系英文名",
      "object": "宾语实体名称",
      "evidence": "原文支持片段"
    }}
  ]
}}
```"""
