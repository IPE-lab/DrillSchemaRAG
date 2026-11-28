"""
Pipeline 编排器 (v2) - 集成全部创新模块的端到端知识图谱构建流水线。

完整流程 (9 步):

  ┌──────────────┐    ┌──────────────────┐    ┌──────────────────────┐
  │ 1.Schema解析  │──►│ 2.文档加载/切分   │──►│ 3.Chunk级自适应投影   │
  └──────────────┘    └──────────────────┘    └──────────┬───────────┘
                                                          │
                                                          ▼
  ┌──────────────────────────────────────────────────────────────────┐
  │                 4. Schema-Driven 实体抽取                        │
  └──────────────────────────────────────────────┬───────────────────┘
                                                  │
                                                  ▼
  ┌──────────────────────┐    ┌──────────────────────────────────────┐
  │ 5. Chunk内关系抽取    │──►│ 6. 跨Chunk关系补全 (Cross-Chunk Link)│
  └──────────────────────┘    └──────────────────────┬───────────────┘
                                                      │
                                                      ▼
  ┌──────────────────────┐    ┌──────────────────────────────────────┐
  │ 7. 图谱组装          │──►│ 8. SHACL四级验证 + 自动修复          │
  └──────────────────────┘    └──────────────────────┬───────────────┘
                                                      │
                                                      ▼
                                              ┌───────────────┐
                                              │ 9. 多格式导出  │
                                              └───────────────┘

  多文档模式额外步骤:
    → 对每份文档执行 Step 1-9
    → 跨文档实体对齐 (Cross-Doc Entity Alignment)
    → 构建多文档分层图谱 (MultiDocKnowledgeGraph)
    → 支持跨井联合查询 & Hybrid Retrieval
"""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path

from .config import AppConfig
from .llm.openai_llm import create_llm
from .llm.base import BaseLLM
from .schema.parser import SchemaParser
from .schema.projector import SchemaProjector, ProjectedSchema
from .schema.models import OntologySchema
from .document.loader import DocumentLoader
from .document.chunker import DocumentChunker, Chunk
from .extraction.prompt_builder import PromptBuilder
from .extraction.entity_extractor import EntityExtractor, ExtractedEntity
from .extraction.relation_extractor import RelationExtractor, ExtractedRelation
from .extraction.cross_chunk_linker import CrossChunkLinker
from .graph.builder import GraphBuilder
from .graph.post_processor import PostProcessor
from .graph.validator import GraphValidator
from .graph.exporter import GraphExporter
from .graph.models import KnowledgeGraph
from .graph.multi_doc import (
    MultiDocKnowledgeGraph, DocumentGraph, CrossDocEntityAligner,
)

logger = logging.getLogger(__name__)


class Pipeline:
    """
    端到端知识图谱构建流水线 (v2)。

    新增能力 (相比 v1):
    - Chunk 级自适应 Schema Projection
    - 跨 Chunk 关系补全
    - SHACL 四级深度验证 + 自动修复
    - 多文档分层图谱构建
    - 图谱增强 Hybrid Retrieval
    """

    def __init__(self, config: AppConfig, llm: BaseLLM | None = None):
        self.config = config
        self.llm = llm or create_llm(config.llm)
        self._base_dir = Path(config.output.dir)
        self._prompt_builder = PromptBuilder(
            prompts_dir=Path(__file__).parent.parent / "prompts"
        )

    # ================================================================
    # 单文档流水线
    # ================================================================

    def run(self) -> KnowledgeGraph:
        """执行单文档知识图谱构建"""
        start_time = time.time()
        logger.info("=" * 60)
        logger.info("Drilling KG Pipeline v2 - 单文档模式")
        logger.info("=" * 60)

        # Step 1: Schema
        logger.info("\n[Step 1/9] 解析 Ontology Schema...")
        schema = self._parse_schema()

        # Step 2: Document
        logger.info("\n[Step 2/9] 加载并切分文档...")
        doc_text = DocumentLoader(self.config.document.path).load()
        chunks = DocumentChunker(
            self.config.document.chunk_size,
            self.config.document.chunk_overlap,
        ).chunk(doc_text)
        if self.config.document.max_chunks:
            chunks = chunks[: self.config.document.max_chunks]
            logger.info("  [快速测试] 限制为前 %d chunks", len(chunks))

        # Step 3: Chunk-Adaptive Projection
        logger.info("\n[Step 3/9] Chunk 级自适应 Schema Projection...")
        projector = SchemaProjector(
            full_schema=schema, llm=self.llm, mode="chunk_adaptive"
        )
        doc_projection = projector.project_for_document(doc_text)

        # Step 4: Entity Extraction
        logger.info("\n[Step 4/9] Schema-Driven 实体抽取...")
        entities = self._extract_entities_adaptive(chunks, projector)
        entities = [e for e in entities if e.name and e.type]
        logger.info("  有效实体: %d", len(entities))
        self._save_checkpoint("entities", entities)

        # Step 5: In-Chunk Relation Extraction
        logger.info("\n[Step 5/9] Chunk 内关系抽取...")
        relations = self._extract_relations(chunks, entities, doc_projection)
        self._save_checkpoint("relations", relations)

        # Step 6: Cross-Chunk Relation Completion
        logger.info("\n[Step 6/9] 跨 Chunk 关系补全...")
        linker = CrossChunkLinker(llm=self.llm, confidence_threshold=0.6)
        cross_relations = linker.complete_relations(entities, relations, doc_projection)
        all_relations = relations + cross_relations
        all_relations = [r for r in all_relations if r.subject and r.predicate and r.object]
        logger.info("  关系总计: %d (chunk内 %d + 跨chunk %d)",
                     len(all_relations), len(relations), len(cross_relations))

        # Step 7: Graph Assembly
        logger.info("\n[Step 7/10] 知识图谱组装...")
        builder = GraphBuilder()
        kg = builder.build(entities, all_relations)

        # Step 8: Post-Processing (垃圾过滤 + 共指消解 + domain/range 重映射 + 置信度)
        logger.info("\n[Step 8/10] 图谱后处理...")
        pp = PostProcessor()
        pp_report = pp.process(kg)
        logger.info("  %s", pp_report.summary())

        # Step 9: SHACL Deep Validation (跳过 LLM 反思以加速)
        logger.info("\n[Step 9/10] SHACL 验证...")
        validator = GraphValidator(schema, llm=self.llm)
        report = validator.validate(kg, auto_fix=True, triple_reflection=False)
        logger.info("  %s", report.summary())

        # Step 10: Export
        logger.info("\n[Step 10/10] 多格式导出...")
        self._export(kg, report, pp_report)

        elapsed = time.time() - start_time
        logger.info("\n" + "=" * 60)
        logger.info("Pipeline 完成! 耗时 %.1fs", elapsed)
        logger.info("  %s", kg.summary())
        logger.info("  验证: %s", report.summary())
        logger.info("=" * 60)

        return kg

    # ================================================================
    # 多文档流水线
    # ================================================================

    def run_multi_doc(self, doc_paths: list[str]) -> MultiDocKnowledgeGraph:
        """执行多文档知识图谱构建"""
        start_time = time.time()
        logger.info("=" * 60)
        logger.info("Drilling KG Pipeline v2 - 多文档模式 (%d 文档)", len(doc_paths))
        logger.info("=" * 60)

        schema = self._parse_schema()
        multi_kg = MultiDocKnowledgeGraph()

        for i, doc_path in enumerate(doc_paths):
            logger.info("\n--- 文档 %d/%d: %s ---", i + 1, len(doc_paths), doc_path)

            try:
                doc_text = DocumentLoader(doc_path).load()
                chunks = DocumentChunker(
                    self.config.document.chunk_size,
                    self.config.document.chunk_overlap,
                ).chunk(doc_text)

                projector = SchemaProjector(
                    full_schema=schema, llm=self.llm, mode="chunk_adaptive"
                )
                doc_projection = projector.project_for_document(doc_text)

                entities = self._extract_entities_adaptive(chunks, projector)
                relations = self._extract_relations(chunks, entities, doc_projection)

                linker = CrossChunkLinker(llm=self.llm)
                cross_relations = linker.complete_relations(entities, relations, doc_projection)

                builder = GraphBuilder()
                kg = builder.build(entities, relations + cross_relations)

                pp = PostProcessor()
                pp.process(kg)

                doc_id = Path(doc_path).stem
                well_name = self._detect_well_name(entities)
                block_name = self._detect_block_name(doc_text)

                doc_graph = DocumentGraph(
                    doc_id=doc_id,
                    doc_name=Path(doc_path).name,
                    well_name=well_name,
                    block_name=block_name,
                    kg=kg,
                )
                multi_kg.add_document_graph(doc_graph)
                logger.info("  => %s | %s | %s", doc_id, well_name, kg.summary())

            except Exception as e:
                logger.error("文档处理失败: %s - %s", doc_path, e)
                continue

        # 跨文档实体对齐
        logger.info("\n--- 跨文档实体对齐 ---")
        aligner = CrossDocEntityAligner(similarity_threshold=0.85)
        aligner.align(multi_kg)

        # 验证与导出
        logger.info("\n--- 导出多文档图谱 ---")
        self._export_multi_doc(multi_kg)

        elapsed = time.time() - start_time
        logger.info("\n" + "=" * 60)
        logger.info("多文档 Pipeline 完成! 耗时 %.1fs", elapsed)
        logger.info("  %s", multi_kg.summary())
        logger.info("=" * 60)

        return multi_kg

    # ================================================================
    # 内部方法
    # ================================================================

    def _save_checkpoint(self, name: str, items: list) -> None:
        """保存中间结果，方便调试和断点恢复"""
        self._base_dir.mkdir(parents=True, exist_ok=True)
        path = self._base_dir / f"checkpoint_{name}.json"
        data = []
        for item in items:
            if hasattr(item, '__dict__'):
                d = {}
                for k, v in item.__dict__.items():
                    d[k] = v
                data.append(d)
            else:
                data.append(str(item))
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        logger.info("  Checkpoint 已保存: %s (%d items)", path.name, len(items))

    def _parse_schema(self) -> OntologySchema:
        return SchemaParser(
            self.config.schema_.schema_dir,
            self.config.schema_.files,
        ).parse()

    def _extract_entities_adaptive(
        self,
        chunks: list[Chunk],
        projector: SchemaProjector,
    ) -> list[ExtractedEntity]:
        """使用 Chunk 级自适应投影的实体抽取"""
        extractor = EntityExtractor(
            self.llm, self._prompt_builder,
            max_retries=self.config.extraction.max_retries,
        )
        all_entities: list[ExtractedEntity] = []

        for i, chunk in enumerate(chunks):
            chunk_schema = projector.project_for_chunk(
                chunk.text, section=chunk.section, chunk_type=chunk.chunk_type
            )
            logger.info(
                "实体抽取: chunk %d/%d (%s, %s, %d types)",
                i + 1, len(chunks), chunk.id, chunk.chunk_type,
                len(chunk_schema.entity_types),
            )
            entities = extractor.extract_from_chunk(chunk, chunk_schema)
            all_entities.extend(entities)

        merged = extractor._merge_entities(all_entities)
        logger.info("实体合并: %d → %d", len(all_entities), len(merged))
        return merged

    def _extract_relations(
        self,
        chunks: list[Chunk],
        entities: list[ExtractedEntity],
        projected: ProjectedSchema,
    ) -> list[ExtractedRelation]:
        extractor = RelationExtractor(
            self.llm, self._prompt_builder,
            max_retries=self.config.extraction.max_retries,
        )
        return extractor.extract_from_chunks(chunks, entities, projected)

    def _export(self, kg: KnowledgeGraph, report, pp_report=None) -> None:
        self._base_dir.mkdir(parents=True, exist_ok=True)

        val_data = report.to_dict()
        if pp_report:
            val_data["post_processing"] = pp_report.summary()
        with open(self._base_dir / "validation_report.json", "w", encoding="utf-8") as f:
            json.dump(val_data, f, ensure_ascii=False, indent=2)

        exporter = GraphExporter(self._base_dir)
        exporter.export(kg, self.config.output.formats)

    def _export_multi_doc(self, multi_kg: MultiDocKnowledgeGraph) -> None:
        self._base_dir.mkdir(parents=True, exist_ok=True)

        out = {
            "summary": multi_kg.summary(),
            "documents": {
                doc_id: {
                    "well_name": dg.well_name,
                    "block_name": dg.block_name,
                    "entity_count": dg.kg.entity_count,
                    "triple_count": dg.kg.triple_count,
                }
                for doc_id, dg in multi_kg.doc_graphs.items()
            },
            "global_entities": [
                {
                    "id": e.global_id,
                    "name": e.canonical_name,
                    "type": e.type,
                    "scope": e.scope,
                    "source_docs": e.source_docs,
                    "aliases": e.aliases,
                }
                for e in multi_kg.global_entities
            ],
            "cross_doc_triples": [t.to_dict() for t in multi_kg.cross_doc_triples],
        }

        with open(self._base_dir / "multi_doc_kg.json", "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=2)

    @staticmethod
    def _detect_well_name(entities: list[ExtractedEntity]) -> str:
        for e in entities:
            if e.type == "Well" and e.name:
                return e.name
            well_name = e.properties.get("井名", "")
            if well_name:
                return well_name
        return ""

    @staticmethod
    def _detect_block_name(doc_text: str) -> str:
        import re
        match = re.search(r'(?:block|区块)\s*[:：]\s*([A-Za-z0-9_-]+)', doc_text[:2000], re.IGNORECASE)
        return match.group(1) if match else ""
