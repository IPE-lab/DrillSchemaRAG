"""Offline wiring check using invented labels and no field measurements."""
from __future__ import annotations

import hashlib
import tempfile
from pathlib import Path

from src.application.well_design_assistant import WellDesignAssistant
from src.document.chunker import DocumentChunker
from src.graph.models import Entity, KnowledgeGraph, Triple
from src.graph.multi_doc import DocumentGraph, MultiDocKnowledgeGraph
from src.graph.validator import GraphValidator
from src.retrieval.hybrid_retriever import HybridRetriever
from src.schema.parser import SchemaParser


class LocalEmbedding:
    """Deterministic character features for a wiring check, not the study model."""

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors = []
        for text in texts:
            vector = [0.0] * 128
            for i in range(max(1, len(text) - 1)):
                token = text[i:i + 2]
                bucket = hashlib.blake2b(token.encode(), digest_size=2).digest()
                vector[int.from_bytes(bucket) % len(vector)] += 1.0
            vectors.append(vector)
        return vectors


def main() -> None:
    root = Path(__file__).parent
    schema = SchemaParser(root / "ontology", [
        "01_class_hierarchy.md", "02_property_dictionary.md",
        "03_relation_model.md", "06_shacl_constraints.md",
    ]).parse()
    source_text = (
        "### [heading1] Illustration\n"
        "DemoWell contains DemoSection. DemoSection has DemoOperation. "
        "DemoOperation has DemoRisk. DemoRisk has DemoMeasure. "
        "These labels are invented to check the software connections only.\n"
    )
    chunks = DocumentChunker().chunk(source_text)
    doc = "Illustration"
    entities = [
        Entity(id="e1", name="DemoWell", type="Well", doc_source=doc),
        Entity(id="e2", name="DemoSection", type="WellSection",
               properties={"开次序号": "1"}, doc_source=doc),
        Entity(id="e3", name="DemoOperation", type="Operation", doc_source=doc),
        Entity(id="e4", name="DemoRisk", type="Risk", doc_source=doc),
        Entity(id="e5", name="DemoMeasure", type="SafetyMeasure", doc_source=doc),
    ]
    triples = [
        Triple("DemoWell", "包含井段", "DemoSection", predicate_en="hasSection", doc_source=doc),
        Triple("DemoSection", "包含作业", "DemoOperation", predicate_en="hasOperation", doc_source=doc),
        Triple("DemoOperation", "存在风险", "DemoRisk", predicate_en="hasRisk", doc_source=doc),
        Triple("DemoRisk", "具有缓解措施", "DemoMeasure", predicate_en="hasMitigation", doc_source=doc),
    ]
    kg = KnowledgeGraph(entities=entities, triples=triples)
    validation = GraphValidator(schema).validate(kg, triple_reflection=False)
    missing_section = GraphValidator(schema).validate(
        KnowledgeGraph(entities=[Entity(id="e0", name="EmptyDemoWell", type="Well")]),
        triple_reflection=False,
    )

    with tempfile.TemporaryDirectory() as temp_dir:
        (Path(temp_dir) / f"{doc}.txt").write_text(source_text, encoding="utf-8")
        result = HybridRetriever(
            kg, embedding_fn=LocalEmbedding(), txt_dir=temp_dir,
        ).retrieve("DemoWell 井段 风险", doc_hint=doc)

    corpus = MultiDocKnowledgeGraph()
    corpus.add_document_graph(DocumentGraph(
        doc_id=doc, doc_name=doc, well_name="DemoWell",
        block_name="DemoBlock", kg=kg,
    ))
    support = WellDesignAssistant(corpus).analyze(
        block="DemoBlock", target_depth=1.0, target_formations=[],
    )

    assert len(schema.entity_types) == 17
    assert validation.error_count == 0
    assert any(issue.category == "cardinality" for issue in missing_section.issues)
    assert result.graph_context and result.graph_context.triples
    assert result.vector_hits
    assert result.chunk_hits
    assert result.organized_evidence and result.organized_evidence.chains
    assert any(chain.end_entity == "DemoMeasure" for chain in result.organized_evidence.chains)
    assert support.neighbor_wells
    assert support.section_recommendations
    print(f"schema={schema.summary()}")
    print(f"chunks={len(chunks)} validation_errors={validation.error_count}")
    print(f"fused_triples={len(result.graph_context.triples)} chunk_hits={len(result.chunk_hits)}")
    print(f"evidence_chains={result.organized_evidence.total_chains}")
    print(f"planning_references={len(support.section_recommendations)}")


if __name__ == "__main__":
    main()
