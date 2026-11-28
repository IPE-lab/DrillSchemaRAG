# DrillSchemaRAG

Research software for evidence-traceable knowledge extraction and reuse in offshore well planning. The package covers document segmentation, ontology-guided extraction, knowledge graph construction and validation, evidence retrieval, and planning support.

## Associated paper

Jiahao Zhang, Botao Lin, Xueyin Han, Han Meng, and Yan Jin. "Evidence Traceable Knowledge Extraction and Reuse for Offshore Well Planning." *SPE Journal*, SPE 237363 (accepted; final publication details pending).

**DOI:** Link to be added after online publication.

## Method overview

![DrillSchemaRAG workflow: schema-guided knowledge graph construction, cross-document alignment, and hybrid retrieval](assets/DrillSchemaRAG-overview.png)

The workflow connects single-document knowledge graph construction, cross-document graph alignment, and evidence-linked retrieval and question answering.

## Release status

The `ontology/` directory provides a parseable set of representative classes, properties, relationships, and a structural constraint corresponding to the ontology schematic in the SPE Journal article. The package demonstrates the main method components using this public schema.

## Data availability

The offshore drilling design documents used in the study are confidential and are not distributed here. This directory contains no source documents, extracted well instances, annotation records, evaluation answers, model outputs, or field screenshots. `demo_method.py` uses invented labels solely to check software connections.

## Local method check

Install `requirements.txt`, then run `python demo_method.py`. The check parses the public schema, splits a temporary document, validates a small graph, exercises path/BFS/semantic/document retrieval, applies reciprocal rank fusion to graph triples, organizes an evidence chain, and invokes the planning support interface. The small embedding in the demo is deterministic test code, not the model used in the study. No API key or network connection is needed for this check.

The full extraction pipeline is available through `run.py` with a configured language model and document input. Copy `config.example.yaml` to `config.yaml`, supply your own permitted input, and set both model endpoints before running it. The optional in-process local embedding backend requires `sentence-transformers`; legacy `.doc` loading requires a separate converter or Windows COM dependencies.

## Included components

- `src/document/`: document loading and structure-aware chunking.
- `src/schema/`: schema models, parsing, and chunk-adaptive projection.
- `src/extraction/`: prompt construction, entity and relation extraction, and cross-chunk linking.
- `src/graph/`: graph models, construction, validation, post-processing, and cross-document integration.
- `src/retrieval/`: schema-path, graph BFS, vector, and source-document retrieval; reciprocal rank fusion of graph triples and evidence-chain organization.
- `src/application/`: planning-support assembly from a supplied knowledge graph.
- `src/llm/`: configurable language-model and embedding interfaces.
- `prompts/`: general extraction prompt templates.
- `ontology/`: public, representative schema tables and a structural constraint used by the local check.
