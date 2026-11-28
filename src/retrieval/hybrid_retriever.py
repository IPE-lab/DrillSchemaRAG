"""
Hybrid Retriever - 图谱结构检索 + 向量语义检索 + 原始文档chunk检索的融合检索器

四路检索融合策略:
  Route 1: Schema-Guided Path Query — 根据问题类型选择 Schema 定义的查询路径
  Route 2: Graph BFS Retrieval — 从锚点实体沿关系路径展开子图
  Route 3: Vector Semantic Retrieval — 用领域嵌入模型检索相关三元组/实体
  Route 4: Document Chunk Retrieval — 原始文档切片嵌入检索

融合方式:
  对多路结果做合并去重，返回结构化知识 + 原文片段的综合上下文。

v3: 增强检索证据 — triple evidence / entity properties / 原始chunk 全部纳入
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from ..graph.models import KnowledgeGraph, Entity, Triple
from ..llm.base import BaseLLM
from .graph_retriever import GraphRetriever, SubgraphContext
from .evidence_chain import EvidenceChainBuilder, OrganizedEvidence

logger = logging.getLogger(__name__)


class EmbeddingFunc(Protocol):
    def embed(self, texts: list[str]) -> list[list[float]]:
        ...


@dataclass
class RetrievalResult:
    """混合检索结果"""
    query: str
    context_text: str = ""
    graph_context: SubgraphContext | None = None
    vector_hits: list[dict] = field(default_factory=list)
    chunk_hits: list[dict] = field(default_factory=list)
    answer: str = ""
    matched_doc: str = ""
    evidence_entities: list[dict] = field(default_factory=list)
    evidence_triples: list[dict] = field(default_factory=list)
    organized_evidence: OrganizedEvidence | None = None

    @property
    def total_triples(self) -> int:
        n = len(self.graph_context.triples) if self.graph_context else 0
        return n + len(self.vector_hits)


QUESTION_ROUTE_MAP: dict[str, list[list[str]]] = {
    "设计井深|井深|多深": [["设计井深"]],
    "井段|开次": [["包含井段"]],
    "套管|钢级": [["包含井段", "包含套管"], ["包含套管"]],
    "钻井液|密度|粘度": [["包含井段", "使用钻井液"], ["使用钻井液"]],
    "钻头|PDC|牙轮": [["包含井段", "使用钻头"], ["使用钻头"]],
    "地层|钻遇": [["包含井段", "钻遇地层"], ["钻遇地层"]],
    "断层|断距": [["包含井段", "钻遇断层"], ["钻遇断层"]],
    "风险|漏失|井涌|溢流": [["包含井段", "包含作业", "存在风险"], ["存在风险"]],
    "安全措施|措施|井控": [["存在风险", "具有缓解措施"], ["具有缓解措施"]],
    "应急|井喷|H2S": [["存在风险", "具有应急程序"]],
    "固井|水泥": [["包含井段", "包含作业"]],
    "试压|压力": [["试压标准"]],
    "起钻|条件": [["前置条件"]],
    "目的层|层位|完钻": [["目的层"], ["钻遇地层"]],
    "井别|井型|水平井|侧钻": [["具有井口"]],
    "防喷器|BOP": [["具有井口"]],
    "井身结构|井眼尺寸": [["包含井段"]],
}


class HybridRetriever:
    """
    图谱增强的混合检索器 (v2: 文档隔离)

    改进:
    1. 先匹配问题对应的源文档，缩小检索范围
    2. 在文档子图内执行三路融合检索
    3. 保留完整的检索证据 (entities + triples)
    """

    def __init__(
        self,
        kg: KnowledgeGraph,
        llm: BaseLLM | None = None,
        embedding_fn: EmbeddingFunc | None = None,
        txt_dir: str | Path | None = None,
    ):
        self.kg = kg
        self.llm = llm
        self.embedding_fn = embedding_fn
        self.txt_dir = Path(txt_dir) if txt_dir else None
        self._chunk_cache: dict[str, tuple[list[str], list[list[float]]]] = {}
        self.disabled_routes: set[str] = set()

        # 按文档分组索引
        self._doc_entities: dict[str, list[Entity]] = {}
        self._doc_triples: dict[str, list[Triple]] = {}
        self._doc_names: list[str] = []
        for e in kg.entities:
            self._doc_entities.setdefault(e.doc_source, []).append(e)
        for t in kg.triples:
            self._doc_triples.setdefault(t.doc_source, []).append(t)
        self._doc_names = sorted(set(
            list(self._doc_entities.keys()) + list(self._doc_triples.keys())
        ))
        if "" in self._doc_names:
            self._doc_names.remove("")

        # 全局三元组嵌入索引（用于向量检索）
        self._triple_texts: list[str] = []
        self._triple_refs: list[Triple] = []
        for t in kg.triples:
            self._triple_texts.append(f"{t.subject} {t.predicate} {t.object}")
            self._triple_refs.append(t)

        self._triple_embeddings: list[list[float]] | None = None
        if embedding_fn and self._triple_texts:
            try:
                self._triple_embeddings = self._embed_texts(embedding_fn, self._triple_texts)
            except Exception as e:
                logger.warning("三元组嵌入计算失败: %s", e)
                self._triple_embeddings = None

    @staticmethod
    def _embed_texts(embedding_fn: EmbeddingFunc, texts: list[str]) -> list[list[float]] | None:
        """Batch embed with Ollama-safe chunk size and per-item fallback."""
        batch_size = 64
        all_embs: list[list[float]] = []
        for i in range(0, len(texts), batch_size):
            batch = [t[:512] if t else " " for t in texts[i:i + batch_size]]
            try:
                all_embs.extend(embedding_fn.embed(batch))
            except Exception as e:
                logger.warning("嵌入批次 %d 失败 (%s)，逐条重试", i // batch_size, e)
                for text in batch:
                    try:
                        all_embs.extend(embedding_fn.embed([text]))
                    except Exception as e2:
                        logger.warning("单条嵌入失败，跳过: %s", e2)
                        all_embs.append([0.0])
        return all_embs

    def _match_doc(self, query: str, doc_hint: str = "") -> str:
        """根据问题和可选的文档提示，匹配最相关的源文档"""
        if doc_hint:
            norm_hint = self._norm_doc(doc_hint)
            for dn in self._doc_names:
                if self._norm_doc(dn) == norm_hint or norm_hint in self._norm_doc(dn) or self._norm_doc(dn) in norm_hint:
                    return dn
            best_score, best_dn = 0, ""
            for dn in self._doc_names:
                s = self._doc_sim(norm_hint, self._norm_doc(dn))
                if s > best_score:
                    best_score, best_dn = s, dn
            if best_score > 0.5:
                return best_dn

        # 从 query 中提取可能的井名/油田名，和文档名匹配
        well_patterns = re.findall(
            r'[A-Z]{1,3}\d{1,3}[-]?\d*[-]?\d*[A-Z]*[-]?[A-Z]*\d*[HhSs]*\d*',
            query
        )
        cn_patterns = re.findall(r'[\u4e00-\u9fff]{2,6}\d{1,3}[-]\d', query)
        candidates = well_patterns + cn_patterns

        for cand in candidates:
            cand_lower = cand.lower()
            for dn in self._doc_names:
                if cand_lower in dn.lower() or cand in dn:
                    return dn

        return ""

    @staticmethod
    def _norm_doc(s: str) -> str:
        s = re.sub(r'^[\d\.\s@]+', '', s)
        s = re.sub(r'[（()）\[\]【】\s_\-]', '', s)
        return s.lower()

    @staticmethod
    def _doc_sim(a: str, b: str) -> float:
        if not a or not b:
            return 0.0
        common = sum(1 for c in a if c in b)
        return common / max(len(a), len(b))

    def _build_doc_kg(self, doc_name: str) -> KnowledgeGraph:
        """构建单文档子图"""
        entities = self._doc_entities.get(doc_name, [])
        triples = self._doc_triples.get(doc_name, [])
        return KnowledgeGraph(entities=list(entities), triples=list(triples))

    # ── Route 4: Document Chunk Retrieval ──

    def _chunk_retrieve(self, query: str, doc_name: str, top_k: int = 5) -> list[dict]:
        """从原始文档txt中切片并语义检索相关片段 (带缓存)"""
        if not self.embedding_fn or not self.txt_dir or not doc_name:
            return []

        if doc_name in self._chunk_cache:
            chunks, chunk_embs = self._chunk_cache[doc_name]
        else:
            doc_text = self._load_doc_text(doc_name)
            if not doc_text:
                return []
            chunks = self._split_chunks(doc_text, chunk_size=800, overlap=200)
            if not chunks:
                return []
            try:
                batch_size = 64
                chunk_embs: list[list[float]] = []
                for i in range(0, len(chunks), batch_size):
                    chunk_embs.extend(self.embedding_fn.embed(chunks[i:i + batch_size]))
                self._chunk_cache[doc_name] = (chunks, chunk_embs)
            except Exception as e:
                logger.warning("chunk嵌入失败: %s", e)
                return []

        try:
            query_emb = self.embedding_fn.embed([query])[0]
        except Exception:
            return []

        scored = []
        for i, ce in enumerate(chunk_embs):
            sim = self._cosine_sim(query_emb, ce)
            scored.append((sim, i))
        scored.sort(key=lambda x: x[0], reverse=True)

        results: list[dict] = []
        for sim, idx in scored[:top_k]:
            if sim < 0.2:
                break
            results.append({"text": chunks[idx], "score": round(sim, 4), "source": doc_name})
        return results

    def _load_doc_text(self, doc_name: str) -> str:
        """加载对应文档名的txt文件"""
        if not self.txt_dir:
            return ""
        norm = re.sub(r'[（()）\[\]【】\s_]', '', doc_name)
        for f in self.txt_dir.iterdir():
            if not f.suffix.lower() == '.txt':
                continue
            fn = re.sub(r'[（()）\[\]【】\s_]', '', f.stem)
            if fn == norm or norm in fn or fn in norm:
                try:
                    return f.read_text(encoding='utf-8')
                except Exception:
                    return ""
        return ""

    @staticmethod
    def _split_chunks(text: str, chunk_size: int = 800, overlap: int = 200) -> list[str]:
        chunks: list[str] = []
        start = 0
        while start < len(text):
            end = start + chunk_size
            chunks.append(text[start:end])
            start = end - overlap
        return [c for c in chunks if len(c.strip()) > 50]

    def _assemble_context(self, merged: SubgraphContext, ranked_evidence: list[dict]) -> str:
        """将四路融合后的图谱与原文证据按 RRF 排名组装为上下文。"""
        sections: list[str] = []
        if merged.entities:
            sections.append("## 相关实体")
            for entity in merged.entities:
                props = ", ".join(f"{k}={v}" for k, v in entity.properties.items() if v)
                sections.append(f"- {entity.name} [{entity.type}]" + (f": {props}" if props else ""))

        if ranked_evidence:
            sections.append("\n## RRF 融合证据")
            for rank, hit in enumerate(ranked_evidence, 1):
                if hit["kind"] == "triple":
                    triple = hit["item"]
                    sections.append(
                        f"{rank}. 图谱: ({triple.subject}, {triple.predicate}, {triple.object})"
                    )
                    if triple.evidence:
                        sections.append(f"   原文: {triple.evidence.strip()[:300]}")
                else:
                    chunk = hit["item"]
                    sections.append(f"{rank}. 原始文档片段 [{chunk['source']}]")
                    sections.append(chunk["text"][:600])

        return "\n".join(sections)

    def retrieve(self, query: str, top_k: int = 15, doc_hint: str = "") -> RetrievalResult:
        """执行文档隔离的混合检索"""
        matched_doc = self._match_doc(query, doc_hint)
        result = RetrievalResult(query=query, matched_doc=matched_doc)

        if matched_doc:
            doc_kg = self._build_doc_kg(matched_doc)
            logger.debug("文档隔离检索: %s (%d实体, %d三元组)",
                        matched_doc[:30], doc_kg.entity_count, doc_kg.triple_count)
        else:
            doc_kg = self.kg
            logger.debug("未匹配文档，使用全局图谱 (%d实体, %d三元组)",
                        doc_kg.entity_count, doc_kg.triple_count)

        doc_retriever = GraphRetriever(doc_kg, max_hops=2)

        # Route 1: Schema-Guided Path Query
        if "schema_path" not in self.disabled_routes:
            path_context = self._schema_guided_query(query, doc_kg, doc_retriever)
        else:
            path_context = SubgraphContext(anchor_entity="")

        # Route 2: Graph BFS Retrieval
        if "bfs" not in self.disabled_routes:
            bfs_context = doc_retriever.retrieve(query, top_k=top_k)
        else:
            bfs_context = SubgraphContext(anchor_entity="")

        # Route 3: Vector Retrieval (scoped to doc)
        if "vector" not in self.disabled_routes:
            vector_hits = self._vector_retrieve(query, top_k=top_k, doc_filter=matched_doc)
        else:
            vector_hits = []

        # Route 4: Document Chunk Retrieval
        if "chunk" not in self.disabled_routes:
            chunk_hits = self._chunk_retrieve(query, matched_doc, top_k=5)
        else:
            chunk_hits = []

        # Fusion
        merged, ranked_evidence = self._fuse_results(
            path_context, bfs_context, vector_hits, chunk_hits, doc_kg, top_k,
        )

        result.graph_context = merged
        result.vector_hits = vector_hits
        result.chunk_hits = chunk_hits

        # Build context from the four-route RRF ranking.
        anchor = merged.anchor_entity or (merged.triples[0].subject if merged.triples else "")
        if anchor and merged.triples:
            result.organized_evidence = EvidenceChainBuilder(doc_kg).build_chains(
                anchor, merged.triples, query=query, max_depth=5,
            )
        result.context_text = self._assemble_context(merged, ranked_evidence)
        if result.organized_evidence and result.organized_evidence.chains:
            result.context_text += "\n" + result.organized_evidence.to_text()

        # Preserve full evidence
        result.evidence_entities = [
            {"name": e.name, "type": e.type, "properties": e.properties,
             "evidence": e.evidence, "doc": e.doc_source}
            for e in merged.entities
        ]
        result.evidence_triples = [
            {"subject": t.subject, "predicate": t.predicate, "object": t.object,
             "type": t.triple_type, "evidence": t.evidence,
             "phase": t.phase, "doc": t.doc_source}
            for t in merged.triples
        ]

        return result

    def retrieve_and_answer(self, query: str, top_k: int = 15, doc_hint: str = "") -> RetrievalResult:
        """检索 + LLM 生成答案"""
        result = self.retrieve(query, top_k, doc_hint)

        if self.llm and result.context_text:
            answer_prompt = f"""基于以下钻井设计知识回答问题。优先使用提供的图谱三元组和原文片段，不要编造。

{result.context_text}

## 问题
{query}

## 要求
- 用中文回答，保持原始数值和单位
- 引用来源信息中的具体数据
- 如果信息不足以回答，明确说明"""

            messages = [
                {"role": "system", "content": "你是钻井工程知识助手，基于知识图谱和原始文档回答工程问题。"},
                {"role": "user", "content": answer_prompt},
            ]
            resp = self.llm.chat(messages)
            result.answer = resp.content

        return result

    def _schema_guided_query(
        self, query: str, doc_kg: KnowledgeGraph, doc_retriever: GraphRetriever
    ) -> SubgraphContext:
        """根据问题类型选择 Schema 路径执行检索"""
        context = SubgraphContext(anchor_entity="")

        matched_paths: list[list[str]] = []
        for pattern, paths in QUESTION_ROUTE_MAP.items():
            keywords = pattern.split("|")
            if any(kw in query for kw in keywords):
                matched_paths.extend(paths)

        if not matched_paths:
            return context

        start_entities = self._find_start_entities(query, doc_kg)
        if not start_entities:
            # Fallback: use Well-type entities from this doc's KG
            start_entities = [e.name for e in doc_kg.entities
                            if e.type in ("Well", "DrillingProject", "Platform")][:3]

        for start in start_entities[:5]:
            for path in matched_paths:
                path_ctx = doc_retriever.retrieve_by_path(start, path)
                context.entities.extend(path_ctx.entities)
                context.triples.extend(path_ctx.triples)

        if context.entities:
            context.anchor_entity = start_entities[0] if start_entities else ""

        return context

    def _find_start_entities(self, query: str, doc_kg: KnowledgeGraph) -> list[str]:
        """从问题中找到起始实体（增强版）"""
        found: list[tuple[int, str]] = []

        for e in doc_kg.entities:
            if len(e.name) < 2:
                continue
            # Exact substring match
            if e.name in query:
                found.append((len(e.name) * 2, e.name))
                continue
            # Normalized match (remove quotes, spaces)
            e_norm = re.sub(r'[\s"\'""'']', '', e.name.lower())
            q_norm = re.sub(r'[\s"\'""'']', '', query.lower())
            if len(e_norm) >= 3 and e_norm in q_norm:
                found.append((len(e_norm), e.name))
                continue
            # Match a well identifier in the query against an entity name.
            if e.type in ("Well", "DrillingProject", "Platform"):
                well_patterns = re.findall(
                    r'[A-Z]{1,3}\d{1,3}[-]?\d*[-]?\d*[A-Z]*[-]?[A-Z]*\d*',
                    query, re.IGNORECASE
                )
                for wp in well_patterns:
                    if wp.lower() in e.name.lower() or e.name.lower().startswith(wp.lower()):
                        found.append((len(wp), e.name))

        found.sort(key=lambda x: x[0], reverse=True)
        seen = set()
        result = []
        for _, name in found:
            if name not in seen:
                seen.add(name)
                result.append(name)
        return result

    def _vector_retrieve(self, query: str, top_k: int = 15, doc_filter: str = "") -> list[dict]:
        """向量语义检索，可选文档过滤"""
        if not self.embedding_fn or not self._triple_embeddings:
            return []

        try:
            query_emb = self.embedding_fn.embed([query])[0]
        except Exception:
            return []

        scored: list[tuple[float, int]] = []
        for i, temb in enumerate(self._triple_embeddings):
            if doc_filter and self._triple_refs[i].doc_source != doc_filter:
                continue
            sim = self._cosine_sim(query_emb, temb)
            scored.append((sim, i))

        scored.sort(key=lambda x: x[0], reverse=True)

        results: list[dict] = []
        for sim, idx in scored[:top_k * 2]:
            if sim < 0.2:
                continue
            t = self._triple_refs[idx]
            results.append({
                "triple": t.to_tuple(),
                "score": round(sim, 4),
                "type": t.triple_type,
                "doc": t.doc_source,
            })
            if len(results) >= top_k:
                break

        return results

    def _fuse_results(
        self,
        path_ctx: SubgraphContext,
        bfs_ctx: SubgraphContext,
        vector_hits: list[dict],
        chunk_hits: list[dict],
        doc_kg: KnowledgeGraph,
        top_k: int,
    ) -> tuple[SubgraphContext, list[dict]]:
        """Fuse graph-path, BFS, semantic, and source-document lists with RRF."""
        merged = SubgraphContext(
            anchor_entity=path_ctx.anchor_entity or bfs_ctx.anchor_entity,
        )
        triple_map = {t.to_tuple(): t for t in doc_kg.triples}
        chunk_map = {(ch["source"], ch["text"]): ch for ch in chunk_hits}
        ranked_lists = [
            [("triple", t.to_tuple()) for t in path_ctx.triples],
            [("triple", t.to_tuple()) for t in bfs_ctx.triples],
            [("triple", tuple(hit["triple"])) for hit in vector_hits],
            [("chunk", ch["source"], ch["text"]) for ch in chunk_hits],
        ]
        scores: dict[tuple, float] = {}
        for ranked in ranked_lists:
            for rank, key in enumerate(dict.fromkeys(ranked), start=1):
                scores[key] = scores.get(key, 0.0) + 1.0 / (60 + rank)
        ordered_keys = sorted(scores, key=lambda key: (-scores[key], key))[:top_k]
        ranked_evidence: list[dict] = []
        for key in ordered_keys:
            if key[0] == "triple" and key[1] in triple_map:
                triple = triple_map[key[1]]
                merged.triples.append(triple)
                ranked_evidence.append({"kind": "triple", "item": triple, "score": scores[key]})
            elif key[0] == "chunk" and key[1:] in chunk_map:
                ranked_evidence.append({
                    "kind": "chunk", "item": chunk_map[key[1:]], "score": scores[key],
                })
        entity_map = {e.name: e for e in doc_kg.entities}
        wanted = {name for t in merged.triples for name in (t.subject, t.object)}
        merged.entities = [e for name, e in entity_map.items() if name in wanted]
        return merged, ranked_evidence

    @staticmethod
    def _cosine_sim(a: list[float], b: list[float]) -> float:
        dot = sum(x * y for x, y in zip(a, b))
        na = sum(x * x for x in a) ** 0.5
        nb = sum(x * x for x in b) ** 0.5
        return dot / (na * nb) if na and nb else 0.0
