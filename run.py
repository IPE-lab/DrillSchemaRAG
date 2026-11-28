#!/usr/bin/env python3
"""
Drilling KG Framework - 入口脚本

使用方式:
  python run.py                          # 使用默认 config.yaml
  python run.py --config my_config.yaml  # 指定配置文件
  python run.py --dry-run                # 只解析 schema + 切分文档，不调用 LLM
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

# 将项目根目录加入 sys.path
ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

from src.config import load_config
from src.pipeline import Pipeline
from src.llm.openai_llm import create_llm
from src.schema.parser import SchemaParser
from src.document.loader import DocumentLoader
from src.document.chunker import DocumentChunker


def setup_logging(level: str = "INFO") -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


def cmd_run(args: argparse.Namespace) -> None:
    """执行完整的知识图谱构建流水线"""
    config = load_config(args.config)
    pipeline = Pipeline(config)
    kg = pipeline.run()
    print(f"\n[OK] 知识图谱构建完成: {kg.summary()}")
    print(f"  输出目录: {config.output.dir}")


def cmd_dry_run(args: argparse.Namespace) -> None:
    """Dry run: 只解析 schema + 切分文档，不调用 LLM"""
    config = load_config(args.config)

    print("=" * 60)
    print("Dry Run - Schema 解析 + 文档切分 (不调用 LLM)")
    print("=" * 60)

    # 解析 Schema
    parser = SchemaParser(config.schema_.schema_dir, config.schema_.files)
    schema = parser.parse()
    print(f"\n[Schema] {schema.summary()}")

    print("\n  实体类型:")
    for et in schema.entity_types[:20]:
        props = [p.name for p in et.properties[:5]]
        print(f"    - {et.name} ({et.name_en}): {props}")

    print(f"\n  关系类型 ({len(schema.relations)}):")
    for r in schema.relations[:15]:
        print(f"    - {r.name}: {r.domain} → {r.range}")

    print(f"\n  约束规则 ({len(schema.constraints)}):")
    for c in schema.constraints[:10]:
        print(f"    - [{c.id}] {c.message}")

    # 加载文档
    doc = DocumentLoader(config.document.path).load()
    print(f"\n[Document] 字符数: {len(doc)}")

    # 切分
    chunker = DocumentChunker(config.document.chunk_size, config.document.chunk_overlap)
    chunks = chunker.chunk(doc)
    print(f"\n[Chunks] {len(chunks)} chunks:")
    for c in chunks[:10]:
        print(f"    - {c.id}: [{c.chunk_type}] {c.section[:30]}... ({c.char_count} chars)")
    if len(chunks) > 10:
        print(f"    ... 共 {len(chunks)} chunks")

    # 保存 dry-run 结果
    out_dir = Path(config.output.dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    schema_out = out_dir / "parsed_schema.json"
    with open(schema_out, "w", encoding="utf-8") as f:
        json.dump({
            "entity_types": [
                {"name": et.name, "name_en": et.name_en, "properties": [p.name for p in et.properties]}
                for et in schema.entity_types
            ],
            "relations": [
                {"name": r.name, "domain": r.domain, "range": r.range}
                for r in schema.relations
            ],
            "constraints": [
                {"id": c.id, "message": c.message}
                for c in schema.constraints
            ],
        }, f, ensure_ascii=False, indent=2)

    chunks_out = out_dir / "document_chunks.json"
    with open(chunks_out, "w", encoding="utf-8") as f:
        json.dump([
            {"id": c.id, "section": c.section, "type": c.chunk_type, "chars": c.char_count, "text": c.text[:200]}
            for c in chunks
        ], f, ensure_ascii=False, indent=2)

    print(f"\n[OK] Dry run 结果已保存到: {out_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Drilling KG Framework - Schema-Driven 钻井工程知识图谱构建",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--config", default="config.yaml", help="配置文件路径")
    parser.add_argument("--log-level", default="INFO", help="日志级别")

    sub = parser.add_subparsers(dest="command")
    sub.add_parser("run", help="执行完整的知识图谱构建流水线")
    sub.add_parser("dry-run", help="Dry run: 只解析 + 切分，不调用 LLM")

    args = parser.parse_args()
    setup_logging(args.log_level)

    if args.command == "dry-run":
        cmd_dry_run(args)
    else:
        cmd_run(args)


if __name__ == "__main__":
    main()
