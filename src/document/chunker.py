"""
文档切分器 - 将钻井设计文档按语义章节和表格边界切分为 chunks。
与通用 RAG 不同，这里优先按文档结构（章节、表格）切分。
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class Chunk:
    """文档切片"""
    id: str
    text: str
    section: str           # 所属章节
    chunk_type: str        # heading | table | paragraph | mixed
    start_pos: int = 0
    end_pos: int = 0

    @property
    def char_count(self) -> int:
        return len(self.text)


class DocumentChunker:
    """
    钻井设计文档切分器。
    策略: 先按章节标题和表格边界切分，再对过长的 chunk 做二次拆分。
    """

    def __init__(self, chunk_size: int = 2000, chunk_overlap: int = 200):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def chunk(self, text: str) -> list[Chunk]:
        raw_segments = self._split_by_structure(text)
        chunks: list[Chunk] = []

        for seg in raw_segments:
            if len(seg["text"]) <= self.chunk_size:
                chunks.append(Chunk(
                    id=f"chunk_{len(chunks):03d}",
                    text=seg["text"],
                    section=seg["section"],
                    chunk_type=seg["type"],
                ))
            else:
                sub_chunks = self._split_long(seg["text"], seg["section"], seg["type"])
                for sc in sub_chunks:
                    sc.id = f"chunk_{len(chunks):03d}"
                    chunks.append(sc)

        logger.info("文档切分完成: %d chunks (avg %d chars)",
                     len(chunks),
                     sum(c.char_count for c in chunks) // max(len(chunks), 1))
        return chunks

    def _split_by_structure(self, text: str) -> list[dict]:
        """按章节标题和表格分隔符切分"""
        segments: list[dict] = []
        current_section = "前言"
        current_text = ""
        current_type = "paragraph"

        for line in text.split("\n"):
            # 章节标题
            heading_match = re.match(r"^###?\s*\[heading[1-4]\]\s*(.+)", line)
            if heading_match:
                if current_text.strip():
                    segments.append({
                        "text": current_text.strip(),
                        "section": current_section,
                        "type": current_type,
                    })
                current_section = heading_match.group(1).strip()
                current_text = line + "\n"
                current_type = "heading"
                continue

            # 表格开始标记
            if line.startswith("[TABLE"):
                if current_text.strip() and current_type != "table":
                    segments.append({
                        "text": current_text.strip(),
                        "section": current_section,
                        "type": current_type,
                    })
                    current_text = ""
                current_type = "table"
                current_text += line + "\n"
                continue

            # 表格分隔线
            if line.startswith("=" * 20):
                current_text += line + "\n"
                if current_type == "table":
                    segments.append({
                        "text": current_text.strip(),
                        "section": current_section,
                        "type": "table",
                    })
                    current_text = ""
                    current_type = "paragraph"
                continue

            current_text += line + "\n"

        if current_text.strip():
            segments.append({
                "text": current_text.strip(),
                "section": current_section,
                "type": current_type,
            })

        return segments

    def _split_long(self, text: str, section: str, chunk_type: str) -> list[Chunk]:
        """将过长的文本按 chunk_size 拆分，保留重叠"""
        chunks: list[Chunk] = []
        step = self.chunk_size - self.chunk_overlap
        for i in range(0, len(text), step):
            end = min(i + self.chunk_size, len(text))
            chunks.append(Chunk(
                id="",
                text=text[i:end],
                section=section,
                chunk_type=chunk_type,
            ))
            if end == len(text):
                break
        return chunks
