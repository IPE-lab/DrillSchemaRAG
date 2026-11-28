"""
文档加载器 - 支持 txt / docx / doc 格式的钻井设计文档
"""
from __future__ import annotations

import logging
import subprocess
from pathlib import Path

logger = logging.getLogger(__name__)


class DocumentLoader:
    """加载文档文本，支持 txt / docx / doc"""

    def __init__(self, path: str | Path):
        self.path = Path(path)

    def load(self) -> str:
        if not self.path.exists():
            raise FileNotFoundError(f"文档文件不存在: {self.path}")

        suffix = self.path.suffix.lower()
        if suffix == ".docx":
            text = self._load_docx()
        elif suffix == ".doc":
            text = self._load_doc()
        else:
            text = self.path.read_text(encoding="utf-8")

        logger.info("文档加载完成: %s (%d chars)", self.path.name, len(text))
        return text

    def _load_docx(self) -> str:
        try:
            from docx import Document
        except ImportError:
            raise ImportError("需要安装 python-docx: pip install python-docx")

        doc = Document(str(self.path))
        paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]

        for table in doc.tables:
            rows = []
            for i, row in enumerate(table.rows):
                cells = [cell.text.strip() for cell in row.cells]
                rows.append(f"  R{i}: {' | '.join(cells)}")
            if rows:
                paragraphs.append(f"[TABLE] (行数: {len(rows)}, 列数: {len(table.columns)})")
                paragraphs.extend(rows)

        return "\n".join(paragraphs)

    def _load_doc(self) -> str:
        # Windows COM automation (most reliable for .doc)
        try:
            return self._load_doc_win32com()
        except Exception as e:
            logger.debug("win32com 加载失败: %s, 尝试其他方式", e)

        try:
            import textract
            raw = textract.process(str(self.path))
            return raw.decode("utf-8", errors="replace")
        except ImportError:
            pass

        try:
            result = subprocess.run(
                ["antiword", str(self.path)],
                capture_output=True, text=True, timeout=30,
            )
            if result.returncode == 0 and result.stdout.strip():
                return result.stdout
        except FileNotFoundError:
            pass

        raise RuntimeError(
            f"无法加载 .doc 文件: {self.path}\n"
            "请安装 pywin32 (pip install pywin32) 或 textract, "
            "或手动将 .doc 转换为 .docx"
        )

    def _load_doc_win32com(self) -> str:
        import win32com.client
        import pythoncom

        pythoncom.CoInitialize()
        word = None
        doc = None
        try:
            word = win32com.client.Dispatch("Word.Application")
            word.Visible = False
            word.DisplayAlerts = False
            doc = word.Documents.Open(str(self.path.resolve()))

            paragraphs = []
            for para in doc.Paragraphs:
                text = para.Range.Text.strip()
                if text:
                    paragraphs.append(text)

            for table in doc.Tables:
                rows = []
                for i in range(1, table.Rows.Count + 1):
                    cells = []
                    for j in range(1, table.Columns.Count + 1):
                        try:
                            cells.append(table.Cell(i, j).Range.Text.strip().rstrip('\x07'))
                        except Exception:
                            cells.append("")
                    rows.append(f"  R{i-1}: {' | '.join(cells)}")
                if rows:
                    paragraphs.append(f"[TABLE] (行数: {len(rows)}, 列数: {table.Columns.Count})")
                    paragraphs.extend(rows)

            return "\n".join(paragraphs)
        finally:
            if doc:
                doc.Close(False)
            if word:
                word.Quit()
            pythoncom.CoUninitialize()
