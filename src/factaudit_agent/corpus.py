"""Knowledge Base loader for JSON corpus and user-uploaded PDF/TXT/MD documents."""

from __future__ import annotations

import io
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO, Dict, List, Optional

from .preprocessing import normalize_text


@dataclass
class EvidenceChunk:
    chunk_id: str
    doc_id: str
    doc_title: str
    category: str
    year: int
    source: str
    section: str
    text: str
    is_custom_upload: bool = False

    def citation(self) -> str:
        return f"[{self.doc_id} | {self.doc_title} — {self.section}]"


class KnowledgeBase:
    """Stores curated academic/pengabdian evidence chunks plus dynamic user-uploaded documents."""

    def __init__(self, chunks: Optional[List[EvidenceChunk]] = None) -> None:
        self.chunks: List[EvidenceChunk] = list(chunks or [])
        self._custom_counter = 0

    def __len__(self) -> int:
        return len(self.chunks)

    @classmethod
    def from_json(cls, json_path: Path) -> "KnowledgeBase":
        data = json.loads(Path(json_path).read_text(encoding="utf-8"))
        chunks: List[EvidenceChunk] = []
        for doc in data.get("documents", []):
            doc_id = doc["doc_id"]
            title = doc["title"]
            category = doc.get("category", "Penelitian")
            year = int(doc.get("year", 2026))
            source = doc.get("source", title)
            for idx, sec in enumerate(doc.get("sections", []), start=1):
                text = normalize_text(sec["text"])
                if not text:
                    continue
                chunks.append(
                    EvidenceChunk(
                        chunk_id=f"{doc_id}-S{idx:02d}",
                        doc_id=doc_id,
                        doc_title=title,
                        category=category,
                        year=year,
                        source=source,
                        section=sec.get("section", f"Bagian {idx}"),
                        text=text,
                        is_custom_upload=False,
                    )
                )
        return cls(chunks)

    def add_plain_text(
        self,
        title: str,
        raw_text: str,
        category: str = "Dokumen Unggahan",
        source: str = "Unggahan Pengguna",
        max_words: int = 85,
        overlap_words: int = 20,
    ) -> List[EvidenceChunk]:
        """Chunk and ingest raw text or markdown into the active Knowledge Base."""
        self._custom_counter += 1
        doc_id = f"UPLOAD-{self._custom_counter:02d}"
        paragraphs = [normalize_text(p) for p in re.split(r"\n{2,}", raw_text) if normalize_text(p)]
        if not paragraphs and normalize_text(raw_text):
            paragraphs = [normalize_text(raw_text)]

        added: List[EvidenceChunk] = []
        sec_idx = 0
        for para in paragraphs:
            words = para.split()
            if len(words) <= max_words:
                sec_idx += 1
                chunk = EvidenceChunk(
                    chunk_id=f"{doc_id}-C{sec_idx:02d}",
                    doc_id=doc_id,
                    doc_title=title,
                    category=category,
                    year=2026,
                    source=source,
                    section=f"Potongan {sec_idx}",
                    text=para,
                    is_custom_upload=True,
                )
                self.chunks.append(chunk)
                added.append(chunk)
            else:
                step = max(1, max_words - overlap_words)
                for start in range(0, len(words), step):
                    piece = " ".join(words[start : start + max_words])
                    if len(piece.split()) < 8:
                        continue
                    sec_idx += 1
                    chunk = EvidenceChunk(
                        chunk_id=f"{doc_id}-C{sec_idx:02d}",
                        doc_id=doc_id,
                        doc_title=title,
                        category=category,
                        year=2026,
                        source=source,
                        section=f"Potongan {sec_idx}",
                        text=piece,
                        is_custom_upload=True,
                    )
                    self.chunks.append(chunk)
                    added.append(chunk)
        return added

    def add_pdf_bytes(self, filename: str, pdf_bytes: bytes, max_words: int = 90) -> List[EvidenceChunk]:
        """Extract page-by-page text from an uploaded PDF and ingest with page citations."""
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(pdf_bytes))
        self._custom_counter += 1
        doc_id = f"PDF-{self._custom_counter:02d}"
        added: List[EvidenceChunk] = []
        chunk_idx = 0

        for page_num, page in enumerate(reader.pages, start=1):
            page_text = normalize_text(page.extract_text() or "")
            if not page_text:
                continue
            words = page_text.split()
            step = max(1, max_words - 20)
            for start in range(0, len(words), step):
                piece = " ".join(words[start : start + max_words])
                if len(piece.split()) < 8:
                    continue
                chunk_idx += 1
                chunk = EvidenceChunk(
                    chunk_id=f"{doc_id}-P{page_num:02d}-C{chunk_idx:02d}",
                    doc_id=doc_id,
                    doc_title=filename,
                    category="PDF Unggahan",
                    year=2026,
                    source=f"File PDF: {filename}",
                    section=f"Halaman {page_num}",
                    text=piece,
                    is_custom_upload=True,
                )
                self.chunks.append(chunk)
                added.append(chunk)
        return added

    def summary(self) -> Dict[str, Any]:
        doc_ids = sorted({c.doc_id for c in self.chunks})
        cats: Dict[str, int] = {}
        for c in self.chunks:
            cats[c.category] = cats.get(c.category, 0) + 1
        return {
            "total_documents": len(doc_ids),
            "total_chunks": len(self.chunks),
            "categories": cats,
            "custom_chunks": sum(1 for c in self.chunks if c.is_custom_upload),
        }
