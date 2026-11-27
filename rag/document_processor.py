"""Document processing and chunking module for AI Tutor RAG."""

import re
from typing import List, Dict, Any, Optional
from dataclasses import dataclass
import pypdf
import io


@dataclass
class DocumentChunk:
    """Represents a discrete text chunk from a document."""
    chunk_id: str
    doc_id: str
    source_name: str
    text: str
    page_number: Optional[int] = None
    chunk_index: int = 0
    token_count: int = 0
    metadata: Optional[Dict[str, Any]] = None


class DocumentProcessor:
    """Handles loading, parsing, and chunking of educational documents (PDF, MD, TXT)."""

    def __init__(self, chunk_size: int = 800, chunk_overlap: int = 150):
        """
        Args:
            chunk_size: Target character length per chunk.
            chunk_overlap: Overlap characters between consecutive chunks.
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def process_file(
        self,
        file_bytes: bytes,
        filename: str,
        doc_id: Optional[str] = None
    ) -> List[DocumentChunk]:
        """Process file bytes and return list of DocumentChunk instances."""
        if not doc_id:
            clean_name = re.sub(r'[^a-zA-Z0-9_-]', '_', filename)
            doc_id = f"doc_{clean_name}"

        ext = filename.lower().split('.')[-1] if '.' in filename else ''

        if ext == 'pdf':
            return self._process_pdf(file_bytes, filename, doc_id)
        elif ext in ['md', 'markdown']:
            return self._process_text_with_sections(file_bytes.decode('utf-8', errors='ignore'), filename, doc_id, is_markdown=True)
        else:
            # Default text handling (txt, py, etc.)
            return self._process_text(file_bytes.decode('utf-8', errors='ignore'), filename, doc_id)

    def _process_pdf(self, file_bytes: bytes, filename: str, doc_id: str) -> List[DocumentChunk]:
        """Extract text page-by-page from PDF and chunk appropriately."""
        chunks: List[DocumentChunk] = []
        reader = pypdf.PdfReader(io.BytesIO(file_bytes))
        global_chunk_idx = 0

        for page_idx, page in enumerate(reader.pages):
            page_num = page_idx + 1
            page_text = page.extract_text() or ""
            page_text = self._clean_text(page_text)
            if not page_text.strip():
                continue

            page_chunks = self._recursive_chunk_text(page_text)
            for c_text in page_chunks:
                chunk_id = f"{doc_id}_p{page_num}_c{global_chunk_idx}"
                chunks.append(DocumentChunk(
                    chunk_id=chunk_id,
                    doc_id=doc_id,
                    source_name=filename,
                    text=c_text,
                    page_number=page_num,
                    chunk_index=global_chunk_idx,
                    token_count=len(c_text.split()),
                    metadata={"source": filename, "page": page_num}
                ))
                global_chunk_idx += 1

        return chunks

    def _process_text_with_sections(self, text: str, filename: str, doc_id: str, is_markdown: bool = True) -> List[DocumentChunk]:
        """Process markdown document preserving headers and section structure where possible."""
        text = self._clean_text(text)
        chunks: List[DocumentChunk] = []
        global_chunk_idx = 0

        # Split markdown by top-level headers (# or ##) if large enough
        if is_markdown and "\n#" in text:
            sections = re.split(r'\n(?=#{1,3}\s)', text)
        else:
            sections = [text]

        for sec in sections:
            sec_text = sec.strip()
            if not sec_text:
                continue

            sub_chunks = self._recursive_chunk_text(sec_text)
            for c_text in sub_chunks:
                chunk_id = f"{doc_id}_c{global_chunk_idx}"
                chunks.append(DocumentChunk(
                    chunk_id=chunk_id,
                    doc_id=doc_id,
                    source_name=filename,
                    text=c_text,
                    page_number=1,
                    chunk_index=global_chunk_idx,
                    token_count=len(c_text.split()),
                    metadata={"source": filename}
                ))
                global_chunk_idx += 1

        return chunks

    def _process_text(self, text: str, filename: str, doc_id: str) -> List[DocumentChunk]:
        """Process plain text files."""
        text = self._clean_text(text)
        chunks: List[DocumentChunk] = []
        raw_chunks = self._recursive_chunk_text(text)

        for idx, c_text in enumerate(raw_chunks):
            chunk_id = f"{doc_id}_c{idx}"
            chunks.append(DocumentChunk(
                chunk_id=chunk_id,
                doc_id=doc_id,
                source_name=filename,
                text=c_text,
                page_number=1,
                chunk_index=idx,
                token_count=len(c_text.split()),
                metadata={"source": filename}
            ))

        return chunks

    def _clean_text(self, text: str) -> str:
        """Standardize newlines and whitespace."""
        text = text.replace('\r\n', '\n').replace('\r', '\n')
        # Remove repeated excessive blank lines
        text = re.sub(r'\n{3,}', '\n\n', text)
        return text

    def _recursive_chunk_text(self, text: str) -> List[str]:
        """
        Recursively break down text by paragraphs -> sentences -> words
        until all chunks fit within chunk_size with chunk_overlap.
        """
        text = text.strip()
        if len(text) <= self.chunk_size:
            return [text] if text else []

        separators = ["\n\n", "\n", ". ", "? ", "! ", " "]
        return self._split_text_with_separators(text, separators)

    def _split_text_with_separators(self, text: str, separators: List[str]) -> List[str]:
        final_chunks: List[str] = []
        separator = separators[-1]
        new_separators = []

        for i, sep in enumerate(separators):
            if sep in text:
                separator = sep
                new_separators = separators[i + 1:]
                break

        splits = text.split(separator)
        current_chunk = ""

        for part in splits:
            candidate = current_chunk + (separator if current_chunk else "") + part
            if len(candidate) <= self.chunk_size:
                current_chunk = candidate
            else:
                if current_chunk:
                    final_chunks.append(current_chunk.strip())
                # If a single part itself exceeds chunk_size, recursively split using next separator
                if len(part) > self.chunk_size and new_separators:
                    sub_parts = self._split_text_with_separators(part, new_separators)
                    final_chunks.extend(sub_parts)
                    current_chunk = ""
                else:
                    # Apply overlap from the tail of current_chunk if available
                    overlap_prefix = ""
                    if current_chunk and self.chunk_overlap > 0:
                        overlap_prefix = current_chunk[-self.chunk_overlap:]
                        if " " in overlap_prefix:
                            overlap_prefix = overlap_prefix[overlap_prefix.index(" ") + 1:]
                    current_chunk = (overlap_prefix + " " + part).strip() if overlap_prefix else part

        if current_chunk.strip():
            final_chunks.append(current_chunk.strip())

        return [c for c in final_chunks if c]
