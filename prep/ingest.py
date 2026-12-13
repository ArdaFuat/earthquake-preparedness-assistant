"""PDF loading, cleaning and the two chunking strategies.

Strategy A, "fixed": fixed-size character windows with overlap (baseline).
Strategy B, "section": structure-aware chunking. The guide's table of contents gives the
section headings; the text is split at those headings, and long sections are split again at
paragraph/bullet boundaries into small child chunks. Every child keeps a pointer to its parent
section, which enables parent-document retrieval (search small, give the LLM the whole section).
"""

from __future__ import annotations

import bisect
import json
import re
from dataclasses import asdict, dataclass

from pypdf import PdfReader

from .config import (CHUNKS_DIR, FIRST_CONTENT_PDF_PAGE, LAST_CONTENT_PDF_PAGE, PDF_PATH, PRINTED_OFFSET,
                     SOURCE_NAME)

FIXED_SIZE, FIXED_OVERLAP = 800, 150
CHILD_TARGET, CHILD_MAX = 500, 900
PAGE_BREAK = "\n\f\n"  # kept inside the text so section children never span two pages


@dataclass
class Chunk:
    chunk_id: str
    text: str
    page: int          # printed page where the chunk starts
    page_end: int
    section: str
    strategy: str
    parent_id: str = ""


@dataclass
class Section:
    section_id: str
    title: str
    text: str
    page: int
    page_end: int


def _clean(text: str) -> str:
    text = re.sub(r"^\s*[0-9ivx]+\s+Ready\.gov\s*", "", text)        # running header "12    Ready.gov"
    for a, b in (("’", "'"), ("‘", "'"), ("“", '"'), ("”", '"'), ("–", "-"),
                 ("—", "-"), ("−", "-")):
        text = text.replace(a, b)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n", text)
    return text.strip()


def load_pages() -> list[tuple[int, str]]:
    """Return (printed page number, cleaned text) for every content page."""
    reader = PdfReader(str(PDF_PATH))
    out = []
    for i in range(FIRST_CONTENT_PDF_PAGE, LAST_CONTENT_PDF_PAGE + 1):
        out.append((i - PRINTED_OFFSET, _clean(reader.pages[i - 1].extract_text() or "")))
    return out


def toc_headings() -> list[str]:
    """Section headings from the table of contents (PDF pages 3-4)."""
    reader = PdfReader(str(PDF_PATH))
    toc = "\n".join(reader.pages[i].extract_text() or "" for i in (2, 3))
    heads = []
    for line in toc.split("\n"):
        m = re.match(r"\s*(.+?)\s*\.{3,}\s*\d+\s*$", line)
        if m:
            heads.append(re.sub(r"\s+", " ", m.group(1)).replace("’", "'").strip())
    return heads


class Document:
    """The whole guide as one string with a page lookup table."""

    def __init__(self, pages: list[tuple[int, str]]):
        self.starts, self.page_nums, parts, pos = [], [], [], 0
        for num, txt in pages:
            self.starts.append(pos); self.page_nums.append(num)
            parts.append(txt); pos += len(txt) + len(PAGE_BREAK)
        self.text = PAGE_BREAK.join(parts)

    def page_at(self, offset: int) -> int:
        return self.page_nums[max(0, bisect.bisect_right(self.starts, offset) - 1)]


def _flat(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def chunk_fixed(doc: Document) -> list[Chunk]:
    chunks, start, i = [], 0, 0
    while start < len(doc.text):
        end = min(start + FIXED_SIZE, len(doc.text))
        if end < len(doc.text):  # do not cut a word in half
            space = doc.text.rfind(" ", start + FIXED_SIZE - 80, end)
            end = space if space > start else end
        chunks.append(Chunk(f"fixed-{i:04d}", _flat(doc.text[start:end]), doc.page_at(start),
                            doc.page_at(end - 1), "", "fixed"))
        i += 1
        if end >= len(doc.text):
            break
        start = doc.text.find(" ", end - FIXED_OVERLAP) + 1  # overlap, starting at a word boundary
    return chunks


def split_sections(doc: Document, headings: list[str]) -> list[Section]:
    """Split the document at TOC headings, searching forward in reading order."""
    flat_text = doc.text
    # map heading -> position; headings may wrap across lines in the body, so match flexibly
    found, cursor = [], 0
    for h in headings:
        pattern = r"\s+".join(re.escape(w) for w in h.split())
        m = re.compile(pattern, re.IGNORECASE).search(flat_text, cursor)
        if m:
            found.append((m.start(), h)); cursor = m.end()
    found = [(0, "Prepare for Disasters")] + [f for f in found if f[0] > 0]
    sections = []
    for k, (pos, title) in enumerate(found):
        end = found[k + 1][0] if k + 1 < len(found) else len(flat_text)
        body = flat_text[pos:end].strip()
        if len(_flat(body)) < 40:
            continue
        sections.append(Section(f"sec-{len(sections):03d}", title, body, doc.page_at(pos), doc.page_at(end - 1)))
    return sections


def _split_children(sec: Section) -> list[str]:
    """Group lines into ~CHILD_TARGET character children, breaking at bullets or sentence ends."""
    children = []
    for segment in sec.text.split("\f"):          # never let a child cross a page break
        units = re.split(r"\n(?=• )|(?<=[.:])\n", segment)
        buf = ""
        for u in units:
            u = u.strip()
            if not u:
                continue
            if buf and len(buf) + len(u) > CHILD_TARGET:
                children.append(buf); buf = ""
            buf = f"{buf}\n{u}" if buf else u
            while len(buf) > CHILD_MAX:  # very long unit: hard split at a space
                cut = buf.rfind(" ", 0, CHILD_TARGET)
                cut = cut if cut > 0 else CHILD_TARGET
                children.append(buf[:cut]); buf = buf[cut:].strip()
        if buf:
            children.append(buf)
    # a tail fragment joins the previous child; a lone heading joins the next one
    merged = []
    for ch in children:
        if merged and len(ch) < 120:
            merged[-1] = f"{merged[-1]}\n{ch}"
        elif merged and len(merged[-1]) < 120:
            merged[-1] = f"{merged[-1]}\n{ch}"
        else:
            merged.append(ch)
    return merged


def chunk_section(doc: Document, sections: list[Section]) -> list[Chunk]:
    chunks = []
    for sec in sections:
        offset = doc.text.find(sec.text)
        for j, child in enumerate(_split_children(sec)):
            pos = doc.text.find(child[:60], offset)
            page = doc.page_at(pos) if pos >= 0 else sec.page
            # prefix the heading: gives each child its context (contextual chunk header)
            chunks.append(Chunk(f"{sec.section_id}-c{j:02d}", f"{sec.title}: {_flat(child)}", page,
                                page, sec.title, "section", sec.section_id))
    return chunks


def _with_page_markers(doc: Document, sec: Section) -> str:
    """Section text for parent-document context, with [p.N] markers where a new page starts,
    so the LLM can cite the exact page of each fact inside a multi-page section."""
    start = doc.text.find(sec.text)
    parts = sec.text.split(PAGE_BREAK)
    out, pos = [parts[0]], start + len(parts[0])
    for part in parts[1:]:
        pos += len(PAGE_BREAK)
        out.append(f" [p.{doc.page_at(pos)}] {part}")
        pos += len(part)
    return _flat("".join(out))


def build_all() -> dict:
    pages = load_pages()
    doc = Document(pages)
    sections = split_sections(doc, toc_headings())
    out = {"fixed": chunk_fixed(doc), "section": chunk_section(doc, sections)}
    CHUNKS_DIR.mkdir(parents=True, exist_ok=True)
    for name, chunks in out.items():
        with open(CHUNKS_DIR / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for c in chunks:
                f.write(json.dumps({**asdict(c), "source": SOURCE_NAME}, ensure_ascii=False) + "\n")
    with open(CHUNKS_DIR / "sections.jsonl", "w", encoding="utf-8") as f:
        for s in sections:
            f.write(json.dumps({**asdict(s), "text": _with_page_markers(doc, s), "source": SOURCE_NAME},
                               ensure_ascii=False) + "\n")
    return {"pages": len(pages), "chars": len(doc.text), "sections": len(sections),
            **{k: len(v) for k, v in out.items()}}


def load_chunks(strategy: str) -> list[dict]:
    return [json.loads(l) for l in open(CHUNKS_DIR / f"{strategy}.jsonl", encoding="utf-8")]


def load_sections() -> dict[str, dict]:
    return {s["section_id"]: s for s in (json.loads(l) for l in open(CHUNKS_DIR / "sections.jsonl", encoding="utf-8"))}
