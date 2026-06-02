"""
interview_extractor.py

Section 2:
Interview Experiences

Pipeline:
Pages 3-4 (PDF pages, 0-indexed as 2-3 in PyPDFLoader)
    ↓
Extract company blocks
    ↓
Deduplicate
    ↓
Semantic / paragraph split (200-300 tokens per chunk)
    ↓
Attach metadata: company, round_number, section='interview'
    ↓
Return LangChain Documents ready for embedding

Per Section 10 chunking strategy:
  - Chunk size  : 200–300 tokens (semantic / paragraph split)
  - Metadata    : company, round_number, section='interview'
  - Dedup first : dataset repeats each company 3× intentionally
  - Target      : ~80–120 total chunks across the full pipeline
"""

import re
import hashlib

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from table_extractor import eligibility_store


INTERVIEW_PAGES = [2, 3, 4]  # PDF pages 3, 4, 5  # PyPDFLoader is 0-indexed; corresponds to PDF pages 3-4


# ── Derive company list from Section 1 so it stays in sync ───────────────────

def get_known_companies() -> list[str]:
    return eligibility_store.all_companies()["company"].tolist()


# ── Core extractor ────────────────────────────────────────────────────────────

def extract_company_blocks(
    documents: list[Document],
    companies: list[str] | None = None,
) -> list[dict]:
    """
    Extracts per-company interview experience blocks from the interview pages.

    Args:
        documents : Full list of Documents from PyPDFLoader.
        companies : Optional override list of company names to split on.
                    Defaults to ELIGIBILITY_DATA companies from Section 1.

    Returns:
        List of dicts with keys: "company", "content".
    """

    if companies is None:
        companies = get_known_companies()

    # ── Collect text from interview pages only ────────────────────────────────

    interview_text = ""

    for doc in documents:
        if doc.metadata.get("page") in INTERVIEW_PAGES:
            interview_text += "\n" + doc.page_content

    if not interview_text.strip():
        raise ValueError(
            f"No text found on pages {INTERVIEW_PAGES}. "
            "Check that PyPDFLoader indexed the correct pages."
        )

    # ── Split text at each company heading ────────────────────────────────────

    # Sort longest-first to avoid partial matches (e.g. "TCS" inside "TCS BaNCS")
    companies_sorted = sorted(companies, key=len, reverse=True)

    pattern = r"(" + "|".join(re.escape(c) for c in companies_sorted) + r")"

    matches = list(re.finditer(pattern, interview_text))

    if not matches:
        raise ValueError(
            "No company headings found in interview text. "
            f"Looked for: {companies_sorted}"
        )

    # ── Build blocks: each block runs from one match to the next ─────────────

    company_blocks = []

    for idx, match in enumerate(matches):
        start = match.start()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(interview_text)

        company_blocks.append(
            {
                "company": match.group(1),
                "content": interview_text[start:end].strip(),
            }
        )

    return company_blocks


# ── Deduplicator ──────────────────────────────────────────────────────────────

def deduplicate_company_blocks(blocks: list[dict]) -> list[dict]:
    """
    Removes duplicate blocks (same company, identical content).
    Uses MD5 hash of normalised content for memory-efficient comparison.
    """

    seen: set[str] = set()
    unique: list[dict] = []

    for block in blocks:
        text = block["content"].strip().lower()
        key = hashlib.md5(text.encode()).hexdigest()

        if key not in seen:
            seen.add(key)
            unique.append(block)

    print(f"Interview blocks before dedup : {len(blocks)}")
    print(f"Interview blocks after  dedup : {len(unique)}")

    return unique


# ── Round number extractor ────────────────────────────────────────────────────

def _extract_round_number(text: str) -> int | None:
    """
    Returns the first round number found in a paragraph, or None.
    Matches patterns like 'Round 1', 'Round 2', etc.
    """
    match = re.search(r"Round\s+(\d+)", text, re.IGNORECASE)
    return int(match.group(1)) if match else None


# ── Chunk builder ─────────────────────────────────────────────────────────────

# 250 tokens ≈ ~1000 chars for typical English text
_SPLITTER = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=100,
    separators=["\n\n", "\n", ". ", " "],
)


def build_interview_chunks(blocks: list[dict]) -> list[Document]:
    """
    Splits each deduplicated company block into 200-300 token semantic chunks
    and attaches metadata as required by Section 10:
      - company
      - round_number  (extracted from chunk text; None if not round-specific)
      - section = 'interview'

    Args:
        blocks : Deduplicated list of {"company", "content"} dicts.

    Returns:
        List of LangChain Documents ready for embedding.
    """
    docs = []

    for block in blocks:
        company = block["company"]
        paragraphs = _SPLITTER.split_text(block["content"])

        for para in paragraphs:
            docs.append(Document(
                page_content=para.strip(),
                metadata={
                    "company":      company,
                    "round_number": _extract_round_number(para),
                    "section":      "interview",
                },
            ))

    return docs


# ── Public entry point ────────────────────────────────────────────────────────

def get_interview_chunks(documents: list[Document]) -> list[Document]:
    """
    Full pipeline: extract → deduplicate → chunk → return Documents.
    Call this from your RAG pipeline.
    """
    raw    = extract_company_blocks(documents)
    unique = deduplicate_company_blocks(raw)
    chunks = build_interview_chunks(unique)
    print(f"Interview chunks ready for embedding: {len(chunks)}")
    return chunks


# ── CLI test ──────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    from langchain_community.document_loaders import PyPDFLoader
    import os

    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    pdf_path = os.path.join(base_dir, "data", "Placement_RAG_Dataset_Enhanced.pdf")

    loader = PyPDFLoader(pdf_path)
    docs = loader.load()

    chunks = get_interview_chunks(docs)

    print(f"\nTotal chunks: {len(chunks)}")
    for c in chunks[:5]:
        print(f"\n── {c.metadata['company']} | round={c.metadata['round_number']} ──")
        print(c.page_content[:200], "...")