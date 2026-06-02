"""
splitter.py
-----------
Handles text splitting and combining all chunk types.

Responsibilities:
  - Split raw PDF text documents into semantic chunks
  - Process table chunks (pass-through, already built)
  - Combine all chunk types into one final list for the vector store
"""

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_core.documents import Document


# ── Text splitter ─────────────────────────────────────────────────────────────

def split_text_documents(documents: list[Document]) -> list[Document]:
    """
    Split raw text documents (from PyPDFLoader) into chunks.

    chunk_size=500, overlap=100 chosen to:
      - Keep interview round details together
      - Allow context overlap across chunk boundaries
      - Avoid splitting mid-sentence
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100,
        separators=["\n\n", "\n", ".", " "],
    )

    chunks = splitter.split_documents(documents)
    print(f"Text chunks created: {len(chunks)}")
    return chunks


# ── Table chunk processor ─────────────────────────────────────────────────────

def process_table_chunks(table_docs: list[Document]) -> list[Document]:
    """
    Table chunks from table_extractor.py are already 1-row = 1-chunk.
    No further splitting needed — just return as-is.
    """
    print(f"Table chunks received: {len(table_docs)}")
    return table_docs


# ── Combiner ──────────────────────────────────────────────────────────────────

def combine_chunks(*chunk_lists: list[Document]) -> list[Document]:
    """
    Combine all chunk types into one final list.
    Accepts any number of chunk lists.

    Usage:
        combine_chunks(text_chunks, table_chunks, graph_chunks)
    """
    combined = []
    for chunk_list in chunk_lists:
        combined.extend(chunk_list)
    print(f"Total combined chunks: {len(combined)}")
    return combined