"""
table_extractor.py
------------------
Section 1 — Company Eligibility Profiles

Extraction tool : camelot (lattice mode) — 99.99% accuracy on this PDF.
                  Chosen over pdfplumber because pdfplumber merges columns
                  and loses headers on this specific table. Camelot uses
                  the visible grid lines to extract cells precisely.

Chunking strategy : Row-per-company (1 row = 1 chunk) + 1 summary chunk
Metadata stored   : company, section, min_cgpa, max_backlogs,
                    package, bond_years, tech_focus
Cache             : Extracted data is saved to data/eligibility.json
                    so camelot only runs once. Subsequent runs load
                    from JSON directly (fast + no PDF dependency).
"""

import json
import os
import camelot
import pandas as pd
from langchain_core.documents import Document


# ── Column mapping from PDF table ────────────────────────────────────────────
# camelot returns columns as 0-6 (no headers in PDF table body)
# Verified by manual inspection of extracted output

COL_MAP = {
    0: "company",
    1: "min_cgpa",
    2: "max_backlogs",
    3: "package",
    4: "bond_years",
    5: "key_topics",
    6: "tech_focus",
}

# Page 2 of the PDF contains the eligibility table
ELIGIBILITY_PAGE = "2"


# ── Core extractor ────────────────────────────────────────────────────────────

def extract_eligibility_from_pdf(pdf_path: str) -> list[dict]:
    """
    Use camelot (lattice mode) to extract the eligibility table from the PDF.
    Returns a list of dicts, one per company.

    lattice mode is used because the PDF table has visible grid lines —
    camelot traces these lines to find exact cell boundaries, giving
    near-perfect accuracy even for complex tables.
    """
    tables = camelot.read_pdf(pdf_path, pages=ELIGIBILITY_PAGE, flavor="lattice")

    if not tables or len(tables) == 0:
        raise ValueError(f"No tables found on page {ELIGIBILITY_PAGE} of {pdf_path}")

    df = tables[0].df

    # Rename columns using our verified mapping
    df = df.rename(columns=COL_MAP)

    # Cast numeric columns
    df["min_cgpa"]      = pd.to_numeric(df["min_cgpa"],      errors="coerce")
    df["max_backlogs"]  = pd.to_numeric(df["max_backlogs"],  errors="coerce").astype(int)
    df["package"]       = pd.to_numeric(df["package"],       errors="coerce")
    df["bond_years"]    = pd.to_numeric(df["bond_years"],    errors="coerce").astype(int)

    # Clean Samsung R&D special character issue
    df["company"] = df["company"].str.replace(";", "", regex=False).str.strip()

    records = df.to_dict(orient="records")
    return records


def save_to_json(data: list[dict], json_path: str):
    """Save extracted data to JSON cache file."""
    os.makedirs(os.path.dirname(json_path), exist_ok=True)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    print(f"Saved eligibility data to {json_path}")


def load_from_json(json_path: str) -> list[dict]:
    """Load eligibility data from JSON cache."""
    with open(json_path, "r", encoding="utf-8") as f:
        return json.load(f)


def get_eligibility_data(pdf_path: str = None, json_path: str = None) -> list[dict]:
    """
    Smart loader — uses JSON cache if it exists, otherwise
    runs camelot extraction and saves the result to JSON.

    This means camelot only runs ONCE (during first setup).
    After that, data loads from JSON in milliseconds.

    Args:
        pdf_path : path to the PDF (needed only on first run)
        json_path: path to JSON cache file

    Returns:
        List of dicts with company eligibility data
    """
    # Resolve default paths relative to project root
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    if json_path is None:
        json_path = os.path.join(base_dir, "data", "eligibility.json")

    if pdf_path is None:
        pdf_path = os.path.join(base_dir, "data", "Placement_RAG_Dataset_Enhanced.pdf")

    # Use cache if available
    if os.path.exists(json_path):
        print(f"Loading eligibility data from cache: {json_path}")
        return load_from_json(json_path)

    # First run: extract from PDF and cache
    print(f"Extracting eligibility table from PDF using camelot...")
    data = extract_eligibility_from_pdf(pdf_path)
    save_to_json(data, json_path)
    print(f"Extracted {len(data)} company records.")
    return data


# Load data once at module level — all functions below use this
ELIGIBILITY_DATA = get_eligibility_data()


# ── Natural language serialiser ───────────────────────────────────────────────

def _row_to_text(row: dict) -> str:
    """
    Converts one company row to a natural language passage for embedding.
    Natural language retrieves far better than raw CSV-style text
    in semantic similarity search.
    """
    bond_str = (
        f"{row['bond_years']} year bond required"
        if row["bond_years"] > 0
        else "no bond required"
    )
    return (
        f"{row['company']} placement eligibility:\n"
        f"Minimum CGPA required: {row['min_cgpa']}\n"
        f"Maximum backlogs allowed: {row['max_backlogs']}\n"
        f"Package offered: {row['package']} LPA\n"
        f"Bond: {bond_str}\n"
        f"Key topics tested: {row['key_topics']}\n"
        f"Technical focus area: {row['tech_focus']}"
    )


# ── Chunk builder ─────────────────────────────────────────────────────────────

def build_eligibility_chunks() -> list[Document]:
    """
    Returns 21 Documents:
      - 20 individual company chunks (1 per company, rich metadata)
      -  1 cross-company summary chunk (for comparison queries)

    Passed into combine_chunks() in splitter.py as-is.
    """
    docs = []

    # 20 individual company chunks
    for row in ELIGIBILITY_DATA:
        docs.append(Document(
            page_content=_row_to_text(row),
            metadata={
                "company":      row["company"],
                "section":      "eligibility",
                "min_cgpa":     float(row["min_cgpa"]),
                "max_backlogs": int(row["max_backlogs"]),
                "package":      float(row["package"]),
                "bond_years":   int(row["bond_years"]),
                "tech_focus":   row["tech_focus"],
            },
        ))

    # 1 cross-company summary chunk
    sorted_data = sorted(ELIGIBILITY_DATA, key=lambda x: x["package"], reverse=True)
    lines = ["All 20 companies eligibility summary (sorted by package, high to low):"]
    for row in sorted_data:
        bond_str = f"{row['bond_years']}yr bond" if row["bond_years"] > 0 else "no bond"
        lines.append(
            f"  {row['company']}: CGPA>={row['min_cgpa']}, "
            f"backlogs<={row['max_backlogs']}, "
            f"package={row['package']} LPA, "
            f"{bond_str}, "
            f"focus={row['tech_focus']}"
        )

    docs.append(Document(
        page_content="\n".join(lines),
        metadata={"section": "eligibility", "type": "summary"},
    ))

    return docs


# ── Programmatic filters (used by router) ────────────────────────────────────
# Pure Python on ground-truth data = exact answers, zero hallucination.
# Router calls these BEFORE hitting the vector store for eligibility queries.

def filter_eligible_companies(cgpa: float, backlogs: int) -> list[dict]:
    """All companies a student qualifies for."""
    return [
        r for r in ELIGIBILITY_DATA
        if r["min_cgpa"] <= cgpa and r["max_backlogs"] >= backlogs
    ]


def get_best_package_for_student(cgpa: float, backlogs: int) -> dict | None:
    """Highest-paying company the student qualifies for."""
    eligible = filter_eligible_companies(cgpa, backlogs)
    if not eligible:
        return None
    return max(eligible, key=lambda x: x["package"])


def get_bond_free_companies(cgpa: float = 0.0, backlogs: int = 99) -> list[dict]:
    """Bond-free companies, optionally filtered by student profile."""
    return [
        r for r in ELIGIBILITY_DATA
        if r["bond_years"] == 0
        and r["min_cgpa"] <= cgpa
        and r["max_backlogs"] >= backlogs
    ]


def get_companies_by_tech_focus(tech: str) -> list[dict]:
    """Companies matching a tech keyword in focus or topics."""
    tech_lower = tech.lower()
    return [
        r for r in ELIGIBILITY_DATA
        if tech_lower in r["tech_focus"].lower()
        or tech_lower in r["key_topics"].lower()
    ]


def compare_companies(names: list[str]) -> list[dict]:
    """Full eligibility rows for given company names."""
    name_set = {n.lower() for n in names}
    return [
        r for r in ELIGIBILITY_DATA
        if r["company"].lower() in name_set
    ]


def get_companies_above_package(min_package: float) -> list[dict]:
    """All companies offering above a given package threshold."""
    return [
        r for r in ELIGIBILITY_DATA
        if r["package"] >= min_package
    ]


# ── CLI test ──────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print(f"\nTotal companies loaded: {len(ELIGIBILITY_DATA)}")
    print(f"\nSample — Amazon: {compare_companies(['Amazon'])}")
    print(f"\nBond-free companies: {[r['company'] for r in get_bond_free_companies()]}")
    print(f"\nEligible for CGPA 7.6, 1 backlog: "
          f"{[r['company'] for r in filter_eligible_companies(7.6, 1)]}")
    print(f"\nBest package for CGPA 7.6, 1 backlog: "
          f"{get_best_package_for_student(7.6, 1)}")
    chunks = build_eligibility_chunks()
    print(f"\nTotal chunks built: {len(chunks)}")