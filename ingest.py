"""
SBC RAG Ingestion Pipeline
===========================
Parses medical insurance Summary of Benefits & Coverage (SBC) PDFs,
extracts text and tables, chunks by section, embeds, and stores in ChromaDB.

Usage:
    python ingest.py --pdf path/to/plan.pdf --plan-name "BlueCross Gold 2024"
    python ingest.py --dir ./sbc_documents/          # batch ingest a folder
    python ingest.py --demo                           # run with synthetic SBC data
"""

import os
import re
import json
import hashlib
import argparse
import textwrap
from pathlib import Path
from dataclasses import dataclass, field, asdict
from typing import Optional

import pdfplumber
import chromadb
from tqdm import tqdm


# ─── Configuration ────────────────────────────────────────────────────────────

CHROMA_DIR      = "./chroma_db"          # where the vector DB lives on disk
COLLECTION_NAME = "sbc_plans"            # ChromaDB collection name
CHUNK_SIZE      = 600                    # target characters per text chunk
CHUNK_OVERLAP   = 80                     # overlap between adjacent text chunks

# SBC documents follow a standard CMS layout — these section headers let us
# tag every chunk with its semantic section for metadata filtering.
SBC_SECTION_PATTERNS = [
    (r"important questions",                    "important_questions"),
    (r"common medical event",                   "coverage_table"),
    (r"excluded services",                      "exclusions"),
    (r"other covered services",                 "other_covered"),
    (r"coverage example",                       "coverage_examples"),
    (r"mental health|behavioral health",        "mental_health"),
    (r"prescription drug|prescription|\brx\b", "prescription_drugs"),
    (r"deductible",                             "deductible"),
    (r"out[\s\-]of[\s\-]pocket",               "oop_maximum"),
    (r"primary care",                           "primary_care"),
    (r"copay|co-pay|copayment",                "copay"),
    (r"coinsurance",                            "coinsurance"),
    (r"specialist",                             "specialist"),
    (r"emergency",                              "emergency"),
    (r"hospital|inpatient",                     "hospital"),
    (r"preventive|prevention",                  "preventive_care"),
    (r"pregnancy|maternity|newborn",            "maternity"),
    (r"rehabilitation|habilitation",            "rehabilitation"),
    (r"durable medical|DME",                    "dme"),
    (r"home health",                            "home_health"),
    (r"hospice",                                "hospice"),
    (r"prior authorization|pre-authorization",  "prior_auth"),
    (r"network|in-network|out-of-network",      "network"),
    (r"hsa|health savings",                     "hsa"),
    (r"premium",                                "premium"),
]


# ─── Data Models ──────────────────────────────────────────────────────────────

@dataclass
class Chunk:
    """A single embeddable unit of SBC content."""
    text:        str
    plan_name:   str
    source_file: str
    page_num:    int
    chunk_type:  str          # "text" | "table"
    section:     str          # semantic section label
    chunk_index: int          # position within this plan's chunk list
    chunk_id:    str = ""     # stable hash ID set after construction

    def __post_init__(self):
        raw = f"{self.plan_name}|{self.source_file}|{self.page_num}|{self.chunk_index}"
        self.chunk_id = hashlib.md5(raw.encode()).hexdigest()[:16]

    def to_metadata(self) -> dict:
        """Return the subset of fields stored as ChromaDB metadata."""
        return {
            "plan_name":   self.plan_name,
            "source_file": self.source_file,
            "page_num":    self.page_num,
            "chunk_type":  self.chunk_type,
            "section":     self.section,
            "chunk_index": self.chunk_index,
        }


# ─── Section Detection ────────────────────────────────────────────────────────

def detect_section(text: str) -> str:
    """Return the best-matching SBC section label for a block of text."""
    lower = text.lower()
    for pattern, label in SBC_SECTION_PATTERNS:
        if re.search(pattern, lower):
            return label
    return "general"


# ─── Table Formatting ─────────────────────────────────────────────────────────

def format_table(rows: list[list]) -> str:
    """
    Convert a pdfplumber table (list of rows, each a list of cell strings)
    into a readable pipe-delimited text block suitable for embedding.
    """
    if not rows:
        return ""
    lines = []
    for row in rows:
        cells = [str(c).strip().replace("\n", " ") if c else "" for c in row]
        lines.append(" | ".join(cells))
    return "\n".join(lines)


# ─── Text Chunking ────────────────────────────────────────────────────────────

def split_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """
    Split a long string into overlapping chunks at sentence/newline boundaries.
    Prefers splitting on double-newlines, then single newlines, then spaces.
    """
    if len(text) <= size:
        return [text.strip()] if text.strip() else []

    chunks = []
    start  = 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            # Try to break on a clean boundary (paragraph > newline > space)
            for sep in ["\n\n", "\n", " "]:
                boundary = text.rfind(sep, start, end)
                if boundary > start:
                    end = boundary
                    break
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start = end - overlap if end < len(text) else len(text)

    return chunks


# ─── PDF Parsing ──────────────────────────────────────────────────────────────

def parse_pdf(pdf_path: str, plan_name: str) -> list[Chunk]:
    """
    Open an SBC PDF and extract all content as a flat list of Chunks.

    Strategy per page:
      1. Extract tables first (they carry the most structured cost data).
      2. Extract remaining prose text, minus any text already captured in tables.
      3. Split long text blocks into overlapping chunks.
      4. Tag each chunk with a detected SBC section.
    """
    chunks      = []
    chunk_index = 0
    source_file = Path(pdf_path).name

    print(f"\n  Parsing: {pdf_path}")

    with pdfplumber.open(pdf_path) as pdf:
        total_pages = len(pdf.pages)
        for page in tqdm(pdf.pages, desc="  Pages", total=total_pages, unit="pg"):
            page_num = page.page_number

            # ── 1. Tables ──────────────────────────────────────────────────
            tables = page.extract_tables()
            table_texts = set()   # collect table cell text to avoid duplication

            for table in tables:
                table_str = format_table(table)
                if not table_str.strip():
                    continue

                # Record cell text so we can skip it from the prose pass
                for row in table:
                    for cell in (row or []):
                        if cell:
                            table_texts.add(str(cell).strip())

                section = detect_section(table_str)
                chunks.append(Chunk(
                    text        = table_str,
                    plan_name   = plan_name,
                    source_file = source_file,
                    page_num    = page_num,
                    chunk_type  = "table",
                    section     = section,
                    chunk_index = chunk_index,
                ))
                chunk_index += 1

            # ── 2. Prose text ──────────────────────────────────────────────
            raw_text = page.extract_text() or ""

            # Strip lines that are entirely composed of table cell values
            # (pdfplumber sometimes includes table content in extract_text())
            filtered_lines = []
            for line in raw_text.splitlines():
                stripped = line.strip()
                if stripped and stripped not in table_texts:
                    filtered_lines.append(line)
            prose = "\n".join(filtered_lines)

            # Split into chunks and embed each
            for sub_text in split_text(prose):
                if len(sub_text) < 30:   # skip noise / stray characters
                    continue
                section = detect_section(sub_text)
                chunks.append(Chunk(
                    text        = sub_text,
                    plan_name   = plan_name,
                    source_file = source_file,
                    page_num    = page_num,
                    chunk_type  = "text",
                    section     = section,
                    chunk_index = chunk_index,
                ))
                chunk_index += 1

    print(f"  → Extracted {chunk_index} chunks from {total_pages} pages")
    return chunks


# ─── Structured Metadata Extraction ──────────────────────────────────────────

def extract_structured_fields(chunks: list[Chunk]) -> dict:
    """
    Rule-based extraction of key numeric fields from SBC chunks.
    This populates a fast-lookup dict for exact cost comparisons
    (used by the cost optimizer) without needing an LLM call.

    For production, you would augment this with a Claude API call
    that receives the full text and returns a validated JSON schema.
    """
    full_text = "\n".join(c.text for c in chunks)

    def find_dollar(pattern: str, text: str = full_text) -> Optional[str]:
        m = re.search(pattern, text, re.IGNORECASE)
        return m.group(1).replace(",", "") if m else None

    def find_bool(pattern: str, text: str = full_text) -> bool:
        return bool(re.search(pattern, text, re.IGNORECASE))

    return {
        "individual_deductible": find_dollar(
            r"individual[^$\n]{0,40}\$\s*([\d,]+)"),
        "family_deductible": find_dollar(
            r"family[^$\n]{0,40}\$\s*([\d,]+)"),
        "individual_oop_max": find_dollar(
            r"out-of-pocket[^$\n]{0,60}individual[^$\n]{0,20}\$\s*([\d,]+)"),
        "family_oop_max": find_dollar(
            r"out-of-pocket[^$\n]{0,60}family[^$\n]{0,20}\$\s*([\d,]+)"),
        "pcp_copay": find_dollar(
            r"primary care[^$\n]{0,40}\$\s*([\d,]+)"),
        "specialist_copay": find_dollar(
            r"specialist[^$\n]{0,40}\$\s*([\d,]+)"),
        "er_cost": find_dollar(
            r"emergency room[^$\n]{0,40}\$\s*([\d,]+)"),
        "generic_rx": find_dollar(
            r"generic[^$\n]{0,40}\$\s*([\d,]+)"),
        "hsa_eligible": find_bool(r"hsa.eligible|health savings account"),
        "requires_referral": find_bool(r"referral required|need a referral"),
    }


# ─── ChromaDB Storage ─────────────────────────────────────────────────────────

class SimpleHashEmbedder:
    """
    Lightweight deterministic embedder using character n-gram hashing.
    No model download required. Good enough for demos and development.
    For production swap to OpenAI text-embedding-3-small or Voyage voyage-3.
    """
    DIM = 512

    def name(self) -> str:
        return "simple_hash_embedder"

    def embed_query(self, input: list[str]) -> list[list[float]]:
        return self(input)

    def __call__(self, input: list[str]) -> list[list[float]]:
        import math
        results = []
        for text in input:
            vec   = [0.0] * self.DIM
            words = re.findall(r'\w+', text.lower())
            for i, word in enumerate(words):
                h = int(hashlib.md5(word.encode()).hexdigest(), 16) % self.DIM
                vec[h] += 1.0
                if i + 1 < len(words):
                    bigram = word + "_" + words[i + 1]
                    h2 = int(hashlib.md5(bigram.encode()).hexdigest(), 16) % self.DIM
                    vec[h2] += 0.5
            norm = math.sqrt(sum(x * x for x in vec)) or 1.0
            results.append([x / norm for x in vec])
        return results


def get_collection():
    """
    Return (or create) the ChromaDB collection using SimpleHashEmbedder.
    For production replace SimpleHashEmbedder() with OpenAI or Voyage ef.
    """
    client = chromadb.PersistentClient(path=CHROMA_DIR)
    ef     = SimpleHashEmbedder()
    collection = client.get_or_create_collection(
        name               = COLLECTION_NAME,
        embedding_function = ef,
        metadata           = {"hnsw:space": "cosine"},
    )
    return collection


def store_chunks(chunks: list[Chunk], collection) -> int:
    """
    Upsert chunks into ChromaDB in batches of 100.
    Returns the number of chunks stored.
    """
    BATCH = 100
    stored = 0
    for i in tqdm(range(0, len(chunks), BATCH), desc="  Storing", unit="batch"):
        batch = chunks[i : i + BATCH]
        collection.upsert(
            ids        = [c.chunk_id   for c in batch],
            documents  = [c.text       for c in batch],
            metadatas  = [c.to_metadata() for c in batch],
        )
        stored += len(batch)
    return stored


# ─── Manifest (human-readable index) ─────────────────────────────────────────

MANIFEST_PATH = "./chroma_db/manifest.json"

def load_manifest() -> dict:
    if os.path.exists(MANIFEST_PATH):
        with open(MANIFEST_PATH) as f:
            return json.load(f)
    return {"plans": {}}

def save_manifest(manifest: dict):
    os.makedirs(os.path.dirname(MANIFEST_PATH), exist_ok=True)
    with open(MANIFEST_PATH, "w") as f:
        json.dump(manifest, f, indent=2)

def register_plan(plan_name: str, pdf_path: str, chunks: list[Chunk],
                  structured: dict):
    manifest = load_manifest()
    manifest["plans"][plan_name] = {
        "source_file":   Path(pdf_path).name,
        "chunk_count":   len(chunks),
        "sections":      list({c.section for c in chunks}),
        "structured":    structured,
    }
    save_manifest(manifest)


# ─── Demo Mode: Synthetic SBC PDF ─────────────────────────────────────────────

DEMO_TEXTS = {
    "BlueCross PPO Gold 2024": """
SUMMARY OF BENEFITS AND COVERAGE
BlueCross PPO Gold Plan 2024 | Plan ID: BCPPO-GOLD-2024

IMPORTANT QUESTIONS
What is the overall deductible?
Individual: $500 | Family: $1,000
This plan covers some items before the deductible. See below.

Are there other deductibles?
$200 for out-of-network specialist services.

What is the out-of-pocket limit for this plan?
Individual: $4,000 | Family: $8,000 (in-network only)

What is not included in the out-of-pocket limit?
Premiums, balance billing, and health care this plan does not cover.

Is there an overall annual limit on what the plan pays? No.

Does this plan use a network of providers?
Yes. See bluecrossca.com or call 1-800-XXX-XXXX.

Do I need a referral to see a specialist? No referral required.

Are there services this plan does not cover?
Yes. See Excluded Services below.

COMMON MEDICAL EVENTS – WHAT YOU WILL PAY
Primary Care Visit (to treat injury or illness): $20 copay (in-network), 40% coinsurance (out-of-network)
Specialist Visit: $40 copay (in-network), 40% coinsurance (out-of-network)
Preventive Care / Screening / Immunization: No charge (in-network), 40% coinsurance (out-of-network)
Emergency Room Care: $300 copay per visit (waived if admitted)
Urgent Care: $50 copay (in-network)
Facility Fee (e.g., hospital room): $250/day copay (max 5 days), then 10% coinsurance
Mental Health Outpatient: $20 copay per visit (same as primary care — parity applies)
Mental Health Inpatient: $250/day copay (max 5 days)
Prescription Drugs – Generic (Tier 1): $10 per 30-day supply
Prescription Drugs – Preferred Brand (Tier 2): $45 per 30-day supply
Prescription Drugs – Non-Preferred Brand (Tier 3): $80 per 30-day supply
Prescription Drugs – Specialty (Tier 4): 20% coinsurance (max $250/month)

PRIOR AUTHORIZATION REQUIREMENTS
Prior authorization is required for:
- All Tier 4 specialty medications
- MRI, CT scans, and PET scans
- Inpatient hospital stays (except emergency admissions)
- Durable medical equipment over $500
Failure to obtain prior authorization may result in claim denial.

HSA ELIGIBILITY
This plan is NOT eligible for a Health Savings Account (HSA).
Because the deductible is below the IRS minimum for HSA-eligible plans,
you cannot open or contribute to an HSA with this plan.

EXCLUDED SERVICES
This plan does not cover:
- Cosmetic surgery
- Long-term care / custodial care
- Dental care (adults)
- Vision correction (eyeglasses, contacts)
- Hearing aids
- Acupuncture
- Weight-loss programs
- Non-emergency care when traveling outside the US

COVERAGE EXAMPLES
Having a Baby (normal delivery):
  Cost if you used in-network providers: About $3,700
  Cost if you used out-of-network providers: About $7,500

Managing Type 2 Diabetes (a year of routine in-network care):
  Cost if you used in-network providers: About $1,500
""",

    "Aetna HDHP Silver 2024": """
SUMMARY OF BENEFITS AND COVERAGE
Aetna High Deductible Health Plan (HDHP) Silver | Plan ID: AET-HDHP-SILVER-2024

IMPORTANT QUESTIONS
What is the overall deductible?
Individual: $1,500 | Family: $3,000
This is an HSA-eligible High Deductible Health Plan. Preventive care is covered before the deductible.

What is the out-of-pocket limit for this plan?
Individual: $6,500 | Family: $13,000 (in-network)
Out-of-network OOP max: Individual $9,000 | Family $18,000

Do I need a referral to see a specialist? No. This is an open-access PPO plan.

HSA ELIGIBILITY
YES — this plan is HSA-eligible. You may contribute up to $4,150 (individual)
or $8,300 (family) to an HSA in 2024. HSA contributions are pre-tax,
reducing your taxable income. Your employer contributes $500/year to your HSA.
Funds roll over year-to-year and can be invested once balance exceeds $1,000.

COMMON MEDICAL EVENTS – WHAT YOU WILL PAY
(Note: most services subject to deductible first, then coinsurance applies)
Primary Care Visit: 20% coinsurance AFTER deductible (in-network)
Specialist Visit: 20% coinsurance AFTER deductible (in-network)
Preventive Care / Screening: No charge (not subject to deductible)
Emergency Room Care: 20% coinsurance AFTER deductible
Urgent Care: $75 copay (not subject to deductible)
Facility Fee (hospital): 20% coinsurance AFTER deductible
Mental Health Outpatient: 20% coinsurance AFTER deductible (parity applies)
Mental Health Inpatient: 20% coinsurance AFTER deductible
Prescription Drugs – Generic (Tier 1): $15 per 30-day supply (after deductible)
Prescription Drugs – Preferred Brand (Tier 2): $50 per 30-day supply (after deductible)
Prescription Drugs – Specialty (Tier 4): 30% coinsurance (max $300/month, after deductible)

PRIOR AUTHORIZATION REQUIREMENTS
Prior authorization required for:
- Out-of-network specialist visits (in-network specialists: no referral needed)
- Inpatient hospital stays beyond 3 days
- All specialty (Tier 4) medications
- Home health care exceeding 60 visits/year
- Bariatric surgery

EXCLUDED SERVICES
- Cosmetic surgery and procedures
- Infertility treatment (beyond diagnostics)
- Long-term / custodial care
- Adult dental and orthodontia
- Vision correction surgery (LASIK)
- Non-medically necessary procedures

COVERAGE EXAMPLES
Having a Baby (normal delivery): About $4,200 in-network
Managing Type 2 Diabetes: About $2,100 in-network
""",

    "UnitedHealth Bronze 2024": """
SUMMARY OF BENEFITS AND COVERAGE
UnitedHealthcare Bronze EPO | Plan ID: UHC-BRONZE-EPO-2024

IMPORTANT QUESTIONS
What is the overall deductible?
Individual: $4,000 | Family: $8,000
ALL services (except preventive care) are subject to deductible before plan pays anything.

What is the out-of-pocket limit for this plan?
Individual: $8,700 | Family: $17,400
This plan has NO out-of-network coverage (EPO network — in-network only).

Does this plan use a network of providers?
Yes — EPO (Exclusive Provider Organization). You MUST use in-network providers.
There is NO coverage for out-of-network care except true emergencies.

Do I need a referral to see a specialist?
YES. A referral from your Primary Care Physician is required before seeing any specialist.

HSA ELIGIBILITY: YES — this plan qualifies as an HSA-eligible HDHP.
Maximum HSA contribution 2024: $4,150 individual / $8,300 family.

COMMON MEDICAL EVENTS – WHAT YOU WILL PAY
(ALL services subject to $4,000 individual / $8,000 family deductible first)
Primary Care Visit: 30% coinsurance AFTER deductible
Specialist Visit: 30% coinsurance AFTER deductible (referral required)
Preventive Care / Screening: No charge (exempt from deductible)
Emergency Room Care: 30% coinsurance AFTER deductible (in-network ER only unless life-threatening)
Urgent Care: 30% coinsurance AFTER deductible
Facility Fee (hospital): 30% coinsurance AFTER deductible
Mental Health Outpatient: 30% coinsurance AFTER deductible
Mental Health Inpatient: 30% coinsurance AFTER deductible
Prescription Drugs – Generic (Tier 1): 30% coinsurance AFTER deductible
Prescription Drugs – Preferred Brand (Tier 2): 40% coinsurance AFTER deductible
Prescription Drugs – Specialty (Tier 4): 50% coinsurance AFTER deductible (max $500/month)

PRIOR AUTHORIZATION REQUIREMENTS
Prior authorization is required for:
- ALL specialist visits (without prior authorization, claim will be denied)
- ALL prescription drugs Tier 2 and above
- Inpatient hospital admissions
- Outpatient surgery
- Advanced imaging (MRI, CT, PET)
- Durable medical equipment
- Home health, skilled nursing, physical therapy

EXCLUDED SERVICES
- All out-of-network care (except true life-threatening emergencies)
- Cosmetic procedures
- Long-term care
- Adult dental, vision, hearing
- Acupuncture, chiropractic (beyond 20 visits/year)
- Infertility treatments
- Bariatric surgery (without medical necessity documentation)

COVERAGE EXAMPLES
Having a Baby (normal delivery): About $5,800 in-network
Managing Type 2 Diabetes: About $3,200 in-network
"""
}


def run_demo():
    """Ingest synthetic SBC content without needing real PDF files."""
    import tempfile
    from reportlab.pdfgen import canvas as rl_canvas

    print("\n── Demo Mode ──────────────────────────────────────────────────")
    print("  Generating synthetic SBC PDFs and ingesting them...\n")

    try:
        from reportlab.pdfgen import canvas as rl_canvas
        has_reportlab = True
    except ImportError:
        has_reportlab = False

    collection = get_collection()
    manifest   = load_manifest()
    all_results = []

    for plan_name, content in DEMO_TEXTS.items():
        print(f"  Plan: {plan_name}")

        # Build chunks directly from the text (no PDF needed for demo)
        chunks      = []
        chunk_index = 0
        for paragraph in content.split("\n\n"):
            for sub in split_text(paragraph):
                if len(sub) < 20:
                    continue
                section = detect_section(sub)
                chunk   = Chunk(
                    text        = sub,
                    plan_name   = plan_name,
                    source_file = f"{plan_name}.pdf",
                    page_num    = 1,
                    chunk_type  = "text",
                    section     = section,
                    chunk_index = chunk_index,
                )
                chunks.append(chunk)
                chunk_index += 1

        structured = extract_structured_fields(chunks)
        stored     = store_chunks(chunks, collection)
        register_plan(plan_name, f"{plan_name}.pdf", chunks, structured)

        result = {
            "plan":       plan_name,
            "chunks":     stored,
            "structured": structured,
        }
        all_results.append(result)
        print(f"  ✓ {stored} chunks stored\n")

    return all_results


# ─── Single PDF Ingest ────────────────────────────────────────────────────────

def ingest_pdf(pdf_path: str, plan_name: str):
    """Full pipeline for a single SBC PDF."""
    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    print(f"\n── Ingesting plan: {plan_name} ──")

    chunks     = parse_pdf(pdf_path, plan_name)
    structured = extract_structured_fields(chunks)

    print(f"\n  Structured fields extracted:")
    for k, v in structured.items():
        print(f"    {k}: {v}")

    collection = get_collection()
    stored     = store_chunks(chunks, collection)
    register_plan(plan_name, pdf_path, chunks, structured)

    print(f"\n  ✓ Done. {stored} chunks stored in ChromaDB.")
    return {"plan": plan_name, "chunks": stored, "structured": structured}


# ─── Batch Ingest ─────────────────────────────────────────────────────────────

def ingest_directory(dir_path: str):
    """
    Ingest all PDFs in a directory. Plan name is inferred from the filename.
    e.g.  BlueCross_Gold_2024.pdf  →  plan_name = "BlueCross Gold 2024"
    """
    pdf_files = list(Path(dir_path).glob("*.pdf"))
    if not pdf_files:
        print(f"No PDF files found in {dir_path}")
        return []

    print(f"\nFound {len(pdf_files)} PDF(s) in {dir_path}")
    results = []
    for pdf_path in pdf_files:
        plan_name = pdf_path.stem.replace("_", " ").replace("-", " ")
        results.append(ingest_pdf(str(pdf_path), plan_name))
    return results


# ─── CLI ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="SBC RAG Ingestion Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=textwrap.dedent("""
        Examples:
          python ingest.py --demo
          python ingest.py --pdf my_plan.pdf --plan-name "BlueCross Gold 2024"
          python ingest.py --dir ./sbc_docs/
          python ingest.py --list
        """),
    )
    parser.add_argument("--demo",      action="store_true",
                        help="Run with built-in synthetic SBC data")
    parser.add_argument("--pdf",       type=str,
                        help="Path to a single SBC PDF file")
    parser.add_argument("--plan-name", type=str,
                        help="Human-readable plan name (required with --pdf)")
    parser.add_argument("--dir",       type=str,
                        help="Directory containing multiple SBC PDF files")
    parser.add_argument("--list",      action="store_true",
                        help="List all ingested plans in the database")
    args = parser.parse_args()

    if args.list:
        manifest = load_manifest()
        if not manifest["plans"]:
            print("No plans ingested yet. Run with --demo to get started.")
        else:
            print("\nIngested plans:")
            for name, info in manifest["plans"].items():
                print(f"  • {name}  ({info['chunk_count']} chunks)")
                for k, v in info.get("structured", {}).items():
                    if v is not None:
                        print(f"      {k}: {v}")
        return

    if args.demo:
        results = run_demo()
    elif args.pdf:
        if not args.plan_name:
            parser.error("--plan-name is required when using --pdf")
        results = [ingest_pdf(args.pdf, args.plan_name)]
    elif args.dir:
        results = ingest_directory(args.dir)
    else:
        parser.print_help()
        return

    # Print summary
    print("\n── Ingestion Summary ──────────────────────────────────────────")
    total_chunks = sum(r["chunks"] for r in results)
    print(f"  Plans ingested : {len(results)}")
    print(f"  Total chunks   : {total_chunks}")
    print(f"  Database path  : {os.path.abspath(CHROMA_DIR)}")
    print(f"  Manifest       : {os.path.abspath(MANIFEST_PATH)}")
    print("\n  Run `python query.py` to query the ingested plans.")


if __name__ == "__main__":
    main()
