"""
CV / ATS Verification Harness
=============================
A standalone diagnostic tool (NOT part of the Streamlit app) that proves — with
numbers — whether the app's generated CV preserves ATS-relevant content vs. the
original resume. It exists to catch exactly the regression that caused an
external ATS score to fall (85% → 65%).

For a given resume + job description it reports:

  1. KEYWORD DIFF   — job-description keyword coverage of the ORIGINAL resume vs.
                      the GENERATED CV (which keywords were kept / lost / gained).
  2. SIZE DIFF      — character and word counts, original vs. generated
                      (catches silent truncation / over-aggressive condensing).
  3. PDF RE-EXTRACT — renders the generated CV to PDF, then re-extracts its text
                      with pdfplumber (what a real ATS parser sees) and re-checks
                      keyword coverage + scans for leftover "[placeholder]" tokens.

Usage (from the project root, using the venv Python):
    python scripts/verify_cv.py --resume path/to/resume.pdf --job path/to/job.txt

  --resume : PDF resume (required)
  --job    : job description as .txt or .pdf (required)
  --no-llm : skip CV generation and instead compare --resume against an already
             generated CV supplied via --generated (a .md/.txt file). Lets you
             run the diff without a Groq key.
  --generated : path to a pre-generated CV text (used with --no-llm)

Requires GROQ_API_KEY in the environment / .env for the generation path.
"""

import argparse
import io
import os
import re
import sys
from pathlib import Path

# Make the project root importable when run as `python scripts/verify_cv.py`
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

import pdfplumber

from utils.ats_score import extract_keywords, keyword_coverage
from utils.pdf_export import markdown_cv_to_pdf_bytes

_PLACEHOLDER_RE = re.compile(r"\[[^\]\n]{0,60}\]")


# ---------------------------------------------------------------------------
# Text helpers
# ---------------------------------------------------------------------------

def _read_pdf_text(path: Path) -> str:
    text_pages = []
    with pdfplumber.open(str(path)) as pdf:
        for page in pdf.pages:
            t = page.extract_text()
            if t:
                text_pages.append(t)
    return "\n\n".join(text_pages)


def _read_any_text(path: Path) -> str:
    if path.suffix.lower() == ".pdf":
        return _read_pdf_text(path)
    return path.read_text(encoding="utf-8", errors="ignore")


def _extract_pdf_bytes_text(pdf_bytes: bytes) -> str:
    text_pages = []
    with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
        for page in pdf.pages:
            t = page.extract_text()
            if t:
                text_pages.append(t)
    return "\n\n".join(text_pages)


def _counts(label: str, text: str) -> None:
    print(f"  {label:<22} chars={len(text):>6,}   words={len(text.split()):>5,}")


# ---------------------------------------------------------------------------
# Report sections
# ---------------------------------------------------------------------------

def report_keyword_diff(job_text: str, original: str, generated: str) -> None:
    print("\n=== 1. KEYWORD COVERAGE DIFF (vs job description) ===")
    orig = keyword_coverage(job_text, original)
    gen = keyword_coverage(job_text, generated)

    print(f"  Job keywords considered : {orig['total']}")
    print(f"  Original resume coverage: {orig['score']}%  "
          f"({len(orig['matched'])}/{orig['total']} matched)")
    print(f"  Generated CV coverage   : {gen['score']}%  "
          f"({len(gen['matched'])}/{gen['total']} matched)")

    delta = gen["score"] - orig["score"]
    verdict = "✅ improved" if delta > 0 else ("➖ unchanged" if delta == 0 else "🔴 REGRESSED")
    print(f"  Coverage change         : {delta:+d} points  → {verdict}")

    orig_set, gen_set = set(orig["matched"]), set(gen["matched"])
    lost = sorted(orig_set - gen_set)
    gained = sorted(gen_set - orig_set)
    if lost:
        print(f"\n  ⚠ Keywords LOST in generation ({len(lost)}): {', '.join(lost)}")
    if gained:
        print(f"  ➕ Keywords GAINED in generation ({len(gained)}): {', '.join(gained)}")
    if not lost and not gained:
        print("  (No change in matched keyword set.)")


def report_size_diff(original: str, generated: str) -> None:
    print("\n=== 2. SIZE DIFF (truncation / condensing check) ===")
    _counts("Original resume", original)
    _counts("Generated CV", generated)
    if len(original) and len(generated) < 0.6 * len(original):
        print("  🔴 Generated CV is <60% the size of the original — likely content loss.")
    else:
        print("  ✅ Size is within a reasonable range of the original.")


def report_pdf_reextract(job_text: str, generated_md: str) -> None:
    print("\n=== 3. PDF RE-EXTRACTION (what a real ATS parser sees) ===")
    pdf_bytes = markdown_cv_to_pdf_bytes(generated_md)
    extracted = _extract_pdf_bytes_text(pdf_bytes)
    _counts("Extracted-from-PDF", extracted)

    cov = keyword_coverage(job_text, extracted)
    print(f"  PDF-extracted coverage  : {cov['score']}%  "
          f"({len(cov['matched'])}/{cov['total']} matched)")

    placeholders = _PLACEHOLDER_RE.findall(extracted)
    if placeholders:
        print(f"  🔴 Placeholder tokens leaked into PDF: {placeholders}")
    else:
        print("  ✅ No '[placeholder]' tokens found in the exported PDF.")

    # Standard-heading presence (parseability signal)
    expected = ["skills", "experience", "education"]
    lower = extracted.lower()
    present = [h for h in expected if h in lower]
    print(f"  Standard headings present: {', '.join(present) if present else 'NONE'} "
          f"({len(present)}/{len(expected)})")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description="CV/ATS verification harness")
    ap.add_argument("--resume", required=True, help="Original resume PDF")
    ap.add_argument("--job", required=True, help="Job description (.txt or .pdf)")
    ap.add_argument("--no-llm", action="store_true", help="Skip generation; use --generated")
    ap.add_argument("--generated", help="Pre-generated CV text (.md/.txt) for --no-llm mode")
    args = ap.parse_args()

    resume_path = Path(args.resume)
    job_path = Path(args.job)
    if not resume_path.exists():
        print(f"Resume not found: {resume_path}"); return 2
    if not job_path.exists():
        print(f"Job file not found: {job_path}"); return 2

    original = _read_pdf_text(resume_path)
    job_text = _read_any_text(job_path)

    print("ResumeAI — CV/ATS Verification Harness")
    print("=" * 55)
    print(f"Resume : {resume_path.name}")
    print(f"Job    : {job_path.name}")
    print(f"Top job keywords: {', '.join(extract_keywords(job_text, 15))}")

    if args.no_llm:
        if not args.generated:
            print("\n--no-llm requires --generated <file>."); return 2
        generated = Path(args.generated).read_text(encoding="utf-8", errors="ignore")
    else:
        if not os.environ.get("GROQ_API_KEY"):
            print("\nNo GROQ_API_KEY set — either export it / add .env, or use "
                  "--no-llm --generated <file>."); return 2
        # Lazy import so --no-llm mode needs no heavy deps
        from backend.rag_pipeline import RAGPipeline
        from backend.pdf_processor import PDFProcessor

        print("\nGenerating tailored CV via the pipeline… (this calls Groq)")
        pipeline = RAGPipeline(groq_api_key=os.environ.get("GROQ_API_KEY", ""))
        processor = PDFProcessor()
        _, resume_docs = processor.process_plain_text(original, "resume", "resume")
        _, job_docs = processor.process_plain_text(job_text, "job", "job_description")
        pipeline.build_index(resume_docs, job_docs)
        generated = pipeline.generate_cv(original, job_text)

    report_keyword_diff(job_text, original, generated)
    report_size_diff(original, generated)
    report_pdf_reextract(job_text, generated)

    print("\nDone.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
