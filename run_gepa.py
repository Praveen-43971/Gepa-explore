"""
run_gepa.py
===========
Entry point for:
  1. Running the GEPA evolution loop on your 5 ground truth documents
  2. Using the best evolved prompts for production inference on new hard documents

Usage:
  # Run GEPA evolution
  python run_gepa.py --mode evolve \
      --pdf_dir ./data/hard_pdfs \
      --gt_dir ./data/ground_truth \
      --output_dir ./gepa_outputs

  # Inference on a new document using best evolved prompts
  python run_gepa.py --mode infer \
      --pdf ./data/new_doc.pdf \
      --prompts_dir ./gepa_outputs \
      --output ./result.csv
"""

import argparse
import json
import logging
import os
import sys
from pathlib import Path

import pandas as pd

from gepa_pipeline import GEPAPipeline, extract_document
from hard_prompts import HARD_STRUCTURE_PROMPT, HARD_EXTRACTION_PROMPT_TEMPLATE

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# GROUND TRUTH FORMAT VALIDATOR
# Call this before running GEPA to ensure your CSVs are correctly formatted
# ─────────────────────────────────────────────────────────────────────────────

CANONICAL_FIELDS = [
    "service_date", "post_date", "ar_date", "batch_date",
    "description", "units", "total_charge", "revenue_code",
    "cpt_hcpcs", "modifiers", "ndc_code", "charge_code"
]

def validate_ground_truth(gt_dir: str) -> bool:
    """
    Validate that ground truth CSVs have the correct column names.
    Prints warnings for missing columns (they'll score as 0 for those fields).
    """
    gt_path = Path(gt_dir)
    all_ok = True

    for f in gt_path.iterdir():
        if f.suffix.lower() not in (".csv", ".xlsx", ".xls"):
            continue
        
        try:
            if f.suffix.lower() == ".csv":
                df = pd.read_csv(f, nrows=0)
            else:
                df = pd.read_excel(f, nrows=0)
        except Exception as e:
            logger.error(f"Cannot read {f.name}: {e}")
            all_ok = False
            continue

        cols = [c.strip().lower() for c in df.columns]
        missing = [c for c in CANONICAL_FIELDS if c not in cols]
        extra   = [c for c in cols if c not in CANONICAL_FIELDS and not c.startswith("_")]

        if missing:
            logger.warning(f"{f.name}: Missing canonical columns: {missing}")
            logger.warning(f"  → Rename your columns to match exactly: {CANONICAL_FIELDS}")
            all_ok = False
        if extra:
            logger.info(f"{f.name}: Extra columns (will be ignored): {extra}")

    return all_ok


# ─────────────────────────────────────────────────────────────────────────────
# EVOLVE MODE
# ─────────────────────────────────────────────────────────────────────────────

def run_evolve(args):
    logger.info("Validating ground truth format...")
    ok = validate_ground_truth(args.gt_dir)
    if not ok and not args.force:
        logger.error("Ground truth validation failed. Fix column names or use --force to proceed anyway.")
        sys.exit(1)

    pipeline = GEPAPipeline(
        initial_structure_prompt=HARD_STRUCTURE_PROMPT,
        initial_extraction_prompt=HARD_EXTRACTION_PROMPT_TEMPLATE,
        ground_truth_dir=args.gt_dir,
        pdf_dir=args.pdf_dir,
        output_dir=args.output_dir
    )

    best_state = pipeline.run()

    # Print final summary
    print("\n" + "="*60)
    print("GEPA EVOLUTION COMPLETE")
    print("="*60)
    print(f"Best round:  {best_state.round_num}")
    print(f"Best score:  {best_state.avg_score:.1%}")
    print(f"\nScore history:")
    df = pipeline.score_history_df()
    print(df.to_string(index=False))
    print(f"\nBest prompts saved to: {args.output_dir}/")
    print(f"  best_structure_prompt.txt")
    print(f"  best_extraction_prompt.txt")
    print(f"  evolution_summary.json")


# ─────────────────────────────────────────────────────────────────────────────
# INFER MODE — Production use of best evolved prompts
# ─────────────────────────────────────────────────────────────────────────────

def run_infer(args):
    prompts_dir = Path(args.prompts_dir)
    
    struct_path   = prompts_dir / "best_structure_prompt.txt"
    extract_path  = prompts_dir / "best_extraction_prompt.txt"

    if not struct_path.exists() or not extract_path.exists():
        logger.error(f"Best prompts not found in {prompts_dir}. Run --mode evolve first.")
        sys.exit(1)

    structure_prompt   = struct_path.read_text()
    extraction_prompt  = extract_path.read_text()

    logger.info(f"Running inference on: {args.pdf}")
    result = extract_document(
        pdf_path=args.pdf,
        structure_prompt=structure_prompt,
        extraction_prompt_template=extraction_prompt,
        dpi=int(args.dpi)
    )

    if result.failure_notes:
        logger.warning(f"Extraction warnings: {result.failure_notes}")

    df = pd.DataFrame(result.rows)
    
    # Reorder to canonical columns
    for col in CANONICAL_FIELDS:
        if col not in df.columns:
            df[col] = ""
    df = df[[c for c in CANONICAL_FIELDS if c in df.columns]]

    output_path = args.output or "extracted_output.csv"
    df.to_csv(output_path, index=False)
    logger.info(f"Saved {len(df)} rows to {output_path}")
    print(df.to_string())


# ─────────────────────────────────────────────────────────────────────────────
# SCORING MODE — Score a single doc against ground truth (for debugging)
# ─────────────────────────────────────────────────────────────────────────────

def run_score(args):
    from gepa_pipeline import score_document

    pred_df = pd.read_csv(args.predicted, dtype=str).fillna("")
    gt_df   = pd.read_csv(args.ground_truth, dtype=str).fillna("")

    predicted_rows = pred_df.to_dict(orient="records")
    doc_score = score_document("debug_doc", predicted_rows, gt_df)

    print(f"\nOverall score: {doc_score.overall_score:.1%}")
    print(f"Row count match: {doc_score.row_count_match}")
    print(f"\nPer-field failure rates:")
    for field, rate in sorted(doc_score.failure_summary.items(), key=lambda x: -x[1]):
        print(f"  {field:20s}: {rate:.1%} failure")
    
    print(f"\nSample wrong cells (first 10):")
    wrong = [cs for cs in doc_score.cell_scores if not cs.correct][:10]
    for cs in wrong:
        print(f"  [{cs.field}] pred='{cs.pred[:40]}' | expected='{cs.expected[:40]}' | {cs.match_type}")


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="GEPA Hard Document Extraction")
    sub = parser.add_subparsers(dest="mode")

    # evolve
    e = sub.add_parser("evolve", help="Run GEPA evolution loop")
    e.add_argument("--pdf_dir",    required=True, help="Dir with PDF files (named by doc_id)")
    e.add_argument("--gt_dir",     required=True, help="Dir with ground truth CSV/Excel files")
    e.add_argument("--output_dir", default="./gepa_outputs", help="Where to save evolved prompts")
    e.add_argument("--force",      action="store_true", help="Skip ground truth validation errors")

    # infer
    i = sub.add_parser("infer", help="Run inference with best evolved prompts")
    i.add_argument("--pdf",         required=True, help="PDF to extract")
    i.add_argument("--prompts_dir", default="./gepa_outputs", help="Dir with best_*.txt prompts")
    i.add_argument("--output",      default=None, help="Output CSV path")
    i.add_argument("--dpi",         default=200,  help="DPI for PDF rendering")

    # score
    s = sub.add_parser("score", help="Score a predicted CSV against ground truth")
    s.add_argument("--predicted",     required=True)
    s.add_argument("--ground_truth",  required=True)

    args = parser.parse_args()

    if args.mode == "evolve":
        run_evolve(args)
    elif args.mode == "infer":
        run_infer(args)
    elif args.mode == "score":
        run_score(args)
    else:
        parser.print_help()
