"""
GEPA Pipeline for Hard Medical Billing Document Extraction
=========================================================
Uses vLLM-served Qwen model via OpenAI SDK.
Implements: Generator → Evaluator → Reflector → Evolver loop
"""

import os
import json
import re
import base64
import hashlib
import logging
from pathlib import Path
from dataclasses import dataclass, field, asdict
from typing import Optional
import pandas as pd
import numpy as np
from openai import OpenAI
from pdf2image import convert_from_path
from rapidfuzz import fuzz
import copy

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------------------

VLLM_BASE_URL = os.getenv("VLLM_BASE_URL", "http://localhost:8000/v1")
VLLM_API_KEY  = os.getenv("VLLM_API_KEY", "EMPTY")
MODEL_NAME    = os.getenv("MODEL_NAME", "Qwen/Qwen2.5-VL-72B-Instruct")  # update to your model id

# Fuzzy match thresholds
DESCRIPTION_FUZZY_THRESHOLD = 85   # rapidfuzz ratio for description / text cells
DATE_FUZZY_THRESHOLD        = 90   # dates: slight format variation allowed
NUMERIC_TOLERANCE           = 0.01 # 1% tolerance for amounts

# GEPA settings
MAX_EVOLUTION_ROUNDS  = 8   # max prompt evolution iterations
MIN_SCORE_IMPROVEMENT = 0.02  # stop if improvement < 2% per round
DOCS_PER_ROUND        = 5   # use all 5 ground truth docs every round (accuracy mode)

CANONICAL_FIELDS = [
    "service_date", "post_date", "ar_date", "batch_date",
    "description", "units", "total_charge", "revenue_code",
    "cpt_hcpcs", "modifiers", "ndc_code", "charge_code"
]

# ---------------------------------------------------------------------------
# DATA STRUCTURES
# ---------------------------------------------------------------------------

@dataclass
class ExtractionResult:
    rows: list[dict]
    raw_structure: dict
    page_count: int
    failure_notes: list[str] = field(default_factory=list)

@dataclass
class CellScore:
    field: str
    predicted: str
    expected: str
    correct: bool
    match_type: str  # "exact", "normalized", "fuzzy", "numeric", "empty_match", "wrong"

@dataclass
class DocumentScore:
    doc_id: str
    cell_scores: list[CellScore]
    row_count_match: bool
    overall_score: float  # fraction of correct cells
    failure_summary: dict  # field -> failure_rate

@dataclass
class EvolutionState:
    round_num: int
    structure_prompt: str
    extraction_prompt: str
    avg_score: float
    doc_scores: list[DocumentScore]
    reflection: str
    prompt_changes: list[str]

# ---------------------------------------------------------------------------
# CLIENT
# ---------------------------------------------------------------------------

client = OpenAI(base_url=VLLM_BASE_URL, api_key=VLLM_API_KEY)

def call_model(messages: list[dict], max_tokens: int = 4096, temperature: float = 0.1) -> str:
    """Call vLLM-served model via OpenAI SDK."""
    resp = client.chat.completions.create(
        model=MODEL_NAME,
        messages=messages,
        max_tokens=max_tokens,
        temperature=temperature,
    )
    return resp.choices[0].message.content.strip()

# ---------------------------------------------------------------------------
# PDF → BASE64 IMAGES
# ---------------------------------------------------------------------------

def pdf_to_base64_images(pdf_path: str, dpi: int = 200) -> list[str]:
    """
    Convert each PDF page to a base64 PNG.
    For scanned/skewed docs, higher DPI helps the model see clearly.
    """
    pages = convert_from_path(pdf_path, dpi=dpi)
    b64_pages = []
    for page in pages:
        import io
        buf = io.BytesIO()
        page.save(buf, format="PNG")
        b64_pages.append(base64.b64encode(buf.getvalue()).decode("utf-8"))
    return b64_pages

def image_message(b64: str) -> dict:
    return {
        "type": "image_url",
        "image_url": {"url": f"data:image/png;base64,{b64}"}
    }

# ---------------------------------------------------------------------------
# STAGE 1: STRUCTURE ANALYSIS (per page)
# ---------------------------------------------------------------------------

def analyze_structure(b64_image: str, structure_prompt: str) -> dict:
    """Run structure prompt on a single page image."""
    messages = [
        {
            "role": "user",
            "content": [
                image_message(b64_image),
                {"type": "text", "text": structure_prompt}
            ]
        }
    ]
    raw = call_model(messages, max_tokens=1024, temperature=0.0)
    try:
        # Strip markdown fences if present
        clean = re.sub(r"```(?:json)?|```", "", raw).strip()
        return json.loads(clean)
    except json.JSONDecodeError:
        logger.warning("Structure parse failed, returning empty mapping")
        return {"column_mapping": {}, "parse_error": raw[:200]}

# ---------------------------------------------------------------------------
# STAGE 2: EXTRACTION (per page)
# ---------------------------------------------------------------------------

def extract_page(b64_image: str, context_json: dict, extraction_prompt_template: str) -> list[dict]:
    """Extract rows from a single page given structure context."""
    prompt = extraction_prompt_template.replace("{context_json}", json.dumps(context_json, indent=2))
    messages = [
        {
            "role": "user",
            "content": [
                image_message(b64_image),
                {"type": "text", "text": prompt}
            ]
        }
    ]
    raw = call_model(messages, max_tokens=4096, temperature=0.0)
    return parse_tsv_or_json(raw)

def parse_tsv_or_json(raw: str) -> list[dict]:
    """Parse model output as TSV (primary) or JSON (fallback)."""
    # Try JSON first
    try:
        clean = re.sub(r"```(?:json)?|```", "", raw).strip()
        data = json.loads(clean)
        if isinstance(data, list):
            return data
        if isinstance(data, dict) and "rows" in data:
            return data["rows"]
    except Exception:
        pass

    # Try TSV
    lines = [l for l in raw.strip().splitlines() if l.strip()]
    if len(lines) < 2:
        return []
    header = [h.strip().lower() for h in lines[0].split("\t")]
    rows = []
    for line in lines[1:]:
        vals = line.split("\t")
        row = {header[i]: vals[i].strip() if i < len(vals) else "" for i in range(len(header))}
        rows.append(row)
    return rows

# ---------------------------------------------------------------------------
# FULL DOCUMENT EXTRACTION
# ---------------------------------------------------------------------------

def extract_document(
    pdf_path: str,
    structure_prompt: str,
    extraction_prompt_template: str,
    dpi: int = 200
) -> ExtractionResult:
    """End-to-end extraction: PDF → images → structure → extract → merge."""
    pages = pdf_to_base64_images(pdf_path, dpi=dpi)
    all_rows = []
    failure_notes = []

    for i, b64 in enumerate(pages):
        logger.info(f"  Processing page {i+1}/{len(pages)}")
        ctx = analyze_structure(b64, structure_prompt)

        if ctx.get("parse_error"):
            failure_notes.append(f"Page {i+1}: structure parse failed")

        rows = extract_page(b64, ctx, extraction_prompt_template)
        for row in rows:
            row["_page"] = i + 1
        all_rows.extend(rows)

    return ExtractionResult(
        rows=all_rows,
        raw_structure=ctx,  # last page ctx (for reference)
        page_count=len(pages),
        failure_notes=failure_notes
    )

# ---------------------------------------------------------------------------
# CELL NORMALIZATION
# ---------------------------------------------------------------------------

NUMERIC_FIELDS      = {"units", "total_charge"}
DATE_FIELDS         = {"service_date", "post_date", "ar_date", "batch_date"}
DESCRIPTION_FIELDS  = {"description"}
CODE_FIELDS         = {"revenue_code", "cpt_hcpcs", "ndc_code", "charge_code", "modifiers"}

def normalize_numeric(val: str) -> Optional[float]:
    """Strip $, commas, spaces → float. Returns None if not parseable."""
    if not val:
        return None
    clean = re.sub(r"[$,\s]", "", str(val))
    try:
        return float(clean)
    except ValueError:
        return None

def normalize_date(val: str) -> str:
    """Normalize common date formats to YYYY-MM-DD for comparison."""
    val = str(val).strip()
    # Try common patterns
    for fmt in ("%m/%d/%Y", "%m-%d-%Y", "%Y-%m-%d", "%d/%m/%Y", "%m/%d/%y"):
        try:
            from datetime import datetime
            return datetime.strptime(val, fmt).strftime("%Y-%m-%d")
        except ValueError:
            continue
    return val.lower()  # fallback: lowercase original

def normalize_code(val: str) -> str:
    return re.sub(r"[\s\-]", "", str(val)).upper()

def normalize_text(val: str) -> str:
    return re.sub(r"\s+", " ", str(val)).strip().lower()

# ---------------------------------------------------------------------------
# CELL SCORER
# ---------------------------------------------------------------------------

def score_cell(field: str, predicted: str, expected: str) -> CellScore:
    """
    Binary correct/wrong per cell with normalized + fuzzy matching.
    Returns CellScore with match_type explaining how it matched.
    """
    pred_str = str(predicted).strip() if predicted is not None else ""
    exp_str  = str(expected).strip()  if expected  is not None else ""

    # Both empty → correct
    if pred_str == "" and exp_str == "":
        return CellScore(field, pred_str, exp_str, True, "empty_match")

    # One empty, other not → wrong
    if pred_str == "" or exp_str == "":
        return CellScore(field, pred_str, exp_str, False, "wrong")

    # --- NUMERIC FIELDS ---
    if field in NUMERIC_FIELDS:
        p_num = normalize_numeric(pred_str)
        e_num = normalize_numeric(exp_str)
        if p_num is not None and e_num is not None:
            correct = abs(p_num - e_num) <= NUMERIC_TOLERANCE * max(abs(e_num), 1e-9)
            return CellScore(field, pred_str, exp_str, correct, "numeric")
        # fallback to normalized string
        correct = normalize_text(pred_str) == normalize_text(exp_str)
        return CellScore(field, pred_str, exp_str, correct, "normalized")

    # --- DATE FIELDS ---
    if field in DATE_FIELDS:
        p_norm = normalize_date(pred_str)
        e_norm = normalize_date(exp_str)
        correct = p_norm == e_norm
        if not correct:
            # Fuzzy fallback for slight formatting differences
            correct = fuzz.ratio(p_norm, e_norm) >= DATE_FUZZY_THRESHOLD
        return CellScore(field, pred_str, exp_str, correct, "date_fuzzy" if correct else "wrong")

    # --- DESCRIPTION FIELDS ---
    if field in DESCRIPTION_FIELDS:
        p_norm = normalize_text(pred_str)
        e_norm = normalize_text(exp_str)
        if p_norm == e_norm:
            return CellScore(field, pred_str, exp_str, True, "exact")
        score = fuzz.partial_ratio(p_norm, e_norm)
        correct = score >= DESCRIPTION_FUZZY_THRESHOLD
        return CellScore(field, pred_str, exp_str, correct, f"fuzzy_{score}")

    # --- CODE FIELDS (revenue_code, cpt_hcpcs, etc.) ---
    if field in CODE_FIELDS:
        p_norm = normalize_code(pred_str)
        e_norm = normalize_code(exp_str)
        correct = p_norm == e_norm
        return CellScore(field, pred_str, exp_str, correct, "exact" if correct else "wrong")

    # --- GENERIC FALLBACK ---
    p_norm = normalize_text(pred_str)
    e_norm = normalize_text(exp_str)
    correct = p_norm == e_norm
    return CellScore(field, pred_str, exp_str, correct, "normalized")

# ---------------------------------------------------------------------------
# DOCUMENT SCORER
# ---------------------------------------------------------------------------

def align_rows(predicted_rows: list[dict], gt_df: pd.DataFrame) -> list[tuple[dict, dict]]:
    """
    Align predicted rows to ground truth rows by service_date + row index.
    Simple alignment: zip by position. 
    For production: implement Hungarian algorithm on date+charge similarity.
    """
    gt_rows = gt_df.to_dict(orient="records")
    n = min(len(predicted_rows), len(gt_rows))
    return list(zip(predicted_rows[:n], gt_rows[:n]))

def score_document(
    doc_id: str,
    predicted_rows: list[dict],
    gt_df: pd.DataFrame
) -> DocumentScore:
    """Score all cells across all aligned rows."""
    gt_rows = gt_df.to_dict(orient="records")
    row_count_match = len(predicted_rows) == len(gt_rows)

    aligned = align_rows(predicted_rows, gt_df)
    all_cell_scores: list[CellScore] = []

    for pred_row, gt_row in aligned:
        for field in CANONICAL_FIELDS:
            pred_val = pred_row.get(field, "")
            gt_val   = gt_row.get(field, "")
            cs = score_cell(field, pred_val, gt_val)
            all_cell_scores.append(cs)

    # Penalty rows: predicted has more rows than GT
    extra_predicted = len(predicted_rows) - len(gt_rows)
    if extra_predicted > 0:
        for _ in range(extra_predicted):
            for field in CANONICAL_FIELDS:
                all_cell_scores.append(CellScore(field, "EXTRA", "", False, "extra_row"))

    # Penalty rows: GT has more rows than predicted (missed rows)
    missing = len(gt_rows) - len(predicted_rows)
    if missing > 0:
        for _ in range(missing):
            for field in CANONICAL_FIELDS:
                all_cell_scores.append(CellScore(field, "", "MISSING", False, "missed_row"))

    total   = len(all_cell_scores)
    correct = sum(1 for cs in all_cell_scores if cs.correct)
    overall_score = correct / total if total > 0 else 0.0

    # Failure summary: per-field failure rate
    failure_summary = {}
    for field in CANONICAL_FIELDS:
        field_cells = [cs for cs in all_cell_scores if cs.field == field]
        if field_cells:
            failure_rate = sum(1 for cs in field_cells if not cs.correct) / len(field_cells)
            if failure_rate > 0:
                failure_summary[field] = round(failure_rate, 3)

    return DocumentScore(
        doc_id=doc_id,
        cell_scores=all_cell_scores,
        row_count_match=row_count_match,
        overall_score=overall_score,
        failure_summary=failure_summary
    )

# ---------------------------------------------------------------------------
# GEPA: REFLECTOR
# ---------------------------------------------------------------------------

REFLECTOR_SYSTEM = """You are an expert at improving LLM prompts for medical billing 
document extraction. You analyze extraction failures and provide precise, actionable 
prompt improvements. Be specific — quote exact prompt sections that need changing."""

def build_failure_report(doc_scores: list[DocumentScore]) -> str:
    """Summarize failures across all docs for the reflector."""
    lines = []
    
    # Aggregate per-field failure rates
    field_failures: dict[str, list[float]] = {f: [] for f in CANONICAL_FIELDS}
    for ds in doc_scores:
        for field, rate in ds.failure_summary.items():
            field_failures[field].append(rate)

    lines.append("=== AGGREGATE FIELD FAILURE RATES ===")
    for field, rates in field_failures.items():
        if rates:
            avg = np.mean(rates)
            lines.append(f"  {field}: {avg:.1%} failure rate across {len(rates)} docs")

    lines.append("\n=== PER-DOCUMENT BREAKDOWN ===")
    for ds in doc_scores:
        lines.append(f"\nDoc {ds.doc_id}: score={ds.overall_score:.1%}, row_count_match={ds.row_count_match}")
        if ds.failure_summary:
            lines.append(f"  Failing fields: {ds.failure_summary}")
        
        # Show up to 5 specific wrong cells
        wrong_cells = [cs for cs in ds.cell_scores if not cs.correct][:5]
        for cs in wrong_cells:
            lines.append(f"  WRONG [{cs.field}]: predicted='{cs.pred[:50]}' expected='{cs.expected[:50]}' type={cs.match_type}")

    return "\n".join(lines)

def reflect(
    structure_prompt: str,
    extraction_prompt: str,
    failure_report: str,
    round_num: int
) -> tuple[str, str, list[str], str]:
    """
    Ask the model to reflect on failures and suggest prompt improvements.
    Returns: (new_structure_prompt, new_extraction_prompt, changes_list, reflection_text)
    """
    reflection_prompt = f"""You are improving prompts for extracting medical billing tables from HARD documents.
Hard documents have: scanned pages, skewed angles, poor quality, no clear table borders, 
multiple tables on a page (only one is the itemized charges table), ambiguous codes 
(revenue code appears as header AND as row values), unclear column boundaries.

## Current Prompts

### STRUCTURE PROMPT:
```
{structure_prompt}
```

### EXTRACTION PROMPT:
```
{extraction_prompt}
```

## Failure Report (Round {round_num})
{failure_report}

## Your Task
1. Identify the ROOT CAUSE of each major failure pattern
2. Propose SPECIFIC changes to the prompts (quote the exact text to change)
3. Return improved prompts

Focus especially on:
- Revenue code confusion (header vs row-level ID)
- Row count mismatches (missed rows, phantom rows)  
- Numeric field errors (units, total_charge)
- Scanned/skewed document handling instructions
- Multi-table disambiguation (how to identify the correct table)

## Output Format (JSON only, no markdown fences)
{{
  "reflection": "2-3 sentence diagnosis of the main failure patterns",
  "changes": ["change 1 description", "change 2 description", ...],
  "new_structure_prompt": "...complete improved structure prompt...",
  "new_extraction_prompt": "...complete improved extraction prompt..."
}}"""

    messages = [
        {"role": "system", "content": REFLECTOR_SYSTEM},
        {"role": "user", "content": reflection_prompt}
    ]
    raw = call_model(messages, max_tokens=6000, temperature=0.3)
    
    try:
        clean = re.sub(r"```(?:json)?|```", "", raw).strip()
        data = json.loads(clean)
        return (
            data["new_structure_prompt"],
            data["new_extraction_prompt"],
            data.get("changes", []),
            data.get("reflection", "")
        )
    except Exception as e:
        logger.error(f"Reflector parse failed: {e}\nRaw: {raw[:300]}")
        # Return originals unchanged on failure
        return structure_prompt, extraction_prompt, ["parse_failed"], raw[:200]

# ---------------------------------------------------------------------------
# GEPA MAIN LOOP
# ---------------------------------------------------------------------------

class GEPAPipeline:
    def __init__(
        self,
        initial_structure_prompt: str,
        initial_extraction_prompt: str,
        ground_truth_dir: str,   # dir with CSV/Excel files named by doc_id
        pdf_dir: str,             # dir with PDF files named by doc_id
        output_dir: str = "./gepa_outputs"
    ):
        self.structure_prompt    = initial_structure_prompt
        self.extraction_prompt   = initial_extraction_prompt
        self.gt_dir              = Path(ground_truth_dir)
        self.pdf_dir             = Path(pdf_dir)
        self.output_dir          = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
        self.evolution_history: list[EvolutionState] = []
        self.best_score   = 0.0
        self.best_state   = None

        # Load ground truth docs
        self.gt_docs = self._load_ground_truth()
        logger.info(f"Loaded {len(self.gt_docs)} ground truth documents")

    def _load_ground_truth(self) -> dict[str, pd.DataFrame]:
        """Load all CSV/Excel ground truth files."""
        docs = {}
        for path in self.gt_dir.iterdir():
            if path.suffix.lower() in (".csv",):
                df = pd.read_csv(path, dtype=str).fillna("")
                docs[path.stem] = df
            elif path.suffix.lower() in (".xlsx", ".xls"):
                df = pd.read_excel(path, dtype=str).fillna("")
                docs[path.stem] = df
        return docs

    def _get_pdf_path(self, doc_id: str) -> Optional[Path]:
        for ext in (".pdf", ".PDF"):
            p = self.pdf_dir / f"{doc_id}{ext}"
            if p.exists():
                return p
        return None

    def evaluate_all_docs(
        self,
        structure_prompt: str,
        extraction_prompt: str
    ) -> tuple[float, list[DocumentScore]]:
        """Run extraction + scoring on all ground truth documents."""
        all_scores = []

        for doc_id, gt_df in self.gt_docs.items():
            pdf_path = self._get_pdf_path(doc_id)
            if pdf_path is None:
                logger.warning(f"PDF not found for doc_id={doc_id}, skipping")
                continue

            logger.info(f"Evaluating doc: {doc_id}")
            try:
                result = extract_document(str(pdf_path), structure_prompt, extraction_prompt)
                doc_score = score_document(doc_id, result.rows, gt_df)
                all_scores.append(doc_score)
                logger.info(f"  Score: {doc_score.overall_score:.1%} | "
                           f"Row match: {doc_score.row_count_match} | "
                           f"Failing fields: {list(doc_score.failure_summary.keys())}")
            except Exception as e:
                logger.error(f"  Extraction failed for {doc_id}: {e}")
                # Add zero score for failed doc
                all_scores.append(DocumentScore(
                    doc_id=doc_id,
                    cell_scores=[],
                    row_count_match=False,
                    overall_score=0.0,
                    failure_summary={"_extraction_failed": 1.0}
                ))

        avg_score = np.mean([ds.overall_score for ds in all_scores]) if all_scores else 0.0
        return avg_score, all_scores

    def run(self) -> EvolutionState:
        """Run the full GEPA evolution loop."""
        logger.info("=" * 60)
        logger.info("GEPA PIPELINE STARTING")
        logger.info(f"Documents: {list(self.gt_docs.keys())}")
        logger.info(f"Max rounds: {MAX_EVOLUTION_ROUNDS}")
        logger.info("=" * 60)

        # Round 0: baseline
        logger.info("\n[Round 0] Baseline evaluation...")
        avg_score, doc_scores = self.evaluate_all_docs(
            self.structure_prompt, self.extraction_prompt
        )
        logger.info(f"Baseline score: {avg_score:.1%}")

        state = EvolutionState(
            round_num=0,
            structure_prompt=self.structure_prompt,
            extraction_prompt=self.extraction_prompt,
            avg_score=avg_score,
            doc_scores=doc_scores,
            reflection="Baseline — no reflection yet",
            prompt_changes=[]
        )
        self.evolution_history.append(state)
        self.best_score = avg_score
        self.best_state = state
        self._save_state(state)

        for round_num in range(1, MAX_EVOLUTION_ROUNDS + 1):
            logger.info(f"\n[Round {round_num}] Reflecting on failures...")

            # Build failure report from last state
            failure_report = build_failure_report(self.evolution_history[-1].doc_scores)
            logger.info(f"Failure report built, sending to reflector...")

            # Reflect → evolve prompts
            new_struct, new_extract, changes, reflection_text = reflect(
                self.evolution_history[-1].structure_prompt,
                self.evolution_history[-1].extraction_prompt,
                failure_report,
                round_num
            )
            logger.info(f"Reflection: {reflection_text}")
            logger.info(f"Changes proposed: {changes}")

            # Evaluate new prompts
            logger.info(f"[Round {round_num}] Evaluating evolved prompts...")
            new_score, new_doc_scores = self.evaluate_all_docs(new_struct, new_extract)
            logger.info(f"Round {round_num} score: {new_score:.1%} (was {self.evolution_history[-1].avg_score:.1%})")

            state = EvolutionState(
                round_num=round_num,
                structure_prompt=new_struct,
                extraction_prompt=new_extract,
                avg_score=new_score,
                doc_scores=new_doc_scores,
                reflection=reflection_text,
                prompt_changes=changes
            )
            self.evolution_history.append(state)
            self._save_state(state)

            # Track best
            if new_score > self.best_score:
                self.best_score = new_score
                self.best_state = state
                logger.info(f"  ✓ New best score: {self.best_score:.1%}")
            else:
                logger.info(f"  ✗ No improvement (best remains {self.best_score:.1%})")

            # Early stop
            improvement = new_score - self.evolution_history[-2].avg_score
            if round_num >= 3 and improvement < MIN_SCORE_IMPROVEMENT:
                logger.info(f"Early stop: improvement {improvement:.2%} < threshold {MIN_SCORE_IMPROVEMENT:.2%}")
                break

        self._save_best_prompts()
        logger.info(f"\nGEPA complete. Best score: {self.best_score:.1%} (Round {self.best_state.round_num})")
        return self.best_state

    def _save_state(self, state: EvolutionState):
        """Persist each round's state for debugging."""
        path = self.output_dir / f"round_{state.round_num:02d}.json"
        data = {
            "round_num": state.round_num,
            "avg_score": state.avg_score,
            "reflection": state.reflection,
            "prompt_changes": state.prompt_changes,
            "doc_scores": [
                {
                    "doc_id": ds.doc_id,
                    "overall_score": ds.overall_score,
                    "row_count_match": ds.row_count_match,
                    "failure_summary": ds.failure_summary
                }
                for ds in state.doc_scores
            ],
            "structure_prompt": state.structure_prompt,
            "extraction_prompt": state.extraction_prompt,
        }
        with open(path, "w") as f:
            json.dump(data, f, indent=2)

    def _save_best_prompts(self):
        """Save the best prompts as standalone files."""
        if not self.best_state:
            return
        (self.output_dir / "best_structure_prompt.txt").write_text(self.best_state.structure_prompt)
        (self.output_dir / "best_extraction_prompt.txt").write_text(self.best_state.extraction_prompt)
        
        summary = {
            "best_round": self.best_state.round_num,
            "best_score": self.best_score,
            "history": [{"round": s.round_num, "score": s.avg_score} for s in self.evolution_history]
        }
        (self.output_dir / "evolution_summary.json").write_text(json.dumps(summary, indent=2))
        logger.info(f"Best prompts saved to {self.output_dir}")

    def score_history_df(self) -> pd.DataFrame:
        """Return evolution history as a DataFrame for analysis."""
        return pd.DataFrame([
            {"round": s.round_num, "score": s.avg_score, "changes": "; ".join(s.prompt_changes)}
            for s in self.evolution_history
        ])
