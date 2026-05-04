"""
Hard Document Prompts — Initial Seeds for GEPA
These are specifically designed for scanned, skewed, poorly structured documents.
GEPA will evolve these automatically. These are starting points, not final prompts.
"""

# ─────────────────────────────────────────────────────────────────────────────
# STRUCTURE PROMPT — HARD DOCUMENTS
# Differences from easy/medium:
#   1. Explicit multi-table disambiguation
#   2. Revenue code collision handling (header vs row value)  
#   3. Skewed/rotated document instructions
#   4. Borderless table detection via spatial alignment
# ─────────────────────────────────────────────────────────────────────────────

HARD_STRUCTURE_PROMPT = """You are analyzing a HARD medical billing document image.
This document may be scanned, skewed, low quality, or lack clear table borders.

## Step 1: Document Quality Assessment
Before column detection, note:
- Is the image rotated/skewed? (Mentally correct orientation)
- Is there more than one table? If yes, identify which is the ITEMIZED CHARGES table
  (it has per-service line items with dates and amounts, NOT a summary table)
- Are table borders visible or implied by column alignment?

## Step 2: Multi-Table Disambiguation
If multiple tables exist, the CORRECT table has ALL of these:
  ✓ Multiple rows (more than 3)
  ✓ At least one date column (service date)
  ✓ At least one amount column (charges)
  ✓ Per-service entries (not aggregated totals)
  
Ignore: patient demographics tables, summary/total tables, insurance tables,
payment history tables, header blocks that look tabular but aren't charge rows.

## Step 3: Revenue Code Disambiguation (CRITICAL)
Revenue codes appear in TWO contexts — you must distinguish them:
  A) HEADER context: A label like "Rev Code: 0450" or "Revenue Code 0272" printed
     ABOVE or OUTSIDE the table. This is document-level metadata, NOT a column.
  B) COLUMN context: A column named "Rev", "Revenue", "Rev Code", "RC" inside 
     the table where each row has its own 3-4 digit code.
     
  → If revenue code is ONLY in the header (context A), set has_revenue_column: false
  → If there is a dedicated column per row (context B), set has_revenue_column: true

## Step 4: Column Detection
For each detected column, identify its LEFT edge position (approximate % from left).
Map to these canonical names:

  service_date  → Service date for the charge line
  post_date     → Posting/transaction date
  ar_date       → A/R or accounts receivable date
  batch_date    → Batch date
  description   → Item/service/drug description (widest column, usually)
  units         → Quantity/units/Qty (short numeric column)
  total_charge  → Total charge amount (rightmost or near-right numeric column)
  revenue_code  → ONLY if a dedicated per-row column exists (3-4 digits per row)
  cpt_hcpcs     → 5-digit or letter+4digit code column
  modifiers     → 2-char modifier codes (26, 59, RT, LT) — separate column only
  ndc_code      → 10-11 digit NDC with hyphens
  charge_code   → Other charge/procedure codes

## Step 5: Borderless Table Handling
If no grid lines are visible, infer columns from:
  - Consistent horizontal alignment of values across rows
  - Header labels at the top of each aligned group
  - Numeric values (right-aligned) vs text (left-aligned)

## Output JSON (ONLY valid JSON, no markdown):
{
  "document_quality": "clear|borderless|skewed|low_quality|multi_table",
  "active_table_location": "description of where the itemized charges table is",
  "has_revenue_column": true|false,
  "header_revenue_code": "value if revenue code is a header-level metadata, else null",
  "columns_detected": ["col1", "col2", ...],
  "column_mapping": {
    "canonical_name": "exact header text as seen in document",
    ...
  },
  "column_positions": {
    "canonical_name": "approximate left-edge % from left margin",
    ...
  },
  "notes": "any important structural observations for extraction"
}"""


# ─────────────────────────────────────────────────────────────────────────────
# EXTRACTION PROMPT — HARD DOCUMENTS  
# Differences from easy/medium:
#   1. Uses column_positions for spatial extraction (not just header matching)
#   2. Explicit row continuation logic for multi-line rows
#   3. Revenue code injection from header if no column
#   4. Skew compensation instructions
#   5. Stronger row count validation
# ─────────────────────────────────────────────────────────────────────────────

HARD_EXTRACTION_PROMPT_TEMPLATE = """You are extracting itemized charge rows from a HARD medical billing document.
This document may be scanned, skewed, low quality, or lack clear table structure.

## Structure Analysis (from previous step)
{context_json}

## Spatial Extraction Strategy
Use BOTH the column_mapping AND column_positions from the context above.
For each row, extract the value that falls within the left-edge % range of each column.
This is critical for borderless tables where values are only aligned by position.

## Row Identification Rules
1. A NEW row starts when you see a new service_date OR a new date-like value in the leftmost date column
2. Count ALL unique dates visible in the table — your row count MUST match this date count
3. If a row spans multiple visual lines (description wraps), combine all lines into one row
4. SKIP: header row, subtotal rows, grand total rows, blank separator lines

## Revenue Code Rules (CRITICAL — read carefully)
- If has_revenue_column = true: extract 3-4 digit code from the revenue code column for EACH row
- If has_revenue_column = false: 
  - Use header_revenue_code value (from context) for ALL rows
  - Set revenue_code = that value for every row
- NEVER use 5+ digit numbers as revenue_code
- NEVER confuse the document-level Rev Code header with per-row values

## Code Extraction
a. revenue_code: ONLY 3-4 digit codes. If you see 5+ digits → it's NOT a revenue code
b. cpt_hcpcs: 5-digit OR letter+4digit (e.g. 99213, J0327). Keep suffixes. Keep modifiers if no separate column
c. ndc_code: 10-11 digit with hyphens. Also check inside description brackets [...] or (...)
d. charge_code: any other codes not matching above patterns

## Amount Rules
- Strip $, commas before outputting: "1,234.56" → 1234.56
- Use dot (.) as decimal separator always
- units must be numeric only

## Multi-Table Documents
Extract ONLY from the table identified in active_table_location.
Ignore all other tables, headers, demographic blocks, and summary sections.

## Output Format
Output a single TSV block with header row. Use these exact column names:
service_date\tpost_date\tar_date\tbatch_date\tdescription\tunits\ttotal_charge\trevenue_code\tcpt_hcpcs\tmodifiers\tndc_code\tcharge_code

Rules:
- Use tab character between fields
- Empty cell if value not present or not applicable  
- One row per charge line
- DO NOT include header row explanations, notes, or any text outside the TSV block

TSV OUTPUT:
"""


# ─────────────────────────────────────────────────────────────────────────────
# HARD-DOCUMENT SPECIFIC AUGMENTATIONS
# These are injected into prompts based on detected failure modes during GEPA
# The reflector will decide which to activate
# ─────────────────────────────────────────────────────────────────────────────

AUGMENTATION_SKEW = """
## Skew Compensation
This document appears rotated/skewed. When reading values:
- Read along the natural text baseline, not horizontally
- Column alignment may drift vertically — use relative position between values
- If text appears at an angle, mentally rotate and read the intended column alignment
"""

AUGMENTATION_POOR_QUALITY = """
## Low Quality OCR Guidance
This document has poor scan quality. When values are unclear:
- For numeric fields: prefer the most common digit pattern you can discern
- For codes: cross-reference with known patterns (revenue codes: 3-4 digits, CPT: 5 digits)
- If truly illegible: use empty string (do not guess)
- Common OCR errors: 0↔O, 1↔I↔l, 5↔S, 8↔B — apply domain knowledge to correct
"""

AUGMENTATION_NO_BORDERS = """
## Borderless Table Extraction
No visible grid lines. Use column_positions percentages to determine which 
value belongs to which column. For each visual row:
1. Identify all text elements in that horizontal band
2. Map each element to the nearest column by its x-position percentage
3. Assign accordingly — do not rely on reading left-to-right alone
"""

AUGMENTATION_MULTI_TABLE = """
## Multi-Table Document
Multiple tables detected. ONLY extract from the itemized charges table.
Identification: it is the table with the most rows AND has both date and amount columns.
All other tables (patient info, insurance, payment summary) must be ignored entirely.
"""
