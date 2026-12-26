# PII Shield (Sprint 1, Team 2) — text + image masking, coordinates preserved

Takes Team 1's Reader OCR JSON, masks personal data in **text and images**, and hands clean text (plus redacted page images) to the Extractor (Team 3).

## Run

```bash
# Text-only (same as before)
python -m squad2_pii.pii_shield <folder or file> [<more folders>...] masked_output.json

# Text + masked images  (images written next to the JSON by default)
python -m squad2_pii.pii_shield <folder> ... masked_output.json --images

# Text + masked images into a chosen directory
python -m squad2_pii.pii_shield <folder> ... masked_output.json --images ./masked_images

# Testing only: also emit text for pages the Reader held
python -m squad2_pii.pii_shield <folder> masked_testing.json --include-held --images

# Recall / release gate on a labelled set (see VALIDATION.md)
python -m eval.recall_eval my_cases.json --min-recall 0.995
```

Image masking uses Pillow, which is installed by the parent `Sprint-2_Team-3/requirements.txt`. Install dependencies once from the parent folder; do not install a separate module-specific requirements file. The Supabase runner loads the single `.env` file from the parent folder.

## Input

Reader JSON as delivered by Team 1 (`*_ocr.json`). Images are auto-discovered from:

- `pages[].preprocessed_image_path` (if the path exists on disk)
- sibling `preprocessed/` folder next to `docs/` (e.g. `Patient_01_.../preprocessed/P01_Lab_Report_p1_clean.png`)

Never used or copied: `full_raw_audit_text` (contains unmasked PII).

## Output

**JSON** (for Team 3):

```json
{
  "pii_shield_version": "2.0",
  "ner": {"available": true, "model": "en_core_web_sm", "reason": null},
  "masked_images_dir": "/abs/path/to/masked_images",
  "documents": [{
    "schema_version": "1.0",
    "coordinate_system": {"type": "normalized", "origin": "top_left", "units": "ratio_0_to_1",
                          "reference_image": "masked_page_image", "geometry": "bounding_box_and_polygon"},
    "doc_id": "P01_Discharge_Summary",
    "case_id": "Patient_01",
    "needs_human_review": false,
    "human_review_approved": false,
    "ready_for_extraction": true,
    "masked_text": "...Patient's Name\n[NAME]\n...",
    "total_redactions": 6,
    "pages": [{
      "page": 1,
      "status": "OK",
      "masked_text": "...",
      "needs_human_review": false,
      "review_reasons": [],
      "image_status": "MASKED",
      "coordinate_check": "VERIFIED",
      "image_width_px": 1241, "image_height_px": 1754,
      "masked_image_path": "P01_Discharge_Summary_p1_masked.png",
      "masked_image_dir": "/abs/path/to/masked_images",
      "text_blocks": [{
        "block_id": 6, "evidence_id": "P01_Discharge_Summary:p1:b6",
        "x": 0.12, "y": 0.34, "width": 0.65, "height": 0.035,
        "polygon": [[0.12, 0.34], [0.77, 0.34], [0.77, 0.375], [0.12, 0.375]],
        "bounding_box": [[149, 596], [955, 596], [955, 658], [149, 658]],
        "released": true, "text": "[NAME]", "redacted": true,
        "redaction_types": ["NAME"], "masked_text_span": [40, 46]
      }],
      "redaction_log": [{"type": "NAME", "rule": "label_name_nextline", "all_types": ["NAME"],
                         "all_rules": ["label_name_nextline"], "block_ids": [6],
                         "evidence_ids": ["P01_Discharge_Summary:p1:b6"], "...": "no original values"}]
    }]
  }]
}
```

**Images**: one PNG per page with PII regions blacked out using the OCR block bounding boxes. File names are `{doc_id}_p{N}_masked.png`. Only the basename is stored in the JSON so patient-name folders never leak.

Team 3 should only process documents with `ready_for_extraction: true` and read `masked_text` (and optionally the masked images).

`ready_for_extraction` is **false** while any page needs human review (`needs_human_review: true`, with the reasons in `review_reasons`: `LOW_OCR_CONFIDENCE`, `NER_UNAVAILABLE`, `IMAGE_<status>` when the masked image was withheld, `AMBIGUOUS_BLOCK_IDS`, `BLOCKS_WITHOUT_GEOMETRY`, `MULTIPLE_PATIENTS_SUSPECTED`, `LABEL_WITHOUT_VALUE`, `SPARSE_OCR_TEXT`). The masked text is still produced so a reviewer can look at it. After a person approves a document, call `shield_document(..., human_reviewed=True)`; that sets `ready_for_extraction` and records `human_review_approved: true`. `db_runner` does not advance a document, or its case, while review is outstanding, and does not upload the masked image of a page that needs review (`image_status: NOT_RELEASED_PENDING_REVIEW`).

### Which masked pages may be displayed

Show a masked page image only if **all** of these are true:

1. The page has `image_status: "MASKED"`.
2. The page has `needs_human_review: false`, or its document has `human_review_approved: true`.
3. The page has `image_width_px` and `image_height_px`.

If any of these fields is missing, as on pages saved by older versions, do **not** show the image. A masked PNG existing in storage is not proof that it is safe. Reprocess the document, then apply the rule again.

### NER model setup and startup check

```bash
pip install -r requirements.txt          # installs spaCy and the pinned en_core_web_sm 3.8.0
python -m squad2_pii.ner_layer           # exit code 0 only if the model is usable
```

The CLI and `db_runner` run the same check at startup: the model must load, be the pinned version and pass a probe sentence. If this module is installed from a parent project's requirements file, that file must include this one (`-r <path>/requirements.txt`). `en_core_web_trf` must also be version 3.8.0; any other model needs `PII_NER_MODEL_VERSION`.

**Use `pip install -r requirements-trf.txt` in production.** The small model misses many names written inside sentences or in capitals (see [EVIDENCE.md](EVIDENCE.md)).

### Resolving review holds

```bash
python -m squad2_pii.review new-token asha      # once; put the printed name:hash in PII_REVIEWERS
python -m squad2_pii.review list
python -m squad2_pii.review show PA-1 <doc_id> --out ./review_tmp
python -m squad2_pii.review approve PA-1 <doc_id> --fingerprint <value> --reason "checked against the scan"
```

`approve` processes the document again and refuses if the result differs from what `show` displayed. `NER_UNAVAILABLE` can never be approved, and a withheld image stays withheld. The approval (reviewer, time, reason, resolved reasons) is stored with the document. Delete `./review_tmp` afterwards. This is an application-level control: anyone with the Supabase service key or write access to `PII_REVIEWERS` can get around it.

Placeholders: `[NAME] [ADDRESS] [PIN] [PHONE] [AADHAAR] [MRN] [DOB] [EMAIL] [ABHA_ID] [PAN] [NUMERIC_ID]`.

## Masked vs kept

- **Masked**: patient/relative name, patient address and PIN, patient mobile/phone, Aadhaar, ABHA, MRN/UHID, DOB, email, PAN.
- **Kept**: diagnosis, procedure, dates, lab values and ranges, ICD/package codes, age/sex, referring doctor name, and administrative numbers that follow a label such as Reg. No, Sample, Claim, Package, Lab, Bill, Invoice, Accession or Report (these are not patient identifiers). Hospital/lab letterhead *organisation* contacts (landline numbers, non-free-mail e-mail, place names, PINs in the first lines above the first patient identifier) stay visible. A labelled value (`Mobile: ...`), a mobile number or a free-mail address is always masked, even in the header.

## Safety behaviour

- Reader holds are respected. Held pages emit **no text** and (unless `--include-held`) no image.
- Blocks the Reader blocked (`blocked_downstream: true`) are skipped.
- The redaction log never holds the original value.
- Calibrated OCR confidence < 0.60 → strict mode, `needs_human_review`, and `ready_for_extraction: false` until a person approves.

## Results on the supplied dataset (Patient_01-05, 20 documents)

Measured with Tesseract standing in for PaddleOCR and `en_core_web_sm`; re-measure with the real engine.

- **0 patient values leaked** in the output JSON or in an OCR re-read of the released images (the only hits were hospital letterhead text, which is kept by design).
- 80-96 redactions depending on OCR mode; age/sex and clinical content preserved (37 of 37 age/sex mentions).
- 17-19 of 20 masked images released with `--verify-images`; the rest are withheld for review.
- 10-15 of 20 documents `ready_for_extraction`; the others are waiting on human review (low OCR confidence or a withheld image).
- This is a small synthetic set. It is not evidence of accuracy on real documents; see `VALIDATION.md`.

## Known limits

- Unlabelled names/places rely on the NER model; `en_core_web_sm` is the minimum, use `en_core_web_trf` in production.
- Image redaction depends on OCR bounding boxes. If a box that must be painted is missing, malformed or in the wrong frame, the image is **withheld** (`NOT_RELEASED_*`) and the page goes to review; text is still masked. Text the OCR never detected can only be caught by `--verify-images`.
- Handwritten or very noisy scans need re-testing. Add Presidio/NER if real documents show misses.


## v2.0 changes

**Geometry Contract 1.0 preserved.** Every page now carries `text_blocks[]` with the Reader's `block_id`,
`evidence_id`, `x`, `y`, `width`, `height`, `polygon` and `bounding_box` copied unchanged, plus
`text` (masked), `redacted`, `redaction_types` and `masked_text_span` (exact offsets into the page's
`masked_text`). `coordinate_system.reference_image` is set to `masked_page_image`; page pixel size
(`image_width_px` x `image_height_px`) is preserved and the masked PNG is verified to have the same size.
The Extractor cites `evidence_id`s; coordinates are copied from these blocks, never produced by the LLM.

**Detection layers.** structured IDs (Aadhaar+Verhoeff, ABHA, PAN, phone, e-mail, MRN, PIN) -> label rules
-> NER (`ner_layer.py`, spaCy) for names/places in running text -> place gazetteer -> name propagation
(a name found anywhere in a document is masked everywhere in it). Doctor names stay visible.
NER is optional: if the model is missing the shield warns and falls back to rules (`ner.available` in the output).

**Bug fixes.**
- `PARTIAL_RFI_RESCAN` on the document used to hold *every* page; now only `page_action` decides per page.
- Blocks the Reader blocked (`blocked_downstream`) were left visible in the masked image; they are now painted.
- An image whose size differs from the Reader's reported size, or a PII block with no bounding box, is no
  longer released (`image_status` explains why) instead of being silently mis-masked.
- `db_runner` queried the case list twice.

**Config.** `PII_NER_MODEL`, `PII_NER_ALLOWLIST`, `PII_GAZETTEER_EXTRA`, `PII_NER_DISABLE=1`.

**Image safety net (`--verify-images` / `PII_VERIFY_IMAGES=1`).** The shield can only paint text the OCR
detected. After painting, the page image is OCR'd again; if sensitive text is still legible the image is
deleted, `image_status` = `NOT_RELEASED_RESIDUAL_PII` and the page is flagged `needs_human_review`. A crashing
verifier never releases an image. The CLI uses Tesseract for the re-read; `db_runner` uses the Reader's
PaddleOCR engine. Image statuses: `MASKED`, `NOT_RELEASED_*` (`RESIDUAL_PII`, `SIZE_MISMATCH`,
`MISSING_GEOMETRY`, `VERIFY_ERROR`, `NO_PILLOW`, `ERROR`), `NO_IMAGE`, `HELD`, `NOT_REQUESTED`.

**Table-style forms.** `Patient's Name   Mrs. X` and `Permanent Address   12, ...` (no colon) are masked, and a
label-less street-address line (several commas plus road/nagar/colony...) is masked as an address.
Hospital letterhead addresses and phone numbers above the first patient identifier stay visible.

## Failure modes and how each is handled

| Risk | Behaviour |
|---|---|
| Several rules hit the same text | Spans are fused; a structured identifier (Aadhaar, phone, MRN...) names the placeholder, else the longest span. The log keeps `all_types` / `all_rules`, and each block's `redaction_types` lists every contributing type. |
| NER model missing | **Fails closed.** The CLI exits and `db_runner` raises unless `--allow-no-ner` / `PII_ALLOW_NO_NER=1`. If allowed, every page gets `ner_active: false` and `needs_human_review: true`. |
| Malformed OCR geometry | `None`, empty, non-numeric, NaN/inf or zero-area boxes never crash. A bad pixel box falls back to the 0..1 box; if neither is usable the image is withheld (`NOT_RELEASED_INVALID_GEOMETRY` / `_MISSING_GEOMETRY`). |
| Coordinate frame mismatch | Image size must equal the Reader's reported size; the pixel box and the 0..1 box must agree within 3% of the page; boxes must lie inside the image. Otherwise `NOT_RELEASED_COORDINATE_MISMATCH` / `_SIZE_MISMATCH`. `coordinate_check` is `VERIFIED` or `BOUNDS_ONLY` (single frame, size not reported). |
| Not yet validated on real data | See `VALIDATION.md`: labelled real set, per-kind 95% lower bound, `--min-recall` release gate. |

## Accuracy

No detector can guarantee 100%. Measure it: `python -m eval.recall_eval your_cases.json`
(labelled real, de-identified OCR text). Target >= 99.5% recall per identifier type, tune for recall over
precision, and send `needs_human_review` pages to a person. The built-in cases are a smoke test only.

## Status of the known issues (v2.1)

| # | Issue | Status |
|---|---|---|
| 1 | Name propagation over-redacts | **Fixed**: only Title/UPPER-case tokens, never common/clinical words, never after `Dr.` |
| 2 | Strict numeric over-redaction | **Fixed**: numbers after Reg/Sample/Claim/Package/Lab/Bill/... labels are kept |
| 3 | Letterhead exemption leaks | **Fixed**: labelled values, mobiles, free-mail and confusable digit strings are never exempt |
| 4 | Depends on OCR text | **Limit**: text the OCR never read cannot be detected; `--verify-images` re-reads the output as a safety net |
| 5 | Depends on bounding boxes | **Handled, fails closed**: bad / missing / mismatching geometry withholds the image |
| 6 | OCR verification is one engine | **Improved**: `verify_ocr` accepts several engines; any one reading PII fails the image. Still not proof |
| 7 | `db_runner` needs the parent project | **Fixed**: works without `OCR_reader` (falls back to Tesseract, clear error if none) |
| 8 | Relative import | **Fixed**: works as package and as script |
| 9 | Environment dependency | **Handled**: `.env` search, `.env.example`, clear errors |
| 10 | Incomplete standalone deps | **Fixed**: `requirements.txt` + `requirements-dev.txt`; spaCy model is a separate download |
| 11 | Multiple-patient ambiguity | **Limit**: one document is assumed to be one patient; names in other documents of the case are not shared |
| 12 | OCR text-order dependence | **Limit**: next-line label values depend on reading order; ambiguous cases fall to review |
| 13 | Missing / duplicate block IDs | **Fixed**: blocks are matched by position, `block_index` added, page flagged `AMBIGUOUS_BLOCK_IDS` |
| 14 | Coordinates after resize | **Handled**: normalized coordinates are cross-checked against pixel boxes; mismatch withholds the image |
| 15 | Incomplete format detection | **Improved**: DOB with month names / ordinals / "born on", spaced PIN, obfuscated e-mail |
| 16 | Doctor / patient name confusion | **Fixed**: `Dr.` values are kept only under a bare `Name` label |
| 17-20 | Validation limits (coverage, no proven 100%, handwriting, skew, blur, stamps) | **Open by nature**: see VALIDATION.md. The 20 synthetic documents are a smoke test, not proof; real scans need a labelled recall run |

## Mitigations added in v2.2 (these reduce the limits above; they do not remove them)

- **NER model**: `en_core_web_trf` is used automatically when installed, else `en_core_web_sm` (override with `PII_NER_MODEL`). The model in use is recorded in the output (`ner.model`).
- **Several patients in one document**: two different `Patient name:` values send the document to review (`MULTIPLE_PATIENTS_SUSPECTED`).
- **Label / value split by the OCR reading order**: a Name / Address / Mobile / ... label with no value after it, on the line or the next one, sends the page to review (`LABEL_WITHOUT_VALUE`).
- **Text the OCR may have missed**: a page with almost no text (`SPARSE_OCR_TEXT`) goes to review; `db_runner` now re-reads every masked image by default (`PII_VERIFY_IMAGES=0` switches it off) and fails if no OCR engine is available.
- **Still true**: validation is on 20 synthetic documents with Tesseract; real-document accuracy needs the `VALIDATION.md` run on labelled real scans through PaddleOCR. Image verification is a check, not a proof.
