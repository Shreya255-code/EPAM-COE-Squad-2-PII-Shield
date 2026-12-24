"""
Squad 2 <-> Supabase connector  (reads PENDING_PII, writes redacted output).

This file does NOT change pii_shield.py. It only:
  1. READS   claim_documents.raw_ocr_json  (written by Squad 1) + page images from the
             'processed-previews' bucket,
  2. CALLS   pii_shield.shield_document()  exactly as Squad 2 wrote it,
  3. WRITES  claim_documents.redacted_ocr_json / pii_redaction_audit / processing_status,
             masked PNGs to 'processed-previews/masked/...',
             claims_cases.sanitized_master_bundle_json / pii_audit_summary / pipeline_stage.

Run from the repository root (credentials come from the environment or a .env file, see _load_env):
    export SUPABASE_URL="https://xxxx.supabase.co"
    export SUPABASE_SERVICE_KEY="<service_role key>"
    python -m squad2_pii.db_runner                    # every case at pipeline_stage = PENDING_PII
    python -m squad2_pii.db_runner PA-2026-TEST01     # only these case numbers
    python -m squad2_pii.db_runner --dry-run          # do everything except write to Supabase
(`python db_runner.py` from inside squad2_pii/ also works.)

A document that needs human review is NOT advanced: it stays at PENDING_PII and its case is not moved on.
A named reviewer can resolve such a hold with ``python -m squad2_pii.review`` (see the README).
"""
import os
import re
import shutil
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

try:
    from . import pii_shield
except ImportError:          # run as a plain script from inside squad2_pii/
    import pii_shield

PREVIEW_BUCKET = "processed-previews"
STAGE_IN, STAGE_OUT = "PENDING_PII", "PENDING_FHIR"
DOC_IN, DOC_OUT = "PENDING_PII", "PENDING_FHIR"


def _safe(name):
    return re.sub(r"[^A-Za-z0-9_-]+", "_", str(name)).strip("_") or "UNNAMED"


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _env_file_candidates():
    here = Path(__file__).resolve().parent
    return [Path.cwd() / ".env", here / ".env", here.parent / ".env", here.parent.parent / ".env"]


def _load_env():
    """Load the first .env found (working dir, this folder, then its parents). Variables already
    exported in the shell win. python-dotenv is optional at runtime: without it only the real
    environment is used."""
    try:
        from dotenv import load_dotenv
    except ImportError:
        print("[warn] python-dotenv not installed; using exported environment variables only.",
              file=sys.stderr)
        return None
    for candidate in _env_file_candidates():
        if candidate.is_file():
            load_dotenv(candidate)
            return candidate
    return None


def connect():
    _load_env()
    from supabase import create_client
    url, key = os.getenv("SUPABASE_URL"), os.getenv("SUPABASE_SERVICE_KEY")
    if not url or not key:
        sys.exit("Set SUPABASE_URL and SUPABASE_SERVICE_KEY (service_role key) first.")
    return create_client(url, key)



def fetch_cases(sb, case_numbers=None):
    q = sb.table("claims_cases").select("case_id, case_number, pipeline_stage")
    rows = q.eq("pipeline_stage", STAGE_IN).execute().data or []
    if case_numbers:
        rows = [r for r in rows if r["case_number"] in case_numbers]
    return rows


def fetch_docs(sb, case_uuid):
    return (sb.table("claim_documents")
            .select("doc_id, file_name, processing_status, raw_ocr_json, redacted_ocr_json")
            .eq("case_id", case_uuid).execute().data or [])


def localise_images(sb, raw_doc, tmp):
    """Squad 1 stores storage KEYS in pages[].preprocessed_image_path. pii_shield reads LOCAL
    files, so download each page image and point the path at the local copy (in memory only)."""
    for pg in raw_doc.get("pages", []):
        key = pg.get("preprocessed_image_path")
        if not key or os.path.isfile(key):
            continue
        try:
            data = sb.storage.from_(PREVIEW_BUCKET).download(key)
            local = Path(tmp) / "in" / Path(key).name
            local.parent.mkdir(parents=True, exist_ok=True)
            local.write_bytes(data)
            pg["preprocessed_image_path"] = str(local)
        except Exception as e:
            print(f"    [warn] page image not downloaded ({key}): {e}", file=sys.stderr)
    return raw_doc



def reader_ocr_text(image_path):
    """Re-read a masked page with the Reader's own OCR engine (PaddleOCR)."""
    from OCR_reader.ocr_pipeline import get_ocr_engine
    texts = []
    for res in get_ocr_engine().predict(image_path):
        texts += [str(t) for t in (res["rec_texts"] if "rec_texts" in res else [])]
    return "\n".join(texts)


def verifiers():
    """OCR engines for the optional image check: the Reader's PaddleOCR when the OCR_reader package is
    importable, and Tesseract when its binary is on PATH. Several engines are all consulted, so a region
    one engine cannot read but another can still fails the image. Raises if none is available."""
    engines = []
    try:
        import OCR_reader.ocr_pipeline  # noqa: F401
        engines.append(reader_ocr_text)
    except ImportError:
        pass
    if shutil.which("tesseract"):
        engines.append(pii_shield.tesseract_ocr_text)
    if not engines:
        raise RuntimeError("image verification needs the OCR_reader package or the tesseract binary "
                           "(or set PII_VERIFY_IMAGES=0 to skip it)")
    return engines


def run_squad2(raw_doc, case_number, img_dir, human_reviewed=False):
    """Every masked image is re-read by the available OCR engines and withheld if PII is still legible.
    Set PII_VERIFY_IMAGES=0 to switch that off (not recommended)."""
    verify = verifiers() if os.getenv("PII_VERIFY_IMAGES") != "0" else None
    out = pii_shield.shield_document(raw_doc, include_held=False, image_out_dir=img_dir, verify_ocr=verify,
                                     human_reviewed=human_reviewed)
    out["case_id"] = case_number
    return out


def upload_masked_images(sb, out, case_number, img_dir, dry):
    """Push masked PNGs to Storage and replace the local temp path by the storage key. A page that still
    needs human review is not uploaded (unless the document was approved): it gets no image path."""
    for pg in out["pages"]:
        pg.pop("masked_image_dir", None)
        name = pg.get("masked_image_path")
        if not name:
            continue
        if pg["needs_human_review"] and not out["human_review_approved"]:
            pg["masked_image_path"] = None
            pg["image_status"] = "NOT_RELEASED_PENDING_REVIEW"
            continue
        key = f"masked/{_safe(case_number)}/{name}"
        if not dry:
            sb.storage.from_(PREVIEW_BUCKET).upload(
                path=key, file=(Path(img_dir) / name).read_bytes(),
                file_options={"content-type": "image/png", "upsert": "true"})
        pg["masked_image_path"] = key
    return out


def audit_of(out):
    types = {}
    for pg in out["pages"]:
        for e in pg["redaction_log"]:
            types[e["type"]] = types.get(e["type"], 0) + 1
    return {"pii_shield_version": out["pii_shield_version"],
            "total_redactions": out["total_redactions"],
            "redactions_by_type": types,
            "needs_human_review": any(p["needs_human_review"] for p in out["pages"]),
            "review_approval": out.get("review_approval"),
            "completed_at_utc": _now()}



def save_document(sb, doc_id, out, dry):
    ready = out["ready_for_extraction"]
    upd = {"redacted_ocr_json": out, "pii_redaction_audit": audit_of(out)}
    if ready:
        upd["processing_status"] = DOC_OUT
    if not dry:
        sb.table("claim_documents").update(upd).eq("doc_id", doc_id).execute()
    return ready


def save_case(sb, case_uuid, case_number, outs, dry):
    bundle = {"case_number": case_number, "pii_shield_version": pii_shield.VERSION,
              "generated_at_utc": _now(), "documents": outs,
              "combined_masked_text": "\n\n".join(
                  f"--- DOCUMENT: {o['doc_id']} ---\n{o['masked_text']}" for o in outs if o["masked_text"])}
    summary = {"documents": len(outs),
               "total_redactions": sum(o["total_redactions"] for o in outs),
               "documents_needing_review": [o["doc_id"] for o in outs
                                            if any(p["needs_human_review"] for p in o["pages"])
                                            and not o.get("human_review_approved")]}
    if not dry:
        sb.table("claims_cases").update({
            "sanitized_master_bundle_json": bundle, "pii_audit_summary": summary,
            "pipeline_stage": STAGE_OUT}).eq("case_id", case_uuid).execute()



def run(sb, case_numbers=None, dry=False):
    pii_shield.ensure_ner(os.getenv("PII_ALLOW_NO_NER") == "1")   # fail closed without the NER model
    cases = fetch_cases(sb, case_numbers)
    if not cases:
        stages = sb.table("claims_cases").select("case_number, pipeline_stage").execute().data
        print(f"No cases at {STAGE_IN} matching {case_numbers or 'any'}. Cases in DB:")
        for r in stages:
            print(f"  {r['case_number']}: {r['pipeline_stage']}")
        return
    for case in cases:
        cn, cu = case["case_number"], case["case_id"]
        print(f"\nCASE {cn}")
        outs, all_ok = [], True
        for row in fetch_docs(sb, cu):
            if row["processing_status"] != DOC_IN or not isinstance(row["raw_ocr_json"], dict):
                if row["processing_status"] in (DOC_OUT, "COMPLETED"):
                    if isinstance(row.get("redacted_ocr_json"), dict):
                        outs.append(row["redacted_ocr_json"])
                else:
                    all_ok = False
                    print(f"  skip {row['file_name']} (status {row['processing_status']})")
                continue
            with tempfile.TemporaryDirectory() as tmp:
                img_dir = str(Path(tmp) / "masked")
                os.makedirs(img_dir)
                raw = localise_images(sb, row["raw_ocr_json"], tmp)
                out = run_squad2(raw, cn, img_dir)
                out = upload_masked_images(sb, out, cn, img_dir, dry)
            ready = save_document(sb, row["doc_id"], out, dry)
            outs.append(out)
            all_ok &= ready
            print(f"  {'OK  ' if ready else 'HOLD'} {row['file_name']}: "
                  f"{out['total_redactions']} redactions")
        if outs and all_ok:
            save_case(sb, cu, cn, outs, dry)
            print(f"  -> case {cn} advanced to {STAGE_OUT}" + ("  (dry run)" if dry else ""))
        else:
            print(f"  -> case {cn} left at {STAGE_IN} (some documents not ready)")


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    run(connect(), args or None, dry="--dry-run" in sys.argv)
