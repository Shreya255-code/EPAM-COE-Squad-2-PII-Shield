"""
Resolve human-review holds. Only reviewers listed in PII_REVIEWERS can see or approve a held document.

    python -m squad2_pii.review new-token <name>         # once per reviewer
    python -m squad2_pii.review list                     # documents waiting at PENDING_PII
    python -m squad2_pii.review show <case_number> <doc_id> --out <dir>
    python -m squad2_pii.review approve <case_number> <doc_id> --fingerprint <value> --reason "<why>"

``show`` and ``approve`` both process the raw OCR again, so the release check always runs; ``approve`` is
refused if the result differs from what was shown, or if a reason cannot be cleared by a person
(pii_shield.NON_RESOLVABLE_REASONS). The reviewer's token is read from PII_REVIEWER_TOKEN or prompted for.

This is an application-level control: anyone holding the Supabase service key or able to edit
PII_REVIEWERS can get around it, so restrict both.
"""
import argparse
import copy
import getpass
import hashlib
import hmac
import json
import os
import secrets
import shutil
import sys
import tempfile
from pathlib import Path

try:
    from . import db_runner, pii_shield
except ImportError:          # run as a plain script from inside squad2_pii/
    import db_runner
    import pii_shield


class ReviewError(RuntimeError):
    """The request was refused; nothing was written."""


def _digest(data) -> str:
    return hashlib.sha256(data if isinstance(data, bytes) else data.encode("utf-8")).hexdigest()


def authenticate(token: str) -> str:
    """Name of the reviewer who owns ``token``. Raises ReviewError when nobody does."""
    given = _digest(token or "")
    for entry in os.getenv("PII_REVIEWERS", "").split(","):
        name, _, stored = entry.strip().partition(":")
        if token and name and hmac.compare_digest(given.encode(), stored.strip().lower().encode()):
            return name
    raise ReviewError("not an authorized reviewer (check PII_REVIEWERS and your token)")


def _held_row(sb, case_number, doc_id):
    case = next((c for c in db_runner.fetch_cases(sb, [case_number])), None)
    if not case:
        raise ReviewError(f"no case {case_number} at {db_runner.STAGE_IN}")
    row = next((r for r in db_runner.fetch_docs(sb, case["case_id"]) if str(r["doc_id"]) == str(doc_id)), None)
    if not row or row["processing_status"] != db_runner.DOC_IN or not isinstance(row["raw_ocr_json"], dict):
        raise ReviewError(f"document {doc_id} is not waiting at {db_runner.DOC_IN}")
    return case, row


def _process(sb, row, case_number, tmp, human_reviewed):
    """Run the shield on the stored raw OCR. Returns (result, image dir, fingerprint of what a person sees)."""
    img_dir = str(Path(tmp) / "masked")
    os.makedirs(img_dir)
    source = _digest(json.dumps(row["raw_ocr_json"], sort_keys=True))
    raw = db_runner.localise_images(sb, copy.deepcopy(row["raw_ocr_json"]), tmp)
    out = db_runner.run_squad2(raw, case_number, img_dir, human_reviewed=human_reviewed)
    pages = [[p["page"], p["status"], p["masked_text"], p["review_reasons"], p["image_status"],
              _digest((Path(img_dir) / p["masked_image_path"]).read_bytes()) if p["masked_image_path"] else None]
             for p in out["pages"]]
    seen = [case_number, str(row["doc_id"]), source, out["pii_shield_version"], out["ner"], pages]
    return out, img_dir, _digest(json.dumps(seen, sort_keys=True))


def _reasons(out):
    return sorted({r for p in out["pages"] for r in p["review_reasons"]})


def show(sb, token, case_number, doc_id, out_dir):
    """Masked text, reasons and masked images of one held document, for the reviewer to inspect."""
    authenticate(token)
    _, row = _held_row(sb, case_number, doc_id)
    with tempfile.TemporaryDirectory() as tmp:
        out, img_dir, fingerprint = _process(sb, row, case_number, tmp, human_reviewed=False)
        os.makedirs(out_dir, exist_ok=True)
        for name in os.listdir(img_dir):
            shutil.copy(os.path.join(img_dir, name), os.path.join(out_dir, name))
    return out, fingerprint


def approve(sb, token, case_number, doc_id, fingerprint, reason, dry=False):
    """Record a reviewer's approval and release the document through the normal release check."""
    reviewer = authenticate(token)
    if not (reason or "").strip():
        raise ReviewError("a reason is required")
    case, row = _held_row(sb, case_number, doc_id)
    with tempfile.TemporaryDirectory() as tmp:
        out, img_dir, current = _process(sb, row, case_number, tmp, human_reviewed=True)
        if current != fingerprint:
            raise ReviewError("the result differs from what was reviewed; run 'show' again")
        blocked = sorted(pii_shield.NON_RESOLVABLE_REASONS & set(_reasons(out)))
        if blocked:
            raise ReviewError(f"cannot be approved: {', '.join(blocked)}. Fix the cause and process it again")
        if not out["human_review_approved"]:
            raise ReviewError("there is no hold to resolve; run python -m squad2_pii.db_runner")
        if not out["ready_for_extraction"]:
            raise ReviewError("the release check still fails (no text to release)")
        out["review_approval"] = {"reviewer": reviewer, "approved_at_utc": db_runner._now(),
                                  "reason": pii_shield.mask_text(reason.strip())[0],
                                  "resolved_reasons": _reasons(out), "fingerprint": current}
        db_runner.upload_masked_images(sb, out, case_number, img_dir, dry)
        db_runner.save_document(sb, row["doc_id"], out, dry)
    if not dry:
        _advance_case(sb, case["case_id"], case_number)
    return out


def _advance_case(sb, case_uuid, case_number):
    """Move the case on only when every one of its documents has been released."""
    rows = db_runner.fetch_docs(sb, case_uuid)
    if all(r["processing_status"] in (db_runner.DOC_OUT, "COMPLETED") for r in rows):
        outs = [r["redacted_ocr_json"] for r in rows if isinstance(r.get("redacted_ocr_json"), dict)]
        if outs:
            db_runner.save_case(sb, case_uuid, case_number, outs, False)
            print(f"  -> case {case_number} advanced to {db_runner.STAGE_OUT}")


def list_held(sb, token):
    authenticate(token)
    for case in db_runner.fetch_cases(sb):
        for row in db_runner.fetch_docs(sb, case["case_id"]):
            if row["processing_status"] != db_runner.DOC_IN:
                continue
            pages = (row.get("redacted_ocr_json") or {}).get("pages", [])
            reasons = sorted({r for p in pages for r in p.get("review_reasons", [])})
            print(f"{case['case_number']}  {row['doc_id']}  {row['file_name']}  "
                  f"{', '.join(reasons) or 'not processed yet'}")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m squad2_pii.review")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("new-token").add_argument("name")
    sub.add_parser("list")
    for cmd in ("show", "approve"):
        p = sub.add_parser(cmd)
        p.add_argument("case_number")
        p.add_argument("doc_id")
        if cmd == "show":
            p.add_argument("--out", required=True, help="local folder for the masked page images")
        else:
            p.add_argument("--fingerprint", required=True)
            p.add_argument("--reason", required=True)
            p.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)

    if a.cmd == "new-token":
        token = secrets.token_urlsafe(32)
        print(f"Token (give only to {a.name}, shown once): {token}")
        print(f"Add to PII_REVIEWERS: {a.name}:{_digest(token)}")
        return
    sb = db_runner.connect()
    token = os.getenv("PII_REVIEWER_TOKEN") or getpass.getpass("Reviewer token: ")
    try:
        if a.cmd == "list":
            list_held(sb, token)
        elif a.cmd == "show":
            out, fingerprint = show(sb, token, a.case_number, a.doc_id, a.out)
            for p in out["pages"]:
                print(f"--- page {p['page']}: {p['image_status']}; reasons: {p['review_reasons']}")
                print(p["masked_text"])
            print(f"\nMasked images: {a.out}\nFingerprint: {fingerprint}")
        else:
            approve(sb, token, a.case_number, a.doc_id, a.fingerprint, a.reason, a.dry_run)
            print("approved" + (" (dry run, nothing written)" if a.dry_run else ""))
    except ReviewError as exc:
        sys.exit(f"[refused] {exc}")


if __name__ == "__main__":
    main()
