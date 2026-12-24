"""Pinned NER model, startup check and authorized resolution of review holds."""
import hashlib
import json
import os
import re
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from PIL import Image

from squad2_pii import db_runner, ner_layer, pii_shield, review
from tests.test_pii_shield import H, LINES, NER_OK, W, _doc

ROOT = Path(__file__).resolve().parent.parent
TOKEN = "test-token"
REVIEWERS = {"PII_REVIEWERS": "asha:" + hashlib.sha256(TOKEN.encode()).hexdigest()}


class Pinning(unittest.TestCase):
    def test_requirements_pin_matches_the_startup_check(self):
        text = (ROOT / "requirements.txt").read_text()
        version = ner_layer.PINNED_MODELS[ner_layer.DEFAULT_MODEL]
        self.assertRegex(text, rf"en_core_web_sm-{re.escape(version)}-py3-none-any\.whl#sha256=[0-9a-f]{{64}}")

    @unittest.skipUnless(NER_OK, "spaCy model not installed")
    def test_wrong_version_fails_closed(self):
        with mock.patch.dict(ner_layer.PINNED_MODELS, {ner_layer._model_name(): "0.0.0"}):
            self.assertFalse(ner_layer.status()["available"])
            with self.assertRaises(pii_shield.NERUnavailableError):
                pii_shield.ensure_ner()
            out = pii_shield.shield_document(_doc(LINES), human_reviewed=True)
        self.assertFalse(out["ready_for_extraction"])

    def test_approval_cannot_clear_missing_ner(self):
        with mock.patch.dict(os.environ, {"PII_NER_DISABLE": "1"}):
            out = pii_shield.shield_document(_doc(LINES), human_reviewed=True)
        self.assertFalse(out["ready_for_extraction"])
        self.assertFalse(out["human_review_approved"])


class FakeDB:
    """Just enough of the database for the review flow."""

    def __init__(self, raw):
        self.case = {"case_id": "c1", "case_number": "PA-1", "pipeline_stage": "PENDING_PII"}
        self.row = {"doc_id": "d1", "file_name": "a.png", "processing_status": "PENDING_PII",
                    "raw_ocr_json": raw, "redacted_ocr_json": None}

    def patches(self):
        def save_document(_sb, _id, out, dry):
            if not dry:
                self.row["redacted_ocr_json"] = out
                self.row["processing_status"] = db_runner.DOC_OUT

        def save_case(*_):
            self.case["pipeline_stage"] = db_runner.STAGE_OUT

        return [mock.patch.object(db_runner, "fetch_cases", lambda *_: [self.case]),
                mock.patch.object(db_runner, "fetch_docs", lambda *_: [self.row]),
                mock.patch.object(db_runner, "save_document", save_document),
                mock.patch.object(db_runner, "save_case", save_case)]


@unittest.skipUnless(NER_OK, "spaCy model not installed")
class ReviewFlow(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = tmp.name
        src = os.path.join(self.tmp, "DOC-101_p1_clean.png")
        Image.new("RGB", (W, H), "white").save(src)
        raw = _doc(LINES)
        raw["pages"][0]["preprocessed_image_path"] = src
        for b in raw["pages"][0]["text_blocks"]:
            b["calibrated_confidence"] = 0.40          # held: LOW_OCR_CONFIDENCE
        self.db = FakeDB(raw)
        env = mock.patch.dict(os.environ, {**REVIEWERS, "PII_VERIFY_IMAGES": "0"})
        for p in [env, *self.db.patches()]:
            p.start()
            self.addCleanup(p.stop)
        self.sb = mock.MagicMock()

    def shown(self):
        return review.show(self.sb, TOKEN, "PA-1", "d1", os.path.join(self.tmp, "view"))[1]

    def assert_still_held(self):
        self.assertEqual(self.db.row["processing_status"], "PENDING_PII")
        self.assertEqual(self.db.case["pipeline_stage"], "PENDING_PII")
        self.sb.storage.from_.return_value.upload.assert_not_called()

    def test_authorized_approval_releases_and_is_recorded(self):
        out = review.approve(self.sb, TOKEN, "PA-1", "d1", self.shown(), "checked against the scan")
        self.assertTrue(out["ready_for_extraction"])
        self.assertEqual(out["review_approval"]["reviewer"], "asha")
        self.assertEqual(out["review_approval"]["resolved_reasons"], ["LOW_OCR_CONFIDENCE"])
        self.assertEqual(self.db.case["pipeline_stage"], db_runner.STAGE_OUT)
        self.assertNotIn(TOKEN, json.dumps(out))

    def test_unknown_token_is_refused(self):
        fingerprint = self.shown()
        for bad in ("", "wrong", "ünïcode"):
            with self.assertRaises(review.ReviewError):
                review.approve(self.sb, bad, "PA-1", "d1", fingerprint, "ok")
        self.assert_still_held()

    def test_changed_result_is_refused(self):
        fingerprint = self.shown()
        self.db.row["raw_ocr_json"]["pages"][0]["text_blocks"][3]["downstream_value"] = "Diagnosis: Other"
        with self.assertRaises(review.ReviewError):
            review.approve(self.sb, TOKEN, "PA-1", "d1", fingerprint, "ok")
        self.assert_still_held()

    def test_missing_ner_cannot_be_approved(self):
        with mock.patch.dict(os.environ, {"PII_NER_DISABLE": "1"}):
            with self.assertRaisesRegex(review.ReviewError, "NER_UNAVAILABLE"):
                review.approve(self.sb, TOKEN, "PA-1", "d1", self.shown(), "ok")
        self.assert_still_held()


if __name__ == "__main__":
    unittest.main()
