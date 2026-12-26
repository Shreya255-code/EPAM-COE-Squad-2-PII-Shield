"""Tests for PII Shield: geometry preservation, masking rules, hold handling, NER layer.

Run from the repo root:  python -m pytest squad2_pii/tests -q
"""
import copy
import json
import os
import tempfile
import unittest

from PIL import Image

from squad2_pii import ner_layer, pii_shield

W, H = 1000, 1400
NER_OK = ner_layer.status()["available"]


def _block(bid, text, y, *, doc="DOC-101", page=1, blocked=False, conf=0.97):
    px = [[100, y], [800, y], [800, y + 40], [100, y + 40]]
    poly = [[round(a / W, 6), round(b / H, 6)] for a, b in px]
    return {"block_id": bid, "evidence_id": f"{doc}:p{page}:b{bid}", "raw_text": text,
            "downstream_value": None if blocked else text, "blocked_downstream": blocked,
            "calibrated_confidence": conf, "bounding_box": px,
            "x": poly[0][0], "y": poly[0][1], "width": round(700 / W, 6), "height": round(40 / H, 6),
            "polygon": poly}


def _doc(lines, *, status="AUTO_COMPLETE", page_action="PARTIAL_OR_FULL_EXTRACTION", blocked=(), doc="DOC-101"):
    blocks = [_block(i + 1, t, 60 + i * 60, doc=doc, blocked=(i + 1) in blocked) for i, t in enumerate(lines)]
    return {"schema_version": "1.0",
            "coordinate_system": {"type": "normalized", "origin": "top_left", "units": "ratio_0_to_1",
                                  "reference_image": "preprocessed_page_image",
                                  "geometry": "bounding_box_and_polygon"},
            "claim_document_id": doc, "document_id": doc, "document_status": status,
            "pages": [{"page_number": 1, "image_width_px": W, "image_height_px": H,
                       "page_action": page_action, "rfi_reasons": [], "text_blocks": blocks}]}


LINES = ["ASG EYE HOSPITALS",                              # 1 letterhead
         "Patient: Sunita Sharma  Age/Sex: 62/Female",    # 2 label name
         "MRN: 458921",                                    # 3
         "Diagnosis: Mature Cataract",                     # 4 kept
         "Mobile: 9876543210",                             # 5
         "Admission Date: 08/12/2026"]                     # 6 kept


class GeometryPreserved(unittest.TestCase):
    def setUp(self):
        self.out = pii_shield.shield_document(_doc(LINES))
        self.page = self.out["pages"][0]

    def test_contract_header(self):
        self.assertEqual(self.out["schema_version"], "1.0")
        self.assertEqual(self.out["coordinate_system"]["reference_image"], "masked_page_image")
        self.assertEqual(self.out["coordinate_system"]["origin"], "top_left")

    def test_every_block_keeps_exact_reader_coordinates(self):
        src = _doc(LINES)["pages"][0]["text_blocks"]
        self.assertEqual(len(self.page["text_blocks"]), len(src))
        for got, want in zip(self.page["text_blocks"], src):
            self.assertEqual(got["evidence_id"], want["evidence_id"])
            for f in pii_shield.GEOMETRY_FIELDS:
                self.assertEqual(got[f], want[f], f)

    def test_page_size_preserved(self):
        self.assertEqual((self.page["image_width_px"], self.page["image_height_px"]), (W, H))

    def test_redacted_flags_follow_masking(self):
        flags = {b["block_id"]: b["redacted"] for b in self.page["text_blocks"]}
        self.assertEqual(flags, {1: False, 2: True, 3: True, 4: False, 5: True, 6: False})

    def test_block_text_never_contains_pii(self):
        joined = " ".join(b["text"] for b in self.page["text_blocks"])
        for secret in ("Sunita", "Sharma", "458921", "9876543210"):
            self.assertNotIn(secret, joined)
        self.assertIn("Mature Cataract", joined)

    def test_masked_text_span_offsets_are_exact(self):
        for b in self.page["text_blocks"]:
            s, e = b["masked_text_span"]
            self.assertEqual(self.page["masked_text"][s:e], b["text"])

    def test_log_links_back_to_evidence_ids(self):
        ids = {i for e in self.page["redaction_log"] for i in e["evidence_ids"]}
        self.assertEqual(ids, {"DOC-101:p1:b2", "DOC-101:p1:b3", "DOC-101:p1:b5"})

    def test_input_not_mutated_and_log_has_no_values(self):
        doc = _doc(LINES)
        before = copy.deepcopy(doc)
        out = pii_shield.shield_document(doc)
        self.assertEqual(doc, before)
        self.assertNotIn("Sunita", json.dumps(out["pages"][0]["redaction_log"]))


class HeldAndBlocked(unittest.TestCase):
    def test_partial_rescan_does_not_hold_good_pages(self):
        """Regression: document_status PARTIAL_RFI_RESCAN used to hold every page."""
        out = pii_shield.shield_document(_doc(LINES, status="PARTIAL_RFI_RESCAN"))
        self.assertEqual(out["pages"][0]["status"], "OK")
        self.assertTrue(out["ready_for_extraction"])

    def test_page_level_hold_withholds_everything(self):
        out = pii_shield.shield_document(_doc(LINES, page_action="TRIGGER_PAGE_RFI_RESCAN"))
        p = out["pages"][0]
        self.assertEqual((p["status"], p["masked_text"], p["text_blocks"]), ("HELD_BY_READER", "", []))
        self.assertFalse(out["ready_for_extraction"])

    def test_reader_blocked_block_has_geometry_but_no_text(self):
        out = pii_shield.shield_document(_doc(LINES, blocked={2}))
        b = out["pages"][0]["text_blocks"][1]
        self.assertFalse(b["released"])
        self.assertIsNone(b["text"])
        self.assertTrue(b["redacted"])
        self.assertTrue(b["bounding_box"])


class _ImageRunner:
    """Shared helper: write a blank page image, point the Reader JSON at it and run the shield."""

    def _run(self, doc, image_size=(W, H)):
        tmp = tempfile.mkdtemp()
        src = os.path.join(tmp, "DOC-101_p1_clean.png")
        Image.new("RGB", image_size, (255, 255, 255)).save(src)
        doc["pages"][0]["preprocessed_image_path"] = src
        out_dir = os.path.join(tmp, "masked")
        os.makedirs(out_dir)
        out = pii_shield.shield_document(doc, image_out_dir=out_dir)
        return out["pages"][0], out_dir


class ImageMasking(_ImageRunner, unittest.TestCase):
    def test_masked_image_same_size_and_painted(self):
        page, out_dir = self._run(_doc(LINES))
        self.assertEqual(page["image_status"], "MASKED")
        img = Image.open(os.path.join(out_dir, page["masked_image_path"]))
        self.assertEqual(img.size, (W, H))
        self.assertEqual(img.getpixel((400, 60 + 60 + 20)), (0, 0, 0))     # block 2 painted
        self.assertEqual(img.getpixel((400, 60 + 3 * 60 + 20)), (255, 255, 255))  # block 4 untouched

    def test_blocked_block_is_painted_too(self):
        """Regression: Reader-blocked blocks were visible in the masked image."""
        page, out_dir = self._run(_doc(LINES, blocked={4}))
        img = Image.open(os.path.join(out_dir, page["masked_image_path"]))
        self.assertEqual(img.getpixel((400, 60 + 3 * 60 + 20)), (0, 0, 0))

    def test_size_mismatch_is_not_released(self):
        page, out_dir = self._run(_doc(LINES), image_size=(W // 2, H // 2))
        self.assertEqual(page["image_status"], "NOT_RELEASED_SIZE_MISMATCH")
        self.assertIsNone(page["masked_image_path"])
        self.assertEqual(os.listdir(out_dir), [])

    def test_missing_geometry_on_pii_block_is_not_released(self):
        doc = _doc(LINES)
        blk = doc["pages"][0]["text_blocks"][1]
        for f in pii_shield.GEOMETRY_FIELDS:
            blk[f] = None
        page, out_dir = self._run(doc)
        self.assertEqual(page["image_status"], "NOT_RELEASED_MISSING_GEOMETRY")
        self.assertEqual(os.listdir(out_dir), [])


class MalformedGeometry(_ImageRunner, unittest.TestCase):
    """Bad OCR geometry must never crash and never release a half-masked image."""

    def _page_with(self, **changes):
        doc = _doc(LINES)
        doc["pages"][0]["text_blocks"][1].update(changes)
        return self._run(doc)

    def test_garbage_pixel_boxes_never_crash_or_release(self):
        bad_everything = dict(polygon=None, x=None, y=None, width=None, height=None)
        for bb in (None, [], [["a", "b"], ["c", "d"]], [[float("nan"), 1], [2, 2]], "oops", [[1, 2]]):
            page, out_dir = self._page_with(bounding_box=bb, **bad_everything)
            self.assertTrue(page["image_status"].startswith("NOT_RELEASED"), (bb, page["image_status"]))
            self.assertEqual(os.listdir(out_dir), [], bb)

    def test_zero_area_box_is_invalid(self):
        page, out_dir = self._page_with(bounding_box=[[100, 200], [100, 200]], polygon=None, x=None, y=None,
                                        width=None, height=None)
        self.assertEqual(page["image_status"], "NOT_RELEASED_INVALID_GEOMETRY")
        self.assertEqual(os.listdir(out_dir), [])

    def test_malformed_pixel_box_falls_back_to_normalized_box(self):
        page, out_dir = self._page_with(bounding_box=[["a", "b"]])
        self.assertEqual(page["image_status"], "MASKED")
        img = Image.open(os.path.join(out_dir, page["masked_image_path"]))
        self.assertEqual(img.getpixel((400, 60 + 60 + 20)), (0, 0, 0))

    def test_inverted_corners_still_paint_the_right_place(self):
        page, out_dir = self._page_with(bounding_box=[[800, 160], [100, 160], [100, 120], [800, 120]])
        self.assertEqual(page["image_status"], "MASKED")
        img = Image.open(os.path.join(out_dir, page["masked_image_path"]))
        self.assertEqual(img.getpixel((400, 140)), (0, 0, 0))


class CoordinateFrames(_ImageRunner, unittest.TestCase):
    def test_pixel_box_outside_the_image_is_a_mismatch(self):
        doc = _doc(LINES)
        doc["pages"][0]["text_blocks"][1].update(bounding_box=[[5000, 5000], [6000, 5050]], polygon=None,
                                                 x=None, y=None, width=None, height=None)
        page, out_dir = self._run(doc)
        self.assertEqual(page["image_status"], "NOT_RELEASED_COORDINATE_MISMATCH")
        self.assertEqual(os.listdir(out_dir), [])

    def test_pixel_and_normalized_boxes_that_disagree_are_a_mismatch(self):
        doc = _doc(LINES)
        doc["pages"][0]["text_blocks"][1]["bounding_box"] = [[100, 900], [800, 900], [800, 940], [100, 940]]
        page, out_dir = self._run(doc)
        self.assertEqual(page["image_status"], "NOT_RELEASED_COORDINATE_MISMATCH")
        self.assertEqual(os.listdir(out_dir), [])

    def test_pixels_mislabelled_as_normalized_are_a_mismatch(self):
        doc = _doc(LINES)
        doc["pages"][0]["text_blocks"][1].update(x=100, y=120, width=700, height=40, polygon=None)
        page, _ = self._run(doc)
        self.assertEqual(page["image_status"], "NOT_RELEASED_COORDINATE_MISMATCH")

    def test_unreported_page_size_is_checked_by_cross_check(self):
        doc = _doc(LINES)
        doc["pages"][0].pop("image_width_px")
        page, _ = self._run(doc)
        self.assertEqual((page["image_status"], page["coordinate_check"]), ("MASKED", "VERIFIED"))

    def test_unreported_size_and_single_frame_is_flagged_bounds_only(self):
        doc = _doc(LINES)
        doc["pages"][0].pop("image_width_px")
        for b in doc["pages"][0]["text_blocks"]:
            b.update(polygon=None, x=None, y=None, width=None, height=None)
        page, _ = self._run(doc)
        self.assertEqual((page["image_status"], page["coordinate_check"]), ("MASKED", "BOUNDS_ONLY"))


class OverlappingDetections(unittest.TestCase):
    def test_every_contributing_rule_is_kept_in_the_log(self):
        _, log = pii_shield.mask_text("Mobile: 9876543210")
        self.assertEqual(len(log), 1)
        self.assertEqual(log[0]["type"], "PHONE")
        self.assertIn("indian_mobile", log[0]["all_rules"])
        self.assertIn("label_phone", log[0]["all_rules"])
        self.assertIn("NUMERIC_ID", log[0]["all_types"])

    def test_structured_identifier_names_the_placeholder_over_generic_ones(self):
        m, log = pii_shield.mask_text("Aadhaar: 2345 6789 0123")
        self.assertEqual(m, "Aadhaar: [AADHAAR]")
        self.assertEqual(log[0]["type"], "AADHAAR")

    def test_adjacent_name_and_address_hits_fuse_without_losing_either_type(self):
        hits = pii_shield.merge_hits([pii_shield.Hit(0, 10, "NAME", "ner_person"),
                                      pii_shield.Hit(5, 30, "ADDRESS", "address_street_pattern")])
        self.assertEqual((hits[0].start, hits[0].end), (0, 30))
        self.assertEqual(hits[0].kinds(), {"NAME", "ADDRESS"})

    def test_block_redaction_types_include_every_contributing_type(self):
        page = pii_shield.shield_document(_doc(LINES))["pages"][0]
        phone_block = page["text_blocks"][4]
        self.assertIn("PHONE", phone_block["redaction_types"])
        self.assertIn("NUMERIC_ID", phone_block["redaction_types"])


class MissingNERModel(unittest.TestCase):
    def setUp(self):
        os.environ["PII_NER_DISABLE"] = "1"

    def tearDown(self):
        os.environ.pop("PII_NER_DISABLE", None)

    def test_ensure_ner_fails_closed(self):
        with self.assertRaises(pii_shield.NERUnavailableError):
            pii_shield.ensure_ner()

    def test_ensure_ner_can_be_explicitly_allowed(self):
        self.assertFalse(pii_shield.ensure_ner(allow_missing=True)["available"])

    def test_pages_are_flagged_for_review_when_ner_is_off(self):
        out = pii_shield.shield_document(_doc(LINES))
        self.assertFalse(out["ner"]["available"])
        self.assertFalse(out["pages"][0]["ner_active"])
        self.assertTrue(out["pages"][0]["needs_human_review"])

    def test_cli_refuses_to_run_without_ner(self):
        with self.assertRaises(SystemExit) as ctx:
            pii_shield.main(["in.json", "out.json"])
        self.assertIn("NER layer unavailable", str(ctx.exception))


class HumanReviewGate(_ImageRunner, unittest.TestCase):
    """A document that needs a person must not be reported as ready for extraction."""

    def _low_confidence_doc(self):
        doc = _doc(LINES)
        for b in doc["pages"][0]["text_blocks"]:
            b["calibrated_confidence"] = 0.40
        return doc

    def test_clean_document_is_ready(self):
        out = pii_shield.shield_document(_doc(LINES))
        self.assertFalse(out["needs_human_review"])
        self.assertTrue(out["ready_for_extraction"])

    def test_low_confidence_document_is_not_ready(self):
        out = pii_shield.shield_document(self._low_confidence_doc())
        self.assertTrue(out["needs_human_review"])
        self.assertFalse(out["ready_for_extraction"])
        self.assertEqual(out["pages"][0]["review_reasons"], ["LOW_OCR_CONFIDENCE"])
        self.assertTrue(out["masked_text"].strip())      # text is still produced for the reviewer

    def test_recorded_human_approval_releases_it(self):
        out = pii_shield.shield_document(self._low_confidence_doc(), human_reviewed=True)
        self.assertTrue(out["ready_for_extraction"])
        self.assertTrue(out["human_review_approved"])

    def test_approval_flag_is_false_when_no_review_was_needed(self):
        out = pii_shield.shield_document(_doc(LINES), human_reviewed=True)
        self.assertFalse(out["human_review_approved"])

    def test_withheld_image_blocks_extraction(self):
        page, _ = self._run(_doc(LINES), image_size=(W // 2, H // 2))      # size mismatch -> not released
        self.assertEqual(page["review_reasons"], ["IMAGE_SIZE_MISMATCH"])
        self.assertTrue(page["needs_human_review"])

    def test_missing_ner_blocks_extraction(self):
        os.environ["PII_NER_DISABLE"] = "1"
        try:
            out = pii_shield.shield_document(_doc(LINES))
        finally:
            del os.environ["PII_NER_DISABLE"]
        self.assertFalse(out["ready_for_extraction"])
        self.assertIn("NER_UNAVAILABLE", out["pages"][0]["review_reasons"])


class ResidualVerification(unittest.TestCase):
    def _run(self, ocr_text):
        tmp = tempfile.mkdtemp()
        src = os.path.join(tmp, "DOC-101_p1_clean.png")
        Image.new("RGB", (W, H), (255, 255, 255)).save(src)
        doc = _doc(LINES)
        doc["pages"][0]["preprocessed_image_path"] = src
        out_dir = os.path.join(tmp, "masked")
        os.makedirs(out_dir)
        out = pii_shield.shield_document(doc, image_out_dir=out_dir, verify_ocr=lambda _p: ocr_text)
        return out["pages"][0], out_dir

    def test_clean_reread_releases_image(self):
        page, out_dir = self._run("ASG EYE HOSPITALS\nDiagnosis: Mature Cataract\nAdmission Date: 08/12/2026")
        self.assertEqual(page["image_status"], "MASKED")
        self.assertEqual(len(os.listdir(out_dir)), 1)

    def test_visible_pii_in_reread_withholds_and_deletes_image(self):
        page, out_dir = self._run("Diagnosis: Mature Cataract\nAadhaar 2345 6789 0123\nMobile 9123456780")
        self.assertEqual(page["image_status"], "NOT_RELEASED_RESIDUAL_PII")
        self.assertIsNone(page["masked_image_path"])
        self.assertTrue(page["needs_human_review"])
        self.assertEqual(os.listdir(out_dir), [])

    def test_visible_patient_name_in_reread_withholds_image(self):
        page, _ = self._run("Sunita Sharma follow up")
        self.assertEqual(page["image_status"], "NOT_RELEASED_RESIDUAL_PII")

    def test_verifier_crash_never_releases(self):
        tmp = tempfile.mkdtemp()
        src = os.path.join(tmp, "DOC-101_p1_clean.png")
        Image.new("RGB", (W, H), (255, 255, 255)).save(src)
        doc = _doc(LINES)
        doc["pages"][0]["preprocessed_image_path"] = src
        out_dir = os.path.join(tmp, "masked")
        os.makedirs(out_dir)

        def boom(_p):
            raise RuntimeError("ocr down")
        page = pii_shield.shield_document(doc, image_out_dir=out_dir, verify_ocr=boom)["pages"][0]
        self.assertEqual(page["image_status"], "NOT_RELEASED_VERIFY_ERROR")
        self.assertEqual(os.listdir(out_dir), [])


class Rules(unittest.TestCase):
    def test_aadhaar_phone_email_pan_abha(self):
        t = "Aadhaar 2345 6789 0123\nPh 9876543210\nmail a.b@x.com\nPAN ABCDE1234F\nABHA 12-3456-7890-1234"
        m, _ = pii_shield.mask_text(t)
        for s in ("2345", "9876543210", "a.b@x.com", "ABCDE1234F", "12-3456"):
            self.assertNotIn(s, m)

    def test_clinical_content_kept(self):
        t = "Diagnosis: Disc herniation at L4-L5\nCT value 120 mg/dL\nICD M51.2\nDate: 08/12/2026"
        self.assertEqual(pii_shield.mask_text(t)[0], t)

    def test_name_propagation_masks_later_mentions(self):
        m, _ = pii_shield.mask_text("Patient: Sunita Sharma\nMrs. Sharma was advised rest.\nSunita is stable.")
        self.assertNotIn("Sharma", m)
        self.assertNotIn("Sunita", m)

    def test_propagation_spans_blocks_of_a_document(self):
        doc = _doc(["Patient: Sunita Sharma", "Follow up with Sunita in 2 weeks"])
        out = pii_shield.shield_document(doc)
        self.assertNotIn("Sunita", out["masked_text"])

    def test_doctor_name_kept(self):
        m, _ = pii_shield.mask_text("Patient: Ravi Kumar\nReferred by: Dr. Mehta")
        self.assertIn("Dr. Mehta", m)

    def test_age_and_gender_are_never_masked(self):
        cases = {
            "Age / Sex 62 / Female": "Age / Sex 62 / Female",
            "Age: 48  Sex: Male": "Age: 48  Sex: Male",
            "Gender: Female": "Gender: Female",
            "62 year old female with cataract": "62 year old female with cataract",
            "Patient: Ravi Kumar  Age/Sex: 48/M": "Patient: [NAME]  Age/Sex: 48/M",
            "Name: Ravi Kumar, 48 yrs, Male": "Name: [NAME], 48 yrs, Male",
            "Patient's Name Mrs. Sunita Sharma Age / Sex 62 / Female": "Patient's Name [NAME] Age / Sex 62 / Female",
        }
        for src, want in cases.items():
            self.assertEqual(pii_shield.mask_text(src)[0], want, src)

    def test_age_sex_cell_after_name_label_is_not_taken_as_the_name(self):
        t = "Patient's Name\n62 Years / Female\nMrs. Sunita Sharma"
        m, _ = pii_shield.mask_text(t)
        self.assertIn("62 Years / Female", m)
        self.assertNotIn("Sunita", m)
        for v in ("Female", "34/F", "48 yrs", "Male"):
            self.assertEqual(pii_shield.mask_text(f"Patient's Name\n{v}")[0], f"Patient's Name\n{v}")

    def test_table_style_fields_without_colon(self):
        m, _ = pii_shield.mask_text("Patient's Name Mrs. Sunita Sharma Age / Sex 62 / Female\n"
                                    "Permanent Address 12, Civil Lines, Near Collectorate, Indore - 452001")
        self.assertNotIn("Sunita", m)
        self.assertNotIn("Civil", m)
        self.assertIn("Age / Sex 62 / Female", m)

    def test_label_less_street_address_line(self):
        m, _ = pii_shield.mask_text("ASG HOSPITAL\nPatient: Ravi Kumar\nB-12, Model Town, Station Road, Gwalior - 474001")
        self.assertNotIn("Station Road", m)
        self.assertNotIn("B-12", m)

    def test_locality_after_residence_cue_is_masked(self):
        for t, secret in (("She is residing in Rajendra Nagar with her son.", "Rajendra Nagar"),
                          ("A resident of Old Subhash Colony, brought at night.", "Subhash Colony")):
            self.assertNotIn(secret, pii_shield.mask_text(t)[0], t)
        t = "Patient is living with a Critical Path plan and resides in the ICU ward."
        self.assertNotIn("residence_locality", [e["rule"] for e in pii_shield.mask_text(t)[1]])

    def test_clinical_lines_survive_ocr_noise(self):
        t = "PROCEDURE: RIGHT EYE Phacoemulsification with Foldable Hydrophobic Acrylic IOL (SEO20A)"
        self.assertEqual(pii_shield.mask_text(t)[0], t)

    def test_letterhead_phone_kept_patient_phone_masked(self):
        m, _ = pii_shield.mask_text("CITY CARE HOSPITAL Ph 0731-2523456\nPatient: Ravi Kumar\nMobile: 9876543210")
        self.assertIn("0731-2523456", m)
        self.assertNotIn("9876543210", m)


@unittest.skipUnless(NER_OK, "spaCy model not installed")
class NER(unittest.TestCase):
    def test_unlabelled_person_and_place_in_running_text(self):
        t = "The attendant, Meenakshi Iyer, brought him from Ujjain after the fall."
        m, log = pii_shield.mask_text(t)
        self.assertNotIn("Meenakshi", m)
        self.assertNotIn("Iyer", m)
        self.assertNotIn("Ujjain", m)
        self.assertTrue(any(e["rule"].startswith("ner_") for e in log))

    def test_all_caps_line(self):
        m, _ = pii_shield.mask_text("PATIENT RAMESH VERMA ADMITTED FOR CATARACT SURGERY")
        self.assertNotIn("RAMESH", m)

    def test_eponymous_disease_and_drug_not_masked(self):
        t = "History of Parkinson disease. Tab. Omega-3 daily."
        self.assertEqual(pii_shield.mask_text(t)[0], t)

    def test_ner_can_be_disabled(self):
        os.environ["PII_NER_DISABLE"] = "1"
        try:
            self.assertIn("Meenakshi", pii_shield.mask_text("Seen with Meenakshi Iyer today.")[0])
        finally:
            del os.environ["PII_NER_DISABLE"]


class GeometryAndReleaseGate(unittest.TestCase):
    TEXT = "Diagnosis: Cataract of the right eye, planned surgery"
    BOX = [[10, 10], [500, 10], [500, 40], [10, 40]]

    def shield(self, block, page_size=True):
        from PIL import Image
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        img = os.path.join(tmp.name, "a.png")
        Image.new("RGB", (800, 600), "white").save(img)
        page = {"page_number": 1, "preprocessed_image_path": img, "text_blocks": [
            {"block_id": 1, "evidence_id": "D:p1:b1", "downstream_value": self.TEXT,
             "calibrated_confidence": 0.99, **block}]}
        if page_size:
            page.update(image_width_px=800, image_height_px=600)
        return pii_shield.shield_document({"document_id": "D", "pages": [page]},
                                          image_out_dir=os.path.join(tmp.name, "out"))

    def test_block_without_geometry_needs_review(self):
        out = self.shield({})
        page = out["pages"][0]
        self.assertIn("BLOCKS_WITHOUT_GEOMETRY", page["review_reasons"])
        self.assertEqual(page["coordinate_check"], "INCOMPLETE")
        self.assertFalse(out["ready_for_extraction"])

    def test_page_size_is_read_from_the_image(self):
        page = self.shield({"bounding_box": self.BOX}, page_size=False)["pages"][0]
        self.assertEqual((page["image_width_px"], page["image_height_px"]), (800, 600))
        self.assertEqual(page["coordinate_check"], "BOUNDS_ONLY")

    def test_page_needing_review_is_not_uploaded(self):
        from unittest import mock
        from squad2_pii import db_runner
        sb = mock.MagicMock()
        out = {"human_review_approved": False,
               "pages": [{"needs_human_review": True, "masked_image_path": "D_p1_masked.png"}]}
        db_runner.upload_masked_images(sb, out, "CASE-1", "unused", dry=False)
        sb.storage.from_.assert_not_called()
        self.assertIsNone(out["pages"][0]["masked_image_path"])
        self.assertEqual(out["pages"][0]["image_status"], "NOT_RELEASED_PENDING_REVIEW")



if __name__ == "__main__":
    unittest.main()


class DbRunnerSetup(unittest.TestCase):
    def test_imports_without_supabase_installed_or_called(self):
        from squad2_pii import db_runner          # supabase / dotenv are imported lazily
        self.assertTrue(callable(db_runner.run))

    def test_env_search_covers_cwd_and_repo_root(self):
        from squad2_pii import db_runner
        paths = [str(p) for p in db_runner._env_file_candidates()]
        self.assertEqual(paths[0], os.path.join(os.getcwd(), ".env"))
        repo_root = os.path.dirname(os.path.dirname(os.path.abspath(db_runner.__file__)))
        self.assertIn(os.path.join(repo_root, ".env"), paths)

    def test_env_file_in_working_directory_is_loaded(self):
        from squad2_pii import db_runner
        tmp, old = tempfile.mkdtemp(), os.getcwd()
        with open(os.path.join(tmp, ".env"), "w") as fh:
            fh.write("PII_TEST_ENV_VALUE=loaded\n")
        os.chdir(tmp)
        try:
            found = db_runner._load_env()
            self.assertEqual(os.environ.get("PII_TEST_ENV_VALUE"), "loaded")
            self.assertEqual(os.path.realpath(found), os.path.realpath(os.path.join(tmp, ".env")))
        finally:
            os.chdir(old)
            os.environ.pop("PII_TEST_ENV_VALUE", None)

    def test_requirements_list_python_dotenv(self):
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        with open(os.path.join(root, "requirements.txt")) as fh:
            self.assertIn("python-dotenv", fh.read())


class V21Regressions(unittest.TestCase):
    """Fixes for over-redaction, letterhead leaks, ambiguous ids and date / pin / e-mail formats."""

    def m(self, text):
        return pii_shield.mask_text(text)[0]

    def test_propagation_spares_doctor_and_common_words(self):
        out = self.m("Patient Name: Sunita Kumar\nDr. Anil Kumar reviewed\nSunita is stable")
        self.assertIn("Dr. Anil Kumar reviewed", out)
        self.assertTrue(out.endswith("[NAME] is stable"))

    def test_propagation_is_case_sensitive_for_words(self):
        out = self.m("Patient Name: Rose Devi\nrose water advised; ROSE DEVI discharged")
        self.assertTrue(out.split("\n")[1].startswith("rose water advised;"))
        self.assertIn("[NAME] discharged", out)

    def test_doctor_prefixed_patient_name_is_masked_under_patient_label(self):
        self.assertEqual(self.m("Patient Name: Dr. Sunita Sharma"), "Patient Name: [NAME]")
        self.assertEqual(self.m("Patient Name\nDr. Sunita Sharma"), "Patient Name\n[NAME]")
        self.assertIn("Dr. Anil Rao", self.m("Name: Dr. Anil Rao"))

    def test_letterhead_exemption_does_not_cover_personal_contacts(self):
        out = self.m("City Hospital\nMobile: 9876543210\nravi@gmail.com\nName: Ravi Verma\nAadhaar: 2345 6789 0123")
        self.assertNotIn("9876543210", out)
        self.assertNotIn("ravi@gmail.com", out)

    def test_admin_numbers_are_kept(self):
        out = self.m("Patient: Ravi Verma\nReg. No: 1234567890\nSample ID 9876543211234\nClaim No 2345678901")
        for v in ("1234567890", "9876543211234", "2345678901"):
            self.assertIn(v, out)

    def test_duplicate_and_missing_block_ids_use_position_and_flag_review(self):
        blocks = [{"block_id": "b1", "evidence_id": "e1", "downstream_value": "Patient Name: Ravi Verma",
                   "x": 0, "y": 0, "width": .1, "height": .1},
                  {"block_id": "b1", "evidence_id": "e1", "downstream_value": "Diagnosis: Cataract",
                   "x": 0, "y": .2, "width": .1, "height": .1},
                  {"block_id": None, "evidence_id": None, "downstream_value": "Mobile 9876543210",
                   "x": 0, "y": .4, "width": .1, "height": .1}]
        out = pii_shield.shield_document({"document_id": "d", "pages": [{"page_number": 1, "text_blocks": blocks}]})
        pg = out["pages"][0]
        self.assertEqual([b["text"] for b in pg["text_blocks"]],
                         ["Patient Name: [NAME]", "Diagnosis: Cataract", "Mobile [PHONE]"])
        self.assertIn("AMBIGUOUS_BLOCK_IDS", pg["review_reasons"])
        self.assertFalse(out["ready_for_extraction"])

    def test_date_of_birth_formats(self):
        for t in ("DOB: 14 Mar 1962", "DOB: 14th March 1962", "DOB: 14/03/1962", "He was born on 14/03/1962."):
            out = self.m(t)
            self.assertIn("[DOB]", out, t)
            self.assertNotRegex(out, r"1962|Mar\b|March", t)

    def test_spaced_pin_and_obfuscated_email(self):
        self.assertNotIn("462 011", self.m("Address: X Road, Bhopal PIN 462 011"))
        out = self.m("ravi (at) gmail.com and ravi.kumar @ gmail.com")
        self.assertNotIn("gmail", out)

    def test_age_and_sex_survive_new_rules(self):
        self.assertIn("Age: 62 Years Sex: Female", self.m("Aadhar No: 2345 6789 0123\nAge: 62 Years Sex: Female"))

    def test_label_words_are_not_names(self):
        if NER_OK:
            self.assertEqual(self.m("Aadhar No: 2345 6789 0123"), "Aadhar No: [AADHAAR]")

    def test_residual_check_consults_every_engine(self):
        calls = []
        def eng(tag, text):
            def f(path):
                calls.append(tag)
                return text
            return f
        n = pii_shield.residual_pii("x.png", [], [eng("a", "clean words"), eng("b", "Mobile: 9876543210")])
        self.assertEqual(calls, ["a", "b"])
        self.assertGreaterEqual(n, 1)


class V22ReviewFlags(unittest.TestCase):
    def reasons(self, lines):
        out = pii_shield.shield_document(_doc(lines))
        return out["pages"][0]["review_reasons"], out

    LONG = ["Discharge Summary of the hospital stay", "Diagnosis: Cataract left eye", "Procedure: Phacoemulsification"]

    def test_two_different_patients_go_to_review(self):
        r, out = self.reasons(["Patient Name: Sunita Sharma"] + self.LONG + ["Patient Name: Rajesh Patel"])
        self.assertIn("MULTIPLE_PATIENTS_SUSPECTED", r)
        self.assertFalse(out["ready_for_extraction"])

    def test_same_patient_twice_is_fine(self):
        r, _ = self.reasons(["Patient Name: Sunita Sharma"] + self.LONG + ["Patient Name: SUNITA SHARMA"])
        self.assertNotIn("MULTIPLE_PATIENTS_SUSPECTED", r)

    def test_label_separated_from_value_goes_to_review(self):
        r, _ = self.reasons(["Patient Name:", "Aadhaar:"] + self.LONG)
        self.assertIn("LABEL_WITHOUT_VALUE", r)

    def test_normal_next_line_value_is_not_flagged(self):
        r, _ = self.reasons(["Patient Name", "Sunita Sharma"] + self.LONG)
        self.assertNotIn("LABEL_WITHOUT_VALUE", r)

    def test_nearly_empty_page_goes_to_review(self):
        r, _ = self.reasons(["Hi"])
        self.assertIn("SPARSE_OCR_TEXT", r)

    def test_default_model_prefers_trf_only_when_installed(self):
        old = os.environ.pop("PII_NER_MODEL", None)
        try:
            self.assertIn(ner_layer._model_name(), ("en_core_web_trf", ner_layer.DEFAULT_MODEL))
            os.environ["PII_NER_MODEL"] = "x_model"
            self.assertEqual(ner_layer._model_name(), "x_model")
        finally:
            os.environ.pop("PII_NER_MODEL", None)
            if old:
                os.environ["PII_NER_MODEL"] = old
