# Validating PII Shield on real documents

The shield cannot be proven to mask "100%" of sensitive data by testing on synthetic documents. This is the
protocol for establishing what it actually achieves on real ones.

## 1. Build a labelled set
- Real documents from the real intake (scans, photos, multi-page PDFs, handwriting, stamps, low light), taken
  with consent / approval and handled inside the secure environment.
- Run the Reader (PaddleOCR) so the text the shield sees is what production will see.
- A person marks every sensitive value (name, address, phone, Aadhaar/ABHA/PAN/MRN, DOB, e-mail, PIN) and
  every value that must stay (age, sex, diagnosis, procedure, dates, doctor names, lab values).
- Two annotators on a sample; resolve disagreements. Keep the set separate from anything used to tune rules.

## 2. Case format (`my_cases.json`)
    [{"kind": "NAME", "text": "<page or line text as the shield receives it>",
      "secrets": ["Sunita", "Sharma"], "keep": ["Mature Cataract", "62 / Female"]}]
One entry per page (or per line). `secrets` / `keep` are exact substrings of the text.

## 3. Run the gate
    python -m squad2_pii.eval.recall_eval my_cases.json --min-recall 0.995
The report shows recall **and its 95% lower confidence bound** per kind. The gate fails (exit code 1) if any
kind's lower bound is under the target, or any secret leaks.

## 4. How many examples are enough
With no misses, n examples only prove recall >= 0.05^(1/n):
| target | examples of that kind needed, zero misses |
|---|---|
| 99%   | 299 |
| 99.5% | 598 |
| 99.9% | 2,995 |
Rare kinds (PAN, ABHA) may never reach this on a small corpus; say so in the report rather than claim it.

## 5. Image check
Run the full pipeline with `--images --verify-images` (or `PII_VERIFY_IMAGES=1` in `db_runner`) on the same set and
count `image_status` values. Review every `NOT_RELEASED_*` page and a random sample of `MASKED` images by eye.

## 6. Release rules
- Ship only if the gate passes on a set that was not used for tuning.
- Re-run on every rule, model or OCR-engine change. Pin the NER model version.
- Pages flagged `needs_human_review`, and every `NOT_RELEASED_*` image, go to a person. Nothing is auto-released.
- Report misses by kind, not as one headline number. A leaked Aadhaar and a leaked first name are not the same.
