# I-16 evidence (26 Dec 2026)

All data here is **synthetic**. Nothing below is evidence about real scans or PaddleOCR.

## Tests
89 of 89 pass with `en_core_web_sm` 3.8.0 and with `en_core_web_trf` 3.8.0.

## Labelled text: `python -m eval.synthetic_eval`
| Kind | Values | Leaked (sm) | Leaked (trf) |
|---|---|---|---|
| Aadhaar, ABHA, DOB, e-mail, MRN, PAN, phone, PIN | 700 each | 0 | 0 |
| Name after a label | 1400 | 0 | 0 |
| Name in a sentence | 1400 | 251 | 2 |
| Name in capitals | 1400 | 276 | 0 |
| Address (street and city counted separately) | 1400 | 28 | 18 |

With `trf`, the 95% lower bound is at least 99.5% for every kind except address (98.1%).
The residence-locality rule was added after seeing this set's address misses, so the address figure is not
an independent measurement. Templates are few, so real text will vary more than this.

## Page images: `python -m eval.image_eval`
30 drawn pages, each clean, noisy, JPEG, rotated and low resolution. Read by Tesseract, then checked
against where each value was drawn. Pages held or withheld are not counted.

| Model | Values left visible on released images |
|---|---|
| sm | names in a sentence: 10 of about 30 in every variant; 2 dates of birth (low resolution) |
| trf | 2 dates of birth (low resolution); nothing else |

The two dates: OCR read `DOB:` as `Dos:`, so the label rule did not fire and the page was not held.
It is not masked automatically because `DOS` also means date of surgery, which must be kept.

## Not done
- **100% masking is not met** and no test can prove it. Proposed target: at least 99.5% lower bound per
  identifier type on a labelled set of real documents (see `VALIDATION.md`).
- **Real scans with PaddleOCR have not been checked.** This needs consented documents inside the secure
  environment.
