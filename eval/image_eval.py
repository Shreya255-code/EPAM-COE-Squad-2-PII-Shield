"""End-to-end masked-image check on RENDERED SYNTHETIC pages (needs the tesseract binary).

    python -m eval.image_eval [--pages 30] [--keep <dir>]

Each page is drawn, degraded, read by Tesseract, masked, and then checked against where each private value
was actually drawn: the fraction of its ink pixels that ended up black. That check does not depend on OCR.
It is not a substitute for real scans read by the production OCR engine.
"""
import io
import random
import sys
import tempfile
from pathlib import Path

from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont

from eval.synthetic_eval import CITY, FIRST, LAST, STREET
from squad2_pii import ner_layer, pii_shield
from tools import ocr_to_reader_json

SIZE = (1240, 1754)
COVERED = 0.99          # share of a value's ink that must be painted
FONT_DIR = "/usr/share/fonts/truetype/dejavu/"


def draw_page(r):
    """Returns (page image, {kind: [ink mask, ...]})."""
    page = Image.new("L", SIZE, 255)
    d = ImageDraw.Draw(page)
    font = ImageFont.truetype(FONT_DIR + r.choice(["DejaVuSans.ttf", "DejaVuSerif.ttf"]), r.choice([24, 28]))
    masks = {}

    def num(n, first="123456789"):
        return r.choice(first) + "".join(r.choice("0123456789") for _ in range(n - 1))

    def line(y, before, value="", kind=None, after="", x=90):
        d.text((x, y), before, font=font, fill=0)
        x += d.textlength(before, font=font)
        if kind:
            mask = Image.new("L", SIZE, 0)
            ImageDraw.Draw(mask).text((x, y), value, font=font, fill=255)
            masks.setdefault(kind, []).append(mask)
        d.text((x, y), value, font=font, fill=0)
        d.text((x + d.textlength(value, font=font), y), after, font=font, fill=0)

    person = lambda: f"{r.choice(FIRST)} {r.choice(LAST)}"
    phone = num(10, "6789")
    line(60, "CITY CARE HOSPITAL")
    line(110, "DISCHARGE SUMMARY")
    line(220, "Patient Name: ", person(), "NAME", "   Age/Sex: 54/M")
    line(280, "Mobile: ", phone[:5] + " " + phone[5:], "PHONE")
    line(340, "Aadhaar No: ", f"{num(4, '23456789')} {num(4)} {num(4)}", "AADHAAR")
    line(400, "Address: ", f"{r.randint(1, 300)}, {r.choice(STREET)}, {r.choice(CITY)}", "ADDRESS")
    line(460, "MRN: ", num(6), "MRN")
    line(520, "DOB: ", f"{r.randint(10, 28)}/0{r.randint(1, 9)}/19{r.randint(40, 99)}", "DOB")
    line(580, "Email: ", f"{r.choice(FIRST).lower()}.{r.choice(LAST).lower()}@gmail.com", "EMAIL")
    line(700, "Diagnosis: Mature Senile Cataract, right eye")
    line(760, "Admission Date: 08/12/2026   Discharge Date: 10/12/2026")
    line(860, "Consent was signed by ", person(), "NAME_running_text", " today.")
    line(920, "Consultant: Dr. Anil Mehta")
    return page, masks


def _noise(img, r):
    noise = Image.effect_noise(img.size, 18)
    return ImageChops.add(img, noise, 1.0, -128).filter(ImageFilter.GaussianBlur(0.6))


def _jpeg(img, r):
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=35)
    return Image.open(io.BytesIO(buf.getvalue())).convert("L")


# name -> (image transform, matching transform for the ground-truth masks)
VARIANTS = {
    "clean": (lambda i, r: i, lambda m: m),
    "noise_blur": (_noise, lambda m: m),
    "jpeg35": (_jpeg, lambda m: m),
    "rotated2deg": (lambda i, r: i.rotate(2, fillcolor=255, resample=Image.BICUBIC),
                    lambda m: m.rotate(2, resample=Image.BICUBIC)),
    "low_res": (lambda i, r: i.resize((744, 1052), Image.LANCZOS), lambda m: m.resize((744, 1052), Image.LANCZOS)),
}


def coverage(mask, masked_page):
    ink = mask.point(lambda v: 255 if v > 128 else 0)
    total = ink.histogram()[255]
    painted = masked_page.convert("L").point(lambda v: 255 if v < 10 else 0)
    return ImageChops.multiply(ink, painted).histogram()[255] / total if total else 1.0


def run(pages, work, seed=16):
    results = {v: {"released": 0, "withheld": 0, "values": {}} for v in VARIANTS}
    for i in range(pages):
        r = random.Random(seed + i)
        page, masks = draw_page(r)
        for variant, (change, change_mask) in VARIANTS.items():
            stem = f"E{i:03}_{variant}"
            src = work / f"{stem}.png"
            change(page, r).save(src)
            reader = work / f"{stem}_ocr.json"
            ocr_to_reader_json.build(src, work, reader)
            out = pii_shield.shield_document(pii_shield.load_inputs(str(reader))[0],
                                             image_out_dir=str(work / "masked"),
                                             verify_ocr=pii_shield.tesseract_ocr_text)
            p, res = out["pages"][0], results[variant]
            # Only images the display rule allows are judged; a held or withheld image is never shown.
            if p["image_status"] != "MASKED" or p["needs_human_review"]:
                res["withheld"] += 1
                continue
            res["released"] += 1
            done = Image.open(work / "masked" / p["masked_image_path"])
            for kind, kind_masks in masks.items():
                for m in kind_masks:
                    tally = res["values"].setdefault(kind, [0, 0])
                    tally[0] += 1
                    if coverage(change_mask(m), done) < COVERED:
                        tally[1] += 1
                        print(f"  EXPOSED {kind} on {stem}")
    return results


def main(argv):
    pages = int(argv[argv.index("--pages") + 1]) if "--pages" in argv else 30
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(argv[argv.index("--keep") + 1] if "--keep" in argv else tmp)
        (work / "masked").mkdir(parents=True, exist_ok=True)
        results = run(pages, work)
    print(f"NER: {ner_layer.status()}")
    exposed = 0
    for variant, res in results.items():
        total = sum(n for n, _ in res["values"].values())
        bad = {k: m for k, (_, m) in res["values"].items() if m}
        exposed += sum(bad.values())
        print(f"{variant:12} released {res['released']:3}  held/withheld {res['withheld']:3}  "
              f"values checked {total:4}  exposed {sum(bad.values()):3} {bad or ''}")
    return 1 if exposed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
