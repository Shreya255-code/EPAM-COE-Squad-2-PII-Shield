"""Stand-in OCR (Tesseract) that writes Reader-contract JSON (line blocks, pixel + normalized polygons).
Used only to exercise the PII shield here, because PaddleOCR is not installable in this sandbox."""
import csv, io, json, os, re, subprocess, sys
from pathlib import Path
from PIL import Image

def to_png(src: Path, out_dir: Path):
    if src.suffix.lower() == ".pdf":
        base = out_dir / src.stem
        subprocess.run(["pdftoppm", "-r", "150", "-png", str(src), str(base)], check=True)
        return sorted(out_dir.glob(f"{src.stem}-*.png"))
    return [src]

def ocr_lines(png: Path):
    tsv = subprocess.run(["tesseract", str(png), "-", "--psm", os.environ.get("PSM","6"), "tsv"], capture_output=True, text=True, check=True).stdout
    rows = list(csv.DictReader(io.StringIO(tsv), delimiter="\t", quoting=csv.QUOTE_NONE))
    lines = {}
    for r in rows:
        if r["level"] != "5" or not r["text"].strip() or float(r["conf"]) < 0:
            continue
        key = (r["block_num"], r["par_num"], r["line_num"])
        lines.setdefault(key, []).append(r)
    out = []
    for words in lines.values():
        words.sort(key=lambda r: int(r["left"]))
        x0 = min(int(w["left"]) for w in words); y0 = min(int(w["top"]) for w in words)
        x1 = max(int(w["left"]) + int(w["width"]) for w in words); y1 = max(int(w["top"]) + int(w["height"]) for w in words)
        text = " ".join(w["text"] for w in words)
        conf = sum(float(w["conf"]) for w in words) / len(words) / 100
        out.append((y0, x0, text, conf, [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]))
    return sorted(out)

def build(src: Path, work: Path, out_json: Path):
    pngs = to_png(src, work)
    doc_id = re.sub(r"[^A-Za-z0-9_-]+", "_", src.stem)
    pages = []
    for pno, png in enumerate(pngs, 1):
        W, H = Image.open(png).size
        blocks = []
        for i, (_, _, text, conf, px) in enumerate(ocr_lines(png), 1):
            poly = [[round(x / W, 6), round(y / H, 6)] for x, y in px]
            xs = [p[0] for p in poly]; ys = [p[1] for p in poly]
            blocks.append({"block_id": i, "evidence_id": f"{doc_id}:p{pno}:b{i}", "raw_text": text, "downstream_value": text,
                           "verified_status": "AUTO_ACCEPTED", "raw_confidence": round(conf, 4), "calibrated_confidence": round(conf, 4),
                           "routing_decision": "AUTO", "blocked_downstream": False, "bounding_box": px,
                           "x": min(xs), "y": min(ys), "width": round(max(xs) - min(xs), 6), "height": round(max(ys) - min(ys), 6), "polygon": poly})
        pages.append({"page_number": pno, "image_width_px": W, "image_height_px": H, "page_action": "PARTIAL_OR_FULL_EXTRACTION",
                      "rfi_reasons": [], "preprocessed_image_path": str(png.resolve()), "text_blocks": blocks})
    doc = {"schema_version": "1.0", "coordinate_system": {"type": "normalized", "origin": "top_left", "units": "ratio_0_to_1",
           "reference_image": "preprocessed_page_image", "geometry": "bounding_box_and_polygon"},
           "claim_document_id": doc_id, "document_id": doc_id, "source_file": src.name, "document_status": "AUTO_COMPLETE",
           "total_pages": len(pages), "pages": pages}
    out_json.write_text(json.dumps(doc, indent=1))

if __name__ == "__main__":
    root, out = Path(sys.argv[1]), Path(sys.argv[2])
    for src in sorted(list(root.glob("*/*.png")) + list(root.glob("*/*.pdf"))):
        case = out / src.parent.name[:10]            # Patient_01
        (case / "docs").mkdir(parents=True, exist_ok=True); (case / "preprocessed").mkdir(exist_ok=True)
        build(src, case / "preprocessed", case / "docs" / f"{re.sub(r'[^A-Za-z0-9_-]+', '_', src.stem)}_ocr.json")
        print("ocr", src.name)
