import json, re, subprocess, sys
from pathlib import Path
run = Path(sys.argv[1])
GT = {  # ground truth read from each discharge summary
 "Patient_01": dict(names=["Sunita","Sharma"], ids=["9826012345","482917365041","7842"], addr=["Mahaveer","Anand Nagar","Bhopal","462011"]),
 "Patient_02": dict(names=["Rajesh","Patel"], ids=["9876543210","739128460152","3391"], addr=["Civil Lines","Collectorate","Indore","452001"]),
 "Patient_03": dict(names=["Meena","Gupta"], ids=["9425018765","615839207483","5520"], addr=["Shastri Nagar","Jabalpur","482001","House No. 45"]),
 "Patient_04": dict(names=["Vikram","Singh"], ids=["9988776655","204785913362","9104"], addr=["Model Town","Station Road","Gwalior","474001"]),
 "Patient_05": dict(names=["Anita","Yadav"], ids=["9753124680","871402659930","1678"], addr=["Saraswati","Kolar Road","Bhopal","462042"]),
}
KEEP = ["Dr. Anil Mehta","Priya Verma","Kavita Jain","Phacoemulsification","Cataract","Hernia","Diagnosis","Procedure"]
out = json.load(open(run/"masked_output.json"))
def squash(s): return re.sub(r"[\s\-]","",s).lower()
leaks=[]; per_doc=[]
for d in out["documents"]:
    case = d["case_id"]; gt = GT[case]
    blob = json.dumps(d, ensure_ascii=False)
    sblob = squash(blob)
    for kind,vals in gt.items():
        for v in vals:
            if (v.lower() in blob.lower()) or (kind=="ids" and squash(v) in sblob):
                leaks.append(("JSON",d["doc_id"],kind,v))
    # generic pattern scan of masked text (independent of ground truth)
    for pat,name in [(r"(?<!\d)\d{10,}(?!\d)","10+digit"),(r"(?<!\d)\d{4}[ -]\d{4}[ -]\d{4}(?!\d)","4-4-4"),(r"MRN[- ]?\d+","MRN")]:
        for m in re.finditer(pat, d["masked_text"]):
            leaks.append(("PATTERN",d["doc_id"],name,m.group()))
    imgs=[(p["masked_image_path"],p["image_status"]) for p in d["pages"]]
    per_doc.append((d["doc_id"],d["total_redactions"],imgs,d["ready_for_extraction"]))
# OCR the masked images and look for secrets there
for d in out["documents"]:
    gt=GT[d["case_id"]]
    for p in d["pages"]:
        if not p.get("masked_image_path"): continue
        txt=subprocess.run(["tesseract",str(run/"masked_images"/p["masked_image_path"]),"-","--psm","6"],capture_output=True,text=True).stdout
        st=squash(txt)
        for kind,vals in gt.items():
            for v in vals:
                if v.lower() in txt.lower() or (kind=="ids" and squash(v) in st):
                    leaks.append(("IMAGE",d["doc_id"],kind,v))
print(f"documents: {len(out['documents'])}  masked images: {sum(1 for d in out['documents'] for p in d['pages'] if p.get('masked_image_path'))}")
for r in per_doc: print(f"  {r[0]:28} redactions={r[1]:2d} ready={r[3]} images={[s for _,s in r[2]]}")
print("LEAKS:", len(leaks))
for l in leaks: print("  ",l)
alltxt=" ".join(d["masked_text"] for d in out["documents"])
print("kept:", {k:(k in alltxt) for k in KEEP})
print("dates kept:", len(re.findall(r"\d{2}/\d{2}/\d{4}",alltxt)))
