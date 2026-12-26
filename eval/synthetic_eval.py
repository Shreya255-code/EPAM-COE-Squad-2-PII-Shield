"""Large labelled SYNTHETIC masking set. Seeded, so every run produces the same cases.

    python -m eval.synthetic_eval [--per-kind 700] [--write cases.json]

It measures the rules on generated text only. It is not evidence about real scans (see VALIDATION.md).
"""
import json
import random
import sys

from eval import recall_eval

FIRST = ("Aarav Aditi Akash Amit Ananya Anjali Arjun Asha Bhavna Chetan Deepak Divya Farhan Gaurav Geeta Harish "
         "Imran Ishita Jaspreet Kiran Lakshmi Manoj Meera Mohan Naveen Neha Nikhil Pooja Prakash Priya Rahul "
         "Rekha Ritu Rohit Salma Sandeep Sarita Shabnam Shivani Sunil Suresh Swati Tanvi Usha Varun Vidya Vinod "
         "Yusuf Zoya Murugan Debashish Gurpreet Lalitha Thomas Fatima Joseph").split()
LAST = ("Agarwal Ahmed Banerjee Bhat Chauhan Chopra Das Deshpande Dubey Fernandes Ghosh Gill Iyer Jadhav Joshi "
        "Kapoor Khan Kulkarni Kumar Malhotra Menon Mishra Mukherjee Naidu Nair Pandey Pillai Qureshi Rao Rathore "
        "Reddy Saxena Sen Shaikh Sharma Shetty Singh Sinha Srivastava Thakur Tiwari Tripathi Varghese Verma").split()
STREET = ["Shyam Nagar", "Model Town", "Gandhi Road", "Nehru Colony", "Tilak Marg", "Lake View Enclave",
          "Station Road", "Laxmi Vihar", "Sadar Bazaar", "Ashok Path", "Green Park Society", "Kamla Ganj"]
CITY = ["Bhopal", "Indore", "Gwalior", "Jabalpur", "Ujjain", "Nagpur", "Pune", "Jaipur", "Lucknow", "Patna",
        "Kochi", "Mysuru", "Sehore", "Vidisha", "Itarsi", "Hoshangabad", "Khandwa", "Shivpuri"]


def _digits(r, n, first="123456789"):
    return r.choice(first) + "".join(r.choice("0123456789") for _ in range(n - 1))


def generate(per_kind=700, seed=16):
    r = random.Random(seed)

    def name():
        return f"{r.choice(FIRST)} {r.choice(LAST)}"

    def upper(n):
        return "".join(r.choice("ABCDEFGHIJKLMNOPQRSTUVWXYZ") for _ in range(n))

    def phone():
        d, s = _digits(r, 10, "6789"), r.choice(["", " ", "-"])
        return r.choice(["", "+91 ", "0"]) + d[:5] + s + d[5:]

    def aadhaar():
        d, s = _digits(r, 12, "23456789"), r.choice(["", " ", "-"])
        return s.join([d[:4], d[4:8], d[8:]])

    def dob():
        d, m, y = r.randint(1, 28), r.randint(1, 12), r.randint(1935, 2020)
        mon = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()[m - 1]
        return r.choice([f"{d:02}/{m:02}/{y}", f"{d:02}-{m:02}-{y}", f"{d} {mon} {y}", f"{y}-{m:02}-{d:02}"])

    def email():
        return f"{r.choice(FIRST).lower()}{r.choice(['.', '_', ''])}{r.choice(LAST).lower()}{r.randint(1, 99)}@" \
               + r.choice(["gmail.com", "yahoo.co.in", "rediffmail.com", "outlook.com"])

    makers = {
        "PHONE": (phone, ["Mobile: {}", "Contact No: {}", "Attendant can be reached on {} after discharge.", "{}"]),
        "AADHAAR": (aadhaar, ["Aadhaar Number: {}", "UID {} verified", "ID proof submitted: {}", "{}"]),
        "MRN": (lambda: _digits(r, r.randint(4, 8)),
                ["MRN: {}", "UHID {}", "Medication / MRN No.\n{}", "Patient ID: {}"]),
        "DOB": (dob, ["DOB: {}", "Date of Birth: {}", "He was born on {}.", "D.O.B. {}"]),
        "EMAIL": (email, ["Email: {}", "Reports to be sent to {}.", "{}"]),
        "PAN": (lambda: f"{upper(5)}{_digits(r, 4)}{upper(1)}", ["PAN: {}", "PAN card {} attached", "{}"]),
        "ABHA_ID": (lambda: f"{_digits(r, 2)}-{_digits(r, 4)}-{_digits(r, 4)}-{_digits(r, 4)}",
                    ["ABHA: {}", "ABHA number {} linked", "{}"]),
        "PIN": (lambda: _digits(r, 6), ["Address: Ward 4, Rampur\nPIN {}", "Village Barkheda, Dist. Raisen - {}"]),
    }
    name_contexts = {
        "NAME_labelled": ["Patient Name: {}", "Patient's Name\n{}", "Name: {}, 45 yrs, Male", "Mrs. {} was advised rest."],
        "NAME_running_text": ["He was brought to casualty by his brother {} at night.",
                              "Discharge advice was explained to {} and the family.",
                              "Consent was signed by {} in the presence of staff.",
                              "{} complained of lower back pain for two weeks."],
        "NAME_all_caps": ["PATIENT {} ADMITTED FOR CATARACT SURGERY", "ACCOMPANIED BY {}"],
    }
    cases = []
    for kind, (make, templates) in makers.items():
        for i in range(per_kind):
            value = make()
            cases.append({"kind": kind, "text": templates[i % len(templates)].format(value),
                          "secrets": [value], "keep": []})
    for kind, templates in name_contexts.items():
        for i in range(per_kind):
            t, full = templates[i % len(templates)], name()
            full = full.upper() if t.isupper() or kind == "NAME_all_caps" else full
            cases.append({"kind": kind, "text": t.format(full), "secrets": full.split(), "keep": []})
    for i in range(per_kind):
        street, city, house = r.choice(STREET), r.choice(CITY), r.randint(1, 300)
        t = ["Address: {h}, {s}, {c}", "Permanent Address   {h}, {s}, {c}", "{h}, {s}, {c}",
             "He lives at {s} in {c}."][i % 4]
        cases.append({"kind": "ADDRESS", "text": t.format(h=house, s=street, c=city),
                      "secrets": [street, city], "keep": []})
    return cases


def main(argv):
    per_kind = int(argv[argv.index("--per-kind") + 1]) if "--per-kind" in argv else 700
    cases = generate(per_kind)
    if "--write" in argv:
        with open(argv[argv.index("--write") + 1], "w", encoding="utf-8") as fh:
            json.dump(cases, fh)
    by_kind, _, _, leaked, _ = recall_eval.evaluate(cases)
    print(f"NER: {recall_eval.ner_layer.status()}")
    print(f"{'kind':18}{'values':>8}{'leaked':>8}{'recall':>9}{'95% lower':>11}")
    for kind, (n, miss) in sorted(by_kind.items()):
        print(f"{kind:18}{n:8}{miss:8}{100 * (n - miss) / n:8.2f}%{100 * recall_eval.recall_lower_bound(n, n - miss):10.2f}%")
    shown = set()
    for kind, secret, masked in leaked:
        shape = (kind, masked.replace(secret, "<>")[:25])
        if shape not in shown and len(shown) < 30:
            shown.add(shape)
            print(f"  example leak [{kind}] {secret!r} in {masked!r}")
    return 1 if leaked else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
