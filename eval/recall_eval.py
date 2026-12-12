"""Recall / precision harness for PII Shield.

Each case is (text, [secret strings that MUST disappear], [clinical strings that MUST stay]).
Secrets and keep-strings are matched as exact substrings of the masked output, so the numbers are
real end-to-end results, not detector internals.

    python -m squad2_pii.eval.recall_eval                 # built-in messy cases
    python -m squad2_pii.eval.recall_eval my_cases.json   # your own: [{"text":..,"secrets":[..],"keep":[..],"kind":".."}]
    python -m squad2_pii.eval.recall_eval my_cases.json --min-recall 0.995   # release gate (exit 1 if not met)

The gate uses the one-sided 95% lower confidence bound of recall per kind, not the raw ratio: zero misses
in 20 examples only proves recall >= 86%. To claim 99.5% you need >= 598 labelled examples of each kind with
no misses (see VALIDATION.md).

IMPORTANT: the built-in cases are a smoke test written by the developers. They are NOT evidence of
accuracy on real documents. Build my_cases.json from a labelled sample of real (consented, de-identified)
OCR output and track recall per entity kind there. Target recall >= 99.5% for identifiers.
"""
import json
import math
import sys
from collections import defaultdict

from squad2_pii import ner_layer, pii_shield

BUILTIN = [
    # unlabelled names / places in running text
    {"kind": "NAME", "text": "He was brought to casualty by his brother Vikram Singh Rathore at 3 am.",
     "secrets": ["Vikram", "Rathore"], "keep": ["casualty"]},
    {"kind": "NAME", "text": "Ms. Anjali Deshmukh complained of lower back pain for 2 weeks.",
     "secrets": ["Anjali", "Deshmukh"], "keep": ["lower back pain"]},
    {"kind": "NAME", "text": "Discharge advice explained to patient and his wife Kavita.",
     "secrets": ["Kavita"], "keep": ["Discharge advice"]},
    {"kind": "NAME", "text": "PATIENT RAMESH VERMA ADMITTED FOR CATARACT SURGERY",
     "secrets": ["RAMESH", "VERMA"], "keep": ["CATARACT SURGERY"]},
    {"kind": "NAME", "text": "Name: Mohd. Irfan Ansari\nAge/Sex: 45/M\nDiagnosis: Disc herniation L4-L5",
     "secrets": ["Irfan", "Ansari"], "keep": ["Disc herniation L4-L5"]},
    {"kind": "ADDRESS", "text": "Patient resides in Ujjain and travelled to Indore for the MRI.",
     "secrets": ["Ujjain", "Indore"], "keep": ["MRI"]},
    {"kind": "ADDRESS", "text": "Address: H-12, Shyam Nagar, Near Gandhi Chowk\nBhopal 462001\nDiagnosis: Fracture shaft femur",
     "secrets": ["Shyam Nagar", "Gandhi", "462001"], "keep": ["Fracture shaft femur"]},
    # structured identifiers, with OCR damage
    {"kind": "AADHAAR", "text": "Aadhaar No: 2345 6789 0123", "secrets": ["2345 6789 0123"], "keep": []},
    {"kind": "AADHAAR", "text": "UID 2345-6789-0123 verified", "secrets": ["2345-6789-0123"], "keep": ["verified"]},
    {"kind": "PHONE", "text": "Contact: +91 98765 43210", "secrets": ["98765 43210"], "keep": []},
    {"kind": "PHONE", "text": "Mob 98765-43210 (attendant)", "secrets": ["98765-43210"], "keep": ["attendant"]},
    {"kind": "PHONE", "text": "Ph: 9B76543210", "secrets": ["9B76543210"], "keep": []},   # OCR B for 8
    {"kind": "EMAIL", "text": "email: sunita.sharma92@gmail.com", "secrets": ["sunita.sharma92@gmail.com"], "keep": []},
    {"kind": "MRN", "text": "UHID 00458921 / MRN: 458921", "secrets": ["00458921", "458921"], "keep": []},
    {"kind": "DOB", "text": "DOB: 14/03/1962", "secrets": ["14/03/1962"], "keep": []},
    {"kind": "PAN", "text": "PAN ABCDE1234F", "secrets": ["ABCDE1234F"], "keep": []},
    {"kind": "ABHA", "text": "ABHA 12-3456-7890-1234", "secrets": ["12-3456-7890-1234"], "keep": []},
    # must NOT be masked
    {"kind": "KEEP", "text": "Admission Date: 08/12/2026\nDischarge Date: 10/12/2026\nHb 11.2 g/dL Platelets 250000",
     "secrets": [], "keep": ["08/12/2026", "10/12/2026", "11.2 g/dL", "250000"]},
    {"kind": "KEEP", "text": "Procedure: Phacoemulsification with Foldable IOL\nTab. Ciprofloxacin 500 mg BD x 5 days",
     "secrets": [], "keep": ["Phacoemulsification", "Ciprofloxacin 500 mg BD"]},
    {"kind": "KEEP", "text": "Referred by Dr. Anil Mehta. History of Parkinson disease.",
     "secrets": [], "keep": ["Dr. Anil Mehta", "Parkinson disease"]},
    {"kind": "KEEP", "text": "MRI: Nerve root impingement on the left at L4-L5.",
     "secrets": [], "keep": ["Nerve root impingement"]},
]


def recall_lower_bound(n: int, hits: int, alpha: float = 0.05) -> float:
    """One-sided Clopper-Pearson lower bound on recall after ``hits`` of ``n`` secrets were masked."""
    if n == 0 or hits == 0:
        return 0.0
    if hits == n:
        return alpha ** (1.0 / n)

    def tail(p):                      # P(X >= hits) for X ~ Binomial(n, p), via log-pmf
        total = 0.0
        for k in range(hits, n + 1):
            lp = (math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)
                  + k * math.log(p) + (n - k) * math.log1p(-p))
            total += math.exp(lp)
        return total
    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if tail(mid) < alpha else (lo, mid)
    return lo


def examples_needed(target: float, alpha: float = 0.05) -> int:
    """Labelled examples with zero misses needed to show recall >= target at 1 - alpha confidence."""
    return math.ceil(math.log(alpha) / math.log(target))


def evaluate(cases):
    leaked, over = [], []
    by_kind = defaultdict(lambda: [0, 0])          # kind -> [secrets total, secrets leaked]
    keep_total = keep_lost = 0
    for c in cases:
        masked, _ = pii_shield.mask_text(c["text"])
        for s in c["secrets"]:
            by_kind[c["kind"]][0] += 1
            if s in masked:
                by_kind[c["kind"]][1] += 1
                leaked.append((c["kind"], s, masked))
        for k in c["keep"]:
            keep_total += 1
            if k not in masked:
                keep_lost += 1
                over.append((k, masked))
    return by_kind, keep_total, keep_lost, leaked, over


def main(argv):
    min_recall = None
    if "--min-recall" in argv:
        i = argv.index("--min-recall")
        min_recall = float(argv[i + 1])
        argv = argv[:i] + argv[i + 2:]
    cases = json.load(open(argv[0], encoding="utf-8")) if argv else BUILTIN
    by_kind, keep_total, keep_lost, leaked, over = evaluate(cases)
    print(f"NER: {ner_layer.status()}")
    print(f"{'kind':10} {'secrets':>8} {'leaked':>7} {'recall':>8} {'95% lower bound':>16}")
    tot = lk = 0
    failed = []
    for kind, (n, l) in sorted(by_kind.items()):
        if kind == "KEEP":
            continue
        tot, lk = tot + n, lk + l
        lb = recall_lower_bound(n, n - l)
        print(f"{kind:10} {n:8d} {l:7d} {100 * (n - l) / n:7.1f}% {100 * lb:15.1f}%")
        if min_recall is not None and lb < min_recall:
            failed.append((kind, n, lb))
    if tot:
        print(f"{'ALL':10} {tot:8d} {lk:7d} {100 * (tot - lk) / tot:7.1f}%")
    print(f"clinical text preserved: {keep_total - keep_lost}/{keep_total}")
    for kind, s, m in leaked:
        print(f"  LEAK [{kind}] {s!r} in {m!r}")
    for k, m in over:
        print(f"  OVER-MASKED {k!r} in {m!r}")
    if min_recall is not None:
        need = examples_needed(min_recall)
        for kind, n, lb in failed:
            print(f"  GATE FAILED [{kind}]: lower bound {100 * lb:.1f}% < {100 * min_recall:.1f}% "
                  f"(n={n}; need >= {need} examples with no misses)")
        print("GATE:", "PASSED" if not failed and not leaked else "FAILED")
        return 1 if failed or leaked else 0
    return 1 if leaked else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
