#!/usr/bin/env python3
"""Score SonarQube findings against OWASP Benchmark ground truth.

Output matches the CodeQL scoring script: sonar-scored.csv with columns
test, category, cwe, is_real_vuln, flagged, result
"""
import argparse, csv, re, sys
import requests

p = argparse.ArgumentParser()
p.add_argument("--host", default="http://localhost:9000")
p.add_argument("--token", required=True)
p.add_argument("--project", default="benchmark")
p.add_argument("--expected", default="expectedresults-1.2.csv")
p.add_argument("--out", default="sonar-scored.csv")
p.add_argument("--raw-out", default="sonar-findings.csv")
p.add_argument("--no-hotspots", action="store_true",
               help="count only issues, ignore Security Hotspots")
args = p.parse_args()

sess = requests.Session()
sess.auth = (args.token, "")  # token as username, empty password
PAGE = 500
TEST_RE = re.compile(r"(BenchmarkTest\d+)")


def paged(path, key, params):
    page = 1
    while True:
        r = sess.get(f"{args.host}{path}",
                     params={**params, "p": page, "ps": PAGE}, timeout=60)
        r.raise_for_status()
        data = r.json()
        yield from data.get(key, [])
        total = data.get("paging", {}).get("total", 0)
        if page * PAGE >= total:
            break
        page += 1


# 1. Ground truth
truth = {}  # test -> (category, is_real, cwe)
with open(args.expected) as f:
    for row in csv.reader(f):
        if not row or row[0].startswith("#"):
            continue
        truth[row[0]] = (row[1], row[2].strip().lower() == "true", int(row[3]))

cwes = sorted({cwe for _, _, cwe in truth.values()})

# 2. Collect findings per CWE
findings = {}   # (test, cwe) -> list of (kind, rule)
raw_rows = []
for cwe in cwes:
    for i in paged("/api/issues/search", "issues",
                   {"componentKeys": args.project, "cwe": cwe}):
        m = TEST_RE.search(i.get("component", ""))
        if m:
            findings.setdefault((m.group(1), cwe), []).append(("issue", i["rule"]))
            raw_rows.append([m.group(1), "issue", i["rule"], cwe,
                             i.get("line", ""), i.get("status", "")])
    if not args.no_hotspots:
        for status in ("TO_REVIEW", "REVIEWED"):
            for h in paged("/api/hotspots/search", "hotspots",
                           {"projectKey": args.project, "cwe": cwe,
                            "status": status}):
                m = TEST_RE.search(h.get("component", ""))
                if m:
                    findings.setdefault((m.group(1), cwe), []).append(
                        ("hotspot", h.get("ruleKey", "")))
                    raw_rows.append([m.group(1), "hotspot", h.get("ruleKey", ""),
                                     cwe, h.get("line", ""), h.get("status", "")])

# 3. Score (same logic as the CodeQL script)
out = []
tp = fp = fn = tn = 0
for test, (cat, real, cwe) in truth.items():
    flagged = (test, cwe) in findings
    label = ("TP" if flagged else "FN") if real else ("FP" if flagged else "TN")
    tp += label == "TP"; fp += label == "FP"
    fn += label == "FN"; tn += label == "TN"
    out.append([test, cat, cwe, real, flagged, label])

with open(args.out, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["test", "category", "cwe", "is_real_vuln", "flagged", "result"])
    w.writerows(out)

with open(args.raw_out, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["test", "kind", "rule", "cwe", "line", "status"])
    w.writerows(raw_rows)

tpr = tp / (tp + fn) if tp + fn else 0.0
fpr = fp / (fp + tn) if fp + tn else 0.0
print(f"TP={tp} FP={fp} FN={fn} TN={tn}")
print(f"TPR={tpr:.3f} FPR={fpr:.3f} Score(TPR-FPR)={tpr - fpr:.3f}")
