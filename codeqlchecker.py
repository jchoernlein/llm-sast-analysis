import json, csv, re, collections

SARIF = "codeql-results.sarif"
EXPECTED = "expectedresults-1.2.csv"  # adjust path

# 1. Load ground truth
truth = {}  # test name -> (category, is_real, cwe)
with open(EXPECTED) as f:
    for row in csv.reader(f):
        if not row or row[0].startswith("#"):
            continue
        name, cat, real, cwe = row[0], row[1], row[2].strip().lower() == "true", int(row[3])
        truth[name] = (cat, real, cwe)

# 2. Parse SARIF into (test name, CWE set) findings
sarif = json.load(open(SARIF))
findings = collections.defaultdict(set)  # test name -> set of CWEs flagged
rows = []
for run in sarif["runs"]:
    rules = {}
    drivers = [run["tool"]["driver"]] + run["tool"].get("extensions", [])
    for d in drivers:
        for r in d.get("rules", []):
            tags = r.get("properties", {}).get("tags", [])
            cwes = {int(m.group(1)) for t in tags
                    if (m := re.search(r"cwe-(\d+)", t, re.I))}
            rules[r["id"]] = cwes
    for res in run.get("results", []):
        uri = res["locations"][0]["physicalLocation"]["artifactLocation"]["uri"]
        m = re.search(r"(BenchmarkTest\d+)", uri)
        if not m:
            continue
        test = m.group(1)
        cwes = rules.get(res["ruleId"], set())
        findings[test] |= cwes
        rows.append([test, res["ruleId"], sorted(cwes), uri,
                     res["locations"][0]["physicalLocation"]["region"]["startLine"]])

# 3. Score
out = []
tp = fp = fn = tn = 0
for test, (cat, real, cwe) in truth.items():
    flagged = cwe in findings.get(test, set())
    label = ("TP" if flagged else "FN") if real else ("FP" if flagged else "TN")
    tp += label == "TP"; fp += label == "FP"; fn += label == "FN"; tn += label == "TN"
    out.append([test, cat, cwe, real, flagged, label])

with open("codeql-scored.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["test", "category", "cwe", "is_real_vuln", "flagged", "result"])
    w.writerows(out)

tpr = tp / (tp + fn); fpr = fp / (fp + tn)
print(f"TP={tp} FP={fp} FN={fn} TN={tn}")
print(f"TPR={tpr:.3f} FPR={fpr:.3f} Score(TPR-FPR)={tpr - fpr:.3f}")
