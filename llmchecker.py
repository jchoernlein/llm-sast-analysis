#!/usr/bin/env python3
"""Prompt an LLM served by llama.cpp's llama-server on each OWASP Benchmark
test file and score it (direct-prompting SAST baseline).

HPC version: talks to llama-server's OpenAI-compatible endpoint
(/v1/chat/completions) instead of Ollama, uses only the standard library
(no `requests`), so it runs with the python3 inside the llama.cpp
Apptainer image, and can keep several server slots busy at once.

Output: <outdir>/run<N>/raw.jsonl     one record per scored test (resumable)
        <outdir>/run<N>/errors.jsonl  failed requests (retried on resume)
        <outdir>/run<N>/meta.json     run settings, prompt, served model
        <outdir>/run<N>/scored.csv    test, category, cwe, is_real_vuln,
                                      flagged, result
"""
import argparse, csv, json, os, random, re, sys, time
import urllib.request, urllib.error
from concurrent.futures import ThreadPoolExecutor, as_completed

p = argparse.ArgumentParser()
p.add_argument("--benchmark", default="BenchmarkJava")
p.add_argument("--expected", default=None,
               help="default: <benchmark>/expectedresults-1.2.csv")
p.add_argument("--model", default="gpt-oss-120b",
               help="label recorded in results (llama-server serves one model)")
p.add_argument("--host", default=os.environ.get("LLM_HOST", "http://127.0.0.1:8080"))
p.add_argument("--run", type=int, default=1, help="run number (for repeats)")
p.add_argument("--outdir", default="llm-results")
p.add_argument("--temperature", type=float, default=0.7)
p.add_argument("--seed", type=int, default=None,
               help="omit for realistic non-determinism across runs")
p.add_argument("--limit", type=int, default=None, help="max files (testing)")
p.add_argument("--per-category", type=int, default=None,
               help="sample N files per category (fixed sampling seed)")
p.add_argument("--constrain", action="store_true",
               help="tell the model the CWE IDs it may choose from")
# HPC / llama-server specific
p.add_argument("--workers", type=int, default=1,
               help="concurrent requests; match llama-server --parallel")
p.add_argument("--max-tokens", type=int, default=4096,
               help="generation cap per answer (includes reasoning tokens)")
p.add_argument("--reasoning-effort", choices=["low", "medium", "high"],
               default="medium", help="gpt-oss reasoning level (chat template)")
p.add_argument("--json-mode", action="store_true",
               help="grammar-constrain output with response_format=json_object "
                    "(off by default: it can interfere with gpt-oss reasoning)")
p.add_argument("--retries", type=int, default=3)
p.add_argument("--timeout", type=int, default=1800, help="seconds per request")
p.add_argument("--wait", type=int, default=0,
               help="seconds to wait for the server's /health before starting")
args = p.parse_args()

expected = args.expected or os.path.join(args.benchmark, "expectedresults-1.2.csv")
testdir = os.path.join(args.benchmark, "src/main/java/org/owasp/benchmark/testcode")
rundir = os.path.join(args.outdir, f"run{args.run}")
os.makedirs(rundir, exist_ok=True)
raw_path = os.path.join(rundir, "raw.jsonl")
err_path = os.path.join(rundir, "errors.jsonl")
host = args.host.rstrip("/")

# 1. Ground truth
truth = {}
with open(expected) as f:
    for row in csv.reader(f):
        if not row or row[0].startswith("#"):
            continue
        truth[row[0]] = (row[1], row[2].strip().lower() == "true", int(row[3]))

tests = sorted(truth)
if args.per_category:
    rng = random.Random(12345)  # fixed so every run samples the same files
    by_cat = {}
    for t in tests:
        by_cat.setdefault(truth[t][0], []).append(t)
    tests = sorted(t for ts in by_cat.values()
                   for t in rng.sample(ts, min(args.per_category, len(ts))))
if args.limit:
    tests = tests[:args.limit]

all_cwes = sorted({c for _, _, c in truth.values()})

SYSTEM = (
    "You are a security code auditor. Analyze the Java servlet code and decide "
    "whether it contains an exploitable security vulnerability. Trace whether "
    "untrusted input actually reaches a sensitive operation without effective "
    "sanitization; do not flag code that is safe. Respond ONLY with JSON of the "
    'form {"vulnerable": true|false, "cwe": <integer CWE ID or null>, '
    '"line": <integer or null>, "reason": "<one sentence>"}.'
)
if args.constrain:
    SYSTEM += (" If vulnerable, cwe must be one of: "
               + ", ".join(map(str, all_cwes)) + ".")


# --- HTTP helpers (stdlib only) -------------------------------------------
def http(method, path, payload=None, timeout=30):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(host + path, data=data, method=method,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode() or "{}")


def wait_for_server(seconds):
    deadline = time.time() + seconds
    while True:
        try:
            http("GET", "/health", timeout=5)
            return
        except Exception as e:
            if time.time() > deadline:
                sys.exit(f"llama-server at {host} not healthy after {seconds}s: {e}")
            time.sleep(10)


if args.wait:
    wait_for_server(args.wait)

# 2. Resume support (records with an error are retried, not reused)
done = {}
if os.path.exists(raw_path):
    with open(raw_path) as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                if not r.get("error"):
                    done[r["test"]] = r

# Run metadata, so every result file can be traced to its settings
meta = {"args": vars(args), "system_prompt": SYSTEM, "n_tests": len(tests),
        "started": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID")}
try:
    props = http("GET", "/props")
    meta["server_model_path"] = props.get("model_path")
    meta["server_build"] = props.get("build_info")
except Exception:
    pass
with open(os.path.join(rundir, "meta.json"), "w") as f:
    json.dump(meta, f, indent=2)


def ask(code):
    payload = {
        "model": args.model,
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
        "messages": [{"role": "system", "content": SYSTEM},
                     {"role": "user", "content": f"```java\n{code}\n```"}],
        # gpt-oss chat template reads reasoning_effort (low/medium/high)
        "chat_template_kwargs": {"reasoning_effort": args.reasoning_effort},
    }
    if args.seed is not None:
        payload["seed"] = args.seed
    if args.json_mode:
        payload["response_format"] = {"type": "json_object"}

    last = None
    for attempt in range(args.retries):
        try:
            d = http("POST", "/v1/chat/completions", payload, timeout=args.timeout)
            choice = d["choices"][0]
            msg = choice["message"]
            return (msg.get("content") or "", msg.get("reasoning_content"),
                    choice.get("finish_reason"), d.get("usage"))
        except urllib.error.HTTPError as e:
            body = e.read().decode(errors="replace")[:500]
            last = RuntimeError(f"HTTP {e.code}: {body}")
            if 400 <= e.code < 500:  # bad request / context overflow: don't retry
                break
        except Exception as e:  # connection reset, timeout, ...
            last = e
        time.sleep(5 * (attempt + 1))
    raise last


def extract_json(text):
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    try:
        return json.loads(text)
    except Exception:
        pass
    # fall back to the last flat {...} object that has a "vulnerable" key
    for m in reversed(list(re.finditer(r"\{[^{}]*\}", text, re.S))):
        try:
            d = json.loads(m.group())
            if isinstance(d, dict) and "vulnerable" in d:
                return d
        except Exception:
            continue
    raise ValueError("no JSON object found in response")


def parse(text):
    try:
        d = extract_json(text)
        vuln = d.get("vulnerable")
        if isinstance(vuln, str):
            vuln = vuln.strip().lower() == "true"
        cwe = d.get("cwe")
        if isinstance(cwe, str):
            m = re.search(r"\d+", cwe)
            cwe = int(m.group()) if m else None
        elif isinstance(cwe, float):
            cwe = int(cwe)
        return bool(vuln), cwe, None
    except Exception as e:
        return False, None, str(e)  # unparseable counts as "not flagged"


def work(test):
    code = open(os.path.join(testdir, test + ".java"), errors="replace").read()
    t0 = time.time()
    try:
        text, reasoning, finish, usage = ask(code)
    except Exception as e:
        return {"test": test, "error": str(e),
                "seconds": round(time.time() - t0, 2)}
    vuln, cwe, err = parse(text)
    return {"test": test, "model": args.model, "vulnerable": vuln, "cwe": cwe,
            "parse_error": err, "finish_reason": finish, "usage": usage,
            "seconds": round(time.time() - t0, 2), "response": text,
            "reasoning": reasoning}


# 3. Query the model (only the main thread writes files)
todo = [t for t in tests if t not in done]
print(f"{len(tests)} tests, {len(done)} already done, {len(todo)} to go, "
      f"{args.workers} worker(s), host {host}", flush=True)
n_err = 0
with open(raw_path, "a") as raw, open(err_path, "a") as errf, \
        ThreadPoolExecutor(max_workers=args.workers) as ex:
    futs = [ex.submit(work, t) for t in todo]
    for i, fut in enumerate(as_completed(futs), 1):
        rec = fut.result()
        if rec.get("error"):
            n_err += 1
            errf.write(json.dumps(rec) + "\n"); errf.flush()
            print(f"[{i}/{len(todo)}] {rec['test']} ERROR {rec['error'][:120]}",
                  flush=True)
            continue
        raw.write(json.dumps(rec) + "\n"); raw.flush()
        done[rec["test"]] = rec
        print(f"[{i}/{len(todo)}] {rec['test']} vuln={rec['vulnerable']} "
              f"cwe={rec['cwe']} finish={rec['finish_reason']} "
              f"({rec['seconds']}s)", flush=True)

# 4. Score (same logic as the CodeQL/Sonar scripts)
out = []
tp = fp = fn = tn = 0
for test in tests:
    cat, real, cwe = truth[test]
    r = done.get(test)
    flagged = bool(r and r["vulnerable"] and r["cwe"] == cwe)
    label = ("TP" if flagged else "FN") if real else ("FP" if flagged else "TN")
    tp += label == "TP"; fp += label == "FP"
    fn += label == "FN"; tn += label == "TN"
    out.append([test, cat, cwe, real, flagged, label])

with open(os.path.join(rundir, "scored.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["test", "category", "cwe", "is_real_vuln", "flagged", "result"])
    w.writerows(out)

missing = sum(1 for t in tests if t not in done)
parse_errs = sum(1 for t in tests if t in done and done[t].get("parse_error"))
truncated = sum(1 for t in tests if t in done
                and done[t].get("finish_reason") == "length")
tpr = tp / (tp + fn) if tp + fn else 0.0
fpr = fp / (fp + tn) if fp + tn else 0.0
print(f"TP={tp} FP={fp} FN={fn} TN={tn}")
print(f"TPR={tpr:.3f} FPR={fpr:.3f} Score(TPR-FPR)={tpr - fpr:.3f}")
print(f"parse_errors={parse_errs} truncated(max_tokens)={truncated} "
      f"request_errors_this_pass={n_err}")
if missing:
    print(f"WARNING: {missing} test(s) have no answer yet and were scored as "
          f"not flagged. Resubmit the job to fill them in.", file=sys.stderr)
    sys.exit(2)
