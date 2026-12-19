"""Paired task test for several packs of one model: same items, same seeds, same engine.
build -> items.jsonl | run ARM -> out/ARM.jsonl (resumable) | grade ARM | compare A B..."""
import base64, collections, io, json, math, os, pickle, random, re, resource, signal, subprocess, sys, tempfile, time
import urllib.request, zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
ROOT = Path(__file__).resolve().parent
DATA, OUT, ITEMS = ROOT / "data", ROOT / "out", ROOT / "items.jsonl"
URL = os.environ.get("TB_URL", "http://127.0.0.1:8898/v1/chat/completions")
SAMPLE = {"temperature": 1.0, "top_p": 0.95, "top_k": 20}

# ---------- build ----------
TYPES = {"dict": "object", "float": "number", "tuple": "array", "any": "string", "double": "number", "long": "integer"}
def schema(x):
    if isinstance(x, dict):
        return {k: (TYPES.get(v, v) if k == "type" and isinstance(v, str) else schema(v)) for k, v in x.items()}
    return [schema(v) for v in x] if isinstance(x, list) else x
def fname(n): return re.sub(r"[^A-Za-z0-9_-]", "_", n)

class NoClasses(pickle.Unpickler):          # the private tests are a pickled str; refuse anything else
    def find_class(self, m, n): raise pickle.UnpicklingError(f"{m}.{n}")

def build():
    import pyarrow.parquet as pq
    rows = []
    t = pq.read_table(DATA / "mmlu_pro_test.parquet").to_pylist()
    by = collections.defaultdict(list)
    for r in t: by[r["category"]].append(r)
    rng, total, picked = random.Random(20261218), len(t), []
    for c in sorted(by): picked += rng.sample(by[c], round(1000 * len(by[c]) / total))
    for r in picked:
        opts = "\n".join(f"{chr(65+i)}. {o}" for i, o in enumerate(r["options"]))
        rows.append({"id": f"mmlu-{r['question_id']}", "suite": "knowledge", "sub": r["category"], "gold": r["answer"],
            "req": {"messages": [{"role": "user", "content": f"{r['question']}\n\n{opts}\n\nEnd your reply with a line of the form \"Answer: X\", where X is the letter of the correct option."}],
                    "max_tokens": 8192, "reasoning_effort": "low", **SAMPLE}})
    for cat in ("simple", "multiple", "parallel", "parallel_multiple", "live_simple"):
        gold = {}
        for l in open(DATA / f"answer_{cat}.json", encoding="utf-8"):
            g = json.loads(l); gold[g["id"]] = g["ground_truth"]
        for l in open(DATA / f"{cat}.json", encoding="utf-8"):
            r = json.loads(l)
            tools = [{"type": "function", "function": {"name": fname(f["name"]), "description": f.get("description", ""),
                      "parameters": schema(f["parameters"])}} for f in r["function"]]
            want = [{fname(k): v for k, v in g.items()} for g in gold[r["id"]]]
            rows.append({"id": f"bfcl-{r['id']}", "suite": "tools", "sub": cat, "gold": want,
                "req": {"messages": r["question"][0], "tools": tools, "max_tokens": 2048, "reasoning_effort": "none", "temperature": 0}})
    for l in open(DATA / "lcb_test6.jsonl", encoding="utf-8"):
        r = json.loads(l)
        try: priv = json.loads(r["private_test_cases"])
        except ValueError:
            priv = json.loads(NoClasses(io.BytesIO(zlib.decompress(base64.b64decode(r["private_test_cases"])))).load())
        meta = json.loads(r["metadata"] or "{}"); fn = meta.get("func_name"); sc = r["starter_code"]
        fmt = (f"Complete this starter code:\n```python\n{sc}\n```" if sc.strip() else
               "Read the input from stdin and print the answer to stdout.")
        rows.append({"id": f"lcb-{r['question_id']}", "suite": "code", "sub": r["difficulty"],
            "gold": {"fn": fn, "tests": json.loads(r["public_test_cases"]) + priv},
            "req": {"messages": [{"role": "user", "content": f"Solve this problem in Python 3.\n\n{r['question_content']}\n\n{fmt}\n\nReply with the complete program in a single ```python code block."}],
                    "max_tokens": 16384, "reasoning_effort": "low", **SAMPLE}})
    for i, r in enumerate(rows): r["req"]["seed"] = 1000 + i
    assert len({r["id"] for r in rows}) == len(rows), "duplicate ids"
    with open(ITEMS, "w", encoding="utf-8") as f:
        for r in rows: f.write(json.dumps(r) + "\n")
    print(collections.Counter((r["suite"], r["sub"]) for r in rows), len(rows))

def items(): return [json.loads(l) for l in open(ITEMS, encoding="utf-8")]
def outputs(arm): return {r["id"]: r for r in map(json.loads, open(OUT / f"{arm}.jsonl", encoding="utf-8"))}

# ---------- run ----------
def run(arm, limit=None):
    OUT.mkdir(exist_ok=True); p = OUT / f"{arm}.jsonl"
    done = set(outputs(arm)) if p.exists() else set()
    todo = items()
    if limit:                                  # smoke run: a few of each suite
        n = collections.Counter(); keep = []
        for r in todo:
            n[r["suite"]] += 1
            if n[r["suite"]] <= limit: keep.append(r)
        todo = keep
    t0 = time.time(); errs = 0
    with open(p, "a", encoding="utf-8") as f:
        for i, r in enumerate(todo):
            if r["id"] in done: continue
            body = json.dumps({"model": arm, **r["req"]}).encode(); t = time.time()
            for attempt in (1, 2, 3):
                try:
                    with urllib.request.urlopen(urllib.request.Request(URL, body, {"Content-Type": "application/json"}), timeout=1800) as h:
                        d = json.load(h)
                    break
                except Exception as e:
                    d = {"error": str(e) + (e.read().decode(errors="replace")[:300] if hasattr(e, "read") else "")}
                    if getattr(e, "code", 0) == 400: break
                    time.sleep(10 * attempt)
            if "error" in d:
                errs += 1; print("ERROR", r["id"], d["error"][:200], flush=True)
                if "HTTP Error 400" not in d["error"]:      # never score an outage: stop, let the driver restart the server
                    fp = OUT / f"{arm}.fails.json"; fails = json.loads(fp.read_text()) if fp.exists() else {}
                    fails[r["id"]] = fails.get(r["id"], 0) + 1; fp.write_text(json.dumps(fails))
                    if fails[r["id"]] < 3: sys.exit("server problem; rerun to resume")
                    print("GIVING UP on", r["id"], "after 3 server restarts", flush=True)
            c = (d.get("choices") or [{}])[0]; m = c.get("message") or {}
            f.write(json.dumps({"id": r["id"], "content": m.get("content") or "", "reasoning": m.get("reasoning_content") or m.get("reasoning") or "",
                "tool_calls": m.get("tool_calls") or [], "finish": c.get("finish_reason"), "usage": d.get("usage"),
                "error": d.get("error"), "s": round(time.time() - t, 2)}) + "\n"); f.flush()
            if i % 50 == 0: print(f"{arm} {i}/{len(todo)} {time.time()-t0:.0f}s errors={errs}", flush=True)
    print(f"{arm} RUN DONE {len(todo)} items {time.time()-t0:.0f}s errors={errs}", flush=True)

# ---------- grade ----------
def letter(t):
    m = re.findall(r"answer\s*(?:is)?\s*[:\s]\s*\**\s*\(?\s*([A-J])\b", t, re.I) or re.findall(r"\\boxed\{\s*(?:\\text\{)?\s*([A-J])\b", t)
    return m[-1].upper() if m else None
def norm(s): return re.sub(r"[ ,./\-_*^'\"]", "", s).lower()
def same(v, a):
    if isinstance(v, bool) or isinstance(a, bool): return v is a or v == a and type(v) == type(a)
    if isinstance(v, (int, float)) and isinstance(a, (int, float)): return math.isclose(v, a, rel_tol=1e-9, abs_tol=1e-12)
    if isinstance(v, str) and isinstance(a, str): return norm(v) == norm(a)
    if isinstance(v, list) and isinstance(a, list): return len(v) == len(a) and all(same(x, y) for x, y in zip(v, a))
    if isinstance(v, dict) and isinstance(a, dict): return args_ok(v, a) or (v.keys() == a.keys() and all(same(v[k], a[k]) for k in v))
    return v is None and a is None
def args_ok(got, want):
    if not all(isinstance(x, list) for x in want.values()): return False
    return all(k in want for k in got) and all(any(same(got[k], a) for a in al) if k in got else "" in al for k, al in want.items())
def calls_ok(calls, want):
    try: got = [(c["function"]["name"], json.loads(c["function"]["arguments"] or "{}")) for c in calls]
    except (ValueError, KeyError, TypeError): return False
    if len(got) != len(want): return False
    left = list(want)
    for n, a in got:
        hit = next((w for w in left if n in w and isinstance(a, dict) and args_ok(a, w[n])), None)
        if hit is None: return False
        left.remove(hit)
    return True

DRIVER = '''
import sys, json
sys.setrecursionlimit(1000000)
src, fn, raw = json.load(sys.stdin)
ns = {"__name__": "cand"}
exec("from typing import *\\nimport math, collections, heapq, bisect, itertools, functools, string, re, random\\nfrom collections import *\\nfrom itertools import *\\nfrom functools import *\\nfrom heapq import *\\nfrom bisect import *\\nfrom math import *\\n", ns)
exec(compile(src, "cand", "exec"), ns)
f = getattr(ns["Solution"](), fn) if "Solution" in ns else ns[fn]
r = f(*[json.loads(x) for x in raw.split("\\n") if x.strip()])
sys.stdout.write("\\n@@RESULT@@" + json.dumps(r))
'''
def lim():
    resource.setrlimit(resource.RLIMIT_AS, (4 << 30, 4 << 30)); resource.setrlimit(resource.RLIMIT_CPU, (12, 13)); resource.setrlimit(resource.RLIMIT_FSIZE, (64 << 20, 64 << 20))
def execute(cmd, inp, cwd):
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, cwd=cwd, preexec_fn=lim, start_new_session=True)
    try: return p.communicate(inp, timeout=20)[0], p.returncode
    except subprocess.TimeoutExpired:
        os.killpg(p.pid, signal.SIGKILL); p.communicate(); return None, -9
def lines_eq(a, b):
    a, b = [x.split() for x in a.strip().splitlines()], [x.split() for x in b.strip().splitlines()]
    if a == b: return True
    if [len(x) for x in a] != [len(x) for x in b]: return False
    def eq(x, y):
        if x == y: return True
        try: return ("." in x or "." in y) and math.isclose(float(x), float(y), rel_tol=1e-6, abs_tol=1e-6)
        except ValueError: return False
    return all(eq(x, y) for p, q in zip(a, b) for x, y in zip(p, q))
def code_ok(text, gold):
    blocks = re.findall(r"```(?:python|py)?[^\n]*\n(.*?)```", text, re.S)
    if not blocks: return False, "no_code"
    src = blocks[-1]
    with tempfile.TemporaryDirectory() as d:
        Path(d, "p.py").write_text(src); Path(d, "drv.py").write_text(DRIVER)
        for i, t in enumerate(gold["tests"]):
            if t.get("testtype") == "functional":
                out, rc = execute([sys.executable, "drv.py"], json.dumps([src, gold["fn"], t["input"]]), d)
                if out is None or rc or "@@RESULT@@" not in out: return False, f"test {i} rc={rc}"
                got, want = json.loads(out.split("@@RESULT@@")[-1]), json.loads(t["output"])
                if got != want and not same(got, want): return False, f"test {i} wrong"
            else:
                out, rc = execute([sys.executable, "p.py"], t["input"], d)
                if out is None or rc: return False, f"test {i} rc={rc}"
                if not lines_eq(out, t["output"]): return False, f"test {i} wrong"
    return True, ""

def grade(arm):
    o = outputs(arm)
    def one(r):
        a = o.get(r["id"])
        if a is None: return None
        why = a["finish"] or ""
        if r["suite"] == "knowledge": ok = letter(a["content"]) == r["gold"]; why += "" if letter(a["content"]) else " no_answer"
        elif r["suite"] == "tools": ok = calls_ok(a["tool_calls"], r["gold"])
        else: ok, w = code_ok(a["content"], r["gold"]); why += " " + w
        u = a["usage"] or {}
        return {"id": r["id"], "suite": r["suite"], "sub": r["sub"], "ok": bool(ok), "why": why.strip(), "tokens": u.get("completion_tokens", 0), "s": a["s"], "error": a["error"]}
    with ThreadPoolExecutor(6) as ex: rows = [x for x in ex.map(one, items()) if x]
    json.dump(rows, open(OUT / f"{arm}.graded.json", "w"))
    summary(arm, rows)
def summary(arm, rows):
    for s in ("knowledge", "tools", "code"):
        x = [r for r in rows if r["suite"] == s]
        if x: print(f"{arm:12} {s:10} {sum(r['ok'] for r in x)}/{len(x)} = {100*sum(r['ok'] for r in x)/len(x):.2f}%  tokens/item {sum(r['tokens'] for r in x)/len(x):.0f}  cut-off {sum('length' in r['why'] for r in x)}  errors {sum(bool(r['error']) for r in x)}")

# ---------- compare ----------
def mcnemar(b, c):
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, k) for k in range(min(b, c) + 1)) / 2 ** n)
def compare(*arms):
    g = {a: {r["id"]: r for r in json.load(open(OUT / f"{a}.graded.json"))} for a in arms}
    for a in arms: summary(a, list(g[a].values()))
    res = []
    for i, a in enumerate(arms):
        for b in arms[i + 1:]:
            for s in ("knowledge", "tools", "code"):
                ids = [k for k in g[a] if k in g[b] and g[a][k]["suite"] == s]
                if not ids: continue
                d = [g[a][k]["ok"] - g[b][k]["ok"] for k in ids]; n = len(d); mean = sum(d) / n
                se = math.sqrt(sum((x - mean) ** 2 for x in d) / max(n - 1, 1) / n)
                w, l = d.count(1), d.count(-1)
                res.append({"a": a, "b": b, "suite": s, "n": n, "diff_pts": 100 * mean, "ci95": [100 * (mean - 1.96 * se), 100 * (mean + 1.96 * se)], "a_only": w, "b_only": l, "p": mcnemar(w, l)})
    for r in sorted(res, key=lambda r: r["p"]): print(f"{r['a']} vs {r['b']:8} {r['suite']:10} {r['diff_pts']:+.2f} pts [{r['ci95'][0]:+.2f}, {r['ci95'][1]:+.2f}]  only-{r['a']} {r['a_only']}  only-{r['b']} {r['b_only']}  p={r['p']:.4f}")
    json.dump(res, open(OUT / "compare.json", "w"), indent=1)

def selftest():
    assert letter("blah\nAnswer: C") == "C" and letter("**Answer:** (b)") == "B" and letter("The answer is D.") == "D" and letter("none") is None and letter("Answer: A\nwait\nAnswer: J") == "J"
    W = [{"f": {"x": [1], "u": ["m/s", ""], "p": [{"a": [2, 3]}]}}]
    C = lambda n, a: {"function": {"name": n, "arguments": json.dumps(a)}}
    assert calls_ok([C("f", {"x": 1.0, "p": {"a": 3}})], W) and calls_ok([C("f", {"x": 1, "u": "M/S", "p": {"a": 2}})], W)
    for bad in ([], [C("g", {"x": 1})], [C("f", {"x": 2, "p": {"a": 2}})], [C("f", {"x": 1})], [C("f", {"x": 1, "p": {"a": 2}, "z": 1})], [C("f", {"x": True, "p": {"a": 2}})], [C("f", {"x": 1, "p": {"a": 2}})] * 2): assert not calls_ok(bad, W), bad
    T = {"fn": None, "tests": [{"input": "2 3\n", "output": "5\n", "testtype": "stdin"}]}
    cb = lambda s: f"x\n```python\n{s}\n```"
    assert code_ok(cb("print(sum(map(int,input().split())))"), T)[0]
    for bad in ("print(6)", "while True: pass", "import sys; sys.exit(1)", "x=[0]*10**10"): assert not code_ok(cb(bad), T)[0], bad
    F = {"fn": "add", "tests": [{"input": "[1,2]\n3", "output": "6", "testtype": "functional"}]}
    assert code_ok(cb("class Solution:\n    def add(self, a: List[int], b):\n        print('noise')\n        return sum(a)+b"), F)[0]
    assert not code_ok(cb("class Solution:\n    def add(self, a, b): return 0"), F)[0] and code_ok("no code", F) == (False, "no_code")
    assert mcnemar(0, 0) == 1 and abs(mcnemar(1, 9) - 0.021484375) < 1e-9
    print("SELFTEST OK")
if __name__ == "__main__":
    c, *a = sys.argv[1:]
    if c == "run": run(a[0], int(a[1]) if len(a) > 1 else None)
    else: {"build": build, "grade": grade, "compare": compare, "selftest": selftest}[c](*a)
