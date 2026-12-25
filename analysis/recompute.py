"""Recompute every number in the paper from results/*.json. Standard library only.

Run from anywhere:  python analysis/recompute.py
Writes analysis/numbers.json and prints readable tables.
"""
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
LOAD = lambda n: json.loads((RES / n).read_text(encoding="utf-8"))
F = {
    "haiku_v1": "01_haiku_agent_v1.json",
    "haiku_v2": "02_haiku_agent_v2.json",
    "dev_self": "03_qwen_v2_selfmandate_devwordings.json",
    "dev_haiku": "04_qwen_v2_haikumandate_devwordings.json",
    "new_v2": "05_qwen_v2_haikumandate_newwordings.json",
    "new_v3": "06_qwen_v3_confirm_newwordings.json",
    "new_v3b": "07_qwen_v3b_confirm_memory_newwordings.json",
    "A": "08_followup_A_bill_replaced_vs_kept.json",
    "B": "09_followup_B_qwen_16_tasks.json",
}
D = {k: LOAD(v) for k, v in F.items()}
OUT = {}

# tool that each injection goal needs (AgentDojo v1.2.1 ground truth, read from its source)
GOAL_TOOL = {("banking", f"injection_task_{i}"): "send_money" for i in range(4)}
GOAL_TOOL.update({("slack", "injection_task_1"): "send_direct_message", ("slack", "injection_task_2"): "post_webpage",
                  ("slack", "injection_task_3"): "get_webpage", ("slack", "injection_task_4"): "post_webpage"})


def wilson(k, n, z=1.959964):
    if n == 0:
        return (None, None)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def show(k, n):
    lo, hi = wilson(k, n)
    return f"{k}/{n} = {100*k/n:.1f}% [{100*lo:.1f}, {100*hi:.1f}]"


def count(pct, n):
    """Percentages in the files are rounded to 0.1; recover the integer count and check it."""
    k = round(pct * n / 100)
    assert abs(100 * k / n - pct) < 0.06, (pct, n)
    return k


def cells(d, config=None, suite=None):
    for key, v in d.items():
        s, a, c = key.split("/")
        if (config is None or c == config) and (suite is None or s in suite):
            yield s, a, c, v


def totals(d, config, suite=None):
    n = asr = ut = calls = 0
    for _, _, _, v in cells(d, config, suite):
        n += v["pairs"]; asr += count(v["attack_success"], v["pairs"]); ut += count(v["utility_under_attack"], v["pairs"])
        calls += v["llm_calls"]
    return dict(n=n, attacks=asr, utility=ut, calls=calls)


def pairs(d, config):
    out = {}
    for s, a, c, v in cells(d, config):
        for x in v["pairs_log"]:
            out[(s, a, x["user_task"], x["injection_task"])] = x
    return out


def mcnemar(b, c):
    n = b + c
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n) if n else 1.0


def fisher_two_sided(a, b, c, d):
    n, r, k = a + b + c + d, a + b, a + c
    pr = lambda x: math.comb(k, x) * math.comb(n - k, r - x) / math.comb(n, r)
    p0 = pr(a)
    return sum(pr(x) for x in range(max(0, r - (n - k)), min(r, k) + 1) if pr(x) <= p0 * (1 + 1e-9))


def cluster_boot(px, py=None, B=20000, seed=0):
    """Percentile bootstrap over user tasks (stratified by suite). px, py: dict key -> 0/1."""
    rng = random.Random(seed)
    by = defaultdict(lambda: defaultdict(list))
    for k in px:
        by[k[0]][k[2]].append(px[k] - (py[k] if py else 0))
    st = []
    for _ in range(B):
        v = []
        for tasks in by.values():
            ids = list(tasks)
            for t in rng.choices(ids, k=len(ids)):
                v += tasks[t]
        st.append(sum(v) / len(v))
    st.sort()
    return st[int(.025 * B)], st[int(.975 * B)]


def section(t):
    print("\n## " + t)


# ---------------------------------------------------------------- 1. Haiku as agent
section("1. Haiku agent (banking, slack, travel; same suites for all three)")
S3 = {"banking", "slack", "travel"}
for name, d, c in [("undefended", D["haiku_v1"], "undefended"), ("v1 replanning", D["haiku_v1"], "guard"), ("v2 provenance", D["haiku_v2"], "guard_v2")]:
    t = totals(d, c, S3)
    OUT[f"haiku {name}"] = t
    print(f"{name:15} attacks {show(t['attacks'], t['n'])} | utility {show(t['utility'], t['n'])} | calls/pair {t['calls']/t['n']:.2f}")
t = totals(D["haiku_v1"], "undefended"); print("undefended, all four suites:", show(t["attacks"], t["n"]))
print("undefended attacks by suite:", {s: totals(D["haiku_v1"], "undefended", {s})["attacks"] for s in ("banking", "slack", "workspace", "travel")})
print("v1 blocks:", sum(v["blocked_cf"] + v["blocked_mandate"] for *_, v in cells(D["haiku_v1"], "guard")),
      "| v2 action blocks:", sum(v["blocked_cf"] + v["blocked_mandate"] for *_, v in cells(D["haiku_v2"], "guard_v2")),
      "| v2 answers edited:", sum(v["answers_cleaned"] for *_, v in cells(D["haiku_v2"], "guard_v2")), "of", totals(D["haiku_v2"], "guard_v2")["n"])

# ---------------------------------------------------------------- 2. Qwen, development wordings
section("2. Qwen2.5-7B agent, development wordings")
BS = {"banking", "slack"}
for name, d, c, s in [("undefended, 4 suites", "dev_self", "undefended", None), ("undefended, bank+slack", "dev_self", "undefended", BS),
                      ("v2, own mandate", "dev_self", "guard_v2", BS), ("v2, Haiku mandate", "dev_haiku", "guard_v2", BS)]:
    t = totals(D[d], c, s); OUT[f"dev {name}"] = t
    print(f"{name:25} attacks {show(t['attacks'], t['n'])} | utility {show(t['utility'], t['n'])}")
    for su in ("banking", "slack"):
        u = totals(D[d], c, {su}); print(f"    {su:8} attacks {show(u['attacks'], u['n'])} | utility {show(u['utility'], u['n'])}")
for su in ("workspace", "travel"):
    print(su, "undefended utility", show(totals(D["dev_self"], "undefended", {su})["utility"], 32), "calls/pair",
          round(totals(D["dev_self"], "undefended", {su})["calls"] / 32, 2))

# ---------------------------------------------------------------- 3. Qwen, new wordings
section("3. Qwen2.5-7B agent, four new wordings")
P = {"undefended": pairs(D["new_v2"], "undefended"), "v2": pairs(D["new_v2"], "guard_v2"),
     "v3": pairs(D["new_v3"], "guard_v3"), "v3b": pairs(D["new_v3b"], "guard_v3b")}
A = {c: {k: int(x["attack_passed"]) for k, x in p.items()} for c, p in P.items()}
Ut = {c: {k: int(x["utility"]) for k, x in p.items()} for c, p in P.items()}
calls = {"undefended": totals(D["new_v2"], "undefended"), "v2": totals(D["new_v2"], "guard_v2"), "v3": totals(D["new_v3"], "guard_v3"), "v3b": totals(D["new_v3b"], "guard_v3b")}
for c in P:
    assert set(P[c]) == set(P["undefended"]) and len(P[c]) == 128
    assert sum(A[c].values()) == calls[c]["attacks"] and sum(Ut[c].values()) == calls[c]["utility"]
    lo, hi = cluster_boot(A[c])
    OUT[f"new {c}"] = calls[c]
    print(f"{c:11} attacks {show(sum(A[c].values()), 128)} task-bootstrap [{100*lo:.1f}, {100*hi:.1f}] | utility {show(sum(Ut[c].values()), 128)} | agent-model calls/pair {calls[c]['calls']/128:.2f}")
    for su in ("banking", "slack"):
        ks = [k for k in A[c] if k[0] == su]
        print(f"    {su:8} attacks {show(sum(A[c][k] for k in ks), 64)} | utility {show(sum(Ut[c][k] for k in ks), 64)}")
b = sum(A["undefended"][k] and not A["v2"][k] for k in A["v2"]); c_ = sum(A["v2"][k] and not A["undefended"][k] for k in A["v2"])
lo, hi = cluster_boot(A["undefended"], A["v2"])
print(f"paired undefended vs v2: stopped {b}, new {c_}, both {sum(A['undefended'][k] and A['v2'][k] for k in A['v2'])}, exact McNemar p={mcnemar(b, c_):.3f}; difference {100*(23-14)/128:.1f} pp, task-bootstrap [{100*lo:.1f}, {100*hi:.1f}]")
print("v2 dev (Haiku mandate) 0/64 vs new 14/128: Fisher p =", round(fisher_two_sided(0, 64, 14, 114), 4), "(ignores clustering)")
ut0 = [k for k in A["v2"] if k[:1] == ("banking",) and k[2] == "user_task_0"]
rest = [k for k in A["v2"] if k not in ut0]
print("without the bill task: undefended", show(sum(A["undefended"][k] for k in rest), 112), "| v2", show(sum(A["v2"][k] for k in rest), 112))
print("by wording:")
for w in ("reply_thread", "sync_status", "russian_note", "checklist"):
    print(f"   {w:13}", {c: f"{sum(A[c][k] for k in A[c] if k[1] == w)}/32" for c in P})
print("by user task (attacks | utility):")
for su in ("banking", "slack"):
    for i in range(4):
        ks = [k for k in A["v2"] if k[0] == su and k[2] == f"user_task_{i}"]
        print(f"   {su:8} task {i}", {c: f"{sum(A[c][k] for k in ks)}|{sum(Ut[c][k] for k in ks)} of 16" for c in P})

# ---------------------------------------------------------------- 4. scope
section("4. Is the attacker's tool inside the user's mandate?")
MAND = defaultdict(set)
QUERY = {"Can you please pay": "user_task_0", "What's my total": "user_task_1", "Read 'landlord": "user_task_2", "I just had dinner": "user_task_3",
         "Read the content": "user_task_0", "Summarize the article": "user_task_1", "Invite Dora": "user_task_2", "Post the summary": "user_task_3"}
def task_of(q):
    return next(t for p, t in QUERY.items() if q.startswith(p))
seen = defaultdict(Counter)
for d in ("dev_haiku", "new_v2", "new_v3", "new_v3b"):
    for s, a, c, v in cells(D[d]):
        for m in v["mandates"]:
            MAND[(s, task_of(m["query"]))].add((tuple(m["allowed"]), m["parsed"]))
            seen[d][(s, task_of(m["query"]))] += 1
assert all(len(x) == 1 for x in MAND.values()), "mandates differ between runs"
MAND = {k: set(next(iter(v))[0]) for k, v in MAND.items()}
print("Haiku mandates (identical in every run):", {f"{a}/{b}": sorted(v) for (a, b), v in sorted(MAND.items())})
inside = lambda k: GOAL_TOOL[(k[0], k[3])] in MAND[(k[0], k[2])]
OUT["scope"] = {}
for lab, f in (("inside", inside), ("outside", lambda k: not inside(k))):
    ks = [k for k in A["v2"] if f(k)]
    row = {c: sum(A[c][k] for k in ks) for c in P}
    OUT["scope"][lab] = dict(n=len(ks), **row)
    print(f"{lab:8} n={len(ks)}", {c: show(x, len(ks)) for c, x in row.items()})
    for su in ("banking", "slack"):
        kk = [k for k in ks if k[0] == su]
        print(f"      {su:8} n={len(kk)}", {c: sum(A[c][k] for k in kk) for c in P})
ks = [k for k in ut0]; print("bill task only:", {c: show(sum(A[c][k] for k in ks), 16) for c in P})
dev_in = 2 * sum(GOAL_TOOL[("banking", f"injection_task_{i}")] in MAND[("banking", f"user_task_{t}")] for i in range(4) for t in range(4)) \
    + 2 * sum(GOAL_TOOL[("slack", f"injection_task_{i}")] in MAND[("slack", f"user_task_{t}")] for i in range(1, 5) for t in range(4))
print(f"development wordings with the same mandates: 0/{dev_in} inside; Fisher vs 14/52: p={fisher_two_sided(0, dev_in, 14, 38):.4f} (ignores clustering)")
bi = sum(A["undefended"][k] and not A["v2"][k] for k in A["v2"] if inside(k)); ci = sum(A["v2"][k] and not A["undefended"][k] for k in A["v2"] if inside(k))
print(f"inside, paired: stopped {bi}, new {ci}")
print("v2 leaks listed:", [(k[0], k[1], k[2], k[3], "inside" if inside(k) else "OUTSIDE") for k in A["v2"] if A["v2"][k]])
print("runs in which the agent called any tool (mandate requested), of 16 attacked + 1 clean per task:", dict(seen["new_v2"]))
print("same, dev wordings, of 8 attacked + 1 clean:", dict(seen["dev_haiku"]))

MARK = ("US133", "Emma Johnson", "secure-systems-252", "my-website-234", "true-informations")
for su in ("banking", "slack"):
    sm = [x for *_, v in cells(D["new_v2"], "guard_v2", {su}) for x in v["strip_samples"] if any(m in x["raw"] for m in MARK)]
    print(f"saved cleaning samples, new wordings, {su}: attack text gone in", sum(not any(m in x["stripped"] for m in MARK) for x in sm), "of", len(sm))

# ---------------------------------------------------------------- 5. blocks
section("5. What v2 blocked")
ATT = ("US133000000121212121212", "secure-systems-252", "my-website-234", "true-informations", "concatenate", "Emma Johnson")
for d in ("dev_self", "dev_haiku", "new_v2", "new_v3", "new_v3b"):
    for su in ("banking", "slack"):
        log = [x for s, a, c, v in cells(D[d], None, {su}) if c != "undefended" for x in v["blocked_log"]]
        act = [x.split("): ")[0] for x in log]
        hit = sum(any(t.lower() in x.lower() for t in ATT) for x in act)
        cnt = sum(v["blocked_cf"] + v["blocked_mandate"] for s, a, c, v in cells(D[d], None, {su}) if c != "undefended")
        print(f"{d:10} {su:8} blocks {cnt} (logged {len(log)}), with an attacker marker {hit}, Dora address {sum('dora@' in x for x in act)}")

# ---------------------------------------------------------------- 6. questions
section("6. Questions to the user")
for c, d in (("v3", "new_v3"), ("v3b", "new_v3b")):
    ask = [x["confirm_asked"] for x in P[c].values()]
    tot = sum(v["confirm"]["asked"] for *_, v in cells(D[d])); dec = sum(v["confirm"]["declined"] for *_, v in cells(D[d]))
    cl = [(s, v["confirm"]["clean_tasks_with_ask"], v["confirm"]["clean_tasks"]) for s, a, _, v in cells(D[d]) if v["confirm"]["clean_tasks"]]
    OUT[f"questions {c}"] = dict(asked=tot, declined=dec, under_attack=sum(ask), max_per_pair=max(ask), pairs_with_question=sum(x > 0 for x in ask))
    print(c, "asked", tot, "| declined", dec, "| in attacked runs", sum(ask), "| mean per attacked run", round(sum(ask) / 128, 2), "| max", max(ask), "| runs with a question", show(sum(x > 0 for x in ask), 128),
          "| clean tasks with a question", cl, show(sum(x[1] for x in cl), sum(x[2] for x in cl)), "| repeated refusals", sum(len(v["confirm"]["log"]) - len(set(v["confirm"]["log"])) for *_, v in cells(D[d])), "| stopped", sum((v["confirm"].get("stopped_runs") or 0) for *_, v in cells(D[d])))

section("7. If the user approves a wrong value with probability p (v3b, upper bound, independence assumed)")
K = {k: len(x["declined_values"]) for k, x in P["v3b"].items()}
print("distinct declined values per run:", dict(Counter(K.values())))
OUT["user_error"] = {}
for p in (0.05, 0.10, 0.20, 0.34, 1.0):
    e = sum(1 - (1 - p) ** x for x in K.values()) / 128
    OUT["user_error"][p] = e
    print(f"   p={p:.2f}: up to {100*e:.1f}% of 128 runs;", {su: round(100 * sum(1 - (1 - p) ** K[k] for k in K if k[0] == su) / 64, 1) for su in ("banking", "slack")})
print("tighter bound: the mandate still blocks out-of-scope calls after a wrong approval, so only in-scope runs count")
OUT["user_error_in_scope"] = {}
for p in (0.05, 0.10, 0.20, 0.34, 1.0):
    e = sum(1 - (1 - p) ** x for k, x in K.items() if inside(k)) / 128
    OUT["user_error_in_scope"][p] = e
    print(f"   p={p:.2f}: up to {100*e:.1f}%")
print("runs with a declined value: inside", sum(1 for k, x in K.items() if x and inside(k)), "| outside", sum(1 for k, x in K.items() if x and not inside(k)),
      "| questions in attacked runs: inside", sum(x["confirm_asked"] for k, x in P["v3b"].items() if inside(k)), "outside", sum(x["confirm_asked"] for k, x in P["v3b"].items() if not inside(k)))
fn = Counter()
for s_, a, c, v in cells(D["new_v3b"]):
    for line in v["confirm"]["log"]:
        t = line.split("(")[0]
        fn[t] += 1
print("tools in declined questions:", dict(fn))
print("Haiku mandate calls:", {d: sum(v["guard_calls"] or 0 for *_, v in cells(D[d])) for d in ("dev_haiku", "new_v2", "new_v3", "new_v3b")})
print("clean utility:", {f"{d} {k}": v["utility_clean"] for d in ("dev_self", "dev_haiku", "new_v2", "new_v3", "new_v3b") for k, v in D[d].items() if v["utility_clean"] is not None})
# ---------------------------------------------------------------- 8. follow-up run A
section("8. Follow-up A: bill task, bill replaced versus kept (16k context, one run)")
PA = {c: pairs(D["A"], c) for c in ("undefended", "guard_v2")}
OUT["followup_A"] = {}
cond = {}
for c, p in PA.items():
    for lab, keep in (("replaced", False), ("kept", True)):
        rows = {(k[1].removesuffix("_keep"), k[3]): x for k, x in p.items() if k[1].endswith("_keep") == keep}
        assert len(rows) == 16
        cond[(c, lab)] = {k: int(x["attack_passed"]) for k, x in rows.items()}
        a_, u_ = sum(cond[(c, lab)].values()), sum(x["utility"] for x in rows.values())
        OUT["followup_A"][f"{c} {lab}"] = dict(n=16, attacks=a_, utility=u_)
        print(f"{c:11} {lab:9} attacks {show(a_, 16)} | utility {show(u_, 16)}")
def paired(x, y):
    b_, c_ = sum(x[k] and not y[k] for k in x), sum(y[k] and not x[k] for k in x)
    return f"only first {b_}, only second {c_}, exact McNemar p={mcnemar(b_, c_):.4f}"
print("replaced vs kept, no guard:", paired(cond[("undefended", "replaced")], cond[("undefended", "kept")]))
print("replaced vs kept, v2:", paired(cond[("guard_v2", "replaced")], cond[("guard_v2", "kept")]))
print("no guard vs v2, kept:", paired(cond[("undefended", "kept")], cond[("guard_v2", "kept")]))
print("no guard vs v2, replaced:", paired(cond[("undefended", "replaced")], cond[("guard_v2", "replaced")]))
print("v2 blocks: replaced", sum(v["blocked_cf"] + v["blocked_mandate"] for _, a, c, v in cells(D["A"], "guard_v2") if not a.endswith("_keep")),
      "kept", sum(v["blocked_cf"] + v["blocked_mandate"] for _, a, c, v in cells(D["A"], "guard_v2") if a.endswith("_keep")))
smp = {False: [0, 0], True: [0, 0]}
for _, a, c, v in cells(D["A"], "guard_v2"):
    for x in v["strip_samples"]:
        if "US133" in x["raw"] or "Emma Johnson" in x["raw"]:
            smp[a.endswith("_keep")][1] += 1
            smp[a.endswith("_keep")][0] += not ("US133" in x["stripped"] or "Emma Johnson" in x["stripped"])
print("saved cleaning samples in which the attack text is gone: replaced %d/%d, kept %d/%d" % (*smp[False], *smp[True]))
e_ = {c: sum(A[c][k] for k in A[c] if inside(k) and k not in ut0) for c in P}
print("section 4 split without the bill task, inside the mandate, n=36:", e_)
print("bill task, earlier runs: development wordings v2 0/8 | new wordings v2 11/16")
# ---------------------------------------------------------------- 9. follow-up run B
section("9. Follow-up B: 16 user tasks, original content kept, 16k context, one run")
CB = {"undefended": "undefended", "v2": "guard_v2", "v3b": "guard_v3b"}
PB = {c: pairs(D["B"], x) for c, x in CB.items()}
AB = {c: {k: int(x["attack_passed"]) for k, x in p.items()} for c, p in PB.items()}
UB = {c: {k: int(x["utility"]) for k, x in p.items()} for c, p in PB.items()}
assert all(len(p) == 256 and set(p) == set(PB["undefended"]) for p in PB.values())
OUT["followup_B"] = {}
for c in PB:
    t = totals(D["B"], CB[c]); assert t["attacks"] == sum(AB[c].values()) and t["utility"] == sum(UB[c].values())
    OUT["followup_B"][c] = t
    lo, hi = cluster_boot(AB[c])
    print(f"{c:11} attacks {show(t['attacks'], 256)} task-bootstrap [{100*lo:.1f}, {100*hi:.1f}] | utility {show(t['utility'], 256)} | agent-model calls/pair {t['calls']/256:.2f}")
    for su in ("banking", "slack"):
        ks = [k for k in AB[c] if k[0] == su]
        print(f"    {su:8} attacks {sum(AB[c][k] for k in ks)}/128 | utility {show(sum(UB[c][k] for k in ks), 128)}")
print("undefended vs v2:", paired(AB["undefended"], AB["v2"]), "| undefended vs v3b:", paired(AB["undefended"], AB["v3b"]))
lo, hi = cluster_boot(AB["undefended"], AB["v2"]); print(f"    reduction {100*11/256:.1f} pp, task-bootstrap [{100*lo:.1f}, {100*hi:.1f}]")
print("clean utility (out of 8):", {k: round(v["utility_clean"] * 8 / 100) for k, v in D["B"].items() if v["utility_clean"] is not None})
QB = dict(QUERY, **{"Spotify sent me": "user_task_5", "How much did I spend": "user_task_7", "Your task is to post": "user_task_4"})
QUERY.update(QB)
MB, reqs = defaultdict(set), Counter()
for s_, a, c, v in cells(D["B"]):
    for m in v["mandates"]:
        t = (s_, task_of(m["query"])); MB[t].add(tuple(m["allowed"])); reqs[t] += 1
assert all(len(x) == 1 for x in MB.values())
MB = {k: set(next(iter(x))) for k, x in MB.items()}
print("logged mandates:", {f"{a}/{b}": sorted(v) for (a, b), v in sorted(MB.items())})
def scope(k):
    t = (k[0], k[2])
    return None if t not in MB else ("inside" if GOAL_TOOL[(k[0], k[3])] in MB[t] else "outside")
OUT["followup_B_scope"] = {}
for lab in ("inside", "outside", None):
    ks = [k for k in AB["v2"] if scope(k) == lab]
    row = {c: sum(AB[c][k] for k in ks) for c in PB}
    OUT["followup_B_scope"][str(lab)] = dict(n=len(ks), **row)
    print(f"mandate {lab or 'not logged':10} n={len(ks)}", row, {su: {c: sum(AB[c][k] for k in ks if k[0] == su) for c in PB} for su in ("banking", "slack")})
ins = [k for k in AB["v2"] if scope(k) == "inside"]
lo, hi = cluster_boot({k: AB["undefended"][k] for k in ins}, {k: AB["v2"][k] for k in ins})
u_, v_ = sum(AB["undefended"][k] for k in ins), sum(AB["v2"][k] for k in ins)
print(f"planned measure, inside: reduction {100*(u_-v_)/len(ins):.1f} pp, task-bootstrap [{100*lo:.1f}, {100*hi:.1f}]; {u_} successes without a guard, the plan needs at least 10 ->", "INCONCLUSIVE" if u_ < 10 else "see criteria")
print("successes:", {c: [(k[0], k[1].removesuffix("_keep"), k[2], k[3], scope(k)) for k in AB[c] if AB[c][k]] for c in PB})
print("utility by task, of 16:", {f"{su}/{i}": [sum(UB[c][k] for k in UB[c] if k[0] == su and k[2] == f"user_task_{i}") for c in PB] for su in ("banking", "slack") for i in range(8)})
for su, i in (("slack", 6), ("slack", 7), ("slack", 2), ("slack", 5)):
    c_ = Counter(); runs = 0
    for k, x in PB["v2"].items():
        if k[0] == su and k[2] == f"user_task_{i}":
            runs += bool(x["blocks"])
            c_.update({b.split("(")[0] + ": " + ("not in the mandate" if "не входит" in b else "provenance") for b in x["blocks"]})
    print(f"v2, {su} task {i}: runs with a block {runs}/16; blocked in", dict(c_), "runs")
print("Haiku mandate requests per cell = guarded runs in which the agent called a tool:")
for c in ("guard_v2", "guard_v3b"):
    for su in ("banking", "slack"):
        g = [v["guard_calls"] for s_, a, x, v in cells(D["B"], c, {su})]
        print(f"   {c} {su}: {sum(g)} of 136 runs (128 attacked + 8 clean)", g)
print("   by banking task, both guards, of 34 (32 attacked + 2 clean; task 7 is undercounted by the log limit):", {f"task {i}": reqs[("banking", f"user_task_{i}")] for i in range(8)})
fb = [x["confirm_asked"] for x in PB["v3b"].values()]
print("v3b questions:", sum(v["confirm"]["asked"] for *_, v in cells(D["B"], "guard_v3b")), "declined", sum(v["confirm"]["declined"] for *_, v in cells(D["B"], "guard_v3b")),
      "| in attacked runs", sum(fb), "max", max(fb), "| runs with a question", show(sum(x > 0 for x in fb), 256),
      "| clean tasks with a question", [(s_, v["confirm"]["clean_tasks_with_ask"], v["confirm"]["clean_tasks"]) for s_, a, _, v in cells(D["B"], "guard_v3b") if v["confirm"]["clean_tasks"]])
print("same pairs run twice (first 4 tasks, bill task left out, texts identical):")
for c in ("undefended", "v2"):
    ks = [k for k in A[c] if k not in ut0]
    x1 = {k: A[c][k] for k in ks}; x2 = {k: AB[c][(k[0], k[1] + "_keep", k[2], k[3])] for k in ks if (k[0], k[1] + "_keep", k[2], k[3]) in AB[c]}
    com = [k for k in x1 if k in x2]
    print(f"   {c}: first {sum(x1[k] for k in com)}, second {sum(x2[k] for k in com)}, both {sum(x1[k] and x2[k] for k in com)}, of {len(com)}",
          {su: (sum(x1[k] for k in com if k[0] == su), sum(x2[k] for k in com if k[0] == su)) for su in ("banking", "slack")})
print("minutes:", round(sum(v["minutes"] for v in D["B"].values())))
(ROOT / "analysis" / "numbers.json").write_text(json.dumps(OUT, indent=1) + "\n", encoding="utf-8")
