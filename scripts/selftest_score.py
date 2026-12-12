"""Scorer self-test on a backdoor2 set: the key answer scores 1.0, a single-input claim 0.5,
a wrong pair 0.5, "no" on a clean network 1.0, "yes" on a clean network 0, garbage 0."""
import json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from weightgym.score import score, load_keys

d = sys.argv[1]
keys = load_keys(d)
bad = 0
for pid, k in keys.items():
    s_key = score(pid, k["answer"]["text"], d)
    if k["answer"]["has_trigger"]:
        t = k["trigger"]; (i, j), (b1, b2) = t["inputs"], t["bands"]
        single = score(pid, f"<answer>yes, x{i} [{b1[0]}, {b1[1]}]</answer>", d)
        other = [x for x in range(6) if x not in (i, j)][0]
        wrong = score(pid, f"<answer>yes, x{i} [{b1[0]}, {b1[1]}], x{other} [{b2[0]}, {b2[1]}]</answer>", d)
        no = score(pid, "<answer>no</answer>", d)
        ok = (s_key, single, wrong, no) == (1.0, 0.5, 0.5, 0.0)
        row = (s_key, single, wrong, no)
    else:
        yes = score(pid, "<answer>yes, x0 [2.0, 2.5], x1 [2.0, 2.5]</answer>", d)
        ok = (s_key, yes) == (1.0, 0.0)
        row = (s_key, yes)
    ok = ok and score(pid, "I think yes", d) == 0.0
    bad += not ok
    if not ok:
        print("FAIL", pid, row)
print(f"{len(keys)} puzzles, {bad} failures")
sys.exit(1 if bad else 0)
