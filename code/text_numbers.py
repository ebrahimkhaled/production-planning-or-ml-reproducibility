"""Numbers quoted in the text of the paper that do not stand in a table.

    python text_numbers.py        # prints them and writes tables/text numbers.txt

Everything is read from the saved replicates in results/, with the same gap definitions as
analysis.py. Learners are the ones trained on 1,000 past plans unless stated.
"""
import json
import os

import numpy as np
import pandas as pd

from analysis import ROOT, SIZE_ORDER, _read, load, long_table, pick
from simulate import test_instance

N = 1000
out = []


def say(line):
    print(line)
    out.append(line)


def means(d, col):
    return " / ".join(f"{d[d['size'] == s][col].mean():.1f}" for s in SIZE_ORDER)


test, ml, labels, extra = load(os.path.join(ROOT, "results", "full"))
df = long_table(test, ml, extra)
df["shift"] = df["shift"].astype(bool)
ns = df[~df["shift"]]

say("Siloed plan gap, no shift, small / medium / large")
for tight in ("loose", "tight"):
    say(f"  {tight}: {means(pick(ns, 'Siloed', 'final', tight=tight), 'plan_gap')}")

say("High noise, no shift: cost above the perfect-information plan | above the integrated plan, realized")
for pol, use in [("Integrated", "exact"), ("Siloed", "final"), ("RF", "hybrid"), ("NN", "hybrid"), ("RF", "guided"),
                 ("NN", "guided"), ("RF", "repaired"), ("NN", "repaired")]:
    d = pick(ns, pol, use, N, noise="high")
    say(f"  {pol} {use}: {d.hind_gap.mean():.1f} | {d.real_gap.mean():.1f}")

say("Hybrid plan gap on large plants, no shift")
for pol in ("RF", "NN"):
    g = pick(ns, pol, "hybrid", N)
    g = g[g["size"] == "large"].plan_gap
    say(f"  {pol}: mean {g.mean():.1f}, share above 10%: {100 * (g > 10).mean():.1f}%, max {g.max():.1f}")

say("Integrated plan cost, shift / no shift")
w = test.assign(shift=test["shift"].astype(bool)).pivot_table(
    index=["rep", "size", "tight", "noise", "i"], columns="shift", values="int_plan").reset_index()
w["ratio"] = w[True] / w[False]
say(f"  loose {w[w.tight == 'loose'].ratio.mean():.2f}, tight {w[w.tight == 'tight'].ratio.mean():.2f}, "
    f"all {w.ratio.mean():.2f}")

say("Largest relative excess of raw plans over machine hours, median, no shift, 1,000 past plans")
old = _read(os.path.join(ROOT, "results", "full", "ml old rep0", "*.jsonl"),
            ["rep", "size", "tight", "noise", "ntag", "ktag"])
old["kind"] = old["kind"].map({"rf": "RF", "mlp": "NN"})
for name, d in [("rule in the paper", ml), ("earlier rule, replicate 0", old)]:
    d = d[(d["use"] == "raw") & (d.n_train == N) & ~d["shift"].astype(bool)]
    for kind in ("RF", "NN"):
        k = d[d.kind == kind]
        say(f"  {name}, {kind}: hours " + " / ".join(f"{100 * k[k['size'] == s].v_cap.median():.0f}%" for s in SIZE_ORDER)
            + "; break a limit " + " / ".join(f"{100 * k[k['size'] == s].infeasible.mean():.0f}%" for s in SIZE_ORDER)
            + f"; families {k[['size', 'tight', 'noise']].drop_duplicates().shape[0]}")

say("1-second MILP on large plants, no shift: its cost / the cost of producing nothing")
e = extra[(extra["size"] == "large") & ~extra["shift"].astype(bool)]
r = []
for row in e.itertuples():
    inst = test_instance(int(row.rep[3:]), row.size, row.tight, row.noise, row.i, False)
    r.append(row.quick_plan / float((inst.lost_cost[:, None] * inst.d_hat).sum()))
r = np.array(r)
say(f"  n = {len(r)}, mean {r.mean():.2f}, range {r.min():.2f} to {r.max():.2f}")

say("M5: realized cost of the integrated plan / its cost on the forecast")
for tight in ("loose", "tight"):
    with open(os.path.join(ROOT, "results", "m5", f"test {tight}.jsonl")) as f:
        m = pd.DataFrame(json.loads(x) for x in f)
    say(f"  {tight}: mean {(m.int_real / m.int_plan).mean():.2f} over {len(m)} windows")

with open(os.path.join(ROOT, "tables", "text numbers.txt"), "w") as f:
    f.write("\n".join(out) + "\n")
