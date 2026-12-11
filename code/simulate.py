"""Run the Monte Carlo study. Every replicate is written to disk as soon as it is done,
so the run can be stopped and restarted at any point (finished work is skipped).

Stages (run in this order; each one resumes on its own):
  labels : past plants with their integrated-MILP plans (training data for the ML policies)
  test   : new plants solved by the integrated MILP and by the siloed sequence
  ml     : ML policies trained on 100 / 300 / 1000 past plans, applied to the test plants
  extra  : two extra benchmarks: the integrated MILP stopped after
           1 second (a fast OR rival), and the plan made with perfect knowledge of the
           realised demand (the best any plan could do on realised cost)

Usage
  python simulate.py --pilot            # small pilot into results/pilot
  python simulate.py --reps 0 1 2       # full run into results/full
  python simulate.py --reps 0 --stage labels
"""
import os
# one maths thread per worker: otherwise each process reserves ~1.5 GB for 24 BLAS threads
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse
import json
import os
import sys
import time
from itertools import product
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dgp import SIZES, make_instance, seed_for                      # noqa: E402
from optimizers import solve_plan, siloed, plan_cost, violations     # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TIGHT, NOISE = ["loose", "tight"], ["low", "high"]
MIP_GAP, TIME_LIMIT = 0.01, 20.0
GOOD = ("Optimal", "Time limit reached")

CONFIG = {
    "full": {"n_train": [100, 300, 1000], "n_test": 100, "out": "full"},
    "pilot": {"n_train": [50, 100, 200], "n_test": 20, "out": "pilot"},
}


def cells():
    return list(product(SIZES, TIGHT, NOISE))


def train_instance(rep, size, tight, noise, i):
    rng = np.random.default_rng(seed_for("train", rep, size, tight, noise, i))
    return make_instance(rng, size, tight, noise, shift=False)


def test_instance(rep, size, tight, noise, i, shift):
    # same seed for both shift levels: the same plant, before and after demand moved
    rng = np.random.default_rng(seed_for("test", rep, size, tight, noise, i))
    return make_instance(rng, size, tight, noise, shift=shift)


# ------------------------------------------------------------------ workers

def work_label(task):
    rep, size, tight, noise, i = task
    inst = train_instance(rep, size, tight, noise, i)
    r = solve_plan(inst, time_limit=TIME_LIMIT, mip_gap=MIP_GAP)
    if r["status"] not in GOOD:          # e.g. "Memory limit reached": redo it on resume
        return None
    return {"i": i, "x": np.round(r["x"].ravel(), 4).tolist(), "obj": r["obj"],
            "gap": r["gap"], "seconds": r["seconds"], "status": r["status"]}


def work_test(task):
    rep, size, tight, noise, i, shift = task
    inst = test_instance(rep, size, tight, noise, i, shift)
    r = solve_plan(inst, time_limit=TIME_LIMIT, mip_gap=MIP_GAP)
    hand, final, rs = siloed(inst, time_limit=TIME_LIMIT)
    if r["status"] not in GOOD or rs["status"] not in GOOD:
        return None
    vh = violations(inst, hand)
    vf = violations(inst, final)
    vi = violations(inst, r["x"])
    return {
        "i": i, "shift": shift,
        "int_plan": plan_cost(inst, r["x"]), "int_obj": r["obj"], "int_bound": r["bound"],
        "int_gap": r["gap"], "int_sec": r["seconds"], "int_status": r["status"],
        "int_real": plan_cost(inst, r["x"], inst.d_real, overflow=True),
        "int_infeasible": vi["infeasible"],
        "n_vars": r["n_vars"], "n_int": r["n_int"], "n_rows": r["n_rows"],
        "silo_plan": plan_cost(inst, final), "silo_real": plan_cost(inst, final, inst.d_real, overflow=True),
        "silo_sec": rs["seconds"], "silo_gap": rs["gap"], "silo_infeasible": vf["infeasible"],
        "hand_infeasible": vh["infeasible"], "hand_cap": vh["capacity"],
        "hand_sto": vh["storage"], "hand_bud": vh["budget"],
        "hand_plan": plan_cost(inst, hand),
    }


def work_extra(task):
    rep, size, tight, noise, i, shift = task
    inst = test_instance(rep, size, tight, noise, i, shift)
    q = solve_plan(inst, time_limit=1.0, mip_gap=MIP_GAP)
    h = solve_plan(inst, time_limit=TIME_LIMIT, mip_gap=MIP_GAP, demand=inst.d_real)
    if q["status"] not in GOOD or h["status"] not in GOOD:
        return None
    vq = violations(inst, q["x"])
    return {"i": i, "shift": shift,
            "quick_plan": plan_cost(inst, q["x"]),
            "quick_real": plan_cost(inst, q["x"], inst.d_real, overflow=True),
            "quick_gap": q["gap"], "quick_sec": q["seconds"], "quick_infeasible": vq["infeasible"],
            "hind_real": plan_cost(inst, h["x"], inst.d_real, overflow=True), "hind_gap": h["gap"]}


def work_ml(task):
    from policies import Policy, use_prediction
    rep, size, tight, noise, n_train, kind, n_test, label_file = task
    labels = {}
    with open(label_file) as f:
        for line in f:
            rec = json.loads(line)
            labels[rec["i"]] = rec["x"]
    ids = sorted(labels)[:n_train]     # the first n_train past plants (a failed solve is skipped)
    train = [train_instance(rep, size, tight, noise, i) for i in ids]
    pol = Policy(kind, seed=seed_for("ml", rep, size, tight, noise, n_train, kind) % 2**31)
    pol.fit(train, [labels[i] for i in ids])
    out = []
    for shift in (False, True):
        for i in range(n_test):
            inst = test_instance(rep, size, tight, noise, i, shift)
            x_pred, p_setup, sec = pol.predict(inst)
            for use, (x, extra) in use_prediction(inst, x_pred, p_setup, pol.tau, guided=(n_train == 1000)).items():
                v = violations(inst, x)
                out.append({
                    "i": i, "shift": shift, "kind": kind, "n_train": n_train, "use": use,
                    "plan": plan_cost(inst, x), "real": plan_cost(inst, x, inst.d_real, overflow=True),
                    "infeasible": v["infeasible"], "v_cap": v["capacity"], "v_sto": v["storage"],
                    "v_bud": v["budget"], "neg": v["negative"], "sec": sec + extra,
                    "train_sec": pol.train_seconds, "tau": pol.tau,
                })
    return task[:6], out


# ------------------------------------------------------------------ resumable driver

def done_ids(path, key="i", extra=None):
    if not os.path.exists(path):
        return set()
    got = set()
    with open(path) as f:
        for line in f:
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:      # a half-written last line after a crash
                continue
            got.add((rec[key], rec[extra]) if extra else rec[key])
    return got


class _safe:
    """Wrap a worker so that one out-of-memory solve does not stop the whole run."""
    def __init__(self, fn):
        self.fn = fn

    def __call__(self, task):
        try:
            return self.fn(task)
        except MemoryError:
            return None


def run_pool(tasks, fn, writer, workers):
    if not tasks:
        return
    t0 = time.time()
    with Pool(workers, maxtasksperchild=50) as pool:
        for k, res in enumerate(pool.imap_unordered(_safe(fn), tasks, chunksize=1), 1):
            if res is not None:      # None = the worker ran out of memory; resume redoes it
                writer(res)
            if k % 50 == 0 or k == len(tasks):
                print(f"  {k}/{len(tasks)}  {time.time() - t0:.0f}s", flush=True)


def stage_labels(rep, cfg, out, workers):
    nmax = max(cfg["n_train"])
    for size, tight, noise in cells():
        path = os.path.join(out, "labels", f"rep{rep} {size} {tight} {noise}.jsonl")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        have = done_ids(path)
        tasks = [(rep, size, tight, noise, i) for i in range(nmax) if i not in have]
        print(f"labels rep{rep} {size} {tight} {noise}: {len(tasks)} to do", flush=True)
        with open(path, "a") as f:
            def w(res):
                f.write(json.dumps(res) + "\n"); f.flush()
            run_pool(tasks, work_label, w, workers)


def stage_test(rep, cfg, out, workers):
    for size, tight, noise in cells():
        path = os.path.join(out, "test", f"rep{rep} {size} {tight} {noise}.jsonl")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        have = done_ids(path, "i", "shift")
        tasks = [(rep, size, tight, noise, i, s) for i in range(cfg["n_test"])
                 for s in (False, True) if (i, s) not in have]
        print(f"test rep{rep} {size} {tight} {noise}: {len(tasks)} to do", flush=True)
        with open(path, "a") as f:
            def w(res):
                f.write(json.dumps(res) + "\n"); f.flush()
            run_pool(tasks, work_test, w, workers)


def stage_extra(rep, cfg, out, workers):
    for size, tight, noise in cells():
        path = os.path.join(out, "extra", f"rep{rep} {size} {tight} {noise}.jsonl")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        have = done_ids(path, "i", "shift")
        tasks = [(rep, size, tight, noise, i, s) for i in range(cfg["n_test"])
                 for s in (False, True) if (i, s) not in have]
        print(f"extra rep{rep} {size} {tight} {noise}: {len(tasks)} to do", flush=True)
        with open(path, "a") as f:
            def w(res):
                f.write(json.dumps(res) + "\n"); f.flush()
            run_pool(tasks, work_extra, w, workers)


def stage_ml(rep, cfg, out, workers):
    d = os.path.join(out, "ml")
    os.makedirs(d, exist_ok=True)
    tasks = []
    for size, tight, noise in cells():
        label_file = os.path.join(out, "labels", f"rep{rep} {size} {tight} {noise}.jsonl")
        for n, kind in product(cfg["n_train"], ["rf", "mlp"]):
            name = os.path.join(d, f"rep{rep} {size} {tight} {noise} n{n} {kind}.jsonl")
            if not os.path.exists(name):
                tasks.append((rep, size, tight, noise, n, kind, cfg["n_test"], label_file))
    # big jobs first, so the pool does not end on one long task
    tasks.sort(key=lambda t: (-list(SIZES).index(t[1]), -t[4]))
    print(f"ml rep{rep}: {len(tasks)} training jobs to do", flush=True)

    def w(res):
        key, recs = res
        rep_, size, tight, noise, n, kind = key
        name = os.path.join(d, f"rep{rep_} {size} {tight} {noise} n{n} {kind}.jsonl")
        tmp = name + ".tmp"
        with open(tmp, "w") as f:
            for r in recs:
                f.write(json.dumps(r) + "\n")
        os.replace(tmp, name)
    run_pool(tasks, work_ml, w, workers)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--reps", type=int, nargs="+", default=[0])
    ap.add_argument("--stage", choices=["labels", "test", "ml", "extra", "all"], default="all")
    ap.add_argument("--workers", type=int, default=14)
    a = ap.parse_args()
    cfg = CONFIG["pilot" if a.pilot else "full"]
    out = os.path.join(ROOT, "results", cfg["out"])
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "config.json"), "w") as f:
        json.dump({**cfg, "mip_gap": MIP_GAP, "time_limit": TIME_LIMIT, "sizes": SIZES}, f, indent=1)
    for rep in a.reps:
        if a.stage in ("labels", "all"):
            stage_labels(rep, cfg, out, a.workers)
        if a.stage in ("test", "all"):
            stage_test(rep, cfg, out, a.workers)
        if a.stage in ("ml", "all"):
            stage_ml(rep, cfg, out, a.workers)
        if a.stage in ("extra", "all"):
            stage_extra(rep, cfg, out, a.workers)
    print("finished", flush=True)
