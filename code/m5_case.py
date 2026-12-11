"""Plasmode case study: real weekly demand from the M5 competition (Walmart), synthetic plant.

Demand is real: weekly unit sales of FOODS items in one Walmart store (CA_3, the largest).
The plant is synthetic: we imagine a plant that makes 10 of these items, with capacity, storage
and a budget sized on the item's past demand (training years), and costs drawn as in the
simulation. The planner forecasts each item by the mean of its last 8 weeks and plans the next
12 weeks. Past windows (2011 to early 2015) train the ML policies; the last 60 weeks are the test.
The test therefore carries the real drift in demand between those years: nothing is shifted by us.

Data: sales_train_evaluation.csv and calendar.csv from the public M5 data set, in the folder named by
the environment variable M5_DATA (default D:/Data/M5).
Usage: python m5_case.py   (resumable; writes results/m5/)
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import json
import os
import sys
from itertools import product

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dgp import Instance, UTIL, STORAGE, BUDGET, seed_for                 # noqa: E402
from optimizers import solve_plan, siloed, plan_cost, violations          # noqa: E402
from simulate import run_pool, done_ids, ROOT, MIP_GAP, TIME_LIMIT, GOOD        # noqa: E402

DATA = os.environ.get("M5_DATA", "D:/Data/M5")
STORE, CAT = "CA_3", "FOODS"
N_ITEMS_POOL, N_GROUPS, P, T = 300, 20, 10, 12
MA_WINDOW, TRAIN_STEP, TEST_STEP, TEST_WEEKS = 8, 2, 4, 60
OUT = os.path.join(ROOT, "results", "m5")


def weekly_sales():
    cache = os.path.join(DATA, f"weekly {STORE} {CAT}.csv")
    if os.path.exists(cache):
        return pd.read_csv(cache, index_col=0)
    cal = pd.read_csv(os.path.join(DATA, "calendar.csv"))
    parts = []   # read in chunks: the full file does not fit in memory next to the workers
    for chunk in pd.read_csv(os.path.join(DATA, "sales_train_evaluation.csv"), chunksize=2000):
        parts.append(chunk[(chunk.store_id == STORE) & (chunk.cat_id == CAT)])
    sales = pd.concat(parts)
    days = [c for c in sales.columns if c.startswith("d_")]
    # this copy of the calendar has no "d" column; row k is day d_(k+1) (starts 2011-01-29)
    wk = cal["wm_yr_wk"].values[[int(c[2:]) - 1 for c in days]]
    m = sales[days].values
    weeks, counts = np.unique(wk, return_counts=True)
    full = weeks[counts == 7]
    W = np.stack([m[:, wk == w].sum(1) for w in full], axis=1)
    df = pd.DataFrame(W, index=sales.item_id.values, columns=full)
    df.to_csv(cache)
    return df


def groups(df):
    top = df.sum(1).sort_values(ascending=False).index[:N_ITEMS_POOL]
    rng = np.random.default_rng(seed_for("m5groups"))
    return [list(rng.choice(top, P, replace=False)) for _ in range(N_GROUPS)]


def windows(n_weeks):
    test_start = n_weeks - TEST_WEEKS
    train = list(range(MA_WINDOW, test_start - T + 1, TRAIN_STEP))
    test = list(range(test_start, n_weeks - T + 1, TEST_STEP))
    return train, test, test_start


def build(D, g, origin, tightness, test_start):
    """Instance for group g (rows of D = its 10 items), planning weeks origin..origin+11."""
    rng = np.random.default_rng(seed_for("m5plant", g))
    setup_cost = rng.uniform(200, 800, P)
    unit_cost = rng.uniform(5, 15, P)
    hold_cost = unit_cost * rng.uniform(0.05, 0.15, P)
    lost_cost = unit_cost * rng.uniform(3, 5, P)
    hours = rng.uniform(0.5, 1.5, P)
    setup_hours = rng.uniform(5, 15, P) * (D[:, :test_start].mean() / 60.0)  # scale to volume
    hist = D[:, :test_start].astype(float)                 # the plant is sized on the past
    mean0 = hist.mean(1)
    capacity = ((hours * mean0).sum() + setup_hours.sum() * 0.5) / UTIL[tightness]
    storage = STORAGE[tightness] * mean0.sum()
    budget = BUDGET[tightness] * (unit_cost * mean0).sum()
    past = D[:, origin - MA_WINDOW:origin].astype(float)
    d_hat = np.repeat(np.maximum(past.mean(1, keepdims=True), 1.0), T, axis=1)
    d_real = D[:, origin:origin + T].astype(float)
    return Instance(P, T, d_hat, d_real, setup_cost, unit_cost, hold_cost, lost_cost, hours,
                    setup_hours, float(capacity), float(storage), float(budget),
                    float(3 * hold_cost.mean()))


_STATE = {}


def _data():
    if "groups" not in _STATE:
        df = weekly_sales()
        _STATE["groups"] = [df.loc[gr].values for gr in groups(df)]
        _STATE["n_weeks"] = df.shape[1]
    return _STATE


def instance(g, origin, tightness):
    s = _data()
    _, _, test_start = windows(s["n_weeks"])
    return build(s["groups"][g], g, origin, tightness, test_start)


def work_label(task):
    g, origin, tightness = task
    inst = instance(g, origin, tightness)
    r = solve_plan(inst, time_limit=TIME_LIMIT, mip_gap=MIP_GAP)
    if r["status"] not in GOOD:
        return None
    return {"g": g, "origin": origin, "id": f"{g}-{origin}", "x": np.round(r["x"].ravel(), 4).tolist(),
            "obj": r["obj"], "gap": r["gap"], "seconds": r["seconds"]}


def work_test(task):
    g, origin, tightness = task
    inst = instance(g, origin, tightness)
    r = solve_plan(inst, time_limit=TIME_LIMIT, mip_gap=MIP_GAP)
    hand, final, rs = siloed(inst, time_limit=TIME_LIMIT)
    if r["status"] not in GOOD or rs["status"] not in GOOD:
        return None
    vh = violations(inst, hand)
    fe = np.abs(inst.d_hat - inst.d_real).sum() / inst.d_real.sum()
    return {"g": g, "origin": origin, "id": f"{g}-{origin}",
            "int_plan": plan_cost(inst, r["x"]), "int_real": plan_cost(inst, r["x"], inst.d_real, True),
            "int_gap": r["gap"], "int_sec": r["seconds"],
            "silo_plan": plan_cost(inst, final), "silo_real": plan_cost(inst, final, inst.d_real, True),
            "silo_sec": rs["seconds"], "hand_infeasible": vh["infeasible"], "forecast_wape": fe}


def work_ml(task):
    from policies import Policy, use_prediction
    kind, tightness, label_file, test_ids = task
    recs = [json.loads(line) for line in open(label_file)]
    train = [instance(r["g"], r["origin"], tightness) for r in recs]
    pol = Policy(kind, seed=seed_for("m5ml", kind, tightness) % 2**31).fit(train, [r["x"] for r in recs])
    out = []
    for g, origin in test_ids:
        inst = instance(g, origin, tightness)
        x_pred, p_setup, sec = pol.predict(inst)
        for use, (x, extra) in use_prediction(inst, x_pred, p_setup, pol.tau).items():
            v = violations(inst, x)
            out.append({"g": g, "origin": origin, "kind": kind, "use": use,
                        "plan": plan_cost(inst, x), "real": plan_cost(inst, x, inst.d_real, True),
                        "infeasible": v["infeasible"], "sec": sec + extra,
                        "train_sec": pol.train_seconds})
    return (kind, tightness), out


def main(workers):
    os.makedirs(OUT, exist_ok=True)
    s = _data()
    train_o, test_o, test_start = windows(s["n_weeks"])
    print(f"weeks {s['n_weeks']}, train windows {len(train_o)}, test windows {len(test_o)}", flush=True)
    for tightness in ("loose", "tight"):
        for stage, origins, fn in (("labels", train_o, work_label), ("test", test_o, work_test)):
            path = os.path.join(OUT, f"{stage} {tightness}.jsonl")
            have = done_ids(path, "id")
            tasks = [(g, o, tightness) for g, o in product(range(N_GROUPS), origins)
                     if f"{g}-{o}" not in have]
            print(f"m5 {stage} {tightness}: {len(tasks)} to do", flush=True)
            with open(path, "a") as f:
                run_pool(tasks, fn, lambda res: (f.write(json.dumps(res) + "\n"), f.flush()), workers)
        test_ids = list(product(range(N_GROUPS), test_o))
        jobs = [(k, tightness, os.path.join(OUT, f"labels {tightness}.jsonl"), test_ids)
                for k in ("rf", "mlp")
                if not os.path.exists(os.path.join(OUT, f"ml {tightness} {k}.jsonl"))]

        def w(res):
            (kind, tg), recs = res
            name = os.path.join(OUT, f"ml {tg} {kind}.jsonl")
            with open(name + ".tmp", "w") as f:
                for r in recs:
                    f.write(json.dumps(r) + "\n")
            os.replace(name + ".tmp", name)
        run_pool(jobs, work_ml, w, min(workers, 2))
    print("finished", flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 14)
