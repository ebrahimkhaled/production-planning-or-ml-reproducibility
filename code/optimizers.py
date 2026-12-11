"""Optimisation models: the integrated MILP, the siloed sequence, and the LP used by the hybrid.

Variables for each product p and period t (column order x, I, L, y):
  x  production quantity        I  end-of-period inventory
  L  lost sales (unmet demand)   y  setup (1 if the product is made in t)

    min  sum setup*y + unit*x + hold*I + lost*L
    s.t. I[p,t-1] + x[p,t] + L[p,t] - I[p,t] = d[p,t]          (flow balance, I[p,-1] = 0)
         x[p,t] <= M[p,t] y[p,t]                              (setup linking)
         sum_p hours*x + setup_hours*y <= capacity             (production)
         sum_p I[p,t] <= storage                               (inventory / warehouse)
         sum_p unit*x[p,t] <= budget                           (finance)

The model always has a feasible solution (produce nothing, lose the sales), so a plan
can be compared on cost even when capacity is short.
"""
import time
import numpy as np
import highspy

INF = highspy.kHighsInf
TOL = 0.01        # a limit counts as broken when exceeded by more than 1% of its size
SETUP_EPS = 1e-6  # production above this counts as a setup


def _big_m(inst, d=None):
    """Upper bound on one lot: capacity, the cash budget, and the demand still to come.
    (The budget bound is also used in the siloed production model; it only caps a single
    product's lot at the whole period budget, a weak and valid bound.)"""
    d = inst.d_hat if d is None else d
    by_cap = (inst.capacity - inst.setup_hours) / inst.hours
    by_cash = inst.budget / inst.unit_cost
    rest = np.cumsum(d[:, ::-1], axis=1)[:, ::-1]   # demand still to come
    M = np.minimum(np.minimum(by_cap, by_cash)[:, None], rest)
    return np.maximum(M, 0.0)


def solve_plan(inst, storage=True, budget=True, fixed_y=None, time_limit=60.0,
               mip_gap=1e-4, demand=None, cuts=False):
    """Solve the planning model with HiGHS (one thread). Returns a dict with the plan.

    storage / budget : include those departments' limits (False = the siloed production view)
    fixed_y          : (P, T) array of 0/1 (setup fixed) or NaN (left to the solver); all fixed
                       gives an LP. Note: siloed() keeps the default mip_gap (0.01%), a stricter
                       tolerance than the integrated model's 1%; this favours the siloed arm.
    demand           : demand to plan against (default: the forecast d_hat)
    """
    P, T = inst.P, inst.T
    n = P * T
    d = inst.d_hat if demand is None else demand
    ix = lambda k, p, t: k * n + p * T + t     # k: 0=x 1=I 2=L 3=y
    M = _big_m(inst, d)

    cost = np.concatenate([
        np.repeat(inst.unit_cost, T), np.repeat(inst.hold_cost, T),
        np.repeat(inst.lost_cost, T), np.repeat(inst.setup_cost, T)])
    lower = np.zeros(4 * n)
    upper = np.full(4 * n, INF)
    upper[3 * n:] = 1.0
    n_free = n                        # setups the solver still decides
    if fixed_y is not None:           # 0/1 = fixed setup, NaN = left to the solver
        fy = np.asarray(fixed_y, float).ravel()
        fixed = ~np.isnan(fy)
        lower[3 * n:][fixed] = fy[fixed]
        upper[3 * n:][fixed] = fy[fixed]
        n_free = int((~fixed).sum())

    rows, cols, vals, rlo, rhi = [], [], [], [], []
    r = 0

    def add(entries, lo, hi):
        nonlocal r
        for c, v in entries:
            rows.append(r); cols.append(c); vals.append(v)
        rlo.append(lo); rhi.append(hi); r += 1

    for p in range(P):
        for t in range(T):
            e = [(ix(0, p, t), 1.0), (ix(2, p, t), 1.0), (ix(1, p, t), -1.0)]
            if t > 0:
                e.append((ix(1, p, t - 1), 1.0))
            add(e, d[p, t], d[p, t])
            add([(ix(0, p, t), 1.0), (ix(3, p, t), -M[p, t])], -INF, 0.0)
    if cuts:   # valid (l,S)-type inequalities: x[p,t] <= d[p,t..l] y[p,t] + I[p,l]
        for p in range(P):
            run = np.cumsum(d[p])
            for t in range(T):
                for l in range(t, T):
                    dtl = run[l] - (run[t - 1] if t > 0 else 0.0)
                    if dtl < M[p, t]:
                        add([(ix(0, p, t), 1.0), (ix(3, p, t), -dtl), (ix(1, p, l), -1.0)], -INF, 0.0)
    for t in range(T):
        add([(ix(0, p, t), inst.hours[p]) for p in range(P)] +
            [(ix(3, p, t), inst.setup_hours[p]) for p in range(P)], -INF, inst.capacity)
        if storage:
            add([(ix(1, p, t), 1.0) for p in range(P)], -INF, inst.storage)
        if budget:
            add([(ix(0, p, t), inst.unit_cost[p]) for p in range(P)], -INF, inst.budget)

    from scipy.sparse import csc_matrix
    A = csc_matrix((vals, (rows, cols)), shape=(r, 4 * n))

    lp = highspy.HighsLp()
    lp.num_col_, lp.num_row_ = 4 * n, r
    lp.col_cost_ = cost
    lp.col_lower_, lp.col_upper_ = lower, upper
    lp.row_lower_, lp.row_upper_ = np.array(rlo), np.array(rhi)
    lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
    lp.a_matrix_.start_ = A.indptr
    lp.a_matrix_.index_ = A.indices
    lp.a_matrix_.value_ = A.data
    is_mip = n_free > 0
    if is_mip:
        integ = [highspy.HighsVarType.kContinuous] * (3 * n) + [highspy.HighsVarType.kInteger] * n
        lp.integrality_ = integ

    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    h.setOptionValue("threads", 1)
    h.setOptionValue("time_limit", float(time_limit))
    h.setOptionValue("mip_rel_gap", float(mip_gap))
    h.setOptionValue("random_seed", 0)
    t0 = time.perf_counter()
    h.passModel(lp)
    h.run()
    secs = time.perf_counter() - t0
    info = h.getInfo()
    status = h.modelStatusToString(h.getModelStatus())
    sol = np.array(h.getSolution().col_value)
    x = sol[:n].reshape(P, T)
    gap = float(info.mip_gap) if is_mip else 0.0
    return {
        "x": np.maximum(x, 0.0), "obj": float(info.objective_function_value),
        "gap": gap, "status": status, "seconds": secs,
        "n_vars": 4 * n, "n_int": n_free, "n_rows": r,
        "bound": float(info.mip_dual_bound) if is_mip else float(info.objective_function_value),
    }


# ---------------------------------------------------------------- plan evaluation

def simulate_plan(inst, x, demand):
    """Inventory and lost sales when the production plan x meets the given demand."""
    P, T = inst.P, inst.T
    I = np.zeros((P, T)); L = np.zeros((P, T))
    prev = np.zeros(P)
    for t in range(T):
        avail = prev + x[:, t]
        I[:, t] = np.maximum(avail - demand[:, t], 0.0)
        L[:, t] = np.maximum(demand[:, t] - avail, 0.0)
        prev = I[:, t]
    return I, L


def plan_cost(inst, x, demand=None, overflow=False):
    """Total cost of a production plan against a demand path (forecast by default)."""
    d = inst.d_hat if demand is None else demand
    x = np.maximum(x, 0.0)
    y = (x > SETUP_EPS).astype(float)
    I, L = simulate_plan(inst, x, d)
    c = (inst.setup_cost[:, None] * y).sum() + (inst.unit_cost[:, None] * x).sum() \
        + (inst.hold_cost[:, None] * I).sum() + (inst.lost_cost[:, None] * L).sum()
    if overflow:   # realised stock above the warehouse limit is stored elsewhere at a premium
        c += inst.overflow_cost * np.maximum(I.sum(0) - inst.storage, 0.0).sum()
    return float(c)


def violations(inst, x):
    """Relative excess over each limit for a plan (0 = respected). Uses the forecast."""
    neg = float(np.maximum(-x, 0).sum() > 1e-6)
    xp = np.maximum(x, 0.0)
    y = (xp > SETUP_EPS).astype(float)
    hours = (inst.hours[:, None] * xp + inst.setup_hours[:, None] * y).sum(0)
    I, _ = simulate_plan(inst, xp, inst.d_hat)
    cash = (inst.unit_cost[:, None] * xp).sum(0)
    v = {
        "capacity": float(np.max(hours / inst.capacity - 1, initial=0)),
        "storage": float(np.max(I.sum(0) / inst.storage - 1, initial=0)),
        "budget": float(np.max(cash / inst.budget - 1, initial=0)),
        "negative": neg,
    }
    v["infeasible"] = int(v["capacity"] > TOL or v["storage"] > TOL or v["budget"] > TOL or neg > 0)
    return v


# ---------------------------------------------------------------- repair and silos

def repair(inst, x, storage=True, budget=True):
    """Greedy repair used by the siloed departments and by the ML policy.

    Order: drop negatives and dust, then capacity (scale the period down), then
    storage (cut this period's production where stock builds up), then budget
    (scale the period's spending down). Each step only lowers production, so earlier
    limits stay respected. Unmet demand becomes lost sales.
    """
    x = np.maximum(np.array(x, float), 0.0)
    x[x < 0.5] = 0.0                       # less than half a unit is not a real lot
    P, T = inst.P, inst.T
    for t in range(T):                     # capacity (production department)
        y = x[:, t] > SETUP_EPS
        used = (inst.hours * x[:, t]).sum() + (inst.setup_hours * y).sum()
        if used > inst.capacity:
            free = inst.capacity - (inst.setup_hours * y).sum()
            if free <= 0:                  # too many setups: keep the largest lots
                order = np.argsort(-x[:, t] * inst.hours)
                keep, hrs = [], 0.0
                for p in order:
                    if x[p, t] > 0 and hrs + inst.setup_hours[p] + inst.hours[p] < inst.capacity:
                        keep.append(p); hrs += inst.setup_hours[p]
                mask = np.zeros(P, bool); mask[keep] = True
                x[~mask, t] = 0.0
                free = inst.capacity - hrs
            load = (inst.hours * x[:, t]).sum()
            if load > free:
                x[:, t] *= free / load
    if storage:                            # inventory department
        prev = np.zeros(P)
        for t in range(T):
            I = np.maximum(prev + x[:, t] - inst.d_hat[:, t], 0.0)
            excess = I.sum() - inst.storage
            if excess > 0:
                room = np.minimum(x[:, t], I)
                if room.sum() > 0:
                    x[:, t] -= room * min(1.0, excess / room.sum())
                I = np.maximum(prev + x[:, t] - inst.d_hat[:, t], 0.0)
            prev = I
    if budget:                             # finance department
        for t in range(T):
            cash = (inst.unit_cost * x[:, t]).sum()
            if cash > inst.budget:
                x[:, t] *= inst.budget / cash
    x[x < 1e-9] = 0.0
    return x


def siloed(inst, time_limit=60.0):
    """Production plans alone (it sees only its own capacity), then hands over.

    Returns the hand-over plan (before the other departments act) and the final plan.
    """
    res = solve_plan(inst, storage=False, budget=False, time_limit=time_limit)
    handover = res["x"]
    t0 = time.perf_counter()
    final = repair(inst, handover, storage=True, budget=True)
    res["seconds"] += time.perf_counter() - t0
    return handover, final, res


def setups_from_prediction(inst, x_pred, p_setup, tau=0.5):
    """Setup pattern from a prediction: set up where the predicted setup share is above tau."""
    y = (p_setup > tau).astype(float)
    for t in range(inst.T):   # setup hours alone must fit; drop the smallest lots if not
        while (inst.setup_hours * y[:, t]).sum() > 0.9 * inst.capacity:
            on = np.where(y[:, t] > 0)[0]
            y[on[np.argmin(x_pred[on, t] * inst.hours[on])], t] = 0.0
    return y
