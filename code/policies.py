"""Machine-learned decision policies.

A policy learns the map  (forecast, plant limits, costs) -> production plan  from past
instances whose plans were found by the integrated MILP. Two learners:
  rf  : random forest (multi-output regression)
  mlp : small neural network, two hidden layers of 128 units

Product-level learning. A plan for P products is learned one product at a time: one training
row per (past instance, product). The row describes the product (its demand path in units of its
own mean, its costs and hours relative to the plant) and the plant around it (the load that all
products put on capacity in each period, and the size of the warehouse and the budget relative
to demand). Apart from the log of the mean demand, all features are ratios, so most keep their meaning when demand grows. This gives the
learner P times more rows than instances and is what a careful analyst would do; learning the
whole plan as one long vector was tried in the pilot and was clearly worse.

The learner predicts the product's decision for every period: the quantity x[p, t] (in periods
of mean demand) and the setup y[p, t] (a 0/1 target, so its prediction is a share). A setup is
predicted when the share is above a threshold tau. Because a missed setup loses sales and an extra
setup only costs a setup, tau is tuned: the learner is fitted on 80% of the past instances, tau is
chosen from {0.2, 0.3, 0.4, 0.5} by the cost of the hybrid plan on the other 20%, and the learner
is then refitted on all past instances.

Three ways to use a prediction:
  raw      : the predicted decision as it is: the quantity where a setup is predicted, rounded
             to whole units (checked for broken limits)
  repaired : the same greedy repair the siloed departments use
  hybrid   : the prediction only chooses the setups; an LP then sets the quantities
             (predicting setups and letting the solver finish follows Yilmaz and
             Buyuktahtakin, 2024)
"""
import time
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

from optimizers import repair, setups_from_prediction, solve_plan, plan_cost, SETUP_EPS

TAUS = (0.2, 0.3, 0.4, 0.5)


def product_rows(inst):
    """Feature matrix (P, k): one row per product, all features scale-free."""
    m = inst.d_hat.mean(1)                                   # mean demand per product
    load = (inst.hours[:, None] * inst.d_hat).sum(0) / inst.capacity          # (T,)
    tot_d, tot_cash = m.sum(), (inst.unit_cost * m).sum()
    hours_share = inst.hours * m / (inst.hours * m).sum()
    plant = np.concatenate([load, [inst.storage / tot_d, inst.budget / tot_cash,
                                   inst.setup_hours.sum() / inst.capacity]])
    rows = []
    for p in range(inst.P):
        own = [np.log(m[p]),
               inst.setup_cost[p] / (inst.unit_cost[p] * m[p]),
               inst.hold_cost[p] / inst.unit_cost[p], inst.lost_cost[p] / inst.unit_cost[p],
               inst.hours[p] * m[p] / inst.capacity, inst.setup_hours[p] / inst.capacity,
               inst.unit_cost[p] * m[p] / inst.budget, hours_share[p],
               inst.setup_cost[p] / (inst.hold_cost[p] * m[p])]     # natural cycle in periods
        rows.append(np.concatenate([inst.d_hat[p] / m[p], own, plant]))
    return np.array(rows)


def make_xy(instances, plans):
    X, Y = [], []
    for i, x in zip(instances, plans):
        x = np.asarray(x).reshape(i.P, i.T)
        m = i.d_hat.mean(1, keepdims=True)
        X.append(product_rows(i))
        Y.append(np.hstack([x / m, (x > SETUP_EPS).astype(float)]))
    return np.vstack(X), np.vstack(Y)


class Policy:
    def __init__(self, kind, seed=0):
        self.kind = kind
        self.seed = seed
        self.tau = 0.5

    def _new_model(self):
        if self.kind == "rf":
            return RandomForestRegressor(n_estimators=200, min_samples_leaf=3, max_features=0.5,
                                         n_jobs=1, random_state=self.seed)
        if self.kind == "mlp":
            return MLPRegressor(hidden_layer_sizes=(128, 128), alpha=1e-3, learning_rate_init=1e-3,
                                max_iter=1000, early_stopping=True, validation_fraction=0.15,
                                n_iter_no_change=20, random_state=self.seed)
        raise ValueError(self.kind)

    def _fit(self, instances, plans):
        X, Y = make_xy(instances, plans)
        self.sx = StandardScaler().fit(X)
        self.sy = StandardScaler().fit(Y)
        self.model = self._new_model()
        if self.kind == "mlp":
            self.model.fit(self.sx.transform(X), self.sy.transform(Y))
        else:
            self.model.fit(self.sx.transform(X), Y)

    def fit(self, instances, plans):
        t0 = time.perf_counter()
        n = len(instances)
        cut = int(round(0.8 * n))
        self._fit(instances[:cut], plans[:cut])          # tune the setup threshold on held-out plants
        held = instances[cut:]
        costs = {tau: 0.0 for tau in TAUS}
        for inst in held:
            x_pred, p_set, _ = self.predict(inst)
            for tau in TAUS:
                y = setups_from_prediction(inst, x_pred, p_set, tau)
                costs[tau] += plan_cost(inst, solve_plan(inst, fixed_y=y)["x"])
        self.tau = min(TAUS, key=lambda t: costs[t])
        self._fit(instances, plans)                       # final learner on all past plants
        self.train_seconds = time.perf_counter() - t0
        return self

    def predict(self, inst):
        """Predicted quantities (P, T), setup shares (P, T) and the seconds it took."""
        t0 = time.perf_counter()
        y = self.model.predict(self.sx.transform(product_rows(inst)))
        if self.kind == "mlp":
            y = self.sy.inverse_transform(y)
        T = inst.T
        x = y[:, :T] * inst.d_hat.mean(1, keepdims=True)
        p = y[:, T:]
        return x, p, time.perf_counter() - t0


def use_prediction(inst, x_pred, p_setup, tau, guided=True):
    """The four uses of one prediction. Returns plans and the seconds each needed
    (from the prediction onwards; building the solver model in Python is not counted)."""
    t0 = time.perf_counter()
    # the predicted quantity is an average over plants with and without a setup, so the lot
    # given a setup is about quantity / setup share
    lot = np.maximum(x_pred, 0.0) / np.maximum(p_setup, 0.05)
    raw = np.round(lot) * (p_setup > tau)
    t_raw = time.perf_counter() - t0
    out = {"raw": (raw, t_raw)}
    t0 = time.perf_counter()
    out["repaired"] = (repair(inst, raw), t_raw + time.perf_counter() - t0)
    t0 = time.perf_counter()
    y = setups_from_prediction(inst, x_pred, p_setup, tau)
    t_y = time.perf_counter() - t0
    lp = solve_plan(inst, fixed_y=y, time_limit=20.0)
    out["hybrid"] = (lp["x"], t_y + lp["seconds"])
    if not guided:
        return out
    # guided: fix only the confident setups (share > 0.8 -> 1, < 0.2 -> 0); the MILP decides
    # the rest under the same 1% / 20 s rule as the integrated model
    t0 = time.perf_counter()
    ones = setups_from_prediction(inst, x_pred, p_setup, 0.8)
    fy = np.full(p_setup.shape, np.nan)
    fy[p_setup < 0.2] = 0.0
    fy[ones > 0] = 1.0
    t_g = time.perf_counter() - t0
    g = solve_plan(inst, fixed_y=fy, time_limit=20.0, mip_gap=0.01)
    out["guided"] = (g["x"], t_g + g["seconds"])
    return out
