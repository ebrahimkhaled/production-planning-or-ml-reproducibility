"""Data-generating process: random production-planning instances.

One instance is a plant that makes P products over T periods. It has
  - a demand forecast d_hat[p, t] (what the planner sees),
  - the realised demand d_real[p, t] (what actually happens),
  - capacity per period (machine hours, setups use hours too),
  - storage space shared by all products,
  - a cash budget per period for production spending,
  - costs: setup, unit production, holding, lost sales.

Factors of the simulation study:
  size       : "small" (4 x 6), "medium" (10 x 12), "large" (25 x 24)
  tightness  : "loose" or "tight" (capacity, storage and budget together)
  noise      : "low" or "high" (spread of demand around its seasonal pattern,
               and of realised demand around the forecast)
  shift      : False (test plants look like training plants) or True
               (demand grew 25% and became more seasonal; the plant did not grow)
"""
from dataclasses import dataclass, asdict
import numpy as np

SIZES = {"small": (4, 6), "medium": (10, 12), "large": (25, 24)}
UTIL = {"loose": 0.65, "tight": 0.90}      # target share of capacity used by average demand
STORAGE = {"loose": 1.5, "tight": 0.6}     # storage, in periods of average total demand
BUDGET = {"loose": 1.6, "tight": 1.1}      # cash budget, in multiples of average spending
NOISE = {"low": 0.10, "high": 0.35}        # log-scale standard deviation
SHIFT_LEVEL, SHIFT_AMPLITUDE = 1.25, 0.50  # demand level and seasonal amplitude under shift
BASE_AMPLITUDE = 0.30


@dataclass
class Instance:
    P: int
    T: int
    d_hat: np.ndarray      # (P, T) forecast
    d_real: np.ndarray     # (P, T) realised demand
    setup_cost: np.ndarray  # (P,)
    unit_cost: np.ndarray   # (P,)
    hold_cost: np.ndarray   # (P,)
    lost_cost: np.ndarray   # (P,)
    hours: np.ndarray       # (P,) machine hours per unit
    setup_hours: np.ndarray  # (P,)
    capacity: float         # hours per period
    storage: float          # units, all products together
    budget: float           # cash per period
    overflow_cost: float    # per unit of storage overflow when realised demand is short

    def to_dict(self):
        out = asdict(self)
        return {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in out.items()}


def make_instance(rng, size, tightness, noise, shift=False):
    P, T = SIZES[size]
    sigma = NOISE[noise]

    # Plant and cost structure (drawn first, so that the plant does not depend on the shift).
    mu = rng.uniform(20, 100, P)
    phase = rng.uniform(0, 1, P)
    setup_cost = rng.uniform(200, 800, P)
    unit_cost = rng.uniform(5, 15, P)
    hold_cost = unit_cost * rng.uniform(0.05, 0.15, P)
    lost_cost = unit_cost * rng.uniform(3, 5, P)
    hours = rng.uniform(0.5, 1.5, P)
    setup_hours = rng.uniform(5, 15, P)
    eps = rng.standard_normal((P, T))
    eta = rng.standard_normal((P, T))

    # The plant is sized for the normal demand pattern.
    tt = np.arange(T)
    season0 = 1 + BASE_AMPLITUDE * np.sin(2 * np.pi * (tt[None, :] / 12 + phase[:, None]))
    mean0 = mu[:, None] * season0
    avg_hours = (hours[:, None] * mean0).sum(0).mean() + setup_hours.sum() * 0.5
    capacity = avg_hours / UTIL[tightness]
    storage = STORAGE[tightness] * mean0.sum(0).mean()
    budget = BUDGET[tightness] * (unit_cost[:, None] * mean0).sum(0).mean()

    # Demand actually faced.
    level, amp = (SHIFT_LEVEL, SHIFT_AMPLITUDE) if shift else (1.0, BASE_AMPLITUDE)
    season = 1 + amp * np.sin(2 * np.pi * (tt[None, :] / 12 + phase[:, None]))
    mean = level * mu[:, None] * season
    d_hat = mean * np.exp(sigma * eps - sigma ** 2 / 2)
    d_real = d_hat * np.exp(sigma * eta - sigma ** 2 / 2)

    return Instance(P, T, d_hat, d_real, setup_cost, unit_cost, hold_cost, lost_cost,
                    hours, setup_hours, float(capacity), float(storage), float(budget),
                    float(3 * hold_cost.mean()))


def features(inst):
    """Flat feature vector the ML policy sees: forecast, plant limits and costs."""
    return np.concatenate([
        inst.d_hat.ravel(),
        [inst.capacity, inst.storage, inst.budget],
        inst.setup_cost, inst.unit_cost, inst.hold_cost, inst.lost_cost,
        inst.hours, inst.setup_hours,
    ])


def seed_for(*parts):
    """Stable integer seed from labels, so every replicate can be rebuilt on its own."""
    import hashlib
    h = hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()
    return int(h[:15], 16)
