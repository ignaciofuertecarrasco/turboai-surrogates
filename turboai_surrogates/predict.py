"""Query the phase 1 surrogates: forward prediction or operating-point search.

Forward prediction (loss, exit angle, mass flow, Zweifel with standard deviations, and the Mach
distribution)::

    python -m turboai_surrogates.predict --P0 1.6e5 --T0 420 --M2is 0.9 --alpha 5

Inverse problem: find the operating point that meets target values, e.g. a mass flow and a loss
at a given T0::

    python -m turboai_surrogates.predict --inverse --target-mdot 4.5 --target-zeta 0.05 --T0 420

The search minimises the squared relative mismatch plus a small penalty on the predictive
variance (keeps the answer where the surrogate is confident), with L-BFGS-B from 40 random
starts in the normalised input box. The output ends with a ``RESULT_JSON`` line.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
from scipy.optimize import minimize

from turboai_surrogates import RESULTS
from turboai.dataset.phase1_campaign import BOUNDS


def load_models(models_dir):
    d = Path(models_dir)
    gps = {p.stem[3:]: joblib.load(p) for p in d.glob("gp_*.joblib")}
    pod = joblib.load(d / "podgp_mis.joblib") if (d / "podgp_mis.joblib").exists() else None
    return gps, pod


def predict(x, gps, pod=None):
    """x = [P0, T0, M2is, alpha]. Returns means, standard deviations and the inference time."""
    t = time.perf_counter()
    out = {}
    for k, gp in gps.items():
        m, s = gp.predict(np.array([x]))
        out[k] = {"mean": float(m[0]), "std": float(s[0])}
    if pod is not None:
        Y, S = pod.predict(np.array([x]))
        n = Y.shape[1] // 2
        out["Mis_SS_peak"] = float(Y[0, :n].max())
        out["Mis_curve"] = {"SS": Y[0, :n].round(4).tolist(), "PS": Y[0, n:].round(4).tolist(),
                            "std_max": float(S.max())}
    out["inference_ms"] = round(1e3 * (time.perf_counter() - t), 2)
    return out


def inverse(targets, gps, fixed=None, n_starts=40, seed=0, uncertainty_weight=0.1):
    """Operating point whose predictions match ``targets`` (dict output name -> value).

    ``fixed`` pins some inputs (e.g. {"T0": 420}). Inputs are optimised in [0, 1]^4.
    """
    keys = list(BOUNDS)
    lo = np.array([BOUNDS[k][0] for k in keys])
    hi = np.array([BOUNDS[k][1] for k in keys])
    fixed = fixed or {}
    scale = {k: max(abs(v), 1e-3) for k, v in targets.items()}

    def to_x(u):
        x = lo + np.clip(u, 0, 1) * (hi - lo)
        for k, v in fixed.items():
            x[keys.index(k)] = v
        return x

    def objective(u):
        x = to_x(u)
        J = 0.0
        for k, v in targets.items():
            m, s = gps[k].predict(np.array([x]))
            J += ((m[0] - v) / scale[k]) ** 2 + uncertainty_weight * (s[0] / scale[k]) ** 2
        return J

    rng = np.random.default_rng(seed)
    best = None
    for u0 in rng.random((n_starts, len(keys))):
        r = minimize(objective, u0, method="L-BFGS-B", bounds=[(0, 1)] * len(keys))
        if best is None or r.fun < best.fun:
            best = r
    x = to_x(best.x)
    return {"operating_point": dict(zip(keys, map(float, x))), "objective": float(best.fun),
            "prediction": predict(x, gps)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Phase 1 surrogate queries.")
    ap.add_argument("--P0", type=float)
    ap.add_argument("--T0", type=float)
    ap.add_argument("--M2is", type=float)
    ap.add_argument("--alpha", type=float, default=0.0)
    ap.add_argument("--models", default=str(RESULTS / "models"))
    ap.add_argument("--inverse", action="store_true")
    ap.add_argument("--target-zeta", type=float)
    ap.add_argument("--target-alpha2", type=float)
    ap.add_argument("--target-mdot", type=float)
    ap.add_argument("--target-zweifel", type=float)
    a = ap.parse_args()
    gps, pod = load_models(a.models)
    if a.inverse:
        targets = {k: v for k, v in (("zeta", a.target_zeta), ("alpha2_deg", a.target_alpha2),
                                     ("mdot_per_m", a.target_mdot), ("zweifel", a.target_zweifel)) if v is not None}
        fixed = {k: v for k, v in (("P0", a.P0), ("T0", a.T0), ("M2is", a.M2is)) if v is not None}
        res = inverse(targets, gps, fixed)
    else:
        res = predict([a.P0, a.T0, a.M2is, a.alpha], gps, pod)
    print("RESULT_JSON " + json.dumps(res))
