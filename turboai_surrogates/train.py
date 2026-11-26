"""Train and evaluate the phase 1 surrogates (fixed geometry, varying operating conditions).

Steps:

1. Load the collected data set and drop unconverged cases (|mass imbalance| > 0.5 %).
2. One ScalarGP per output: loss, exit angle, mass flow, Zweifel. Test-set metrics: R2, mean
   and max absolute error, coverage of the 95 % interval.
3. Mach distribution with POD-GP and with an MLP ensemble; the first member of the ensemble is
   also exported to ONNX.
4. Active learning experiment: starting from 8 random cases, add the case where the GP is most
   uncertain (vs a random case) and track the test error. Repeated for 3 seeds.
5. Input relevance from the ARD length scales.

Usage::

    python -m turboai_surrogates.train data/bc_v1.npz --out results
    python -m turboai_surrogates.train data/bc_v1.npz --out results --replot   # figures only

Outputs: metrics.json, parity.png, mis_test_cases.png, active_learning.png, sensitivity.png,
models/*.joblib, mis_mlp.onnx.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from turboai.ml import plots  # noqa: E402
from turboai.ml.surrogates import MLPConfig, MLPEnsemble, PODGP, ScalarGP, coverage, r2  # noqa: E402
from turboai_surrogates import RESULTS  # noqa: E402

TARGETS = ["zeta", "alpha2_deg", "mdot_per_m", "zweifel"]
FEATURE_NAMES = ["M2is", "log10 Re2", "alpha_in", "T0"]


def load(npz, max_imbalance=0.005):
    d = np.load(npz, allow_pickle=True)
    X, Y, names = d["X"], d["Y"], [str(n) for n in d["Y_names"]]
    Mis = np.c_[d["Mis_SS"], d["Mis_PS"]]
    ok = np.isfinite(Y).all(1) & np.isfinite(Mis).all(1)
    ok &= np.abs(Y[:, names.index("mass_imbalance")]) < max_imbalance
    print(f"{ok.sum()}/{len(ok)} converged cases kept (|mass imbalance| < {max_imbalance})")
    tr, te = ok & (d["split"] == "train"), ok & (d["split"] == "test")
    return d, X, Y, names, Mis, tr, te


def active_learning_study(X, y, tr, te, n0=8, n_max=64, seeds=3):
    """Test RMSE of y versus training-set size for uncertainty sampling and random sampling."""
    pool = np.where(tr)[0]
    n_max = min(len(pool), n_max)

    def one_run(strategy, seed):
        rng = np.random.default_rng(seed)
        chosen = list(rng.choice(pool, n0, replace=False))
        curve = []
        while len(chosen) <= n_max:
            gp = ScalarGP().fit(X[chosen], y[chosen])
            rmse = float(np.sqrt(np.mean((gp.predict(X[te], False) - y[te]) ** 2)))
            curve.append((len(chosen), rmse))
            rest = np.setdiff1d(pool, chosen)
            if len(rest) == 0:
                break
            if strategy == "active":                 # largest predictive standard deviation
                _, s = gp.predict(X[rest])
                chosen.append(int(rest[np.argmax(s)]))
            else:
                chosen.append(int(rng.choice(rest)))
        return np.array(curve)

    return ([one_run("active", s) for s in range(seeds)], [one_run("random", s) for s in range(seeds)])


def train(npz, out):
    """Fit all models, save them to out/models and the test metrics to out/metrics.json."""
    out = Path(out)
    (out / "models").mkdir(parents=True, exist_ok=True)
    d, X, Y, names, Mis, tr, te = load(npz)
    metrics = {"n_train": int(tr.sum()), "n_test": int(te.sum()), "scalars": {}, "mis": {}}

    # 1. scalar Gaussian processes
    for k in TARGETS:
        j, s = names.index(k), plots.SCALE.get(k, 1.0)
        gp = ScalarGP().fit(X[tr], Y[tr, j])
        joblib.dump(gp, out / "models" / f"gp_{k}.joblib")
        m, sd = gp.predict(X[te])
        err = np.abs(Y[te, j] - m) * s
        metrics["scalars"][k] = dict(r2=r2(Y[te, j], m), mae=float(err.mean()), max_err=float(err.max()),
                                     coverage95=coverage(Y[te, j], m, sd),
                                     length_scales=[float(v) for v in gp.length_scales()])

    # 2. Mach distribution
    pod = PODGP(n_modes=min(8, int(tr.sum()) - 1)).fit(X[tr], Mis[tr])
    mlp = MLPEnsemble(MLPConfig()).fit(X[tr], Mis[tr])
    joblib.dump(pod, out / "models" / "podgp_mis.joblib")
    joblib.dump(mlp, out / "models" / "mlp_mis.joblib")
    for name, model in (("POD-GP", pod), ("MLP-ensemble", mlp)):
        e = np.abs(model.predict(X[te])[0] - Mis[te])
        metrics["mis"][name] = dict(mae=float(e.mean()), p95=float(np.percentile(e, 95)), max=float(e.max()),
                                    r2=r2(Mis[te], model.predict(X[te])[0]))
    metrics["mis"]["pod_energy"] = [float(v) for v in pod.energy]
    try:
        mlp.export_onnx(str(out / "mis_mlp.onnx"))
    except Exception as e:  # noqa: BLE001  - ONNX is optional
        print("ONNX export skipped:", e)

    # 3. active learning
    active, random = active_learning_study(X, Y[:, names.index("zeta")], tr, te)
    metrics["active_learning"] = {"active": [r.tolist() for r in active], "random": [r.tolist() for r in random]}

    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps({k: v for k, v in metrics.items() if k != "active_learning"}, indent=2))


def figures(npz, out):
    """Draw every figure from the saved models and metrics (no training)."""
    out = Path(out)
    d, X, Y, names, Mis, tr, te = load(npz)
    metrics = json.loads((out / "metrics.json").read_text())
    gps = {k: joblib.load(out / "models" / f"gp_{k}.joblib") for k in TARGETS}
    pod = joblib.load(out / "models" / "podgp_mis.joblib")
    mlp = joblib.load(out / "models" / "mlp_mis.joblib")

    truth, pred, std, r2s = {}, {}, {}, {}
    for k, gp in gps.items():
        j = names.index(k)
        pred[k], std[k] = gp.predict(X[te])
        truth[k], r2s[k] = Y[te, j], metrics["scalars"][k]["r2"]
    plots.parity(truth, pred, std, r2s, out / "parity.png",
                 "Unseen test cases: Gaussian-process surrogate vs CFD (bars: 95 % interval)")

    P1, S1 = pod.predict(X[te])
    P2, _ = mlp.predict(X[te])
    err = np.abs(P1 - Mis[te]).mean(1)
    pick, best, worst = plots.spread_cases(err)
    titles = []
    for i in pick:
        P0, T0, M, a = X[te][i]
        tag = " [best]" if i == best else " [worst]" if i == worst else ""
        titles.append(f"P0={P0 / 1e5:.2f} bar, T0={T0:.0f} K, M2is={M:.3f}, α={a:+.1f}°\n"
                      f"mean |ΔMis| = {err[i]:.4f}{tag}")
    plots.mis_cases(d["x_stations"], Mis[te][pick], P1[pick], S1[pick], P2[pick], titles,
                    out / "mis_test_cases.png",
                    "Blade isentropic Mach number on unseen operating points: surrogates (ms) vs CFD (minutes)")

    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for label, key, c in (("Active learning (max GP uncertainty)", "active", "C0"), ("Random sampling", "random", "C3")):
        runs = [np.array(r) for r in metrics["active_learning"][key]]
        n = min(len(r) for r in runs)
        arr = np.stack([r[:n, 1] for r in runs]) * 100
        ax.plot(runs[0][:n, 0], arr.mean(0), c=c, lw=2, label=label)
        ax.fill_between(runs[0][:n, 0], arr.min(0), arr.max(0), color=c, alpha=0.15)
    ax.set_xlabel("Number of CFD simulations used for training")
    ax.set_ylabel("Test RMSE of ζ [% points]")
    ax.set_yscale("log")
    ax.grid(alpha=0.3, which="both")
    ax.legend(frameon=False)
    ax.set_title("How many CFD runs does the surrogate need?")
    fig.tight_layout()
    fig.savefig(out / "active_learning.png", dpi=160)
    plt.close(fig)

    plots.relevance(gps, FEATURE_NAMES, out / "sensitivity.png",
                    "What drives each output? (GP automatic relevance determination)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Train the phase 1 surrogates.")
    ap.add_argument("npz")
    ap.add_argument("--out", default=str(RESULTS))
    ap.add_argument("--replot", action="store_true", help="only redraw the figures from saved models")
    a = ap.parse_args()
    if not a.replot:
        train(a.npz, a.out)
    figures(a.npz, a.out)
