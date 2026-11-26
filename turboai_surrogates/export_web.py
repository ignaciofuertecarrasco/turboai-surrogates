"""Export the phase 1 Gaussian processes to JSON so that web/index.html can evaluate them in plain
JavaScript (no server, no Python).

A trained scikit-learn GP is fully described by its training inputs X, the vector
alpha = K^-1 y, the Cholesky factor L of K and the kernel hyper-parameters. For a new input x*:

    mean(x*) = k(x*, X) . alpha
    var(x*)  = c + noise - | L^-1 k(x*, X) |^2

(inputs standardised, output de-standardised with the stored scalers). The arrays are written
at full precision: with very small noise levels K is badly conditioned and rounding alpha or L
visibly corrupts the predictions.

Usage::

    python -m turboai_surrogates.export_web results/models data/bc_v1.npz web/model.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np

from turboai.config import AXIAL_CHORD, LS89_EXP, PITCH, PROFILE
from turboai.cfd.validation import POINTS
from turboai.ml.surrogates import features


def _gp_payload(sgp):
    gp, k = sgp.gp, sgp.gp.kernel_
    return {"X": gp.X_train_.tolist(), "alpha": gp.alpha_.tolist(), "L": gp.L_.tolist(),
            "c": float(k.k1.k1.constant_value), "ls": np.atleast_1d(k.k1.k2.length_scale).tolist(),
            "noise": float(k.k2.noise_level),
            "x_mean": sgp.sx.mean_.tolist(), "x_scale": sgp.sx.scale_.tolist(),
            "y_mean": float(sgp.sy.mean_[0]), "y_scale": float(sgp.sy.scale_[0])}


def export(models_dir, npz, out):
    m = Path(models_dir)
    gps = {p.stem[3:]: joblib.load(p) for p in sorted(m.glob("gp_*.joblib"))}
    pod = joblib.load(m / "podgp_mis.joblib")
    d = np.load(npz, allow_pickle=True)
    te = d["split"] == "test"
    y_names = [str(n) for n in d["Y_names"]]
    payload = {
        "features": "M2is, log10(Re2), alpha_in_deg, T0 (computed from P0, T0, M2is, alpha)",
        "scalars": {k: _gp_payload(g) for k, g in gps.items()},
        "pod": {"mean": np.round(pod.pca.mean_, 6).tolist(), "components": np.round(pod.pca.components_, 6).tolist(),
                "modes": [_gp_payload(g) for g in pod.gps]},
        "x_stations": d["x_stations"].round(5).tolist(),
        "test_cases": [{"X": d["X"][i].tolist(), "Mis_SS": d["Mis_SS"][i].round(4).tolist(),
                        "Mis_PS": d["Mis_PS"][i].round(4).tolist(), "id": str(d["ids"][i]),
                        "Y": dict(zip(y_names, d["Y"][i].round(6).tolist()))} for i in np.where(te)[0]],
        "n_train": int((d["split"] == "train").sum()),
    }
    prof = np.loadtxt(PROFILE)
    payload["profile"] = {"xy": np.round(prof * 1000, 3).tolist(), "pitch_mm": PITCH * 1e3, "units": "mm"}
    experiments = {}
    for name, op in POINTS.items():
        f = LS89_EXP / name.lower() / "pressureDistribution.dat"
        if f.exists():
            e = np.loadtxt(f, skiprows=2)
            experiments[name] = {"X": [op["P0"], op["T0"], op["M2is"], 0.0],
                                 "x": np.round(e[:, 0] / (AXIAL_CHORD * 1e3), 4).tolist(), "Mis": e[:, 4].tolist()}
    payload["experiments"] = experiments
    # reference values to check the JavaScript implementation against Python
    x0 = d["X"][te][:1]
    payload["check"] = {"X": x0[0].tolist(), "features": features(x0)[0].tolist(),
                        "zeta_pred": float(gps["zeta"].predict(x0)[0][0])}
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(payload, separators=(",", ":")))
    print(f"wrote {out} ({Path(out).stat().st_size / 1e3:.0f} kB)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Export the phase 1 GPs for the web demo.")
    ap.add_argument("models_dir")
    ap.add_argument("npz")
    ap.add_argument("out")
    a = ap.parse_args()
    export(a.models_dir, a.npz, a.out)
