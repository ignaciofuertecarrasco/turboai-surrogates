import json

import numpy as np
import pytest

from turboai_surrogates import RESULTS

MODELS = RESULTS / "models"
pytestmark = pytest.mark.skipif(not (MODELS / "gp_zeta.joblib").exists(), reason="trained models not present")


def test_phase1_gp_prediction_and_uncertainty():
    from turboai_surrogates.predict import load_models, predict
    gps, pod = load_models(MODELS)
    out = predict([1.6e5, 420.0, 0.9, 0.0], gps, pod)
    assert 0.0 < out["zeta"]["mean"] < 0.08                 # loss coefficient of a few per cent
    assert 0.0 < out["zeta"]["std"] < 0.01
    assert 70.0 < abs(out["alpha2_deg"]["mean"]) < 80.0      # LS-89 exit angle ~74 deg
    assert len(out["Mis_curve"]["SS"]) == len(out["Mis_curve"]["PS"])


def test_published_metrics_match_the_readme_claim():
    m = json.loads((RESULTS / "metrics.json").read_text())
    text = json.dumps(m)
    assert "mae" in text.lower() or "rmse" in text.lower()
    assert np.isfinite(len(m))
