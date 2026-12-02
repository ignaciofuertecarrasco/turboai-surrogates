<!-- header:start -->
<p align="center">
  <img src="assets/banner.png" alt="turboai-surrogates" width="100%">
</p>

<p align="center">
  <a href="https://github.com/ignaciofuertecarrasco/turboai-surrogates/actions/workflows/ci.yml"><img src="https://github.com/ignaciofuertecarrasco/turboai-surrogates/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <img src="https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white" alt="Python 3.12">
  <img src="https://img.shields.io/badge/scikit--learn-GP-F7931E?logo=scikitlearn&logoColor=white" alt="scikit-learn GP">
  <img src="https://img.shields.io/badge/ONNX-export-005CED?logo=onnx&logoColor=white" alt="ONNX export">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-16a34a" alt="license MIT"></a>
</p>

<p align="center">
  <sub>Part of <a href="https://ignaciofuertecarrasco.github.io/cax-portfolio/"><b>One turbine vane, the whole CAX chain</b></a>: twelve small open-source projects around one public turbine benchmark</sub><br>
  <sub><a href="https://github.com/ignaciofuertecarrasco/TurboAI">CFD</a> · <a href="https://github.com/ignaciofuertecarrasco/openfoam-viscous-work">viscous work</a> · <b>surrogates</b> · <a href="https://github.com/ignaciofuertecarrasco/turboai-shape-ml">shape ML</a> · <a href="https://github.com/ignaciofuertecarrasco/turboai-damage">damage</a> · <a href="https://github.com/ignaciofuertecarrasco/turboai-agent">agent</a> · <a href="https://github.com/ignaciofuertecarrasco/vane-thermomech">CAD → FEA → CAM</a> · <a href="https://github.com/ignaciofuertecarrasco/cax-components">components</a> · <a href="https://github.com/ignaciofuertecarrasco/vane-incidence">incidence</a> · <a href="https://github.com/ignaciofuertecarrasco/turboai-neural-operator">neural operator</a> · <a href="https://github.com/ignaciofuertecarrasco/turboai-multifidelity">multi-fidelity</a> · <a href="https://github.com/ignaciofuertecarrasco/turboai-agent-eval">agent evaluation</a></sub>
</p>
<!-- header:end -->

**Millisecond surrogates of a transonic turbine cascade, trained on 128 OpenFOAM simulations, with calibrated
uncertainty, active learning and three deployment targets (Python, ONNX, a static web page).**

<!-- glance:start -->
## At a glance

| **1 ms** | **0.005 pp** | **96 %** | **~20 vs ~50** |
|:-:|:-:|:-:|:-:|
| per prediction, against ~3 min per CFD run | loss error on unseen operating points | of the CFD values inside the 95 % intervals | CFD runs: active learning vs random sampling |
<!-- glance:end -->


![Gaussian-process surrogate against CFD on an unseen case](results/media/03_surrogate.png)

The CFD comes from [TurboAI](https://github.com/ignaciofuertecarrasco/TurboAI): RANS of the VKI LS-89 turbine vane, validated
against the wind tunnel. One simulation takes about three minutes on one core; the surrogates answer in about a
millisecond, over the operating envelope

| input | range |
|---|---|
| inlet total pressure P0 | 1.2-1.8 bar |
| inlet total temperature T0 | 380-460 K |
| exit isentropic Mach number M2is | 0.70-1.05 (subsonic to transonic) |
| inlet flow angle | -10 to +10 deg |

## Models

| output | model | unseen-case error (24 test cases) |
|---|---|---|
| loss coefficient ζ | Gaussian process (anisotropic Matérn) | MAE 0.005 % points, R² 0.9998 |
| exit flow angle α₂ | Gaussian process | MAE 0.0006 deg |
| mass flow | Gaussian process | MAE 0.006 % |
| Zweifel loading coefficient | Gaussian process | R² 0.99999 |
| isentropic Mach number along the blade (2 × 120 points) | POD + Gaussian processes (8 modes, 99.9 % energy) | MAE 0.0007 |
| same | ensemble of 5 MLPs (PyTorch), exported to ONNX | MAE 0.0005 |

The 95 % intervals of the Gaussian processes contain the CFD value in 96 % of the test cases, so the
uncertainty is a reasonable guide for when to go back to CFD.

These errors are measured against the CFD the models learn from, which uses the coarse TurboAI mesh. They say how
well the surrogate reproduces that CFD, not how well it predicts the real flow. The coarse mesh itself overestimates
the loss by 0.13 to 0.47 points compared with the fine mesh (more near choking), forty times the surrogate's own
error; [turboai-multifidelity](https://github.com/ignaciofuertecarrasco/turboai-multifidelity) measures that bias
with 56 fine-mesh runs and shows how a few of them correct it.

![parity](results/parity.png)

## How many simulations are needed?

Active learning (the next CFD run is placed where the Gaussian process is least certain) reaches with
about 20 runs the accuracy that random sampling reaches with about 50. Shaded bands: spread over five repetitions.

![active learning](results/active_learning.png)

## Quick start

```bash
pip install -e .            # needs the turboai package (core repository) for the data and CFD utilities
python -m turboai_surrogates.predict --P0 1.6e5 --T0 420 --M2is 0.9 --alpha 5
python -m turboai_surrogates.predict --inverse --target-mdot 4.5 --target-zeta 0.05 --T0 420   # operating point
python -m turboai_surrogates.train data/bc_v1.npz                       # retrain
python -m turboai_surrogates.export_web results/models data/bc_v1.npz web/model.json
```

`web/index.html` is a self-contained page: the Gaussian processes are evaluated in JavaScript from
`web/model.json`, with sliders for the four inputs and the loading plotted live.
**Live demo: https://ignaciofuertecarrasco.github.io/cax-portfolio/demo/**

## Repository layout

| path | |
|---|---|
| `turboai_surrogates/train.py` | Gaussian processes, POD-GP, MLP ensemble, active-learning study, figures |
| `turboai_surrogates/predict.py` | forward prediction and inverse search on the operating point |
| `turboai_surrogates/export_web.py` | export of the Gaussian processes to JSON for the web page |
| `data/bc_v1.npz` | the 152-case data set (inputs, scalars, wall distributions) |
| `results/` | trained models, ONNX export, metrics and figures |
| `web/` | interactive page |

<!-- footer:start -->
## The series

| # | Project | Question |
|:-:|---|---|
| 1 | [TurboAI](https://github.com/ignaciofuertecarrasco/TurboAI) | OpenFOAM CFD of a transonic vane, checked against the wind tunnel, with a Python API |
| 2 | [openfoam-viscous-work](https://github.com/ignaciofuertecarrasco/openfoam-viscous-work) | Viscous heating in the rhoSimpleFoam energy equation, added as an fvOption |
| 3 | **turboai-surrogates** (this one) | How few CFD runs does a millisecond surrogate need? |
| 4 | [turboai-shape-ml](https://github.com/ignaciofuertecarrasco/turboai-shape-ml) | Gaussian processes or a graph network over blade shape? Design checked by CFD |
| 5 | [turboai-damage](https://github.com/ignaciofuertecarrasco/turboai-damage) | Where does a 0.4 mm defect hurt, and can a model tell without CFD? |
| 6 | [turboai-agent](https://github.com/ignaciofuertecarrasco/turboai-agent) | The toolbox as typed tools for an LLM agent (MCP) |
| 7 | [vane-thermomech](https://github.com/ignaciofuertecarrasco/vane-thermomech) | CAD → mesh → thermal, static and modal FEA of the cooled vane, CAM, ML data set |
| 8 | [cax-components](https://github.com/ignaciofuertecarrasco/cax-components) | CFD, FEA and a differentiable surrogate as Tesseract components |
| 9 | [vane-incidence](https://github.com/ignaciofuertecarrasco/vane-incidence) | What ±20° of off-design incidence does to loss, heat transfer and metal temperature |
| 10 | [turboai-neural-operator](https://github.com/ignaciofuertecarrasco/turboai-neural-operator) | Can a neural operator learn the whole flow field from the blade geometry alone? |
| 11 | [turboai-multifidelity](https://github.com/ignaciofuertecarrasco/turboai-multifidelity) | Many coarse-mesh runs and a few fine-mesh runs: how few fine runs are enough? |
| 12 | [turboai-agent-eval](https://github.com/ignaciofuertecarrasco/turboai-agent-eval) | How well do small local LLMs use simulation tools, and what does a harness add? |

Overview page: https://ignaciofuertecarrasco.github.io/cax-portfolio/

## License

MIT, see [LICENSE](LICENSE). The LS-89 geometry and measurements are from T. Arts et al., VKI TN-174 (1990).
<!-- footer:end -->
