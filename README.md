# ECG Triage

**[Live demo: abhimannyu22.github.io/ecg-triage](https://abhimannyu22.github.io/ecg-triage/)**

[![CI](https://github.com/abhimannyu22/ecg-triage/actions/workflows/ci.yml/badge.svg)](https://github.com/abhimannyu22/ecg-triage/actions/workflows/ci.yml)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/abhimannyu22/ecg-triage/blob/main/notebooks/demo.ipynb)
[![Model on Hugging Face](https://img.shields.io/badge/model-Hugging%20Face-yellow)](https://huggingface.co/abhimannyu22/ecg-triage)

A 1D ResNet that reads a 10-second ECG for five abnormality classes, measures exactly what a single-lead handheld device gives up compared with a 12-lead ECG, refuses to guess on noisy recordings, and runs entirely in your browser as a 1.36 MB int8 model.

> **Research and educational use only.** Not a medical device. Not for clinical decisions. Not validated for diagnosis.

[![The demo: a 12-lead ECG swept onto a monitor in the browser](docs/demo.png)](https://abhimannyu22.github.io/ecg-triage/)

In the demo you can pick one of 12 real PTB-XL test recordings or open your own, switch between all 12 leads and Lead I only to watch the confidence change, and add noise until the model stops reading. Nothing is uploaded: the model runs on your device.

## Results

Test fold of PTB-XL (2,158 ECGs, never used for training or model selection). Macro AUROC over the five classes, with bootstrap 95% confidence intervals.

| Model | Given 12 leads | Given Lead I only |
|---|---|---|
| **Deployed model** (trained with random lead dropout) | **0.926** (0.919–0.933) | **0.836** (0.824–0.847) |
| 12-lead specialist | 0.927 (0.920–0.933) | 0.466 (0.454–0.479) |
| Lead-I specialist | n/a | 0.836 (0.825–0.847) |

| Class | 12 leads | Lead I only | Lost |
|---|---|---|---|
| Normal ECG (NORM) | 0.945 | 0.889 | 0.056 |
| Myocardial infarction (MI) | 0.928 | 0.785 | **0.143** |
| ST/T change (STTC) | 0.935 | 0.875 | 0.060 |
| Conduction disturbance (CD) | 0.922 | 0.816 | 0.106 |
| Hypertrophy (HYP) | 0.901 | 0.814 | 0.087 |

What the numbers say:

- **A single lead costs 0.090 AUROC** (95% CI 0.081 to 0.101), most of it in MI: Lead I views the lateral wall and misses most inferior and anterior infarcts.
- **One model can serve both devices.** Trained with random lead dropout, it matches the 12-lead specialist and the Lead-I specialist (paired differences −0.001 and −0.000, both CIs spanning zero). A 12-lead model that never saw missing leads collapses to 0.466.
- **Failure analysis changed the preprocessing.** Per-lead normalization erased absolute voltage, the main evidence for hypertrophy; switching to one fixed scale lifted HYP AUROC from 0.835 to 0.901 ([experiment](results/normalization_experiment.md)).
- **Calibrated:** expected calibration error 0.026 with 12 leads, 0.051 with Lead I ([reliability diagrams](results/)).
- **Abstention:** a signal-quality check keeps 99.9% of clean ECGs, and on a test set where half the ECGs carry added noise it lifts AUROC from 0.877 to 0.920 by refusing the unreadable ones.
- **Small and fast:** int8 quantization to 1.36 MB changed AUROC by at most 0.0015; 3.4 ms p95 per ECG on one core of a 10th-generation Intel Core i3 laptop ([benchmark](results/deployment.md)).

Subgroups (sex, age), known failure modes and limitations are in the **[model card](MODEL_CARD.md)**. The full tables are in [`results/`](results/).

## Run the API with Docker

```bash
docker run -p 8000:8000 ghcr.io/abhimannyu22/ecg-triage:latest
```

Then open **http://localhost:8000/docs**: an interactive page where you can try every endpoint. The image holds the model and the 12 example ECGs, so it needs no internet once pulled and no GPU.

| Endpoint | What it does |
|---|---|
| `POST /samples/{ecg_id}` | run a built-in example, for example `17577` (normal) or `11124` (refused: saturated) |
| `POST /predict/csv` | upload a CSV, 1000 rows x 12 leads in mV, optional header; `?mode=lead-I` for Lead I only |
| `POST /predict` | send the same signal as JSON: `{"signal": [[...12 values...], ...1000 rows], "mode": "12-lead"}` |
| `GET /info`, `GET /health` | input format, classes, noise limits, model fingerprint; liveness |

```bash
curl -X POST "http://localhost:8000/predict/csv?mode=12-lead" -F "file=@samples/record_17577.csv"
```

Every response carries the disclaimer. Build it yourself with `docker build -t ecg-triage .`; without Docker, `pip install -e ".[api]"` and `uvicorn ecg_triage.api:app`. CI builds the image and calls the API inside it on every push; pushing a version tag publishes it to GitHub Container Registry.

## Run it yourself

No PyTorch and no dataset needed: the inference package depends only on NumPy and ONNX Runtime, and the model and 12 sample ECGs are in the repository.

Or open the repository in **GitHub Codespaces** (Code → Codespaces → Create codespace, or [this link](https://codespaces.new/abhimannyu22/ecg-triage)): a browser VS Code with the package, the API and the test tools already installed, so `make test` and `make api` work straight away.

Quickest: the [Colab notebook](https://colab.research.google.com/github/abhimannyu22/ecg-triage/blob/main/notebooks/demo.ipynb) installs the package and runs all 12 examples in about a minute on a free CPU runtime.

```bash
git clone https://github.com/abhimannyu22/ecg-triage.git
cd ecg-triage
pip install -e .
python predict.py samples/record_17577.csv
python predict.py samples/record_17577.csv --mode lead-I
```

```
Research and educational use only. Not a medical device. Not for clinical decisions. Not validated for diagnosis.

samples/record_17577.csv   [12-lead mode]   estimated noise 0.010 mV
  NORM   0.97  ###################   Normal ECG
  MI     0.00                        Myocardial infarction
  STTC   0.01                        ST/T change
  CD     0.01                        Conduction disturbance
  HYP    0.01                        Hypertrophy
```

Or install without cloning; the model (1.36 MB) is downloaded on first use from the [GitHub release](https://github.com/abhimannyu22/ecg-triage/releases/tag/v0.1.0), with [Hugging Face](https://huggingface.co/abhimannyu22/ecg-triage) as a mirror, and checked against its SHA-256 fingerprint:

```bash
pip install git+https://github.com/abhimannyu22/ecg-triage.git
```

```python
from ecg_triage.infer import ECGTriage, load_csv
result = ECGTriage().predict(load_csv("my_ecg.csv"), mode="12-lead")   # or mode="lead-I"
```

Your own ECG: a CSV with 1000 rows and 12 columns (leads I, II, III, aVR, aVL, aVF, V1–V6), in millivolts, sampled at 100 Hz. Add `--json` for machine-readable output.

## Train and evaluate from scratch

```bash
make install-train   # pinned PyTorch, pandas, wfdb, ONNX tools (requirements-train.txt)
make data            # downloads PTB-XL 1.0.3 from PhysioNet if needed, unzips it, builds the cache
make train           # the three models, 30 epochs each, seed 42
make eval            # results table and CIs, calibration, subgroups, abstention, failure gallery
make export          # ONNX, int8, latency benchmark
make samples         # demo samples and their expected outputs
```

Each step skips work that is already done: `make data` reuses a PTB-XL zip you downloaded by hand, and `make train` skips models that already exist. `make` alone lists every command.

<details>
<summary>Without make (for example on Windows)</summary>

Windows can install make with `winget install ezwinports.make`, or run the same steps directly:

```bash
pip install -r requirements-train.txt && pip install -e ".[train,dev]"
python -m training.download          # PTB-XL into data/ptb-xl/
python -m training.data              # cache: data/processed/ptbxl_100hz.npz
python -m training.train --leads dropout --epochs 30   # the deployed model
python -m training.train --leads all --epochs 30       # 12-lead specialist
python -m training.train --leads I --epochs 30         # Lead-I specialist
python -m training.report            # results table, CIs, calibration
python -m training.subgroups         # sex and age
python -m training.abstention_eval   # signal-quality abstention
python -m training.failures          # the 15 worst predictions, drawn
python -m training.export            # ONNX, int8, latency
python -m training.make_samples      # demo samples and their expected outputs
```
</details>

A retrained model will differ slightly from the published one (GPU training is not bit-for-bit repeatable). The site, the package and the Docker image use the committed `web/model/ecg_int8.onnx`; to publish a new model, copy it there and update `MODEL_SHA256` in `src/ecg_triage/infer.py` and the fingerprint in the `Dockerfile` and `.github/workflows/release.yml`.

## Runtime and hardware

| Task | What it needs | Time |
|---|---|---|
| Download PTB-XL | 1.8 GB zip, several GB of disk once unzipped and cached | depends on your connection |
| Build the cache | the cache file is about 1 GB (21,388 ECGs x 12 leads x 1000 samples, float32) and is loaded into memory for training, so leave a few GB of RAM free | one-off |
| Train one model | 1.26 M parameters; a GPU is strongly recommended. The results here were trained on a free Google Colab T4 | about 7 minutes per model on a T4 |
| Inference | 1.36 MB int8 model, CPU only, NumPy + ONNX Runtime | 1.6 ms median, 3.4 ms p95 per ECG on one core of a 10th-generation Intel Core i3 laptop ([benchmark](results/deployment.md)) |

The browser demo, the pip package, the Colab notebook and the Docker image need no GPU and no dataset.

## Releases

Pushing a version tag (`git tag v0.2.0 && git push origin v0.2.0`) runs `.github/workflows/release.yml`: it checks the committed model's fingerprint, creates the GitHub release with the model attached, and publishes the model and its card to Hugging Face.

## Tests

```bash
pytest           # preprocessing units, model vs expected outputs, predict.py smoke test, API
npm ci && npm test   # the browser's web/ecg.js + the model in Node vs Python
```

For the API tests, install with `pip install -e ".[dev]"`. CI runs both on every push, and also builds the Docker image and tests the API inside it. The parity test loads the website's own `web/ecg.js` unchanged, so the browser and Python cannot drift apart silently.

## Repository layout

```
src/ecg_triage/   inference package: preprocessing, quality check, ONNX inference (NumPy + ONNX Runtime only), api.py
predict.py        command-line tool
Makefile          make data / train / eval / export / test / api
Dockerfile        the API image (FastAPI, pinned versions in requirements-api.txt)
.devcontainer/    GitHub Codespaces setup
requirements-*.txt  exact versions: -train for training, -api for the Docker image
notebooks/        demo.ipynb, the Colab notebook
training/         data loading, model, training, evaluation, export (PyTorch)
web/              the browser demo (ONNX Runtime Web), model in web/model/
samples/          12 PTB-XL test ECGs as CSV, with expected outputs in manifest.json
results/          every table and figure quoted above
tests/            pytest and Node parity tests
MODEL_CARD.md     intended use, data, subgroups, failure modes, limitations
```

## Data and credits

Trained and tested on PTB-XL: Wagner, P., Strodthoff, N., Bousseljot, R.-D., Kreiseler, D., Lunze, F. I., Samek, W., & Schaeffter, T. (2020). PTB-XL, a large publicly available electrocardiography dataset. *Scientific Data*, 7, 154. Published on [PhysioNet](https://physionet.org/content/ptb-xl/1.0.3/) under CC BY 4.0; the sample recordings in `samples/` are shared under the same licence. Fonts: Bodoni Moda and Geist (SIL Open Font License). Animation: [Motion](https://motion.dev).
