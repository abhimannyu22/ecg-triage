"""Export the dropout model to ONNX, quantize it to int8, check accuracy, measure size and speed.

python -m training.export
Writes models/ecg_fp32.onnx, models/ecg_int8.onnx and results/deployment.md
"""
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
from onnxruntime.quantization.shape_inference import quant_pre_process
from sklearn.metrics import roc_auc_score
from torch import nn

from ecg_triage.preprocess import normalize_fixed
from training.data import load_cache
from training.report import load_model
from training.train import only_lead_I, predict

PT = Path("models/resnet_dropout.pt")
FP32 = Path("models/ecg_fp32.onnx")
PREP = Path("models/ecg_prep.onnx")
INT8 = Path("models/ecg_int8.onnx")


def to_input(ecg):
    """One ECG (1000, 12) in mV -> model input (1, 12, 1000), fixed-scaled."""
    return np.ascontiguousarray(normalize_fixed(ecg).T[None, :, :])


def export_fp32():
    model = load_model("dropout", 12).eval()
    wrapped = nn.Sequential(model, nn.Sigmoid())          # output probabilities, not logits
    dummy = torch.zeros(1, 12, 1000)
    torch.onnx.export(wrapped, (dummy,), str(FP32), input_names=["ecg"], output_names=["probabilities"])
    # Some exporter versions store weights in a separate .data file: pack everything into one file
    packed = onnx.load(str(FP32))
    onnx.save(packed, str(FP32), save_as_external_data=False)
    leftover = Path(str(FP32) + ".data")
    if leftover.exists():
        leftover.unlink()


class Calibration(CalibrationDataReader):
    """Feeds example ECGs to the quantizer so it can learn typical value ranges."""

    def __init__(self, ecgs):
        self.items = iter([{"ecg": to_input(e)} for e in ecgs])

    def get_next(self):
        return next(self.items, None)


def session(path, threads=1):
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


def run(sess, X):
    return np.concatenate([sess.run(None, {"ecg": to_input(e)})[0] for e in X])


def latency_ms(sess, ecg, runs=300):
    """Time single-ECG inference: p50 = typical, p95 = slow-case (95% of runs are faster)."""
    x = {"ecg": to_input(ecg)}
    for _ in range(20):                                    # warm-up runs, not timed
        sess.run(None, x)
    times = []
    for _ in range(runs):
        start = time.perf_counter()
        sess.run(None, x)
        times.append((time.perf_counter() - start) * 1000)
    return np.percentile(times, 50), np.percentile(times, 95)


def macro(y, p):
    return roc_auc_score(y, p, average="macro")


def main():
    data = load_cache()
    X_test, y_test = data["X"][data["fold"] == 10], data["y"][data["fold"] == 10]
    rng = np.random.default_rng(0)
    calib_idx = rng.choice(np.where(data["fold"] <= 8)[0], 300, replace=False)
    calib = data["X"][calib_idx].copy()
    calib[150:, :, 1:] = 0                                 # half of the calibration ECGs: Lead I only
    del data

    print("1/4 Exporting to ONNX (float32)...")
    export_fp32()

    print("2/4 Quantizing to int8...")
    quant_pre_process(str(FP32), str(PREP))
    quantize_static(str(PREP), str(INT8), Calibration(calib), quant_format=QuantFormat.QDQ,
                    per_channel=True, weight_type=QuantType.QInt8, activation_type=QuantType.QUInt8)

    print("3/4 Checking accuracy on the test set...")
    X_lead_I = only_lead_I(X_test)
    torch_model = load_model("dropout", 12)
    p_torch = predict(torch_model, X_test[:200], "cpu")
    fp32, int8 = session(FP32), session(INT8)
    max_diff = float(np.abs(run(fp32, X_test[:200]) - p_torch).max())
    print(f"   PyTorch vs ONNX float32, largest probability difference: {max_diff:.2e}")

    rows = []
    for name, path, sess in [("ONNX float32", FP32, fp32), ("ONNX int8", INT8, int8)]:
        auc_12 = macro(y_test, run(sess, X_test))
        auc_I = macro(y_test, run(sess, X_lead_I))
        rows.append([name, path.stat().st_size / 1e6, auc_12, auc_I])
        print(f"   {name}: 12-lead {auc_12:.4f} | Lead I {auc_I:.4f}")

    print("4/4 Measuring speed (1 CPU thread, single ECG)...")
    for row, path in zip(rows, [FP32, INT8]):
        p50, p95 = latency_ms(session(path, threads=1), X_test[0])
        row += [p50, p95]

    lines = [
        "| Model | Size (MB) | Test AUROC 12-lead | Test AUROC Lead I | Latency p50 (ms) | Latency p95 (ms) |",
        "|---|---|---|---|---|---|",
        f"| PyTorch (.pt) | {PT.stat().st_size / 1e6:.2f} | - | - | - | - |",
    ]
    for name, size, a12, aI, p50, p95 in rows:
        lines.append(f"| {name} | {size:.2f} | {a12:.4f} | {aI:.4f} | {p50:.2f} | {p95:.2f} |")
    lines.append("")
    lines.append(f"PyTorch vs ONNX float32 max probability difference (200 test ECGs): {max_diff:.2e}")
    lines.append("Latency: model only (no preprocessing), batch of 1, 1 CPU thread, 300 timed runs after 20 warm-up runs.")

    Path("results").mkdir(exist_ok=True)
    Path("results/deployment.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(lines))


if __name__ == "__main__":
    main()