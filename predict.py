"""Read one or more ECG CSV files and print the model's assessment.

python predict.py samples/record_01234.csv
python predict.py samples/record_01234.csv --mode lead-I
python predict.py samples/*.csv --json
"""
import argparse
import json

from ecg_triage.infer import CLASS_NAMES, CLASSES, ECGTriage, load_csv

DISCLAIMER = ("Research and educational use only. Not a medical device. "
              "Not for clinical decisions. Not validated for diagnosis.")


def main():
    parser = argparse.ArgumentParser(description="ECG abnormality screening (research use only).")
    parser.add_argument("files", nargs="+", help="CSV files: 1000 rows x 12 leads, millivolts, 100 Hz")
    parser.add_argument("--mode", choices=["12-lead", "lead-I"], default="12-lead")
    parser.add_argument("--json", action="store_true", help="print machine-readable JSON")
    args = parser.parse_args()

    model = ECGTriage()
    results = {path: model.predict(load_csv(path), args.mode) for path in args.files}

    if args.json:
        print(json.dumps(results, indent=2))
        return

    print(DISCLAIMER)
    for path, r in results.items():
        print(f"\n{path}   [{r['mode']} mode]   estimated noise {r['noise_mv']:.3f} mV")
        if r["missing_leads"]:
            print("  Leads treated as missing:", ", ".join(r["missing_leads"]))
        if not r["ok"]:
            print("  ABSTAINED:", r["reason"])
            continue
        for c in CLASSES:
            p = r["probabilities"][c]
            bar = "#" * round(p * 20)
            print(f"  {c:5s} {p:5.2f}  {bar:<20s}  {CLASS_NAMES[c]}")


if __name__ == "__main__":
    main()