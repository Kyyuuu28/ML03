# -*- coding: utf-8 -*-
"""A/B full-size experiment: cache-free baseline vs cache-free compiled inference.

Both arms use the same Model hyperparameters, training code, data, evaluator
and 10-thread protocol. Only ML2026_INFERENCE_MODE differs.
"""
import argparse, json, os, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
EVALUATOR = ROOT / "evaluate.py"


def run_arm(mode, output_name, timeout):
    env = os.environ.copy()
    env["ML2026_INFERENCE_MODE"] = mode
    cmd = [sys.executable, str(EVALUATOR), "--test", "test_public.csv", "--out", output_name]
    print("\n=== {}: cache-free full evaluation ===".format(mode.upper()), flush=True)
    subprocess.run(cmd, cwd=str(ROOT), env=env, check=True, timeout=timeout)
    with (ROOT / output_name).open("r", encoding="utf-8") as f:
        return json.load(f)


def make_comparison(a, b):
    metrics = {}
    for key, label in [("auc", "ROC-AUC"), ("accuracy", "Accuracy")]:
        av, bv = a["metrics"][key], b["metrics"][key]
        metrics[label] = {"A": av, "B": bv, "delta_B_minus_A": round(bv - av, 8)}
    for key, label in [("training_time_s", "Training Time"),
                       ("prediction_time_s", "Prediction Time"),
                       ("latency_s", "Latency")]:
        av, bv = a[key], b[key]
        metrics[label] = {
            "A": av, "B": bv,
            "delta_B_minus_A": round(bv - av, 6),
            "relative_change_percent": round((bv - av) / av * 100.0, 3) if av else None,
            "speedup_A_over_B": round(av / bv, 4) if bv else None,
        }
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reuse-existing", action="store_true")
    parser.add_argument("--timeout", type=int, default=600)
    args = parser.parse_args()

    if args.reuse_existing:
        with (ROOT / "result_A.json").open("r", encoding="utf-8") as f:
            result_a = json.load(f)
        with (ROOT / "result_B.json").open("r", encoding="utf-8") as f:
            result_b = json.load(f)
    else:
        result_a = run_arm("baseline", "result_A.json", args.timeout)
        result_b = run_arm("compiled", "result_B.json", args.timeout)

    if result_a["test_file"]["rows"] != 40000 or result_b["test_file"]["rows"] != 40000:
        raise SystemExit("A/B must both evaluate all 40,000 public test records")
    if result_a["test_file"]["md5"] != result_b["test_file"]["md5"]:
        raise SystemExit("A/B test file mismatch")
    if result_a["code_sha256"] != result_b["code_sha256"]:
        raise SystemExit("A/B source-code mismatch; only inference mode may differ")

    comparison = make_comparison(result_a, result_b)
    gate = result_a["metrics"]["auc"] >= 0.98 and result_b["metrics"]["auc"] >= 0.98
    doc = {
        "protocol": "Full train + 40,000-row public evaluation; identical source, hyperparameters, seed, data, evaluator and 10-thread protocol; no prediction cache in either arm.",
        "inference_modes": {
            "A": "raw selected-feature expansion + ordinary binned tree traversal",
            "B": "precompiled tree-node traversal + extraction of only required raw fields",
        },
        "A_baseline": result_a,
        "B_compiled": result_b,
        "metrics": comparison,
        "auc_gate_passed_both": gate,
    }
    with (ROOT / "analysis_results.json").open("w", encoding="utf-8") as f:
        json.dump(doc, f, ensure_ascii=False, indent=2)

    final = dict(result_b)
    final["comparison"] = doc
    with (ROOT / "result.json").open("w", encoding="utf-8") as f:
        json.dump(final, f, ensure_ascii=False, indent=2)

    print("\n=== A/B summary ===")
    print(json.dumps(comparison, ensure_ascii=False, indent=2))
    print("Both ROC-AUC gates passed:", gate)
    if not gate:
        raise SystemExit("ROC-AUC >= 0.98 gate failed")


if __name__ == "__main__":
    main()