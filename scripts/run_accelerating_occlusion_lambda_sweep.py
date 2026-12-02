import csv
import re
import subprocess
import sys
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TRAIN_SCRIPT = PROJECT_ROOT / "scripts" / "train_request_policy_accelerating_occlusion.py"
RESULTS_DIR = PROJECT_ROOT / "results"
LOG_DIR = RESULTS_DIR / "accelerating_occlusion_lambda_sweep_logs"
RESULTS_CSV = RESULTS_DIR / "accelerating_occlusion_lambda_results.csv"
SUMMARY_CSV = RESULTS_DIR / "accelerating_occlusion_lambda_summary.csv"

LAMBDAS = (0.2, 1.0, 3.0, 5.0, 8.0)
SEEDS = (0, 1, 2)
TIMESTEPS = 50000
EVAL_EPISODES = 200
VERBOSE_EVAL_EPISODES = 5

METRIC_LABELS = (
    "Success rate",
    "Collision rate",
    "Timeout rate",
    "Average requests",
    "Average initial requests",
    "Average refresh requests",
    "Average NONE actions",
    "Average left requests",
    "Average right requests",
    "Average front requests",
    "Average rear requests",
    "Average behavior requests",
    "Average state requests",
    "Average left_front requests",
    "Average left_rear requests",
    "Average right_front requests",
    "Average right_rear requests",
    "Average waits",
    "Average decisions",
    "Average message units",
    "Average communication cost",
    "Average PPO episode reward",
)


def lambda_name(value):
    return str(int(value)) if float(value).is_integer() else str(value).replace(".", "p")


def extract_float(output, label):
    matches = re.findall(
        rf"^{re.escape(label)}:\s*([-+]?\d*\.?\d+)(%)?\s*$",
        output,
        flags=re.MULTILINE,
    )
    if not matches:
        raise ValueError(f"Could not find metric '{label}'")
    value, percent = matches[-1]
    value = float(value)
    return value / 100.0 if percent else value


def run_one(communication_cost, seed):
    name = lambda_name(communication_cost)
    output_model = PROJECT_ROOT / "models" / (
        f"request_policy_accelerating_occlusion_lambda{name}_seed{seed}"
    )
    log_path = LOG_DIR / (
        f"request_policy_accelerating_occlusion_lambda{name}_seed{seed}.log"
    )
    command = [
        sys.executable,
        str(TRAIN_SCRIPT),
        "--timesteps", str(TIMESTEPS),
        "--eval-episodes", str(EVAL_EPISODES),
        "--verbose-eval-episodes", str(VERBOSE_EVAL_EPISODES),
        "--seed", str(seed),
        "--communication-cost", str(communication_cost),
        "--output-model", str(output_model),
    ]

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as log_file:
        process = subprocess.Popen(
            command,
            cwd=PROJECT_ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        lines = []
        assert process.stdout is not None
        for line in process.stdout:
            print(line, end="")
            log_file.write(line)
            lines.append(line)
        return_code = process.wait()

    if return_code != 0:
        raise subprocess.CalledProcessError(return_code, command)

    output = "".join(lines)
    metrics = {}
    for label in METRIC_LABELS:
        key = label.lower().replace(" ", "_")
        metrics[key] = extract_float(output, label)

    return {"lambda": communication_cost, "seed": seed, **metrics}


def save_rows(rows, path):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def build_summary(rows):
    fields = [key for key in rows[0] if key not in ("lambda", "seed")]
    summary = []
    for value in LAMBDAS:
        selected = [row for row in rows if np.isclose(row["lambda"], value)]
        if not selected:
            continue
        row = {"lambda": value, "seeds_completed": len(selected)}
        for field in fields:
            values = np.asarray([item[field] for item in selected], dtype=float)
            row[f"{field}_mean"] = float(np.mean(values))
            row[f"{field}_std"] = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
        summary.append(row)
    return summary


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for communication_cost in LAMBDAS:
        for seed in SEEDS:
            row = run_one(communication_cost, seed)
            rows.append(row)
            save_rows(rows, RESULTS_CSV)
            save_rows(build_summary(rows), SUMMARY_CSV)

    print("Saved per-run results:", RESULTS_CSV)
    print("Saved multi-seed summary:", SUMMARY_CSV)


if __name__ == "__main__":
    main()
