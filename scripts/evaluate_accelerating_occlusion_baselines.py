import csv
import sys
from argparse import Namespace
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

import train_request_policy_four_car as policy_base
from accelerating_occlusion_scenario import (
    AcceleratingOcclusionRequestPolicyEnv,
)


policy_base.RequestPolicyEnv = AcceleratingOcclusionRequestPolicyEnv

import evaluate_four_car_baselines as baseline_base

# only running the baseline comparison evaluation for the best lambda value as per the main experiment results.
LAMBDAS = (5.0,)
SEEDS = (0, 1, 2)
EPISODES = 200


def model_path(value, seed):
    name = baseline_base.lambda_name(value)
    return PROJECT_ROOT / "models" / (
        f"request_policy_accelerating_occlusion_lambda{name}_seed{seed}.zip"
    )


def evaluate_lambda(value):
    from stable_baselines3 import PPO

    args = Namespace(
        world_model=(
            PROJECT_ROOT
            / "models"
            / "driving_world_model_four_car_extended_age.pt"
        ),
        episodes=EPISODES,
        random_seed=12345,
        communication_cost=value,
        planning_horizon=6,
        planner_gamma=0.99,
        max_decisions=30,
        success_reward=100.0,
        collision_penalty=100.0,
        timeout_penalty=30.0,
    )

    rows = []
    for training_seed in SEEDS:
        policy_file = model_path(value, training_seed)
        if not policy_file.exists():
            raise FileNotFoundError(policy_file)

        ppo_model = PPO.load(policy_file)
        for method in baseline_base.METHODS:
            metrics = baseline_base.evaluate_method_for_seed(
                method=method,
                args=args,
                ppo_model=ppo_model,
                training_seed=training_seed,
            )
            rows.append(
                {
                    "lambda": value,
                    "method": method,
                    "seed": training_seed,
                    **metrics,
                }
            )

    return rows


def save(rows, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main():
    rows = []
    output = PROJECT_ROOT / "results" / "accelerating_occlusion_baselines.csv"
    summary_output = (
        PROJECT_ROOT / "results" / "accelerating_occlusion_baselines_summary.csv"
    )

    for value in LAMBDAS:
        rows.extend(evaluate_lambda(value))
        save(rows, output)

    summary_rows = []
    for value in LAMBDAS:
        value_rows = [row for row in rows if row["lambda"] == value]
        summary_rows.extend(baseline_base.build_summary(value_rows))

    save(summary_rows, summary_output)
    print("Saved baseline results:", output)
    print("Saved baseline summary:", summary_output)


if __name__ == "__main__":
    main()
