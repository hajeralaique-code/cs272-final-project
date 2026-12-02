import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

import train_request_policy_four_car as policy_base
from accelerating_occlusion_scenario import (
    AcceleratingOcclusionRequestPolicyEnv,
)


policy_base.RequestPolicyEnv = AcceleratingOcclusionRequestPolicyEnv

import evaluate_four_car_lambda_sweep as evaluation_base


def scenario_model_path(communication_cost, seed):
    name = evaluation_base.lambda_name(communication_cost)
    return PROJECT_ROOT / "models" / (
        f"request_policy_accelerating_occlusion_lambda{name}_seed{seed}.zip"
    )


evaluation_base.get_model_path = scenario_model_path
evaluation_base.RESULTS_CSV = (
    PROJECT_ROOT / "results" / "accelerating_occlusion_lambda_evaluation.csv"
)
evaluation_base.SUMMARY_CSV = (
    PROJECT_ROOT / "results" / "accelerating_occlusion_lambda_evaluation_summary.csv"
)


if __name__ == "__main__":
    evaluation_base.main()
