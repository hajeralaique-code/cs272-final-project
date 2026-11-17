import csv
import re
import subprocess
import sys
from pathlib import Path

import numpy as np


# PROJECT PATHS
# Finds the project root and request-policy training script
# and creates separate locations for the extended-age sweep
# so the original experiment is preserved

PROJECT_ROOT = Path(
    __file__
).resolve().parents[1]

TRAIN_SCRIPT = (
    PROJECT_ROOT
    / "scripts"
    / "train_request_policy_four_car.py"
)

RESULTS_DIR = (
    PROJECT_ROOT
    / "results"
)

LOG_DIR = (
    RESULTS_DIR
    / "four_car_extended_lambda_sweep_logs"
)

RESULTS_CSV = (
    RESULTS_DIR
    / "four_car_extended_lambda_multiseed_results.csv"
)

SUMMARY_CSV = (
    RESULTS_DIR
    / "four_car_extended_lambda_multiseed_summary.csv"
)


# SWEEP SETTINGS
# Runs every communication cost with seeds 0, 1, and 2
# using the improved extended-age four-car world model

LAMBDAS = (
    0.2,
    1.0,
    3.0,
    5.0,
    8.0,
)

SEEDS = (
    0,
    1,
    2,
)

TIMESTEPS = 50000
EVAL_EPISODES = 200
VERBOSE_EVAL_EPISODES = 5


# RESULT FIELDS
# Lists every evaluation metric extracted from the final
# request-policy summary printed by the training script

METRIC_FIELDS = (
    "success_rate",
    "collision_rate",
    "timeout_rate",
    "average_requests",
    "average_initial_requests",
    "average_refresh_requests",
    "average_none_actions",
    "average_left_requests",
    "average_right_requests",
    "average_front_requests",
    "average_rear_requests",
    "average_behavior_requests",
    "average_state_requests",
    "average_left_front_requests",
    "average_left_rear_requests",
    "average_right_front_requests",
    "average_right_rear_requests",
    "average_waits",
    "average_decisions",
    "average_message_units",
    "average_communication_cost",
    "average_ppo_episode_reward",
)


def lambda_name(
    communication_cost,
):

    # MODEL NAME
    # Converts values such as 5.0 into lambda5
    # and values such as 0.2 into lambda0p2

    if float(
        communication_cost
    ).is_integer():

        return str(
            int(
                communication_cost
            )
        )

    return str(
        communication_cost
    ).replace(
        ".",
        "p",
    )


def extract_float(
    output,
    label,
):

    # METRIC EXTRACTION
    # Finds the final numeric value printed after a summary label

    pattern = (
        rf"^{re.escape(label)}:\s*"
        rf"([-+]?\d*\.?\d+)"
        rf"(%)?\s*$"
    )

    matches = re.findall(
        pattern,
        output,
        flags=re.MULTILINE,
    )

    if not matches:

        raise ValueError(
            (
                "Could not find metric "
                f"'{label}' in evaluation output"
            )
        )

    value_text, percent_sign = (
        matches[
            -1
        ]
    )

    value = float(
        value_text
    )

    if percent_sign:

        value /= 100.0

    return value


def parse_evaluation_summary(
    output,
):

    # FINAL SUMMARY
    # Extracts the evaluation statistics printed after
    # the deterministic evaluation episodes

    return {
        "success_rate":
            extract_float(
                output,
                "Success rate",
            ),

        "collision_rate":
            extract_float(
                output,
                "Collision rate",
            ),

        "timeout_rate":
            extract_float(
                output,
                "Timeout rate",
            ),

        "average_requests":
            extract_float(
                output,
                "Average requests",
            ),

        "average_initial_requests":
            extract_float(
                output,
                "Average initial requests",
            ),

        "average_refresh_requests":
            extract_float(
                output,
                "Average refresh requests",
            ),

        "average_none_actions":
            extract_float(
                output,
                "Average NONE actions",
            ),

        "average_left_requests":
            extract_float(
                output,
                "Average left requests",
            ),

        "average_right_requests":
            extract_float(
                output,
                "Average right requests",
            ),

        "average_front_requests":
            extract_float(
                output,
                "Average front requests",
            ),

        "average_rear_requests":
            extract_float(
                output,
                "Average rear requests",
            ),

        "average_behavior_requests":
            extract_float(
                output,
                "Average behavior requests",
            ),

        "average_state_requests":
            extract_float(
                output,
                "Average state requests",
            ),

        "average_left_front_requests":
            extract_float(
                output,
                "Average left_front requests",
            ),

        "average_left_rear_requests":
            extract_float(
                output,
                "Average left_rear requests",
            ),

        "average_right_front_requests":
            extract_float(
                output,
                "Average right_front requests",
            ),

        "average_right_rear_requests":
            extract_float(
                output,
                "Average right_rear requests",
            ),

        "average_waits":
            extract_float(
                output,
                "Average waits",
            ),

        "average_decisions":
            extract_float(
                output,
                "Average decisions",
            ),

        "average_message_units":
            extract_float(
                output,
                "Average message units",
            ),

        "average_communication_cost":
            extract_float(
                output,
                "Average communication cost",
            ),

        "average_ppo_episode_reward":
            extract_float(
                output,
                "Average PPO episode reward",
            ),
    }


def save_results_csv(
    results,
):

    # PER-RUN RESULTS
    # Saves one row for every lambda and seed combination

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    fieldnames = (
        "lambda",
        "seed",
        *METRIC_FIELDS,
    )

    with open(
        RESULTS_CSV,
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )

        writer.writeheader()

        for result in results:

            writer.writerow(
                {
                    field:
                        result[
                            field
                        ]
                    for field
                    in fieldnames
                }
            )


def build_summary(
    results,
):

    # MULTI-SEED SUMMARY
    # Calculates mean and sample standard deviation
    # across seeds 0, 1, and 2 for every lambda

    summary_rows = []

    for communication_cost in LAMBDAS:

        lambda_results = [
            result
            for result in results
            if np.isclose(
                result[
                    "lambda"
                ],
                communication_cost,
            )
        ]

        if not lambda_results:

            continue

        row = {
            "lambda":
                communication_cost,

            "seeds_completed":
                len(
                    lambda_results
                ),
        }

        for field in METRIC_FIELDS:

            values = np.asarray(
                [
                    result[
                        field
                    ]
                    for result
                    in lambda_results
                ],
                dtype=np.float64,
            )

            row[
                f"{field}_mean"
            ] = float(
                np.mean(
                    values
                )
            )

            if len(
                values
            ) > 1:

                row[
                    f"{field}_std"
                ] = float(
                    np.std(
                        values,
                        ddof=1,
                    )
                )

            else:

                row[
                    f"{field}_std"
                ] = 0.0

        summary_rows.append(
            row
        )

    return summary_rows


def save_summary_csv(
    summary_rows,
):

    # AGGREGATE RESULTS
    # Saves mean and standard deviation for every metric
    # at each communication cost

    if not summary_rows:

        return

    fieldnames = list(
        summary_rows[
            0
        ].keys()
    )

    with open(
        SUMMARY_CSV,
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )

        writer.writeheader()

        for row in summary_rows:

            writer.writerow(
                row
            )


def save_all_results(
    results,
):

    # CHECKPOINT RESULTS
    # Rewrites both CSV files after every completed run
    # so finished experiments survive an interrupted sweep

    save_results_csv(
        results
    )

    summary_rows = build_summary(
        results
    )

    save_summary_csv(
        summary_rows
    )


def run_lambda(
    communication_cost,
    seed,
):

    name = lambda_name(
        communication_cost
    )

    # NEW EXTENDED-AGE MODEL NAME
    # Keeps these PPO policies separate from the policies
    # trained with the original four-car world model

    output_model = (
        PROJECT_ROOT
        / "models"
        / (
            "request_policy_four_car_extended_"
            f"lambda{name}_seed{seed}"
        )
    )

    log_path = (
        LOG_DIR
        / (
            "request_policy_four_car_extended_"
            f"lambda{name}_seed{seed}.log"
        )
    )

    command = [
        sys.executable,
        str(
            TRAIN_SCRIPT
        ),

        "--timesteps",
        str(
            TIMESTEPS
        ),

        "--eval-episodes",
        str(
            EVAL_EPISODES
        ),

        "--verbose-eval-episodes",
        str(
            VERBOSE_EVAL_EPISODES
        ),

        "--seed",
        str(
            seed
        ),

        "--communication-cost",
        str(
            communication_cost
        ),

        "--output-model",
        str(
            output_model
        ),
    ]

    print(
        "\n"
        "=========================================="
    )

    print(
        "FOUR-CAR EXTENDED-AGE LAMBDA SWEEP"
    )

    print(
        "=========================================="
    )

    print(
        "Lambda:",
        communication_cost,
    )

    print(
        "Seed:",
        seed,
    )

    print(
        "Timesteps:",
        TIMESTEPS,
    )

    print(
        "Evaluation episodes:",
        EVAL_EPISODES,
    )

    print(
        "Output model:",
        output_model,
    )

    print(
        "Log file:",
        log_path,
    )

    print(
        "==========================================\n"
    )

    LOG_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # TRAIN AND EVALUATE
    # Streams the child process to the terminal while also
    # saving every printed line to a permanent log file

    process = subprocess.Popen(
        command,
        cwd=PROJECT_ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )

    captured_lines = []

    with open(
        log_path,
        "w",
        encoding="utf-8",
    ) as log_file:

        assert process.stdout is not None

        for line in process.stdout:

            print(
                line,
                end="",
            )

            log_file.write(
                line
            )

            log_file.flush()

            captured_lines.append(
                line
            )

    return_code = process.wait()

    if return_code != 0:

        raise subprocess.CalledProcessError(
            return_code,
            command,
        )

    output = "".join(
        captured_lines
    )

    metrics = parse_evaluation_summary(
        output
    )

    result = {
        "lambda":
            float(
                communication_cost
            ),

        "seed":
            int(
                seed
            ),

        **metrics,
    }

    print(
        "\n"
        "=========================================="
    )

    print(
        (
            f"LAMBDA {communication_cost} "
            f"SEED {seed} COMPLETE"
        )
    )

    print(
        "=========================================="
    )

    print(
        "Success:",
        f"{metrics['success_rate']:.2%}",
    )

    print(
        "Collision:",
        f"{metrics['collision_rate']:.2%}",
    )

    print(
        "Requests:",
        f"{metrics['average_requests']:.2f}",
    )

    print(
        "NONE:",
        f"{metrics['average_none_actions']:.2f}",
    )

    print(
        "Message units:",
        f"{metrics['average_message_units']:.2f}",
    )

    print(
        "PPO reward:",
        f"{metrics['average_ppo_episode_reward']:.2f}",
    )

    return result


def print_per_run_results(
    results,
):

    # FINAL PER-RUN TABLE
    # Prints the most important metrics for all 15 trained policies

    print(
        "\n"
        "=========================================================================="
    )

    print(
        "FINAL EXTENDED-AGE MULTI-SEED SWEEP RESULTS"
    )

    print(
        "=========================================================================="
    )

    print(
        (
            f"{'Lambda':>7} "
            f"{'Seed':>5} "
            f"{'Success':>9} "
            f"{'Collision':>10} "
            f"{'Requests':>9} "
            f"{'NONE':>7} "
            f"{'MsgUnits':>9} "
            f"{'Reward':>9}"
        )
    )

    print(
        "-" * 76
    )

    for result in results:

        print(
            (
                f"{result['lambda']:>7.1f} "
                f"{result['seed']:>5d} "
                f"{result['success_rate']:>8.2%} "
                f"{result['collision_rate']:>9.2%} "
                f"{result['average_requests']:>9.2f} "
                f"{result['average_none_actions']:>7.2f} "
                f"{result['average_message_units']:>9.2f} "
                f"{result['average_ppo_episode_reward']:>9.2f}"
            )
        )


def print_summary(
    summary_rows,
):

    # FINAL MULTI-SEED TABLE
    # Prints mean and standard deviation across the three
    # seeds for each communication cost

    print(
        "\n"
        "=========================================================================================="
    )

    print(
        "EXTENDED-AGE RESULTS ACROSS SEEDS"
    )

    print(
        "=========================================================================================="
    )

    print(
        (
            f"{'Lambda':>7} "
            f"{'Seeds':>5} "
            f"{'Success mean±sd':>19} "
            f"{'Collision mean±sd':>21} "
            f"{'Requests mean±sd':>20} "
            f"{'MsgUnits mean±sd':>20}"
        )
    )

    print(
        "-" * 94
    )

    for row in summary_rows:

        success_text = (
            f"{row['success_rate_mean'] * 100:.2f}"
            f"±"
            f"{row['success_rate_std'] * 100:.2f}%"
        )

        collision_text = (
            f"{row['collision_rate_mean'] * 100:.2f}"
            f"±"
            f"{row['collision_rate_std'] * 100:.2f}%"
        )

        requests_text = (
            f"{row['average_requests_mean']:.2f}"
            f"±"
            f"{row['average_requests_std']:.2f}"
        )

        message_units_text = (
            f"{row['average_message_units_mean']:.2f}"
            f"±"
            f"{row['average_message_units_std']:.2f}"
        )

        print(
            (
                f"{row['lambda']:>7.1f} "
                f"{row['seeds_completed']:>5d} "
                f"{success_text:>19} "
                f"{collision_text:>21} "
                f"{requests_text:>20} "
                f"{message_units_text:>20}"
            )
        )


def main():

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    LOG_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    results = []

    print(
        "\n"
        "=========================================="
    )

    print(
        "STARTING FOUR-CAR EXTENDED-AGE MULTI-SEED SWEEP"
    )

    print(
        "=========================================="
    )

    print(
        "Lambdas:",
        LAMBDAS,
    )

    print(
        "Seeds:",
        SEEDS,
    )

    print(
        "Timesteps per run:",
        TIMESTEPS,
    )

    print(
        "Evaluation episodes per run:",
        EVAL_EPISODES,
    )

    print(
        "Total runs:",
        len(
            LAMBDAS
        )
        * len(
            SEEDS
        ),
    )

    print(
        "Results CSV:",
        RESULTS_CSV,
    )

    print(
        "Summary CSV:",
        SUMMARY_CSV,
    )

    print(
        "Logs:",
        LOG_DIR,
    )

    # RUN SWEEP
    # Runs every lambda for all three seeds and checkpoints
    # the result files immediately after every completed run

    for communication_cost in LAMBDAS:

        for seed in SEEDS:

            result = run_lambda(
                communication_cost,
                seed,
            )

            results.append(
                result
            )

            save_all_results(
                results
            )

            print(
                "\nSaved current sweep results"
            )

            print(
                RESULTS_CSV
            )

            print(
                SUMMARY_CSV
            )

    summary_rows = build_summary(
        results
    )

    print_per_run_results(
        results
    )

    print_summary(
        summary_rows
    )

    print(
        "\n"
        "=========================================="
    )

    print(
        "FOUR-CAR EXTENDED-AGE MULTI-SEED SWEEP COMPLETE"
    )

    print(
        "=========================================="
    )

    print(
        "\nPer-run results:"
    )

    print(
        RESULTS_CSV
    )

    print(
        "\nAcross-seed summary:"
    )

    print(
        SUMMARY_CSV
    )

    print(
        "\nIndividual logs:"
    )

    print(
        LOG_DIR
    )

    print(
        "\nMODELS:"
    )

    for communication_cost in LAMBDAS:

        for seed in SEEDS:

            name = lambda_name(
                communication_cost
            )

            print(
                (
                    "models/"
                    "request_policy_four_car_extended_"
                    f"lambda{name}_seed{seed}.zip"
                )
            )


if __name__ == "__main__":
    main()