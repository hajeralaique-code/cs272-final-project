import csv
import sys
from pathlib import Path

import numpy as np


# PROJECT PATHS

PROJECT_ROOT = Path(
    __file__
).resolve().parents[1]

sys.path.insert(
    0,
    str(
        PROJECT_ROOT
    ),
)

sys.path.insert(
    0,
    str(
        PROJECT_ROOT
        / "scripts"
    ),
)


from train_request_policy_four_car import (
    RequestPolicyEnv,
)


# FINAL EVALUATION SETTINGS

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

EVAL_EPISODES = 200

WORLD_MODEL = (
    PROJECT_ROOT
    / "models"
    / "driving_world_model_four_car_extended_age.pt"
)

RESULTS_DIR = (
    PROJECT_ROOT
    / "results"
)

RESULTS_CSV = (
    RESULTS_DIR
    / "four_car_final_lambda_evaluation.csv"
)

SUMMARY_CSV = (
    RESULTS_DIR
    / "four_car_final_lambda_summary.csv"
)


def lambda_name(
    communication_cost,
):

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


def get_model_path(
    communication_cost,
    seed,
):

    name = lambda_name(
        communication_cost
    )

    return (
        PROJECT_ROOT
        / "models"
        / (
            "request_policy_four_car_extended_"
            f"lambda{name}_seed{seed}.zip"
        )
    )


def evaluate_policy(
    PPO,
    communication_cost,
    training_seed,
):

    model_path = get_model_path(
        communication_cost,
        training_seed,
    )

    if not model_path.exists():

        raise FileNotFoundError(
            (
                "Missing PPO model: "
                f"{model_path}"
            )
        )

    if not WORLD_MODEL.exists():

        raise FileNotFoundError(
            (
                "Missing world model: "
                f"{WORLD_MODEL}"
            )
        )

    model = PPO.load(
        model_path
    )

    env = RequestPolicyEnv(
        world_model_path=
            WORLD_MODEL,

        communication_cost=
            communication_cost,

        planning_horizon=
            6,

        planner_gamma=
            0.99,

        max_decisions=
            30,

        success_reward=
            100.0,

        collision_penalty=
            100.0,

        timeout_penalty=
            30.0,

        render_mode=None,
    )

    successes = 0
    collisions = 0
    timeouts = 0

    total_requests = 0
    total_initial_requests = 0
    total_refresh_requests = 0

    total_waits = 0
    total_decisions = 0

    total_message_units = 0.0
    total_communication_cost = 0.0
    total_episode_reward = 0.0

    try:

        for episode in range(
            EVAL_EPISODES
        ):

            # NON-OVERLAPPING HELD-OUT BLOCKS
            #
            # training seed 0:
            #     10000-10199
            #
            # training seed 1:
            #     10200-10399
            #
            # training seed 2:
            #     10400-10599

            episode_seed = (
                10000
                + (
                    training_seed
                    * EVAL_EPISODES
                )
                + episode
            )

            (
                observation,
                _,
            ) = env.reset(
                seed=episode_seed
            )

            terminated = False
            truncated = False
            info = {}

            while not (
                terminated
                or truncated
            ):

                (
                    action,
                    _,
                ) = model.predict(
                    observation,
                    deterministic=True,
                )

                action = int(
                    np.asarray(
                        action
                    ).item()
                )

                (
                    observation,
                    _reward,
                    terminated,
                    truncated,
                    info,
                ) = env.step(
                    action
                )

            successes += int(
                info[
                    "success"
                ]
            )

            collisions += int(
                info[
                    "collision"
                ]
            )

            timeouts += int(
                truncated
                and not info[
                    "success"
                ]
                and not info[
                    "collision"
                ]
            )

            total_requests += int(
                info[
                    "requests"
                ]
            )

            total_initial_requests += int(
                info[
                    "initial_requests"
                ]
            )

            total_refresh_requests += int(
                info[
                    "refresh_requests"
                ]
            )

            total_waits += int(
                info[
                    "waits"
                ]
            )

            total_decisions += int(
                info[
                    "decisions"
                ]
            )

            total_message_units += float(
                info[
                    "message_units"
                ]
            )

            total_communication_cost += float(
                info[
                    "communication_cost"
                ]
            )

            total_episode_reward += float(
                info[
                    "episode_reward"
                ]
            )

    finally:

        env.close()

    n = float(
        EVAL_EPISODES
    )

    return {
        "lambda":
            float(
                communication_cost
            ),

        "seed":
            int(
                training_seed
            ),

        "success_rate":
            successes
            / n,

        "collision_rate":
            collisions
            / n,

        "timeout_rate":
            timeouts
            / n,

        "avg_requests":
            total_requests
            / n,

        "avg_initial_requests":
            total_initial_requests
            / n,

        "avg_refresh_requests":
            total_refresh_requests
            / n,

        "avg_waits":
            total_waits
            / n,

        "avg_decisions":
            total_decisions
            / n,

        "avg_message_units":
            total_message_units
            / n,

        "avg_communication_cost":
            total_communication_cost
            / n,

        "avg_episode_reward":
            total_episode_reward
            / n,
    }


def save_results(
    rows,
):

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    with open(
        RESULTS_CSV,
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(
                rows[
                    0
                ].keys()
            ),
        )

        writer.writeheader()

        writer.writerows(
            rows
        )


def build_summary(
    rows,
):

    fields = (
        "success_rate",
        "collision_rate",
        "timeout_rate",
        "avg_requests",
        "avg_initial_requests",
        "avg_refresh_requests",
        "avg_waits",
        "avg_decisions",
        "avg_message_units",
        "avg_communication_cost",
        "avg_episode_reward",
    )

    summary = []

    for communication_cost in LAMBDAS:

        lambda_rows = [
            row
            for row in rows
            if np.isclose(
                row[
                    "lambda"
                ],
                communication_cost,
            )
        ]

        output = {
            "lambda":
                communication_cost,
        }

        for field in fields:

            values = np.asarray(
                [
                    row[
                        field
                    ]
                    for row
                    in lambda_rows
                ],
                dtype=np.float64,
            )

            output[
                f"{field}_mean"
            ] = float(
                np.mean(
                    values
                )
            )

            output[
                f"{field}_std"
            ] = float(
                np.std(
                    values,
                    ddof=1,
                )
            )

        summary.append(
            output
        )

    return summary


def save_summary(
    rows,
):

    with open(
        SUMMARY_CSV,
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(
                rows[
                    0
                ].keys()
            ),
        )

        writer.writeheader()

        writer.writerows(
            rows
        )


def print_summary(
    rows,
):

    print(
        "\n"
        "=============================================================================================="
    )

    print(
        "FINAL FOUR-CAR LAMBDA EVALUATION"
    )

    print(
        "=============================================================================================="
    )

    print(
        (
            f"{'LAMBDA':>7}"
            f"{'SUCCESS':>18}"
            f"{'COLLISION':>18}"
            f"{'REQUESTS':>18}"
            f"{'MSG UNITS':>18}"
            f"{'WAITS':>18}"
        )
    )

    print(
        "-" * 97
    )

    for row in rows:

        success = (
            f"{row['success_rate_mean'] * 100:.2f}"
            f"±"
            f"{row['success_rate_std'] * 100:.2f}%"
        )

        collision = (
            f"{row['collision_rate_mean'] * 100:.2f}"
            f"±"
            f"{row['collision_rate_std'] * 100:.2f}%"
        )

        requests = (
            f"{row['avg_requests_mean']:.2f}"
            f"±"
            f"{row['avg_requests_std']:.2f}"
        )

        messages = (
            f"{row['avg_message_units_mean']:.2f}"
            f"±"
            f"{row['avg_message_units_std']:.2f}"
        )

        waits = (
            f"{row['avg_waits_mean']:.2f}"
            f"±"
            f"{row['avg_waits_std']:.2f}"
        )

        print(
            (
                f"{row['lambda']:>7.1f}"
                f"{success:>18}"
                f"{collision:>18}"
                f"{requests:>18}"
                f"{messages:>18}"
                f"{waits:>18}"
            )
        )


def main():

    try:

        from stable_baselines3 import (
            PPO,
        )

    except ImportError as error:

        raise SystemExit(
            "Install Stable-Baselines3 first:\n"
            "pip install stable-baselines3"
        ) from error

    print(
        "\n"
        "=========================================="
    )

    print(
        "REEVALUATING EXISTING FOUR-CAR POLICIES"
    )

    print(
        "=========================================="
    )

    print(
        "World model:",
        WORLD_MODEL,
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
        "Episodes per policy:",
        EVAL_EPISODES,
    )

    print(
        "No training will be performed."
    )

    rows = []

    for communication_cost in LAMBDAS:

        for training_seed in SEEDS:

            print(
                (
                    f"\nEvaluating "
                    f"lambda={communication_cost} "
                    f"seed={training_seed}"
                )
            )

            row = evaluate_policy(
                PPO=PPO,
                communication_cost=
                    communication_cost,
                training_seed=
                    training_seed,
            )

            rows.append(
                row
            )

            # Save after every completed policy so progress
            # is preserved if evaluation is interrupted.

            save_results(
                rows
            )

            print(
                (
                    f"Success="
                    f"{row['success_rate']:.2%}, "
                    f"collision="
                    f"{row['collision_rate']:.2%}, "
                    f"requests="
                    f"{row['avg_requests']:.2f}, "
                    f"message units="
                    f"{row['avg_message_units']:.2f}"
                )
            )

    summary = build_summary(
        rows
    )

    save_summary(
        summary
    )

    print_summary(
        summary
    )

    print(
        "\nPer-policy results:"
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


if __name__ == "__main__":
    main()