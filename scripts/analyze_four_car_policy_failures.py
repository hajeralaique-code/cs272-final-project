import argparse
import csv
import sys
from pathlib import Path

import numpy as np


# PROJECT PATHS
# Adds the project and scripts folders so the analyzer can
# reuse the exact trained request-policy environment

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

from train_driving_world_model_four_car import (
    AGE_SCALE,
    VEHICLES,
    VEHICLE_INDICES,
)


# ANALYSIS SETTINGS
# Focuses on lambda 5 because it produced the strongest
# mean success and collision performance across the
# three extended-age PPO training seeds

LAMBDAS = (
    5.0,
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

FAILURES_CSV = (
    RESULTS_DIR
    / "four_car_extended_lambda5_collision_analysis.csv"
)

SUMMARY_CSV = (
    RESULTS_DIR
    / "four_car_extended_lambda5_collision_summary.csv"
)


def lambda_name(
    communication_cost,
):

    # MODEL NAME
    # Matches the naming convention used by the
    # extended-age lambda sweep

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

    # EXTENDED-AGE PPO MODEL
    # Loads the request policies trained against the
    # improved extended-age four-car world model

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


def get_belief_snapshot(
    belief,
):

    # BELIEF SNAPSHOT
    # Records what the planner actually knew about each
    # traffic vehicle at the final decision

    snapshot = {}

    for target in VEHICLES:

        indices = (
            VEHICLE_INDICES[
                target
            ]
        )

        snapshot[
            f"{target}_visible"
        ] = float(
            belief[
                indices[
                    "visible"
                ]
            ]
        )

        snapshot[
            f"{target}_state_known"
        ] = float(
            belief[
                indices[
                    "state_known"
                ]
            ]
        )

        snapshot[
            f"{target}_behavior_known"
        ] = float(
            belief[
                indices[
                    "behavior_known"
                ]
            ]
        )

        snapshot[
            f"{target}_state_age"
        ] = float(
            belief[
                indices[
                    "state_age"
                ]
            ]
            * AGE_SCALE
        )

        snapshot[
            f"{target}_behavior_age"
        ] = float(
            belief[
                indices[
                    "behavior_age"
                ]
            ]
            * AGE_SCALE
        )

    return snapshot


def get_true_traffic_snapshot(
    env,
):

    # TRUE TRAFFIC SNAPSHOT
    # Records simulator truth only for offline diagnosis.
    # This information is never given back to the policy.

    snapshot = {}

    for target in VEHICLES:

        state = (
            env.sim.get_true_traffic_state(
                target
            )
        )

        snapshot[
            f"{target}_true_x"
        ] = float(
            state[
                "position"
            ]
        )

        snapshot[
            f"{target}_true_speed"
        ] = float(
            state[
                "speed"
            ]
        )

        snapshot[
            f"{target}_true_behavior"
        ] = state[
            "behavior"
        ]

        snapshot[
            f"{target}_true_visible"
        ] = bool(
            state[
                "visible"
            ]
        )

    return snapshot


def classify_turn_confidence(
    turn_reward,
):

    # TURN CONFIDENCE
    # Separates collisions into high-confidence false-safe,
    # moderate positive, and non-positive planner predictions

    turn_reward = float(
        turn_reward
    )

    if turn_reward >= 95.0:

        return "EXTREME_GE_95"

    if turn_reward >= 80.0:

        return "HIGH_80_TO_95"

    if turn_reward > 0.0:

        return "MODERATE_0_TO_80"

    return "NONPOSITIVE_LE_0"


def evaluate_model(
    PPO,
    communication_cost,
    seed,
    verbose_failures,
):

    model_path = get_model_path(
        communication_cost,
        seed,
    )

    if not model_path.exists():

        raise FileNotFoundError(
            (
                "Missing policy model: "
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

    print(
        "\n"
        "=========================================="
    )

    print(
        "ANALYZING EXTENDED-AGE POLICY"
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
        "Policy:",
        model_path,
    )

    print(
        "World model:",
        WORLD_MODEL,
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

    failures = []

    successes = 0
    collisions = 0
    timeouts = 0

    try:

        for episode in range(
            EVAL_EPISODES
        ):

            evaluation_seed = (
                seed
                + 10000
                + episode
            )

            (
                observation,
                _,
            ) = env.reset(
                seed=evaluation_seed
            )

            terminated = False
            truncated = False

            final_record = None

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

                # PRE-DECISION BELIEF
                # Stores what PPO and MPC knew before the
                # communication action is applied

                belief_before = (
                    env.belief.copy()
                )

                (
                    observation,
                    reward,
                    terminated,
                    truncated,
                    info,
                ) = env.step(
                    action
                )

                # POST-MESSAGE BELIEF
                # This is the belief MPC used after the selected
                # request and before executing WAIT or TURN

                belief_after = (
                    info[
                        "belief"
                    ].copy()
                )

                final_record = {
                    "lambda":
                        float(
                            communication_cost
                        ),

                    "training_seed":
                        int(
                            seed
                        ),

                    "episode":
                        int(
                            episode
                        ),

                    "evaluation_seed":
                        int(
                            evaluation_seed
                        ),

                    "decision":
                        int(
                            info[
                                "decisions"
                            ]
                            - 1
                        ),

                    "request_action":
                        info[
                            "request_action"
                        ],

                    "request_type":
                        info[
                            "request_type"
                        ],

                    "message_type":
                        info[
                            "message_type"
                        ],

                    "drive_action":
                        info[
                            "drive_action"
                        ],

                    "planner_best_waits":
                        int(
                            info[
                                "planner_best_waits"
                            ]
                        ),

                    "planner_return":
                        float(
                            info[
                                "planner_return"
                            ]
                        ),

                    "planner_turn_reward":
                        float(
                            info[
                                "planner_turn_reward"
                            ]
                        ),

                    "turn_confidence":
                        classify_turn_confidence(
                            info[
                                "planner_turn_reward"
                            ]
                        ),

                    "step_reward":
                        float(
                            reward
                        ),

                    "requests":
                        int(
                            info[
                                "requests"
                            ]
                        ),

                    "initial_requests":
                        int(
                            info[
                                "initial_requests"
                            ]
                        ),

                    "refresh_requests":
                        int(
                            info[
                                "refresh_requests"
                            ]
                        ),

                    "none_actions":
                        int(
                            info[
                                "none_actions"
                            ]
                        ),

                    "message_units":
                        float(
                            info[
                                "message_units"
                            ]
                        ),

                    "communication_cost":
                        float(
                            info[
                                "communication_cost"
                            ]
                        ),

                    "waits":
                        int(
                            info[
                                "waits"
                            ]
                        ),

                    "belief_before":
                        belief_before,

                    "belief_after":
                        belief_after,
                }

                # TRUE STATE AT FINAL DECISION
                # Simulator truth is attached only for offline
                # analysis and never changes the policy action

                if (
                    terminated
                    or truncated
                ):

                    final_record.update(
                        get_true_traffic_snapshot(
                            env
                        )
                    )

            if info[
                "success"
            ]:

                successes += 1

            elif info[
                "collision"
            ]:

                collisions += 1

                collision_record = {
                    key:
                        value
                    for key, value
                    in final_record.items()
                    if key
                    not in (
                        "belief_before",
                        "belief_after",
                    )
                }

                collision_record.update(
                    get_belief_snapshot(
                        final_record[
                            "belief_after"
                        ]
                    )
                )

                failures.append(
                    collision_record
                )

                if (
                    len(
                        failures
                    )
                    <= verbose_failures
                ):

                    print(
                        "\n"
                        "------------------------------------------"
                    )

                    print(
                        "COLLISION"
                    )

                    print(
                        "------------------------------------------"
                    )

                    print(
                        "Episode:",
                        episode,
                    )

                    print(
                        "Evaluation seed:",
                        evaluation_seed,
                    )

                    print(
                        "Final request:",
                        final_record[
                            "request_action"
                        ],
                    )

                    print(
                        "Request type:",
                        final_record[
                            "request_type"
                        ],
                    )

                    print(
                        "Drive action:",
                        final_record[
                            "drive_action"
                        ],
                    )

                    print(
                        "Planner return:",
                        round(
                            final_record[
                                "planner_return"
                            ],
                            2,
                        ),
                    )

                    print(
                        "Planner TURN reward:",
                        round(
                            final_record[
                                "planner_turn_reward"
                            ],
                            2,
                        ),
                    )

                    print(
                        "TURN confidence:",
                        final_record[
                            "turn_confidence"
                        ],
                    )

                    print(
                        "Requests:",
                        final_record[
                            "requests"
                        ],
                    )

                    print(
                        "Waits:",
                        final_record[
                            "waits"
                        ],
                    )

                    print(
                        "\nBelief at collision:"
                    )

                    for target in VEHICLES:

                        print(
                            (
                                f"  {target:12} "
                                f"visible="
                                f"{int(collision_record[f'{target}_visible'])} "
                                f"state_known="
                                f"{int(collision_record[f'{target}_state_known'])} "
                                f"state_age="
                                f"{collision_record[f'{target}_state_age']:.0f} "
                                f"behavior_known="
                                f"{int(collision_record[f'{target}_behavior_known'])} "
                                f"behavior_age="
                                f"{collision_record[f'{target}_behavior_age']:.0f}"
                            )
                        )

                    print(
                        "\nTrue traffic:"
                    )

                    for target in VEHICLES:

                        print(
                            (
                                f"  {target:12} "
                                f"x="
                                f"{collision_record[f'{target}_true_x']:7.2f} "
                                f"v="
                                f"{collision_record[f'{target}_true_speed']:5.2f} "
                                f"behavior="
                                f"{collision_record[f'{target}_true_behavior']}"
                            )
                        )

            else:

                timeouts += 1

    finally:

        env.close()

    print(
        "\nResult:"
    )

    print(
        "Success:",
        f"{successes / EVAL_EPISODES:.2%}",
    )

    print(
        "Collision:",
        f"{collisions / EVAL_EPISODES:.2%}",
    )

    print(
        "Timeout:",
        f"{timeouts / EVAL_EPISODES:.2%}",
    )

    print(
        "Collision records:",
        len(
            failures
        ),
    )

    return failures


def save_failures(
    failures,
):

    # COLLISION CSV
    # Saves one row for every collision across all three
    # extended-age lambda-5 policy seeds

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    if not failures:

        print(
            "No collision records to save"
        )

        return

    fieldnames = list(
        failures[
            0
        ].keys()
    )

    with open(
        FAILURES_CSV,
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )

        writer.writeheader()

        writer.writerows(
            failures
        )


def summarize_failures(
    failures,
):

    # FAILURE SUMMARY
    # Identifies whether the remaining lambda-5 collisions
    # are high-confidence model errors or lower-confidence
    # planner decisions

    summary_rows = []

    for communication_cost in LAMBDAS:

        lambda_failures = [
            failure
            for failure in failures
            if np.isclose(
                failure[
                    "lambda"
                ],
                communication_cost,
            )
        ]

        if not lambda_failures:

            continue

        turn_rewards = np.asarray(
            [
                failure[
                    "planner_turn_reward"
                ]
                for failure
                in lambda_failures
            ],
            dtype=np.float64,
        )

        no_request_collisions = sum(
            failure[
                "request_action"
            ]
            == "NONE"
            for failure
            in lambda_failures
        )

        requested_collisions = (
            len(
                lambda_failures
            )
            - no_request_collisions
        )

        nonpositive = sum(
            failure[
                "planner_turn_reward"
            ]
            <= 0.0
            for failure
            in lambda_failures
        )

        moderate_positive = sum(
            0.0
            < failure[
                "planner_turn_reward"
            ]
            < 80.0
            for failure
            in lambda_failures
        )

        highly_confident = sum(
            80.0
            <= failure[
                "planner_turn_reward"
            ]
            < 95.0
            for failure
            in lambda_failures
        )

        extremely_confident = sum(
            failure[
                "planner_turn_reward"
            ]
            >= 95.0
            for failure
            in lambda_failures
        )

        zero_wait_collisions = sum(
            failure[
                "waits"
            ]
            == 0
            for failure
            in lambda_failures
        )

        early_wait_collisions = sum(
            1
            <= failure[
                "waits"
            ]
            <= 5
            for failure
            in lambda_failures
        )

        medium_wait_collisions = sum(
            6
            <= failure[
                "waits"
            ]
            <= 10
            for failure
            in lambda_failures
        )

        late_wait_collisions = sum(
            failure[
                "waits"
            ]
            >= 11
            for failure
            in lambda_failures
        )

        summary_rows.append(
            {
                "lambda":
                    communication_cost,

                "collisions":
                    len(
                        lambda_failures
                    ),

                "collision_after_none":
                    no_request_collisions,

                "collision_after_request":
                    requested_collisions,

                "mean_predicted_turn_reward":
                    float(
                        np.mean(
                            turn_rewards
                        )
                    ),

                "std_predicted_turn_reward":
                    float(
                        np.std(
                            turn_rewards,
                            ddof=1,
                        )
                    )
                    if len(
                        turn_rewards
                    ) > 1
                    else 0.0,

                "collisions_turn_reward_le_0":
                    nonpositive,

                "collisions_turn_reward_0_to_80":
                    moderate_positive,

                "collisions_turn_reward_80_to_95":
                    highly_confident,

                "collisions_turn_reward_ge_95":
                    extremely_confident,

                "collisions_wait_0":
                    zero_wait_collisions,

                "collisions_wait_1_to_5":
                    early_wait_collisions,

                "collisions_wait_6_to_10":
                    medium_wait_collisions,

                "collisions_wait_ge_11":
                    late_wait_collisions,
            }
        )

    return summary_rows


def save_summary(
    summary_rows,
):

    # SUMMARY CSV
    # Saves the main collision-diagnosis statistics

    if not summary_rows:

        return

    with open(
        SUMMARY_CSV,
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(
                summary_rows[
                    0
                ].keys()
            ),
        )

        writer.writeheader()

        writer.writerows(
            summary_rows
        )


def print_summary(
    summary_rows,
):

    print(
        "\n"
        "=============================================================================================="
    )

    print(
        "EXTENDED-AGE LAMBDA-5 COLLISION ANALYSIS"
    )

    print(
        "=============================================================================================="
    )

    print(
        (
            f"{'Lambda':>7} "
            f"{'Collisions':>11} "
            f"{'NONE':>7} "
            f"{'Request':>8} "
            f"{'TURN reward':>14} "
            f"{'<=0':>6} "
            f"{'0-80':>7} "
            f"{'80-95':>7} "
            f"{'>=95':>7}"
        )
    )

    print(
        "-" * 92
    )

    for row in summary_rows:

        turn_reward_text = (
            f"{row['mean_predicted_turn_reward']:.1f}"
            f"±"
            f"{row['std_predicted_turn_reward']:.1f}"
        )

        print(
            (
                f"{row['lambda']:>7.1f} "
                f"{row['collisions']:>11d} "
                f"{row['collision_after_none']:>7d} "
                f"{row['collision_after_request']:>8d} "
                f"{turn_reward_text:>14} "
                f"{row['collisions_turn_reward_le_0']:>6d} "
                f"{row['collisions_turn_reward_0_to_80']:>7d} "
                f"{row['collisions_turn_reward_80_to_95']:>7d} "
                f"{row['collisions_turn_reward_ge_95']:>7d}"
            )
        )

    print(
        "\n"
        "=============================================================================================="
    )

    print(
        "COLLISIONS BY NUMBER OF REAL WAITS BEFORE TURN"
    )

    print(
        "=============================================================================================="
    )

    print(
        (
            f"{'Lambda':>7} "
            f"{'wait=0':>10} "
            f"{'wait=1-5':>12} "
            f"{'wait=6-10':>13} "
            f"{'wait>=11':>11}"
        )
    )

    print(
        "-" * 60
    )

    for row in summary_rows:

        print(
            (
                f"{row['lambda']:>7.1f} "
                f"{row['collisions_wait_0']:>10d} "
                f"{row['collisions_wait_1_to_5']:>12d} "
                f"{row['collisions_wait_6_to_10']:>13d} "
                f"{row['collisions_wait_ge_11']:>11d}"
            )
        )


def main():

    global EVAL_EPISODES

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--episodes",
        type=int,
        default=EVAL_EPISODES,
    )

    parser.add_argument(
        "--verbose-failures",
        type=int,
        default=5,
    )

    args = parser.parse_args()

    EVAL_EPISODES = int(
        args.episodes
    )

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
        "EXTENDED-AGE LAMBDA-5 FAILURE ANALYSIS"
    )

    print(
        "=========================================="
    )

    print(
        "World model:",
        WORLD_MODEL,
    )

    print(
        "Seeds:",
        SEEDS,
    )

    print(
        "Episodes per seed:",
        EVAL_EPISODES,
    )

    print(
        "Total evaluation episodes:",
        (
            EVAL_EPISODES
            * len(
                SEEDS
            )
        ),
    )

    all_failures = []

    for communication_cost in LAMBDAS:

        for seed in SEEDS:

            failures = evaluate_model(
                PPO=PPO,

                communication_cost=
                    communication_cost,

                seed=seed,

                verbose_failures=
                    args.verbose_failures,
            )

            all_failures.extend(
                failures
            )

    save_failures(
        all_failures
    )

    summary_rows = summarize_failures(
        all_failures
    )

    save_summary(
        summary_rows
    )

    print_summary(
        summary_rows
    )

    print(
        "\nSaved collision records:"
    )

    print(
        FAILURES_CSV
    )

    print(
        "\nSaved collision summary:"
    )

    print(
        SUMMARY_CSV
    )


if __name__ == "__main__":
    main()