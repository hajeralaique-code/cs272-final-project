import argparse
import csv
import sys
from pathlib import Path

import numpy as np


# PROJECT IMPORTS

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
    REWARD_SCALE,
    WAIT_TIME_COST,
    VEHICLES,
    VEHICLE_SIDE,
    VEHICLE_INDICES,
    BEHAVIOR_TO_VALUE,
    normalize_x,
    normalize_speed,
    execute_complete_turn,
)


# METHODS

NO_COMM = "no_comm"
FULL_ORACLE = "full_oracle"
RANDOM = "random"
PPO_POLICY = "ppo"
PLANNING_VALUE = "planning_value"

METHODS = (
    NO_COMM,
    FULL_ORACLE,
    RANDOM,
    PPO_POLICY,
    PLANNING_VALUE,
)

SEEDS = (
    0,
    1,
    2,
)

NONE = RequestPolicyEnv.REQUEST_NONE

NORMAL_REQUEST_ACTIONS = tuple(
    range(
        9
    )
)

RESULT_FIELDS = (
    "success_rate",
    "collision_rate",
    "timeout_rate",
    "avg_requests",
    "avg_initial_requests",
    "avg_refresh_requests",
    "avg_none",
    "avg_left",
    "avg_right",
    "avg_front",
    "avg_rear",
    "avg_behavior",
    "avg_state",
    "avg_waits",
    "avg_decisions",
    "avg_message_units",
    "avg_communication_cost",
    "avg_episode_reward",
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


def get_ppo_model_path(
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


# FULL ORACLE
#
# Gives fresh state + behavior for all four traffic vehicles
# at every decision. Driving still uses the same frozen learned
# world model and MPC. This is an information upper bound, not
# a deployable request policy.


def apply_full_oracle_information(
    env,
):

    step_message_units = 0.0

    for target in VEHICLES:

        indices = (
            VEHICLE_INDICES[
                target
            ]
        )

        true_state = (
            env.sim.get_true_traffic_state(
                target
            )
        )

        env.belief[
            indices[
                "state_known"
            ]
        ] = 1.0

        env.belief[
            indices[
                "x"
            ]
        ] = normalize_x(
            true_state[
                "position"
            ]
        )

        env.belief[
            indices[
                "speed"
            ]
        ] = normalize_speed(
            true_state[
                "speed"
            ]
        )

        env.belief[
            indices[
                "state_age"
            ]
        ] = 0.0

        env.belief[
            indices[
                "behavior_known"
            ]
        ] = 1.0

        env.belief[
            indices[
                "behavior"
            ]
        ] = float(
            BEHAVIOR_TO_VALUE[
                true_state[
                    "behavior"
                ]
            ]
        )

        env.belief[
            indices[
                "behavior_age"
            ]
        ] = 0.0

        # Match the existing message-size accounting:
        # behavior = 0.5 units, state = 1.0 unit.
        step_message_units += 1.5

        env.requests += 2
        env.state_requests += 1
        env.behavior_requests += 1
        env.target_requests[
            target
        ] += 2

        if (
            VEHICLE_SIDE[
                target
            ]
            == "left"
        ):

            env.left_requests += 2

        else:

            env.right_requests += 2

        if target.endswith(
            "_front"
        ):

            env.front_requests += 2

        else:

            env.rear_requests += 2

    communication_cost = (
        env.communication_cost
        * step_message_units
    )

    env.total_message_units += (
        step_message_units
    )

    env.total_communication_cost += (
        communication_cost
    )

    return communication_cost


# HYPOTHETICAL REQUEST
#
# Used only by the planning-value reference. The environment
# state and communication counters are restored afterward.


def hypothetical_request_belief(
    env,
    action,
):

    if action == NONE:

        return (
            env.belief.copy(),
            0.0,
        )

    saved = {
        "belief":
            env.belief.copy(),

        "previous_request":
            env.previous_request,

        "requests":
            env.requests,

        "initial_requests":
            env.initial_requests,

        "refresh_requests":
            env.refresh_requests,

        "none_actions":
            env.none_actions,

        "left_requests":
            env.left_requests,

        "right_requests":
            env.right_requests,

        "front_requests":
            env.front_requests,

        "rear_requests":
            env.rear_requests,

        "behavior_requests":
            env.behavior_requests,

        "state_requests":
            env.state_requests,

        "target_requests":
            dict(
                env.target_requests
            ),

        "total_communication_cost":
            env.total_communication_cost,

        "total_message_units":
            env.total_message_units,
    }

    (
        request_cost,
        _received,
        _request_type,
        _message_type,
    ) = env._apply_request(
        action
    )

    hypothetical_belief = (
        env.belief.copy()
    )

    env.belief = saved[
        "belief"
    ]

    env.previous_request = saved[
        "previous_request"
    ]

    env.requests = saved[
        "requests"
    ]

    env.initial_requests = saved[
        "initial_requests"
    ]

    env.refresh_requests = saved[
        "refresh_requests"
    ]

    env.none_actions = saved[
        "none_actions"
    ]

    env.left_requests = saved[
        "left_requests"
    ]

    env.right_requests = saved[
        "right_requests"
    ]

    env.front_requests = saved[
        "front_requests"
    ]

    env.rear_requests = saved[
        "rear_requests"
    ]

    env.behavior_requests = saved[
        "behavior_requests"
    ]

    env.state_requests = saved[
        "state_requests"
    ]

    env.target_requests = saved[
        "target_requests"
    ]

    env.total_communication_cost = saved[
        "total_communication_cost"
    ]

    env.total_message_units = saved[
        "total_message_units"
    ]

    return (
        hypothetical_belief,
        request_cost,
    )


def planner_value_for_belief(
    env,
    belief,
):

    original_belief = (
        env.belief.copy()
    )

    env.belief = (
        belief.copy()
    )

    try:

        (
            _drive_action,
            best_plan,
            _candidates,
        ) = env._choose_drive_action()

    finally:

        env.belief = (
            original_belief
        )

    return float(
        best_plan[
            "return"
        ]
    )


def choose_planning_value_request(
    env,
):

    scores = {}

    for action in NORMAL_REQUEST_ACTIONS:

        (
            belief,
            request_cost,
        ) = hypothetical_request_belief(
            env,
            action,
        )

        predicted_value = (
            planner_value_for_belief(
                env,
                belief,
            )
        )

        scores[
            action
        ] = (
            predicted_value
            - (
                request_cost
                / REWARD_SCALE
            )
        )

    return max(
        scores,
        key=scores.get,
    )


def select_request(
    method,
    env,
    ppo_model,
    observation,
    rng,
):

    if method == NO_COMM:

        return NONE

    if method == RANDOM:

        return int(
            rng.choice(
                NORMAL_REQUEST_ACTIONS
            )
        )

    if method == PPO_POLICY:

        (
            action,
            _,
        ) = ppo_model.predict(
            observation,
            deterministic=True,
        )

        return int(
            np.asarray(
                action
            ).item()
        )

    if method == PLANNING_VALUE:

        return int(
            choose_planning_value_request(
                env
            )
        )

    raise ValueError(
        f"Unsupported method: {method}"
    )


def result_from_info(
    info,
    truncated,
):

    return {
        "success":
            bool(
                info[
                    "success"
                ]
            ),

        "collision":
            bool(
                info[
                    "collision"
                ]
            ),

        "timeout":
            bool(
                truncated
                and not info[
                    "success"
                ]
                and not info[
                    "collision"
                ]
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

        "left_requests":
            int(
                info[
                    "left_requests"
                ]
            ),

        "right_requests":
            int(
                info[
                    "right_requests"
                ]
            ),

        "front_requests":
            int(
                info[
                    "front_requests"
                ]
            ),

        "rear_requests":
            int(
                info[
                    "rear_requests"
                ]
            ),

        "behavior_requests":
            int(
                info[
                    "behavior_requests"
                ]
            ),

        "state_requests":
            int(
                info[
                    "state_requests"
                ]
            ),

        "waits":
            int(
                info[
                    "waits"
                ]
            ),

        "decisions":
            int(
                info[
                    "decisions"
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

        "episode_reward":
            float(
                info[
                    "episode_reward"
                ]
            ),
    }


def run_normal_episode(
    env,
    method,
    ppo_model,
    episode_seed,
    rng,
):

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

        request_action = (
            select_request(
                method=method,
                env=env,
                ppo_model=ppo_model,
                observation=observation,
                rng=rng,
            )
        )

        (
            observation,
            _reward,
            terminated,
            truncated,
            info,
        ) = env.step(
            request_action
        )

    return result_from_info(
        info,
        truncated,
    )


def run_full_oracle_episode(
    env,
    episode_seed,
):

    env.reset(
        seed=episode_seed
    )

    terminated = False
    truncated = False
    success = False
    collision = False

    while not (
        terminated
        or truncated
    ):

        env.decisions += 1

        env._fuse_local_observation()

        step_communication_cost = (
            apply_full_oracle_information(
                env
            )
        )

        (
            drive_action,
            _best_plan,
            _candidates,
        ) = env._choose_drive_action()

        reward = (
            -step_communication_cost
        )

        if drive_action == "WAIT":

            env.waits += 1

            reward += (
                WAIT_TIME_COST
            )

            belief_before_wait = (
                env.belief.copy()
            )

            (
                _,
                _environment_reward,
                terminated,
                truncated,
                _,
            ) = env.sim.step(
                env.driving_actions[
                    "SLOWER"
                ]
            )

            env._advance_belief_after_wait(
                belief_before_wait
            )

            env._fuse_local_observation()

            if (
                env.decisions
                >= env.max_decisions
                and not terminated
            ):

                truncated = True

        else:

            (
                success,
                collision,
                _returned_reward,
            ) = execute_complete_turn(
                env.sim
            )

            terminated = True

        if collision:

            reward -= (
                env.collision_penalty
            )

        elif success:

            reward += (
                env.success_reward
            )

        if (
            truncated
            and not success
            and not collision
        ):

            reward -= (
                env.timeout_penalty
            )

        env.total_episode_reward += (
            reward
        )

    return {
        "success":
            bool(
                success
            ),

        "collision":
            bool(
                collision
            ),

        "timeout":
            bool(
                truncated
                and not success
                and not collision
            ),

        "requests":
            int(
                env.requests
            ),

        "initial_requests":
            0,

        "refresh_requests":
            0,

        "none_actions":
            0,

        "left_requests":
            int(
                env.left_requests
            ),

        "right_requests":
            int(
                env.right_requests
            ),

        "front_requests":
            int(
                env.front_requests
            ),

        "rear_requests":
            int(
                env.rear_requests
            ),

        "behavior_requests":
            int(
                env.behavior_requests
            ),

        "state_requests":
            int(
                env.state_requests
            ),

        "waits":
            int(
                env.waits
            ),

        "decisions":
            int(
                env.decisions
            ),

        "message_units":
            float(
                env.total_message_units
            ),

        "communication_cost":
            float(
                env.total_communication_cost
            ),

        "episode_reward":
            float(
                env.total_episode_reward
            ),
    }


def make_metrics():

    return {
        "episodes": 0,
        "successes": 0,
        "collisions": 0,
        "timeouts": 0,
        "requests": 0,
        "initial_requests": 0,
        "refresh_requests": 0,
        "none_actions": 0,
        "left_requests": 0,
        "right_requests": 0,
        "front_requests": 0,
        "rear_requests": 0,
        "behavior_requests": 0,
        "state_requests": 0,
        "waits": 0,
        "decisions": 0,
        "message_units": 0.0,
        "communication_cost": 0.0,
        "episode_reward": 0.0,
    }


def add_result(
    metrics,
    result,
):

    metrics[
        "episodes"
    ] += 1

    metrics[
        "successes"
    ] += int(
        result[
            "success"
        ]
    )

    metrics[
        "collisions"
    ] += int(
        result[
            "collision"
        ]
    )

    metrics[
        "timeouts"
    ] += int(
        result[
            "timeout"
        ]
    )

    for key in (
        "requests",
        "initial_requests",
        "refresh_requests",
        "none_actions",
        "left_requests",
        "right_requests",
        "front_requests",
        "rear_requests",
        "behavior_requests",
        "state_requests",
        "waits",
        "decisions",
        "message_units",
        "communication_cost",
        "episode_reward",
    ):

        metrics[
            key
        ] += result[
            key
        ]


def summarize_metrics(
    metrics,
):

    n = float(
        metrics[
            "episodes"
        ]
    )

    return {
        "success_rate":
            metrics[
                "successes"
            ]
            / n,

        "collision_rate":
            metrics[
                "collisions"
            ]
            / n,

        "timeout_rate":
            metrics[
                "timeouts"
            ]
            / n,

        "avg_requests":
            metrics[
                "requests"
            ]
            / n,

        "avg_initial_requests":
            metrics[
                "initial_requests"
            ]
            / n,

        "avg_refresh_requests":
            metrics[
                "refresh_requests"
            ]
            / n,

        "avg_none":
            metrics[
                "none_actions"
            ]
            / n,

        "avg_left":
            metrics[
                "left_requests"
            ]
            / n,

        "avg_right":
            metrics[
                "right_requests"
            ]
            / n,

        "avg_front":
            metrics[
                "front_requests"
            ]
            / n,

        "avg_rear":
            metrics[
                "rear_requests"
            ]
            / n,

        "avg_behavior":
            metrics[
                "behavior_requests"
            ]
            / n,

        "avg_state":
            metrics[
                "state_requests"
            ]
            / n,

        "avg_waits":
            metrics[
                "waits"
            ]
            / n,

        "avg_decisions":
            metrics[
                "decisions"
            ]
            / n,

        "avg_message_units":
            metrics[
                "message_units"
            ]
            / n,

        "avg_communication_cost":
            metrics[
                "communication_cost"
            ]
            / n,

        "avg_episode_reward":
            metrics[
                "episode_reward"
            ]
            / n,
    }


def method_name(
    method,
):

    names = {
        NO_COMM:
            "NO COMM",

        FULL_ORACLE:
            "FULL ORACLE",

        RANDOM:
            "RANDOM",

        PPO_POLICY:
            "PPO",

        PLANNING_VALUE:
            "PLAN-VALUE*",
    }

    return names[
        method
    ]


def evaluate_method_for_seed(
    method,
    args,
    ppo_model,
    training_seed,
):

    env = RequestPolicyEnv(
        world_model_path=
            args.world_model,

        communication_cost=
            args.communication_cost,

        planning_horizon=
            args.planning_horizon,

        planner_gamma=
            args.planner_gamma,

        max_decisions=
            args.max_decisions,

        success_reward=
            args.success_reward,

        collision_penalty=
            args.collision_penalty,

        timeout_penalty=
            args.timeout_penalty,

        render_mode=None,
    )

    metrics = make_metrics()

    try:

        for episode in range(
            args.episodes
        ):

            # Match the PPO sweep evaluation convention.
            # NON-OVERLAPPING HELD-OUT EVALUATION BLOCKS
            #
            # seed 0 -> 10000-10199
            # seed 1 -> 10200-10399
            # seed 2 -> 10400-10599
            #
            # This prevents the three evaluation sets from overlapping.

            episode_seed = (
                10000
                + (
                    training_seed
                    * args.episodes
                )
                + episode
            )

            rng = np.random.default_rng(
                args.random_seed
                + training_seed * 100000
                + episode
            )

            if method == FULL_ORACLE:

                result = (
                    run_full_oracle_episode(
                        env=env,
                        episode_seed=
                            episode_seed,
                    )
                )

            else:

                result = (
                    run_normal_episode(
                        env=env,
                        method=method,
                        ppo_model=
                            ppo_model,
                        episode_seed=
                            episode_seed,
                        rng=rng,
                    )
                )

            add_result(
                metrics,
                result,
            )

    finally:

        env.close()

    return summarize_metrics(
        metrics
    )


def save_per_seed_csv(
    rows,
    path,
):

    fieldnames = (
        "method",
        "seed",
        *RESULT_FIELDS,
    )

    with open(
        path,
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
            rows
        )


def build_summary(
    rows,
):

    summary = []

    for method in METHODS:

        method_rows = [
            row
            for row in rows
            if row[
                "method"
            ]
            == method
        ]

        output = {
            "method":
                method,
        }

        for field in RESULT_FIELDS:

            values = np.asarray(
                [
                    row[
                        field
                    ]
                    for row
                    in method_rows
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
            ] = (
                float(
                    np.std(
                        values,
                        ddof=1,
                    )
                )
                if len(
                    values
                ) > 1
                else 0.0
            )

        summary.append(
            output
        )

    return summary


def save_summary_csv(
    rows,
    path,
):

    with open(
        path,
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
        "FOUR-CAR COMMUNICATION BASELINES ACROSS SEEDS"
    )

    print(
        "=============================================================================================="
    )

    print(
        (
            f"{'METHOD':<13}"
            f"{'SUCCESS':>18}"
            f"{'COLLISION':>18}"
            f"{'REQUESTS':>18}"
            f"{'MSG UNITS':>18}"
            f"{'WAITS':>18}"
        )
    )

    print(
        "-" * 103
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
                f"{method_name(row['method']):<13}"
                f"{success:>18}"
                f"{collision:>18}"
                f"{requests:>18}"
                f"{messages:>18}"
                f"{waits:>18}"
            )
        )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--world-model",
        default=(
            "models/"
            "driving_world_model_four_car_extended_age.pt"
        ),
    )

    parser.add_argument(
        "--episodes",
        type=int,
        default=200,
    )

    parser.add_argument(
        "--random-seed",
        type=int,
        default=12345,
    )

    parser.add_argument(
        "--communication-cost",
        type=float,
        default=5.0,
    )

    parser.add_argument(
        "--planning-horizon",
        type=int,
        default=6,
    )

    parser.add_argument(
        "--planner-gamma",
        type=float,
        default=0.99,
    )

    parser.add_argument(
        "--max-decisions",
        type=int,
        default=30,
    )

    parser.add_argument(
        "--success-reward",
        type=float,
        default=100.0,
    )

    parser.add_argument(
        "--collision-penalty",
        type=float,
        default=100.0,
    )

    parser.add_argument(
        "--timeout-penalty",
        type=float,
        default=30.0,
    )

    args = parser.parse_args()

    try:

        from stable_baselines3 import (
            PPO,
        )

    except ImportError as error:

        raise SystemExit(
            "Install Stable-Baselines3 first:\n"
            "pip install stable-baselines3"
        ) from error

    results_dir = (
        PROJECT_ROOT
        / "results"
    )

    results_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    per_seed_csv = (
        results_dir
        / "four_car_baseline_results.csv"
    )

    summary_csv = (
        results_dir
        / "four_car_baseline_summary.csv"
    )

    rows = []

    print(
        "\n"
        "=========================================="
    )

    print(
        "FOUR-CAR BASELINE EVALUATION"
    )

    print(
        "=========================================="
    )

    print(
        "World model:",
        args.world_model,
    )

    print(
        "Lambda:",
        args.communication_cost,
    )

    print(
        "Seeds:",
        SEEDS,
    )

    print(
        "Episodes per seed:",
        args.episodes,
    )

    for training_seed in SEEDS:

        ppo_path = (
            get_ppo_model_path(
                args.communication_cost,
                training_seed,
            )
        )

        if not ppo_path.exists():

            raise FileNotFoundError(
                (
                    "Missing PPO model: "
                    f"{ppo_path}"
                )
            )

        ppo_model = PPO.load(
            ppo_path
        )

        for method in METHODS:

            print(
                (
                    f"\nEvaluating "
                    f"{method_name(method)} "
                    f"seed={training_seed}"
                )
            )

            result = (
                evaluate_method_for_seed(
                    method=method,
                    args=args,
                    ppo_model=ppo_model,
                    training_seed=
                        training_seed,
                )
            )

            row = {
                "method":
                    method,

                "seed":
                    training_seed,

                **result,
            }

            rows.append(
                row
            )

            # Checkpoint after every completed evaluation.
            save_per_seed_csv(
                rows,
                per_seed_csv,
            )

    summary = build_summary(
        rows
    )

    save_summary_csv(
        summary,
        summary_csv,
    )

    print_summary(
        summary
    )

    print(
        "\nPer-seed results:"
    )

    print(
        per_seed_csv
    )

    print(
        "\nAcross-seed summary:"
    )

    print(
        summary_csv
    )

    print(
        "\nPLAN-VALUE* is an oracle/reference baseline:"
    )

    print(
        (
            "it inspects each possible truthful reply "
            "before choosing the request."
        )
    )


if __name__ == "__main__":
    main()
