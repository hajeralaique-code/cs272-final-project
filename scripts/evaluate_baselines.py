import argparse
import sys
from pathlib import Path

import numpy as np


# ============================================================
# PROJECT IMPORTS
# ============================================================

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1]),
)

sys.path.insert(
    0,
    str(Path(__file__).resolve().parent),
)

from train_request_policy import (
    RequestPolicyEnv,
)

from train_driving_world_model import (
    REWARD_SCALE,
    WAIT_TIME_COST,
    execute_complete_turn,

    LEFT_STATE_KNOWN,
    LEFT_X,
    LEFT_SPEED,
    LEFT_STATE_AGE,
    LEFT_BEHAVIOR_KNOWN,
    LEFT_BEHAVIOR,
    LEFT_BEHAVIOR_AGE,

    RIGHT_STATE_KNOWN,
    RIGHT_X,
    RIGHT_SPEED,
    RIGHT_STATE_AGE,
    RIGHT_BEHAVIOR_KNOWN,
    RIGHT_BEHAVIOR,
    RIGHT_BEHAVIOR_AGE,

    BEHAVIOR_TO_VALUE,

    normalize_x,
    normalize_speed,
)


# ============================================================
# METHODS
# ============================================================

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


# ============================================================
# REQUEST CONSTANTS
# ============================================================

NONE = RequestPolicyEnv.REQUEST_NONE
LEFT = RequestPolicyEnv.REQUEST_LEFT
RIGHT = RequestPolicyEnv.REQUEST_RIGHT


# ============================================================
# FULL ORACLE INFORMATION
# ============================================================

def apply_full_oracle_information(env):
    """
    Give the ego complete fresh true information about BOTH
    traffic vehicles.

    This is the assignment's full-information upper bound.

    It is NOT the normal communication protocol.

    Every decision receives:
        LEFT x
        LEFT speed
        LEFT behavior

        RIGHT x
        RIGHT speed
        RIGHT behavior

    All ages reset to zero.

    For communication accounting we count two full-information
    transmissions per decision:

        1 unit LEFT
        1 unit RIGHT

    Therefore:
        message units = 2 per decision

    Communication cost:
        2 * lambda per decision

    This deliberately represents worst-case communication.
    """

    left_true = env.sim.get_true_traffic_state(
        "left"
    )

    right_true = env.sim.get_true_traffic_state(
        "right"
    )

    # ========================================================
    # LEFT COMPLETE TRUTH
    # ========================================================

    env.belief[
        LEFT_STATE_KNOWN
    ] = 1.0

    env.belief[
        LEFT_X
    ] = normalize_x(
        left_true[
            "position"
        ]
    )

    env.belief[
        LEFT_SPEED
    ] = normalize_speed(
        left_true[
            "speed"
        ]
    )

    env.belief[
        LEFT_STATE_AGE
    ] = 0.0

    env.belief[
        LEFT_BEHAVIOR_KNOWN
    ] = 1.0

    env.belief[
        LEFT_BEHAVIOR
    ] = float(
        BEHAVIOR_TO_VALUE[
            left_true[
                "behavior"
            ]
        ]
    )

    env.belief[
        LEFT_BEHAVIOR_AGE
    ] = 0.0

    # ========================================================
    # RIGHT COMPLETE TRUTH
    # ========================================================

    env.belief[
        RIGHT_STATE_KNOWN
    ] = 1.0

    env.belief[
        RIGHT_X
    ] = normalize_x(
        right_true[
            "position"
        ]
    )

    env.belief[
        RIGHT_SPEED
    ] = normalize_speed(
        right_true[
            "speed"
        ]
    )

    env.belief[
        RIGHT_STATE_AGE
    ] = 0.0

    env.belief[
        RIGHT_BEHAVIOR_KNOWN
    ] = 1.0

    env.belief[
        RIGHT_BEHAVIOR
    ] = float(
        BEHAVIOR_TO_VALUE[
            right_true[
                "behavior"
            ]
        ]
    )

    env.belief[
        RIGHT_BEHAVIOR_AGE
    ] = 0.0

    # ========================================================
    # COMMUNICATION ACCOUNTING
    # ========================================================
    #
    # Full oracle receives two complete messages every
    # decision.
    # ========================================================

    message_units = 2.0

    communication_cost = (
        env.communication_cost
        * message_units
    )

    env.requests += 2

    env.left_requests += 1
    env.right_requests += 1

    env.total_message_units += (
        message_units
    )

    env.total_communication_cost += (
        communication_cost
    )

    return communication_cost


# ============================================================
# HYPOTHETICAL NORMAL REQUEST
# ============================================================

def hypothetical_request_belief(
    env,
    action,
):
    """
    Temporarily apply one NORMAL communication request.

    Used only by the oracle planning-value reference.

    The actual environment reply is inspected before choosing
    the request, so this is not a deployable policy.
    """

    if action == NONE:

        return (
            env.belief.copy(),
            0.0,
        )

    saved_belief = (
        env.belief.copy()
    )

    saved_previous_request = (
        env.previous_request
    )

    saved_requests = (
        env.requests
    )

    saved_initial_requests = (
        env.initial_requests
    )

    saved_refresh_requests = (
        env.refresh_requests
    )

    saved_none_actions = (
        env.none_actions
    )

    saved_left_requests = (
        env.left_requests
    )

    saved_right_requests = (
        env.right_requests
    )

    saved_total_cost = (
        env.total_communication_cost
    )

    saved_message_units = (
        env.total_message_units
    )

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

    # Restore everything.
    env.belief = (
        saved_belief
    )

    env.previous_request = (
        saved_previous_request
    )

    env.requests = (
        saved_requests
    )

    env.initial_requests = (
        saved_initial_requests
    )

    env.refresh_requests = (
        saved_refresh_requests
    )

    env.none_actions = (
        saved_none_actions
    )

    env.left_requests = (
        saved_left_requests
    )

    env.right_requests = (
        saved_right_requests
    )

    env.total_communication_cost = (
        saved_total_cost
    )

    env.total_message_units = (
        saved_message_units
    )

    return (
        hypothetical_belief,
        request_cost,
    )


# ============================================================
# PLANNER VALUE
# ============================================================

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


# ============================================================
# ORACLE PLANNING-VALUE REQUEST
# ============================================================

def choose_planning_value_request(
    env,
):
    """
    Compare:

        NONE
        normal LEFT request
        normal RIGHT request

    using:

        predicted MPC return - communication cost

    IMPORTANT:
    This evaluates the actual possible reply before choosing.
    Therefore this is an oracle/reference baseline.
    """

    # ========================================================
    # NONE
    # ========================================================

    none_belief = (
        env.belief.copy()
    )

    none_value = (
        planner_value_for_belief(
            env,
            none_belief,
        )
    )

    none_score = (
        none_value
    )

    # ========================================================
    # LEFT
    # ========================================================

    (
        left_belief,
        left_cost,
    ) = hypothetical_request_belief(
        env,
        LEFT,
    )

    left_value = (
        planner_value_for_belief(
            env,
            left_belief,
        )
    )

    left_score = (
        left_value
        -
        (
            left_cost
            / REWARD_SCALE
        )
    )

    # ========================================================
    # RIGHT
    # ========================================================

    (
        right_belief,
        right_cost,
    ) = hypothetical_request_belief(
        env,
        RIGHT,
    )

    right_value = (
        planner_value_for_belief(
            env,
            right_belief,
        )
    )

    right_score = (
        right_value
        -
        (
            right_cost
            / REWARD_SCALE
        )
    )

    scores = {
        NONE:
            none_score,

        LEFT:
            left_score,

        RIGHT:
            right_score,
    }

    best_action = max(
        scores,
        key=scores.get,
    )

    return (
        best_action,
        {
            "none":
                none_score
                * REWARD_SCALE,

            "left":
                left_score
                * REWARD_SCALE,

            "right":
                right_score
                * REWARD_SCALE,
        },
    )


# ============================================================
# SELECT REQUEST
# ============================================================

def select_request(
    method,
    env,
    ppo_model,
    observation,
    rng,
):

    if method == NO_COMM:

        return (
            NONE,
            None,
        )

    if method == RANDOM:

        action = int(
            rng.choice(
                [
                    NONE,
                    LEFT,
                    RIGHT,
                ]
            )
        )

        return (
            action,
            None,
        )

    if method == PPO_POLICY:

        (
            action,
            _,
        ) = ppo_model.predict(
            observation,
            deterministic=True,
        )

        action = int(
            np.asarray(
                action
            ).item()
        )

        return (
            action,
            None,
        )

    if method == PLANNING_VALUE:

        return (
            choose_planning_value_request(
                env
            )
        )

    raise ValueError(
        f"Unsupported method: {method}"
    )


# ============================================================
# RUN NORMAL ONE-REQUEST EPISODE
# ============================================================

def run_normal_episode(
    env,
    method,
    ppo_model,
    seed,
    rng,
):

    (
        observation,
        _,
    ) = env.reset(
        seed=seed
    )

    terminated = False
    truncated = False

    info = {}

    while not (
        terminated
        or truncated
    ):

        (
            request_action,
            _scores,
        ) = select_request(
            method=method,
            env=env,
            ppo_model=ppo_model,
            observation=observation,
            rng=rng,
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

        "none_actions":
            int(
                info[
                    "none_actions"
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


# ============================================================
# RUN FULL ORACLE EPISODE
# ============================================================

def run_full_oracle_episode(
    env,
    seed,
):
    """
    Complete fresh true information every decision.

    Driving still uses the SAME learned world model + MPC.

    Only the information available to the planner changes.
    """

    env.reset(
        seed=seed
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

        # ====================================================
        # LEGITIMATE LOCAL SENSING
        # ====================================================

        env._fuse_local_observation()

        # ====================================================
        # COMPLETE TRUE INFORMATION
        # ====================================================

        step_communication_cost = (
            apply_full_oracle_information(
                env
            )
        )

        # ====================================================
        # SAME LEARNED MPC
        # ====================================================

        (
            drive_action,
            _best_plan,
            _candidates,
        ) = env._choose_drive_action()

        reward = (
            -step_communication_cost
        )

        # ====================================================
        # WAIT
        # ====================================================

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

        # ====================================================
        # TURN
        # ====================================================

        else:

            (
                success,
                collision,
                _returned_reward,
            ) = execute_complete_turn(
                env.sim
            )

            terminated = True

        # ====================================================
        # OUTCOME REWARD
        # ====================================================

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

        "left_requests":
            int(
                env.left_requests
            ),

        "right_requests":
            int(
                env.right_requests
            ),

        "none_actions":
            0,

        "initial_requests":
            0,

        "refresh_requests":
            0,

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


# ============================================================
# METRICS
# ============================================================

def make_metrics():

    return {
        "episodes": 0,
        "successes": 0,
        "collisions": 0,
        "timeouts": 0,

        "requests": 0,
        "left_requests": 0,
        "right_requests": 0,
        "none_actions": 0,

        "initial_requests": 0,
        "refresh_requests": 0,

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

    metrics[
        "requests"
    ] += (
        result[
            "requests"
        ]
    )

    metrics[
        "left_requests"
    ] += (
        result[
            "left_requests"
        ]
    )

    metrics[
        "right_requests"
    ] += (
        result[
            "right_requests"
        ]
    )

    metrics[
        "none_actions"
    ] += (
        result[
            "none_actions"
        ]
    )

    metrics[
        "initial_requests"
    ] += (
        result[
            "initial_requests"
        ]
    )

    metrics[
        "refresh_requests"
    ] += (
        result[
            "refresh_requests"
        ]
    )

    metrics[
        "waits"
    ] += (
        result[
            "waits"
        ]
    )

    metrics[
        "decisions"
    ] += (
        result[
            "decisions"
        ]
    )

    metrics[
        "message_units"
    ] += (
        result[
            "message_units"
        ]
    )

    metrics[
        "communication_cost"
    ] += (
        result[
            "communication_cost"
        ]
    )

    metrics[
        "episode_reward"
    ] += (
        result[
            "episode_reward"
        ]
    )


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

        "avg_none":
            metrics[
                "none_actions"
            ]
            / n,

        "avg_initial":
            metrics[
                "initial_requests"
            ]
            / n,

        "avg_refresh":
            metrics[
                "refresh_requests"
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


# ============================================================
# DISPLAY NAMES
# ============================================================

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


# ============================================================
# EVALUATE ONE METHOD
# ============================================================

def evaluate_method(
    method,
    args,
    ppo_model,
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

    print(
        "\n========================================"
    )

    print(
        "EVALUATING:",
        method_name(
            method
        ),
    )

    print(
        "========================================"
    )

    try:

        for episode in range(
            args.episodes
        ):

            episode_seed = (
                args.seed
                + episode
            )

            rng = np.random.default_rng(
                args.random_seed
                + episode
            )

            if method == FULL_ORACLE:

                result = (
                    run_full_oracle_episode(
                        env=env,
                        seed=episode_seed,
                    )
                )

            else:

                result = (
                    run_normal_episode(
                        env=env,
                        method=method,
                        ppo_model=ppo_model,
                        seed=episode_seed,
                        rng=rng,
                    )
                )

            add_result(
                metrics,
                result,
            )

            if (
                (episode + 1)
                % 100
                == 0
            ):

                print(
                    (
                        f"Completed "
                        f"{episode + 1}/"
                        f"{args.episodes}"
                    ),
                    flush=True,
                )

    finally:

        env.close()

    return summarize_metrics(
        metrics
    )


# ============================================================
# SUMMARY
# ============================================================

def print_summary(
    results,
    args,
):

    print(
        "\n"
        "================================================================================================================"
    )

    print(
        "COMMUNICATION BASELINE SUMMARY"
    )

    print(
        "================================================================================================================"
    )

    print(
        (
            f"{'METHOD':<13}"
            f"{'SUCCESS':>10}"
            f"{'COLL':>9}"
            f"{'TIMEOUT':>9}"
            f"{'REQ':>8}"
            f"{'NONE':>8}"
            f"{'LEFT':>8}"
            f"{'RIGHT':>8}"
            f"{'WAITS':>8}"
            f"{'MSG':>8}"
            f"{'COMM$':>9}"
            f"{'REWARD':>10}"
        )
    )

    print(
        "-" * 108
    )

    for method in METHODS:

        result = results[
            method
        ]

        print(
            (
                f"{method_name(method):<13}"
                f"{result['success_rate']:>9.2%}"
                f"{result['collision_rate']:>8.2%}"
                f"{result['timeout_rate']:>8.2%}"
                f"{result['avg_requests']:>8.2f}"
                f"{result['avg_none']:>8.2f}"
                f"{result['avg_left']:>8.2f}"
                f"{result['avg_right']:>8.2f}"
                f"{result['avg_waits']:>8.2f}"
                f"{result['avg_message_units']:>8.2f}"
                f"{result['avg_communication_cost']:>9.2f}"
                f"{result['avg_episode_reward']:>10.2f}"
            )
        )

    print(
        "================================================================================================================"
    )

    print(
        "\nSettings:"
    )

    print(
        "  Episodes:",
        args.episodes,
    )

    print(
        "  Starting scenario seed:",
        args.seed,
    )

    print(
        "  Communication lambda:",
        args.communication_cost,
    )

    print(
        "  World model:",
        args.world_model,
    )

    print(
        "  PPO model:",
        args.ppo_model,
    )

    print(
        "\nDefinitions:"
    )

    print(
        (
            "  FULL ORACLE = complete fresh true state "
            "+ behavior for both sides every decision."
        )
    )

    print(
        (
            "  FULL ORACLE is the driving-performance "
            "upper bound and communication worst case."
        )
    )

    print(
        (
            "  PLAN-VALUE* = oracle planning-value "
            "reference using normal communication messages."
        )
    )

    print(
        (
            "  PLAN-VALUE* inspects the possible actual "
            "reply before selecting NONE/LEFT/RIGHT."
        )
    )


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--world-model",
        default=(
            "models/"
            "driving_world_model_age_2k.pt"
        ),
    )

    parser.add_argument(
        "--ppo-model",
        default=(
            "models/"
            "request_policy_ppo_20k_lambda5.zip"
        ),
    )

    parser.add_argument(
        "--episodes",
        type=int,
        default=500,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=50000,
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

    print(
        "\nLoading PPO:",
        args.ppo_model,
    )

    ppo_model = PPO.load(
        args.ppo_model
    )

    print(
        "Loaded."
    )

    print(
        "\nFair-comparison setup:"
    )

    print(
        (
            "  Every method receives the same sequence "
            "of scenario seeds."
        )
    )

    print(
        (
            "  Every method uses the same frozen "
            "driving world model."
        )
    )

    print(
        (
            "  Every method uses the same learned MPC "
            "for WAIT/TURN."
        )
    )

    print(
        (
            "  Only information/communication behavior "
            "changes."
        )
    )

    results = {}

    for method in METHODS:

        results[
            method
        ] = evaluate_method(
            method=method,
            args=args,
            ppo_model=ppo_model,
        )

    print_summary(
        results,
        args,
    )


if __name__ == "__main__":
    main()