import argparse
import sys
from pathlib import Path

import numpy as np
import torch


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

from envs.intersection_env import (
    OccludedIntersectionEnv,
)

from train_driving_world_model import (
    DrivingWorldModel,

    WAIT,
    TURN,

    REWARD_SCALE,
    WAIT_TIME_COST,

    STATE_SIZE,

    EGO_SPEED,
    EGO_X,
    EGO_Y,

    LEFT_OCCLUSION,
    LEFT_VISIBLE,
    LEFT_STATE_KNOWN,
    LEFT_X,
    LEFT_SPEED,
    LEFT_STATE_AGE,
    LEFT_BEHAVIOR_KNOWN,
    LEFT_BEHAVIOR,
    LEFT_BEHAVIOR_AGE,

    RIGHT_OCCLUSION,
    RIGHT_VISIBLE,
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
    normalize_ego_y,

    make_model_input,
    apply_state_delta,
)


# ============================================================
# CONDITIONS
# ============================================================

LOCAL = "LOCAL"
LEFT = "LEFT"
RIGHT = "RIGHT"
BOTH = "BOTH"


# ============================================================
# LOAD WORLD MODEL
# ============================================================

def load_world_model(path):

    model = DrivingWorldModel()

    state_dict = torch.load(
        path,
        map_location="cpu",
    )

    model.load_state_dict(
        state_dict
    )

    model.eval()

    for parameter in model.parameters():
        parameter.requires_grad = False

    return model


# ============================================================
# BUILD LEGITIMATE LOCAL BELIEF
# ============================================================

def make_local_belief(env):

    belief = np.zeros(
        STATE_SIZE,
        dtype=np.float32,
    )

    ego = env.controlled_vehicles[0]

    left_true = env.get_true_traffic_state(
        "left"
    )

    right_true = env.get_true_traffic_state(
        "right"
    )

    # Ego state
    belief[EGO_SPEED] = normalize_speed(
        ego.speed
    )

    belief[EGO_X] = normalize_x(
        ego.position[0]
    )

    belief[EGO_Y] = normalize_ego_y(
        ego.position[1]
    )

    # Occlusion
    belief[LEFT_OCCLUSION] = (
        env.get_occlusion_level(
            "left"
        )
    )

    belief[RIGHT_OCCLUSION] = (
        env.get_occlusion_level(
            "right"
        )
    )

    # Visibility
    left_visible = bool(
        left_true["visible"]
    )

    right_visible = bool(
        right_true["visible"]
    )

    belief[LEFT_VISIBLE] = float(
        left_visible
    )

    belief[RIGHT_VISIBLE] = float(
        right_visible
    )

    # Local sensing gives x/speed only when visible.
    if left_visible:

        belief[LEFT_STATE_KNOWN] = 1.0

        belief[LEFT_X] = normalize_x(
            left_true["position"]
        )

        belief[LEFT_SPEED] = normalize_speed(
            left_true["speed"]
        )

        belief[LEFT_STATE_AGE] = 0.0

    if right_visible:

        belief[RIGHT_STATE_KNOWN] = 1.0

        belief[RIGHT_X] = normalize_x(
            right_true["position"]
        )

        belief[RIGHT_SPEED] = normalize_speed(
            right_true["speed"]
        )

        belief[RIGHT_STATE_AGE] = 0.0

    return belief


# ============================================================
# APPLY ONE REAL COMMUNICATION MESSAGE
# ============================================================

def add_message(
    env,
    belief,
    side,
):

    belief = belief.copy()

    message = env.get_communication_message(
        side
    )

    message_type = message[
        "message_type"
    ]

    if side == "left":

        if message_type == "full_state":

            belief[LEFT_STATE_KNOWN] = 1.0

            belief[LEFT_X] = normalize_x(
                message["position"]
            )

            belief[LEFT_SPEED] = normalize_speed(
                message["speed"]
            )

            belief[LEFT_STATE_AGE] = 0.0

        elif message_type == "behavior":

            belief[
                LEFT_BEHAVIOR_KNOWN
            ] = 1.0

            belief[
                LEFT_BEHAVIOR
            ] = float(
                BEHAVIOR_TO_VALUE[
                    message["behavior"]
                ]
            )

            belief[
                LEFT_BEHAVIOR_AGE
            ] = 0.0

        else:

            raise ValueError(
                f"Unknown LEFT message: {message}"
            )

    elif side == "right":

        if message_type == "full_state":

            belief[
                RIGHT_STATE_KNOWN
            ] = 1.0

            belief[
                RIGHT_X
            ] = normalize_x(
                message["position"]
            )

            belief[
                RIGHT_SPEED
            ] = normalize_speed(
                message["speed"]
            )

            belief[
                RIGHT_STATE_AGE
            ] = 0.0

        elif message_type == "behavior":

            belief[
                RIGHT_BEHAVIOR_KNOWN
            ] = 1.0

            belief[
                RIGHT_BEHAVIOR
            ] = float(
                BEHAVIOR_TO_VALUE[
                    message["behavior"]
                ]
            )

            belief[
                RIGHT_BEHAVIOR_AGE
            ] = 0.0

        else:

            raise ValueError(
                f"Unknown RIGHT message: {message}"
            )

    else:

        raise ValueError(
            f"Unknown side: {side}"
        )

    return belief, message


# ============================================================
# ONE LEARNED WORLD-MODEL STEP
# ============================================================

def predict_step(
    model,
    belief,
    action,
):

    model_input = make_model_input(
        knowledge_state=belief,
        action=action,
    )

    tensor = torch.tensor(
        model_input,
        dtype=torch.float32,
    ).unsqueeze(0)

    with torch.no_grad():

        (
            predicted_delta,
            predicted_reward,
            predicted_terminal_logit,
        ) = model(
            tensor
        )

    predicted_delta = (
        predicted_delta[0]
        .cpu()
        .numpy()
    )

    next_belief = apply_state_delta(
        knowledge_state=belief,
        predicted_delta=predicted_delta,
    )

    predicted_reward = float(
        predicted_reward[
            0,
            0
        ].item()
    )

    terminal_probability = float(
        torch.sigmoid(
            predicted_terminal_logit[
                0,
                0
            ]
        ).item()
    )

    return (
        next_belief,
        predicted_reward,
        terminal_probability,
    )


# ============================================================
# PLAN VALUE
# ============================================================

def evaluate_plan(
    model,
    initial_belief,
    waits_before_turn,
    gamma,
):

    belief = initial_belief.copy()

    total_return = 0.0
    discount = 1.0

    for _ in range(
        waits_before_turn
    ):

        (
            belief,
            _,
            _,
        ) = predict_step(
            model=model,
            belief=belief,
            action=WAIT,
        )

        total_return += (
            discount
            * (
                WAIT_TIME_COST
                / REWARD_SCALE
            )
        )

        discount *= gamma

    (
        _,
        turn_reward,
        _,
    ) = predict_step(
        model=model,
        belief=belief,
        action=TURN,
    )

    total_return += (
        discount
        * turn_reward
    )

    return float(
        total_return
    )


def get_best_plan(
    model,
    belief,
    horizon,
    gamma,
):

    values = []

    for waits in range(
        horizon + 1
    ):

        value = evaluate_plan(
            model=model,
            initial_belief=belief,
            waits_before_turn=waits,
            gamma=gamma,
        )

        values.append(
            value
        )

    best_waits = int(
        np.argmax(
            values
        )
    )

    best_value = float(
        values[
            best_waits
        ]
    )

    action = (
        "TURN"
        if best_waits == 0
        else "WAIT"
    )

    return {
        "action": action,
        "waits": best_waits,
        "value": best_value,
    }


# ============================================================
# MAIN DIAGNOSTIC
# ============================================================

def run_diagnostic(
    model,
    episodes,
    seed,
    horizon,
    gamma,
    verbose_episodes,
):

    env = OccludedIntersectionEnv(
        render_mode=None
    )

    left_value_gains = []
    right_value_gains = []
    both_value_gains = []

    left_action_changes = 0
    right_action_changes = 0
    both_action_changes = 0

    left_plan_changes = 0
    right_plan_changes = 0
    both_plan_changes = 0

    left_positive = 0
    right_positive = 0

    left_better = 0
    right_better = 0
    tied = 0

    left_message_units = []
    right_message_units = []

    try:

        for episode in range(
            episodes
        ):

            env.reset(
                seed=(
                    seed
                    + episode
                )
            )

            # --------------------------------------------
            # LOCAL ONLY
            # --------------------------------------------

            local_belief = make_local_belief(
                env
            )

            local_plan = get_best_plan(
                model=model,
                belief=local_belief,
                horizon=horizon,
                gamma=gamma,
            )

            # --------------------------------------------
            # LEFT MESSAGE
            # --------------------------------------------

            (
                left_belief,
                left_message,
            ) = add_message(
                env=env,
                belief=local_belief,
                side="left",
            )

            left_plan = get_best_plan(
                model=model,
                belief=left_belief,
                horizon=horizon,
                gamma=gamma,
            )

            # --------------------------------------------
            # RIGHT MESSAGE
            # --------------------------------------------

            (
                right_belief,
                right_message,
            ) = add_message(
                env=env,
                belief=local_belief,
                side="right",
            )

            right_plan = get_best_plan(
                model=model,
                belief=right_belief,
                horizon=horizon,
                gamma=gamma,
            )

            # --------------------------------------------
            # BOTH MESSAGES
            # --------------------------------------------

            (
                both_belief,
                _,
            ) = add_message(
                env=env,
                belief=local_belief,
                side="left",
            )

            (
                both_belief,
                _,
            ) = add_message(
                env=env,
                belief=both_belief,
                side="right",
            )

            both_plan = get_best_plan(
                model=model,
                belief=both_belief,
                horizon=horizon,
                gamma=gamma,
            )

            # --------------------------------------------
            # VALUE GAINS
            # --------------------------------------------

            left_gain = (
                left_plan["value"]
                - local_plan["value"]
            )

            right_gain = (
                right_plan["value"]
                - local_plan["value"]
            )

            both_gain = (
                both_plan["value"]
                - local_plan["value"]
            )

            left_value_gains.append(
                left_gain
            )

            right_value_gains.append(
                right_gain
            )

            both_value_gains.append(
                both_gain
            )

            if left_gain > 0.0:
                left_positive += 1

            if right_gain > 0.0:
                right_positive += 1

            if left_gain > right_gain:
                left_better += 1

            elif right_gain > left_gain:
                right_better += 1

            else:
                tied += 1

            # --------------------------------------------
            # ACTION CHANGES
            # --------------------------------------------

            if (
                left_plan["action"]
                != local_plan["action"]
            ):
                left_action_changes += 1

            if (
                right_plan["action"]
                != local_plan["action"]
            ):
                right_action_changes += 1

            if (
                both_plan["action"]
                != local_plan["action"]
            ):
                both_action_changes += 1

            # A plan change also counts a change in the
            # predicted number of waits.
            if (
                left_plan["waits"]
                != local_plan["waits"]
            ):
                left_plan_changes += 1

            if (
                right_plan["waits"]
                != local_plan["waits"]
            ):
                right_plan_changes += 1

            if (
                both_plan["waits"]
                != local_plan["waits"]
            ):
                both_plan_changes += 1

            left_message_units.append(
                env.get_message_cost_multiplier(
                    "left"
                )
            )

            right_message_units.append(
                env.get_message_cost_multiplier(
                    "right"
                )
            )

            # --------------------------------------------
            # VERBOSE EXAMPLES
            # --------------------------------------------

            if (
                episode
                < verbose_episodes
            ):

                scenario = (
                    env.get_scenario_description()
                )

                print(
                    "\n========================================"
                )

                print(
                    f"EPISODE {episode + 1}"
                )

                print(
                    "========================================"
                )

                print(
                    "SCENARIO:"
                )

                print(
                    scenario
                )

                print(
                    "\nLEFT MESSAGE:",
                    left_message,
                )

                print(
                    "RIGHT MESSAGE:",
                    right_message,
                )

                print(
                    "\nLOCAL:"
                )

                print(
                    (
                        f"  action="
                        f"{local_plan['action']}, "
                        f"waits="
                        f"{local_plan['waits']}, "
                        f"value="
                        f"{local_plan['value'] * REWARD_SCALE:.2f}"
                    )
                )

                print(
                    "LEFT:"
                )

                print(
                    (
                        f"  action="
                        f"{left_plan['action']}, "
                        f"waits="
                        f"{left_plan['waits']}, "
                        f"value="
                        f"{left_plan['value'] * REWARD_SCALE:.2f}, "
                        f"gain="
                        f"{left_gain * REWARD_SCALE:+.2f}"
                    )
                )

                print(
                    "RIGHT:"
                )

                print(
                    (
                        f"  action="
                        f"{right_plan['action']}, "
                        f"waits="
                        f"{right_plan['waits']}, "
                        f"value="
                        f"{right_plan['value'] * REWARD_SCALE:.2f}, "
                        f"gain="
                        f"{right_gain * REWARD_SCALE:+.2f}"
                    )
                )

                print(
                    "BOTH:"
                )

                print(
                    (
                        f"  action="
                        f"{both_plan['action']}, "
                        f"waits="
                        f"{both_plan['waits']}, "
                        f"value="
                        f"{both_plan['value'] * REWARD_SCALE:.2f}, "
                        f"gain="
                        f"{both_gain * REWARD_SCALE:+.2f}"
                    )
                )

    finally:

        env.close()

    # ========================================================
    # SUMMARY
    # ========================================================

    left_value_gains = np.asarray(
        left_value_gains
    )

    right_value_gains = np.asarray(
        right_value_gains
    )

    both_value_gains = np.asarray(
        both_value_gains
    )

    n = float(
        episodes
    )

    print(
        "\n"
        "============================================================"
    )

    print(
        "LEFT VS RIGHT PLANNING-VALUE DIAGNOSTIC"
    )

    print(
        "============================================================"
    )

    print(
        "Episodes:",
        episodes,
    )

    print(
        "\nAVERAGE VALUE GAIN OVER LOCAL:"
    )

    print(
        (
            "  LEFT : "
            f"{left_value_gains.mean() * REWARD_SCALE:+.3f}"
        )
    )

    print(
        (
            "  RIGHT: "
            f"{right_value_gains.mean() * REWARD_SCALE:+.3f}"
        )
    )

    print(
        (
            "  BOTH : "
            f"{both_value_gains.mean() * REWARD_SCALE:+.3f}"
        )
    )

    print(
        "\nMEDIAN VALUE GAIN OVER LOCAL:"
    )

    print(
        (
            "  LEFT : "
            f"{np.median(left_value_gains) * REWARD_SCALE:+.3f}"
        )
    )

    print(
        (
            "  RIGHT: "
            f"{np.median(right_value_gains) * REWARD_SCALE:+.3f}"
        )
    )

    print(
        (
            "  BOTH : "
            f"{np.median(both_value_gains) * REWARD_SCALE:+.3f}"
        )
    )

    print(
        "\nMESSAGE HAS POSITIVE PREDICTED VALUE:"
    )

    print(
        (
            "  LEFT : "
            f"{left_positive / n:.2%}"
        )
    )

    print(
        (
            "  RIGHT: "
            f"{right_positive / n:.2%}"
        )
    )

    print(
        "\nMESSAGE CHANGES IMMEDIATE WAIT/TURN ACTION:"
    )

    print(
        (
            "  LEFT : "
            f"{left_action_changes / n:.2%}"
        )
    )

    print(
        (
            "  RIGHT: "
            f"{right_action_changes / n:.2%}"
        )
    )

    print(
        (
            "  BOTH : "
            f"{both_action_changes / n:.2%}"
        )
    )

    print(
        "\nMESSAGE CHANGES BEST WAIT COUNT:"
    )

    print(
        (
            "  LEFT : "
            f"{left_plan_changes / n:.2%}"
        )
    )

    print(
        (
            "  RIGHT: "
            f"{right_plan_changes / n:.2%}"
        )
    )

    print(
        (
            "  BOTH : "
            f"{both_plan_changes / n:.2%}"
        )
    )

    print(
        "\nWHICH SINGLE REQUEST HAS HIGHER VALUE:"
    )

    print(
        (
            "  LEFT better : "
            f"{left_better / n:.2%}"
        )
    )

    print(
        (
            "  RIGHT better: "
            f"{right_better / n:.2%}"
        )
    )

    print(
        (
            "  TIE         : "
            f"{tied / n:.2%}"
        )
    )

    print(
        "\nAVERAGE MESSAGE UNITS:"
    )

    print(
        (
            "  LEFT : "
            f"{np.mean(left_message_units):.3f}"
        )
    )

    print(
        (
            "  RIGHT: "
            f"{np.mean(right_message_units):.3f}"
        )
    )

    print(
        "============================================================"
    )


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        default=(
            "models/"
            "driving_world_model_age_2k.pt"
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
        default=40000,
    )

    parser.add_argument(
        "--planning-horizon",
        type=int,
        default=6,
    )

    parser.add_argument(
        "--gamma",
        type=float,
        default=0.99,
    )

    parser.add_argument(
        "--verbose-episodes",
        type=int,
        default=5,
    )

    args = parser.parse_args()

    model = load_world_model(
        args.model
    )

    print(
        "\nLoaded:",
        args.model,
    )

    print(
        "\nThis diagnostic does NOT train anything."
    )

    print(
        (
            "It compares LOCAL vs LEFT vs RIGHT vs BOTH "
            "using the same frozen world model."
        )
    )

    run_diagnostic(
        model=model,

        episodes=
            args.episodes,

        seed=
            args.seed,

        horizon=
            args.planning_horizon,

        gamma=
            args.gamma,

        verbose_episodes=
            args.verbose_episodes,
    )


if __name__ == "__main__":
    main()
    