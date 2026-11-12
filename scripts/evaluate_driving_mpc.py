import argparse
import sys
import time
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

from train_world_model import (
    AcceleratingWorldModelEnv,
    execute_complete_turn,
)

from train_driving_world_model import (
    DrivingWorldModel,
    WAIT,
    TURN,
    REWARD_SCALE,
    WAIT_TIME_COST,
    get_true_state,
    make_knowledge_state,
    make_model_input,
    apply_state_delta,
)


# ============================================================
# INFORMATION MODES
# ============================================================

INFORMATION_MODES = {
    "none": (False, False),
    "left": (True, False),
    "right": (False, True),
    "both": (True, True),
}


# ============================================================
# LOAD MODEL
# ============================================================

def load_world_model(model_path):

    model = DrivingWorldModel()

    state_dict = torch.load(
        model_path,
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
# PRESERVE INFORMATION MASK
# ============================================================

def preserve_information_mask(
    predicted_state,
    left_known,
    right_known,
):

    state = np.asarray(
        predicted_state,
        dtype=np.float32,
    ).copy()

    if left_known:
        state[3] = 1.0

    else:
        state[3] = 0.0
        state[4] = 0.0
        state[5] = 0.0

    if right_known:
        state[6] = 1.0

    else:
        state[6] = 0.0
        state[7] = 0.0
        state[8] = 0.0

    return state


# ============================================================
# ONE WORLD-MODEL STEP
# ============================================================

def predict_step(
    model,
    knowledge_state,
    action,
    left_known,
    right_known,
):

    model_input = make_model_input(
        knowledge_state=knowledge_state,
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

    predicted_next_state = apply_state_delta(
        knowledge_state=knowledge_state,
        predicted_delta=predicted_delta,
    )

    predicted_next_state = preserve_information_mask(
        predicted_state=predicted_next_state,
        left_known=left_known,
        right_known=right_known,
    )

    predicted_reward = float(
        predicted_reward[
            0,
            0
        ].item()
    )

    predicted_terminal_probability = float(
        torch.sigmoid(
            predicted_terminal_logit[
                0,
                0
            ]
        ).item()
    )

    return (
        predicted_next_state,
        predicted_reward,
        predicted_terminal_probability,
    )


# ============================================================
# EVALUATE ONE PLAN
# ============================================================

def evaluate_plan(
    model,
    initial_knowledge_state,
    waits_before_turn,
    left_known,
    right_known,
    gamma,
):
    """
    Candidate plans:

        TURN

        WAIT -> TURN

        WAIT -> WAIT -> TURN

        ...

    WAIT:
        World model predicts how the knowledge state evolves.
        The task's actual WAIT reward is used.

    TURN:
        World model predicts the terminal driving reward.

    There is NO:
        TTC
        safe-distance threshold
        collision threshold
        forced WAIT
        forced TURN
    """

    state = np.asarray(
        initial_knowledge_state,
        dtype=np.float32,
    ).copy()

    total_return = 0.0
    discount = 1.0

    predicted_rewards = []

    # ========================================================
    # IMAGINED WAITS
    # ========================================================

    for _ in range(
        waits_before_turn
    ):

        (
            next_state,
            _predicted_wait_reward,
            _,
        ) = predict_step(
            model=model,
            knowledge_state=state,
            action=WAIT,
            left_known=left_known,
            right_known=right_known,
        )

        # ----------------------------------------------------
        # IMPORTANT
        # ----------------------------------------------------
        #
        # WAIT_TIME_COST is part of the environment/task
        # objective.
        #
        # The world model is still responsible for predicting
        # how the traffic/belief evolves after WAIT.
        #
        # This does NOT encode when a turn is safe.
        # ----------------------------------------------------

        wait_reward = (
            WAIT_TIME_COST
            / REWARD_SCALE
        )

        total_return += (
            discount
            * wait_reward
        )

        predicted_rewards.append(
            wait_reward
        )

        discount *= gamma

        state = next_state

    # ========================================================
    # IMAGINED TURN
    # ========================================================

    (
        _,
        turn_reward,
        turn_terminal_probability,
    ) = predict_step(
        model=model,
        knowledge_state=state,
        action=TURN,
        left_known=left_known,
        right_known=right_known,
    )

    total_return += (
        discount
        * turn_reward
    )

    predicted_rewards.append(
        turn_reward
    )

    return {
        "waits":
            waits_before_turn,

        "return":
            float(total_return),

        "predicted_rewards":
            predicted_rewards,

        "turn_reward":
            float(turn_reward),

        "turn_terminal_probability":
            float(
                turn_terminal_probability
            ),
    }


# ============================================================
# MPC
# ============================================================

def choose_action(
    model,
    knowledge_state,
    left_known,
    right_known,
    planning_horizon,
    gamma,
):

    plans = []

    for waits in range(
        planning_horizon + 1
    ):

        plan = evaluate_plan(
            model=model,
            initial_knowledge_state=
                knowledge_state,
            waits_before_turn=waits,
            left_known=left_known,
            right_known=right_known,
            gamma=gamma,
        )

        plans.append(
            plan
        )

    best_plan = max(
        plans,
        key=lambda item:
            item["return"],
    )

    if best_plan["waits"] == 0:
        action = "TURN"

    else:
        action = "WAIT"

    return (
        action,
        best_plan,
        plans,
    )


# ============================================================
# PRINT PLANS
# ============================================================

def print_plan_table(plans):

    print(
        "    WORLD-MODEL PLANS:"
    )

    for plan in plans:

        waits = plan[
            "waits"
        ]

        predicted_return = (
            plan["return"]
            * REWARD_SCALE
        )

        predicted_turn_reward = (
            plan["turn_reward"]
            * REWARD_SCALE
        )

        if waits == 0:
            label = "TURN NOW"

        elif waits == 1:
            label = "WAIT 1 -> TURN"

        else:
            label = (
                f"WAIT {waits} -> TURN"
            )

        print(
            f"      {label:<18}"
            f"return="
            f"{predicted_return:>8.2f}  "
            f"turn_reward="
            f"{predicted_turn_reward:>8.2f}"
        )


# ============================================================
# RUN ONE REAL EPISODE
# ============================================================

def run_episode(
    env,
    model,
    seed,
    left_known,
    right_known,
    planning_horizon,
    gamma,
    max_decisions,
    verbose,
    render_delay,
):

    env.reset(
        seed=seed
    )

    driving_actions = (
        env.action_type.actions_indexes
    )

    waits = 0
    decisions = 0

    success = False
    collision = False
    timed_out = False

    while decisions < max_decisions:

        # ====================================================
        # CURRENT REAL INFORMATION
        # ====================================================

        true_state = get_true_state(
            env
        )

        knowledge_state = make_knowledge_state(
            true_state=true_state,
            left_known=left_known,
            right_known=right_known,
        )

        # ====================================================
        # MPC
        # ====================================================

        (
            drive_action,
            best_plan,
            plans,
        ) = choose_action(
            model=model,
            knowledge_state=
                knowledge_state,
            left_known=left_known,
            right_known=right_known,
            planning_horizon=
                planning_horizon,
            gamma=gamma,
        )

        if verbose:

            print(
                f"\nDecision {decisions}"
            )

            if left_known:

                print(
                    (
                        "    LEFT:  "
                        f"x={true_state[3] * 100:.2f}, "
                        f"v={true_state[4] * 15:.2f}"
                    )
                )

            else:

                print(
                    "    LEFT:  UNKNOWN"
                )

            if right_known:

                print(
                    (
                        "    RIGHT: "
                        f"x={true_state[5] * 100:.2f}, "
                        f"v={true_state[6] * 15:.2f}"
                    )
                )

            else:

                print(
                    "    RIGHT: UNKNOWN"
                )

            print_plan_table(
                plans
            )

            if best_plan["waits"] == 0:

                print(
                    "    BEST PLAN: TURN NOW"
                )

            else:

                print(
                    (
                        "    BEST PLAN: "
                        f"WAIT "
                        f"{best_plan['waits']} "
                        "THEN TURN"
                    )
                )

            print(
                "    ACTION:",
                drive_action,
            )

        decisions += 1

        # ====================================================
        # REAL TURN
        # ====================================================

        if drive_action == "TURN":

            (
                success,
                collision,
                _,
            ) = execute_complete_turn(
                env
            )

            break

        # ====================================================
        # REAL WAIT
        # ====================================================

        (
            _,
            _,
            terminated,
            truncated,
            _,
        ) = env.step(
            driving_actions[
                "SLOWER"
            ]
        )

        waits += 1

        if terminated or truncated:

            ego = (
                env.controlled_vehicles[
                    0
                ]
            )

            collision = bool(
                ego.crashed
            )

            timed_out = (
                not collision
            )

            break

        if render_delay > 0.0:

            time.sleep(
                render_delay
            )

    else:

        timed_out = True

    return {
        "success":
            bool(success),

        "collision":
            bool(collision),

        "timed_out":
            bool(timed_out),

        "waits":
            waits,

        "decisions":
            decisions,
    }


# ============================================================
# EVALUATE INFORMATION MODE
# ============================================================

def evaluate_mode(
    model,
    mode_name,
    left_known,
    right_known,
    episodes,
    seed,
    planning_horizon,
    gamma,
    max_decisions,
    render,
    render_episodes,
    render_delay,
):

    render_mode = (
        "human"
        if render
        else None
    )

    env = AcceleratingWorldModelEnv(
        render_mode=render_mode
    )

    successes = 0
    collisions = 0
    timeouts = 0

    total_waits = 0
    total_decisions = 0

    print(
        "\n========================================"
    )

    print(
        f"EVALUATING: {mode_name}"
    )

    print(
        "========================================"
    )

    try:

        for episode in range(
            episodes
        ):

            verbose = (
                episode
                < render_episodes
            )

            if verbose:

                print(
                    (
                        f"\n--- "
                        f"{mode_name} "
                        f"Episode "
                        f"{episode + 1} ---"
                    )
                )

            result = run_episode(
                env=env,
                model=model,
                seed=(
                    seed
                    + episode
                ),
                left_known=left_known,
                right_known=right_known,
                planning_horizon=
                    planning_horizon,
                gamma=gamma,
                max_decisions=
                    max_decisions,
                verbose=verbose,
                render_delay=(
                    render_delay
                    if render
                    else 0.0
                ),
            )

            successes += int(
                result["success"]
            )

            collisions += int(
                result["collision"]
            )

            timeouts += int(
                result["timed_out"]
            )

            total_waits += (
                result["waits"]
            )

            total_decisions += (
                result["decisions"]
            )

            if verbose:

                print(
                    "\nEpisode result:"
                )

                print(
                    "    Success:",
                    result["success"],
                )

                print(
                    "    Collision:",
                    result["collision"],
                )

                print(
                    "    Timed out:",
                    result["timed_out"],
                )

                print(
                    "    Waits:",
                    result["waits"],
                )

                print(
                    "    Decisions:",
                    result["decisions"],
                )

    finally:

        env.close()

    return {
        "mode":
            mode_name,

        "success_rate":
            successes / episodes,

        "collision_rate":
            collisions / episodes,

        "timeout_rate":
            timeouts / episodes,

        "average_waits":
            total_waits / episodes,

        "average_decisions":
            total_decisions / episodes,
    }


# ============================================================
# SUMMARY
# ============================================================

def print_summary(results):

    print(
        "\n"
        "============================================================"
    )

    print(
        "LEARNED-REWARD MPC SUMMARY"
    )

    print(
        "============================================================"
    )

    print(
        f"{'MODE':<12}"
        f"{'SUCCESS':>12}"
        f"{'COLLISION':>12}"
        f"{'TIMEOUT':>12}"
        f"{'AVG WAITS':>12}"
        f"{'AVG DEC':>12}"
    )

    print(
        "-" * 72
    )

    for result in results:

        print(
            f"{result['mode']:<12}"
            f"{result['success_rate']:>11.2%}"
            f"{result['collision_rate']:>11.2%}"
            f"{result['timeout_rate']:>11.2%}"
            f"{result['average_waits']:>12.2f}"
            f"{result['average_decisions']:>12.2f}"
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
            "driving_world_model.pt"
        ),
    )

    parser.add_argument(
        "--episodes",
        type=int,
        default=200,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=30000,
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
        "--max-decisions",
        type=int,
        default=30,
    )

    parser.add_argument(
        "--mode",
        choices=[
            "none",
            "left",
            "right",
            "both",
            "all",
        ],
        default="all",
    )

    parser.add_argument(
        "--render",
        action="store_true",
    )

    parser.add_argument(
        "--render-episodes",
        type=int,
        default=3,
    )

    parser.add_argument(
        "--render-delay",
        type=float,
        default=0.75,
    )

    args = parser.parse_args()

    model = load_world_model(
        args.model
    )

    print(
        "\nLoaded world model:",
        args.model,
    )

    print(
        "Planner objective:"
    )

    print(
        "    maximize cumulative task reward"
    )

    print(
        "WAIT reward:",
        WAIT_TIME_COST,
    )

    print(
        "TURN reward: learned from world model"
    )

    print(
        "No TTC / safe-distance / collision threshold."
    )

    results = []

    if args.mode == "all":

        modes = (
            "none",
            "left",
            "right",
            "both",
        )

    else:

        modes = (
            args.mode,
        )

    for mode_name in modes:

        (
            left_known,
            right_known,
        ) = INFORMATION_MODES[
            mode_name
        ]

        result = evaluate_mode(
            model=model,
            mode_name=
                mode_name.upper(),
            left_known=
                left_known,
            right_known=
                right_known,
            episodes=
                args.episodes,
            seed=
                args.seed,
            planning_horizon=
                args.planning_horizon,
            gamma=
                args.gamma,
            max_decisions=
                args.max_decisions,
            render=
                args.render,
            render_episodes=
                args.render_episodes,
            render_delay=
                args.render_delay,
        )

        results.append(
            result
        )

    print_summary(
        results
    )


if __name__ == "__main__":
    main()