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

from envs.intersection_env import (
    OccludedIntersectionEnv,
)

from train_driving_world_model import (
    DrivingWorldModel,

    WAIT,
    TURN,

    REWARD_SCALE,
    WAIT_TIME_COST,

    AGE_SCALE,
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

    encode_behavior,
    normalize_x,
    normalize_speed,
    normalize_ego_y,

    make_model_input,
    apply_state_delta,

    execute_complete_turn,
)


# ============================================================
# EVALUATION MODES
# ============================================================
#
# LOCAL:
#   Ego receives only legitimate local sensing.
#   No communication.
#   Previously observed information is remembered and
#   propagated using the learned world model.
#
# ORACLE:
#   Ego receives fresh true information about BOTH traffic
#   vehicles every decision step for free.
#
# The driving planner is identical in both modes.
#
# This is the assignment's required information-value check.
# ============================================================

LOCAL = "local"
ORACLE = "oracle"


# ============================================================
# LOAD WORLD MODEL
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
# EMPTY BELIEF
# ============================================================

def make_empty_belief(env):
    """
    Construct the ego's initial belief without revealing
    hidden traffic.

    The belief contains:
        ego state
        occlusion condition
        legitimate local observations

    Hidden traffic remains unknown.
    """

    belief = np.zeros(
        STATE_SIZE,
        dtype=np.float32,
    )

    return update_belief_from_environment(
        env=env,
        belief=belief,
        oracle=False,
    )


# ============================================================
# UPDATE BELIEF FROM REAL ENVIRONMENT
# ============================================================

def update_belief_from_environment(
    env,
    belief,
    oracle=False,
):
    """
    Fuse fresh information from the REAL environment into the
    current belief.

    LOCAL mode:
        only physically visible traffic refreshes x/speed.

    ORACLE mode:
        both vehicles' true x/speed AND behavior are supplied
        every decision step for free.

    This function does NOT decide whether WAIT or TURN is safe.
    """

    belief = np.asarray(
        belief,
        dtype=np.float32,
    ).copy()

    ego = env.controlled_vehicles[0]

    left_true = env.get_true_traffic_state(
        "left"
    )

    right_true = env.get_true_traffic_state(
        "right"
    )

    # ========================================================
    # EGO
    # ========================================================

    belief[
        EGO_SPEED
    ] = normalize_speed(
        ego.speed
    )

    belief[
        EGO_X
    ] = normalize_x(
        ego.position[0]
    )

    belief[
        EGO_Y
    ] = normalize_ego_y(
        ego.position[1]
    )

    # ========================================================
    # OCCLUSION
    # ========================================================

    belief[
        LEFT_OCCLUSION
    ] = env.get_occlusion_level(
        "left"
    )

    belief[
        RIGHT_OCCLUSION
    ] = env.get_occlusion_level(
        "right"
    )

    # ========================================================
    # CURRENT LOCAL VISIBILITY
    # ========================================================

    left_visible = bool(
        left_true[
            "visible"
        ]
    )

    right_visible = bool(
        right_true[
            "visible"
        ]
    )

    belief[
        LEFT_VISIBLE
    ] = float(
        left_visible
    )

    belief[
        RIGHT_VISIBLE
    ] = float(
        right_visible
    )

    # ========================================================
    # ORACLE
    # ========================================================
    #
    # Oracle receives true information every decision.
    #
    # No communication cost is charged.
    # ========================================================

    if oracle:

        belief[
            LEFT_STATE_KNOWN
        ] = 1.0

        belief[
            LEFT_X
        ] = normalize_x(
            left_true[
                "position"
            ]
        )

        belief[
            LEFT_SPEED
        ] = normalize_speed(
            left_true[
                "speed"
            ]
        )

        belief[
            LEFT_STATE_AGE
        ] = 0.0

        belief[
            LEFT_BEHAVIOR_KNOWN
        ] = 1.0

        belief[
            LEFT_BEHAVIOR
        ] = encode_behavior(
            left_true[
                "behavior"
            ]
        )

        belief[
            LEFT_BEHAVIOR_AGE
        ] = 0.0

        belief[
            RIGHT_STATE_KNOWN
        ] = 1.0

        belief[
            RIGHT_X
        ] = normalize_x(
            right_true[
                "position"
            ]
        )

        belief[
            RIGHT_SPEED
        ] = normalize_speed(
            right_true[
                "speed"
            ]
        )

        belief[
            RIGHT_STATE_AGE
        ] = 0.0

        belief[
            RIGHT_BEHAVIOR_KNOWN
        ] = 1.0

        belief[
            RIGHT_BEHAVIOR
        ] = encode_behavior(
            right_true[
                "behavior"
            ]
        )

        belief[
            RIGHT_BEHAVIOR_AGE
        ] = 0.0

        return belief

    # ========================================================
    # LOCAL-ONLY SENSING
    # ========================================================
    #
    # If traffic is visible, obtain a fresh x/speed
    # measurement.
    #
    # If traffic becomes hidden afterward, the old belief is
    # retained and propagated by the world model.
    # ========================================================

    if left_visible:

        belief[
            LEFT_STATE_KNOWN
        ] = 1.0

        belief[
            LEFT_X
        ] = normalize_x(
            left_true[
                "position"
            ]
        )

        belief[
            LEFT_SPEED
        ] = normalize_speed(
            left_true[
                "speed"
            ]
        )

        belief[
            LEFT_STATE_AGE
        ] = 0.0

    if right_visible:

        belief[
            RIGHT_STATE_KNOWN
        ] = 1.0

        belief[
            RIGHT_X
        ] = normalize_x(
            right_true[
                "position"
            ]
        )

        belief[
            RIGHT_SPEED
        ] = normalize_speed(
            right_true[
                "speed"
            ]
        )

        belief[
            RIGHT_STATE_AGE
        ] = 0.0

    # ========================================================
    # KEEP UNKNOWN VALUES CLEAN
    # ========================================================

    if (
        belief[
            LEFT_STATE_KNOWN
        ]
        < 0.5
    ):

        belief[
            LEFT_X
        ] = 0.0

        belief[
            LEFT_SPEED
        ] = 0.0

        belief[
            LEFT_STATE_AGE
        ] = 0.0

    if (
        belief[
            RIGHT_STATE_KNOWN
        ]
        < 0.5
    ):

        belief[
            RIGHT_X
        ] = 0.0

        belief[
            RIGHT_SPEED
        ] = 0.0

        belief[
            RIGHT_STATE_AGE
        ] = 0.0

    # LOCAL mode does not magically learn behavior.
    #
    # If behavior had somehow been acquired previously, it
    # could remain in the belief. For this oracle/local test,
    # LOCAL never communicates, so normally these stay unknown.

    if (
        belief[
            LEFT_BEHAVIOR_KNOWN
        ]
        < 0.5
    ):

        belief[
            LEFT_BEHAVIOR
        ] = 0.0

        belief[
            LEFT_BEHAVIOR_AGE
        ] = 0.0

    if (
        belief[
            RIGHT_BEHAVIOR_KNOWN
        ]
        < 0.5
    ):

        belief[
            RIGHT_BEHAVIOR
        ] = 0.0

        belief[
            RIGHT_BEHAVIOR_AGE
        ] = 0.0

    return belief


# ============================================================
# ONE WORLD-MODEL STEP
# ============================================================

def predict_step(
    model,
    knowledge_state,
    action,
):
    """
    Predict one imagined WAIT/TURN step.

    No handcrafted safety logic is used.
    """

    model_input = make_model_input(
        knowledge_state=
            knowledge_state,

        action=
            action,
    )

    tensor = torch.tensor(
        model_input,
        dtype=torch.float32,
    ).unsqueeze(
        0
    )

    with torch.no_grad():

        (
            predicted_delta,
            predicted_reward,
            predicted_terminal_logit,
        ) = model(
            tensor
        )

    predicted_delta = (
        predicted_delta[
            0
        ]
        .cpu()
        .numpy()
    )

    predicted_next_state = (
        apply_state_delta(
            knowledge_state=
                knowledge_state,

            predicted_delta=
                predicted_delta,
        )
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
# EVALUATE CANDIDATE PLAN
# ============================================================

def evaluate_plan(
    model,
    initial_knowledge_state,
    waits_before_turn,
    gamma,
):
    """
    Candidate plans:

        TURN

        WAIT -> TURN

        WAIT -> WAIT -> TURN

        ...

    WAIT:
        state evolution comes from the learned world model.

        WAIT reward is the known task cost:
            WAIT_TIME_COST

    TURN:
        terminal driving reward comes from the learned
        world model.

    There is NO:
        TTC threshold
        safe-distance threshold
        collision-distance threshold
        forced WAIT
        forced TURN
    """

    state = np.asarray(
        initial_knowledge_state,
        dtype=np.float32,
    ).copy()

    total_return = 0.0
    discount = 1.0

    # ========================================================
    # IMAGINED WAITS
    # ========================================================

    for _ in range(
        waits_before_turn
    ):

        (
            state,
            _predicted_wait_reward,
            _predicted_terminal_probability,
        ) = predict_step(
            model=model,
            knowledge_state=state,
            action=WAIT,
        )

        wait_reward = (
            WAIT_TIME_COST
            / REWARD_SCALE
        )

        total_return += (
            discount
            * wait_reward
        )

        discount *= gamma

    # ========================================================
    # IMAGINED TURN
    # ========================================================

    (
        _,
        predicted_turn_reward,
        predicted_terminal_probability,
    ) = predict_step(
        model=model,
        knowledge_state=state,
        action=TURN,
    )

    total_return += (
        discount
        * predicted_turn_reward
    )

    return {
        "waits":
            int(
                waits_before_turn
            ),

        "return":
            float(
                total_return
            ),

        "turn_reward":
            float(
                predicted_turn_reward
            ),

        "turn_terminal_probability":
            float(
                predicted_terminal_probability
            ),
    }


# ============================================================
# MPC
# ============================================================

def choose_action(
    model,
    knowledge_state,
    planning_horizon,
    gamma,
):
    """
    Enumerate WAIT^k -> TURN plans.

    Execute only the first action of the highest-value plan.

    The planner replans after every real environment step.
    """

    plans = []

    for waits in range(
        planning_horizon + 1
    ):

        plan = evaluate_plan(
            model=model,

            initial_knowledge_state=
                knowledge_state,

            waits_before_turn=
                waits,

            gamma=
                gamma,
        )

        plans.append(
            plan
        )

    best_plan = max(
        plans,
        key=lambda item:
            item[
                "return"
            ],
    )

    if (
        best_plan[
            "waits"
        ]
        == 0
    ):

        action = "TURN"

    else:

        action = "WAIT"

    return (
        action,
        best_plan,
        plans,
    )


# ============================================================
# PRINT BELIEF
# ============================================================

def print_belief(
    belief,
):

    print(
        (
            "    LEFT: "
            f"occ={belief[LEFT_OCCLUSION]:.1f}, "
            f"visible={int(belief[LEFT_VISIBLE])}, "
            f"known={int(belief[LEFT_STATE_KNOWN])}, "
            f"age="
            f"{belief[LEFT_STATE_AGE] * AGE_SCALE:.0f}"
        )
    )

    if (
        belief[
            LEFT_STATE_KNOWN
        ]
        >= 0.5
    ):

        print(
            (
                "        "
                f"x={belief[LEFT_X] * 100:.2f}, "
                f"v={belief[LEFT_SPEED] * 15:.2f}"
            )
        )

    if (
        belief[
            LEFT_BEHAVIOR_KNOWN
        ]
        >= 0.5
    ):

        print(
            (
                "        "
                f"behavior="
                f"{belief[LEFT_BEHAVIOR]:.0f}, "
                f"behavior_age="
                f"{belief[LEFT_BEHAVIOR_AGE] * AGE_SCALE:.0f}"
            )
        )

    print(
        (
            "    RIGHT: "
            f"occ={belief[RIGHT_OCCLUSION]:.1f}, "
            f"visible={int(belief[RIGHT_VISIBLE])}, "
            f"known={int(belief[RIGHT_STATE_KNOWN])}, "
            f"age="
            f"{belief[RIGHT_STATE_AGE] * AGE_SCALE:.0f}"
        )
    )

    if (
        belief[
            RIGHT_STATE_KNOWN
        ]
        >= 0.5
    ):

        print(
            (
                "        "
                f"x={belief[RIGHT_X] * 100:.2f}, "
                f"v={belief[RIGHT_SPEED] * 15:.2f}"
            )
        )

    if (
        belief[
            RIGHT_BEHAVIOR_KNOWN
        ]
        >= 0.5
    ):

        print(
            (
                "        "
                f"behavior="
                f"{belief[RIGHT_BEHAVIOR]:.0f}, "
                f"behavior_age="
                f"{belief[RIGHT_BEHAVIOR_AGE] * AGE_SCALE:.0f}"
            )
        )


# ============================================================
# PRINT PLAN TABLE
# ============================================================

def print_plan_table(
    plans,
):

    print(
        "    WORLD-MODEL PLANS:"
    )

    for plan in plans:

        waits = plan[
            "waits"
        ]

        predicted_return = (
            plan[
                "return"
            ]
            * REWARD_SCALE
        )

        predicted_turn_reward = (
            plan[
                "turn_reward"
            ]
            * REWARD_SCALE
        )

        if waits == 0:

            label = (
                "TURN NOW"
            )

        elif waits == 1:

            label = (
                "WAIT 1 -> TURN"
            )

        else:

            label = (
                f"WAIT {waits} -> TURN"
            )

        print(
            (
                f"      {label:<18}"
                f"return="
                f"{predicted_return:>8.2f}  "
                f"turn_reward="
                f"{predicted_turn_reward:>8.2f}"
            )
        )


# ============================================================
# RUN ONE REAL EPISODE
# ============================================================

def run_episode(
    env,
    model,
    seed,
    mode,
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

    oracle = (
        mode == ORACLE
    )

    # ========================================================
    # INITIAL BELIEF
    # ========================================================

    belief = np.zeros(
        STATE_SIZE,
        dtype=np.float32,
    )

    belief = (
        update_belief_from_environment(
            env=env,
            belief=belief,
            oracle=oracle,
        )
    )

    waits = 0
    decisions = 0

    success = False
    collision = False
    timed_out = False

    total_task_reward = 0.0

    while (
        decisions
        < max_decisions
    ):

        # ====================================================
        # FUSE CURRENT REAL OBSERVATION
        # ====================================================

        belief = (
            update_belief_from_environment(
                env=env,
                belief=belief,
                oracle=oracle,
            )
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
                belief,

            planning_horizon=
                planning_horizon,

            gamma=
                gamma,
        )

        if verbose:

            print(
                f"\nDecision {decisions}"
            )

            print(
                "    MODE:",
                mode.upper(),
            )

            print_belief(
                belief
            )

            print_plan_table(
                plans
            )

            if (
                best_plan[
                    "waits"
                ]
                == 0
            ):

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

        if (
            drive_action
            == "TURN"
        ):

            (
                success,
                collision,
                returned_reward,
            ) = execute_complete_turn(
                env
            )

            if collision:

                total_task_reward += (
                    -REWARD_SCALE
                )

            elif success:

                total_task_reward += (
                    REWARD_SCALE
                )

            else:

                total_task_reward += float(
                    returned_reward
                )

            break

        # ====================================================
        # REAL WAIT
        # ====================================================
        #
        # Before taking the real WAIT, ask the learned world
        # model to propagate the CURRENT belief one step.
        #
        # Then the real environment advances.
        #
        # Finally, legitimate fresh sensing/oracle information
        # is fused into that propagated belief at the beginning
        # of the next decision.
        # ====================================================

        (
            propagated_belief,
            _,
            _,
        ) = predict_step(
            model=model,
            knowledge_state=belief,
            action=WAIT,
        )

        (
            _,
            _environment_reward,
            terminated,
            truncated,
            _,
        ) = env.step(
            driving_actions[
                "SLOWER"
            ]
        )

        belief = (
            propagated_belief
        )

        waits += 1

        total_task_reward += (
            WAIT_TIME_COST
        )

        if (
            terminated
            or truncated
        ):

            ego = (
                env.controlled_vehicles[
                    0
                ]
            )

            collision = bool(
                ego.crashed
            )

            timed_out = bool(
                not collision
            )

            break

        if (
            render_delay
            > 0.0
        ):

            time.sleep(
                render_delay
            )

    else:

        timed_out = True

    return {
        "success":
            bool(
                success
            ),

        "collision":
            bool(
                collision
            ),

        "timed_out":
            bool(
                timed_out
            ),

        "waits":
            int(
                waits
            ),

        "decisions":
            int(
                decisions
            ),

        "task_reward":
            float(
                total_task_reward
            ),
    }


# ============================================================
# EVALUATE ONE MODE
# ============================================================

def evaluate_mode(
    model,
    mode,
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

    env = OccludedIntersectionEnv(
        render_mode=
            render_mode
    )

    successes = 0
    collisions = 0
    timeouts = 0

    total_waits = 0
    total_decisions = 0
    total_task_reward = 0.0

    print(
        "\n========================================"
    )

    print(
        f"EVALUATING: "
        f"{mode.upper()}"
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
                        f"{mode.upper()} "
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

                mode=mode,

                planning_horizon=
                    planning_horizon,

                gamma=
                    gamma,

                max_decisions=
                    max_decisions,

                verbose=
                    verbose,

                render_delay=(
                    render_delay
                    if render
                    else 0.0
                ),
            )

            successes += int(
                result[
                    "success"
                ]
            )

            collisions += int(
                result[
                    "collision"
                ]
            )

            timeouts += int(
                result[
                    "timed_out"
                ]
            )

            total_waits += (
                result[
                    "waits"
                ]
            )

            total_decisions += (
                result[
                    "decisions"
                ]
            )

            total_task_reward += (
                result[
                    "task_reward"
                ]
            )

            if verbose:

                print(
                    "\nEpisode result:"
                )

                print(
                    "    Success:",
                    result[
                        "success"
                    ],
                )

                print(
                    "    Collision:",
                    result[
                        "collision"
                    ],
                )

                print(
                    "    Timed out:",
                    result[
                        "timed_out"
                    ],
                )

                print(
                    "    Waits:",
                    result[
                        "waits"
                    ],
                )

                print(
                    "    Decisions:",
                    result[
                        "decisions"
                    ],
                )

                print(
                    "    Task reward:",
                    round(
                        result[
                            "task_reward"
                        ],
                        2,
                    ),
                )

            if (
                (episode + 1)
                % 100
                == 0
            ):

                print(
                    (
                        f"    Completed "
                        f"{episode + 1}/"
                        f"{episodes}"
                    ),
                    flush=True,
                )

    finally:

        env.close()

    return {
        "mode":
            mode.upper(),

        "success_rate":
            successes
            / episodes,

        "collision_rate":
            collisions
            / episodes,

        "timeout_rate":
            timeouts
            / episodes,

        "average_waits":
            total_waits
            / episodes,

        "average_decisions":
            total_decisions
            / episodes,

        "average_task_reward":
            total_task_reward
            / episodes,
    }


# ============================================================
# SUMMARY
# ============================================================

def print_summary(
    results,
):

    print(
        "\n"
        "=============================================================="
    )

    print(
        "LOCAL-ONLY VS ORACLE MPC SUMMARY"
    )

    print(
        "=============================================================="
    )

    print(
        (
            f"{'MODE':<12}"
            f"{'SUCCESS':>11}"
            f"{'COLLISION':>12}"
            f"{'TIMEOUT':>10}"
            f"{'AVG WAIT':>11}"
            f"{'AVG DEC':>10}"
            f"{'AVG REWARD':>13}"
        )
    )

    print(
        "-" * 79
    )

    for result in results:

        print(
            (
                f"{result['mode']:<12}"
                f"{result['success_rate']:>10.2%}"
                f"{result['collision_rate']:>11.2%}"
                f"{result['timeout_rate']:>9.2%}"
                f"{result['average_waits']:>11.2f}"
                f"{result['average_decisions']:>10.2f}"
                f"{result['average_task_reward']:>13.2f}"
            )
        )

    print(
        "=============================================================="
    )

    # ========================================================
    # ORACLE GAP
    # ========================================================

    local_result = None
    oracle_result = None

    for result in results:

        if (
            result[
                "mode"
            ]
            == "LOCAL"
        ):

            local_result = result

        elif (
            result[
                "mode"
            ]
            == "ORACLE"
        ):

            oracle_result = result

    if (
        local_result is not None
        and oracle_result is not None
    ):

        success_gap = (
            oracle_result[
                "success_rate"
            ]
            -
            local_result[
                "success_rate"
            ]
        )

        collision_gap = (
            local_result[
                "collision_rate"
            ]
            -
            oracle_result[
                "collision_rate"
            ]
        )

        reward_gap = (
            oracle_result[
                "average_task_reward"
            ]
            -
            local_result[
                "average_task_reward"
            ]
        )

        print(
            "\nORACLE INFORMATION GAP"
        )

        print(
            (
                "    Success improvement: "
                f"{success_gap:+.2%}"
            )
        )

        print(
            (
                "    Collision reduction: "
                f"{collision_gap:+.2%}"
            )
        )

        print(
            (
                "    Average reward improvement: "
                f"{reward_gap:+.2f}"
            )
        )

        print(
            "\nInterpretation:"
        )

        if (
            success_gap > 0.0
            or collision_gap > 0.0
            or reward_gap > 0.0
        ):

            print(
                (
                    "    Oracle information improves "
                    "driving performance."
                )
            )

            print(
                (
                    "    This indicates that communication "
                    "can have planning value."
                )
            )

        else:

            print(
                (
                    "    Oracle information did NOT improve "
                    "driving performance."
                )
            )

            print(
                (
                    "    The scenario/planner should be "
                    "examined before training the request "
                    "policy."
                )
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
            LOCAL,
            ORACLE,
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
        "\nEvaluation:"
    )

    print(
        "    LOCAL  = local sensing + persistent belief"
    )

    print(
        "    ORACLE = true information for free"
    )

    print(
        "\nPlanner:"
    )

    print(
        (
            "    Learned world-model MPC over "
            "WAIT^k -> TURN plans"
        )
    )

    print(
        "    No TTC threshold"
    )

    print(
        "    No safe-distance rule"
    )

    print(
        "    No handcrafted turn rule"
    )

    print(
        "\nWAIT task reward:",
        WAIT_TIME_COST,
    )

    results = []

    if (
        args.mode
        == "all"
    ):

        modes = (
            LOCAL,
            ORACLE,
        )

    else:

        modes = (
            args.mode,
        )

    for mode in modes:

        result = evaluate_mode(
            model=model,

            mode=mode,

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