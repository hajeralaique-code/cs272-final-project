import argparse
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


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


# ============================================================
# CONSTANTS
# ============================================================

WAIT = 0
TURN = 1

ACTION_SIZE = 2

REWARD_SCALE = 100.0

# Waiting is allowed.
# This simply makes unnecessary waiting slightly undesirable.
WAIT_TIME_COST = -1.0


# ============================================================
# BEHAVIOR ENCODING
# ============================================================

BEHAVIOR_TO_VALUE = {
    "decelerate": -1.0,
    "constant": 0.0,
    "accelerate": 1.0,
}

VALUE_TO_BEHAVIOR = {
    -1: "decelerate",
    0: "constant",
    1: "accelerate",
}


# ============================================================
# KNOWLEDGE STATE
# ============================================================
#
# The world model receives what the ego currently knows.
#
#  0  ego speed
#  1  ego x
#  2  ego y
#
#  3  left occlusion level
#  4  left locally visible
#  5  left physical state known
#  6  left x belief
#  7  left speed belief
#  8  left state age
#  9  left behavior known
# 10  left behavior
# 11  left behavior age
#
# 12  right occlusion level
# 13  right locally visible
# 14  right physical state known
# 15  right x belief
# 16  right speed belief
# 17  right state age
# 18  right behavior known
# 19  right behavior
# 20  right behavior age
#
# Age is normalized by AGE_SCALE. A fresh sensor measurement
# or communication reply has age 0. A remembered/predicted
# belief becomes older after each WAIT.
#
# FULL OCCLUSION REQUEST:
#     returns x + speed and refreshes state age
#
# PARTIAL OCCLUSION REQUEST:
#     returns behavior and refreshes behavior age
#
# Local sensing can reveal x + speed whenever a vehicle is
# physically visible, refreshing state age to zero.
#
# No age threshold is used to decide whether to communicate.
# PPO will later learn whether freshness is valuable.
# ============================================================

AGE_SCALE = 10.0
MAX_NORMALIZED_AGE = 1.0

STATE_SIZE = 21

MODEL_INPUT_SIZE = (
    STATE_SIZE
    + ACTION_SIZE
)


# ============================================================
# STATE INDICES
# ============================================================

EGO_SPEED = 0
EGO_X = 1
EGO_Y = 2

LEFT_OCCLUSION = 3
LEFT_VISIBLE = 4
LEFT_STATE_KNOWN = 5
LEFT_X = 6
LEFT_SPEED = 7
LEFT_STATE_AGE = 8
LEFT_BEHAVIOR_KNOWN = 9
LEFT_BEHAVIOR = 10
LEFT_BEHAVIOR_AGE = 11

RIGHT_OCCLUSION = 12
RIGHT_VISIBLE = 13
RIGHT_STATE_KNOWN = 14
RIGHT_X = 15
RIGHT_SPEED = 16
RIGHT_STATE_AGE = 17
RIGHT_BEHAVIOR_KNOWN = 18
RIGHT_BEHAVIOR = 19
RIGHT_BEHAVIOR_AGE = 20


# ============================================================
# CONTINUOUS DYNAMICS INDICES
# ============================================================
#
# The learned model predicts physical motion. Ages are updated
# deterministically because they are timestamps/freshness, not
# hidden road dynamics.
# ============================================================

CONTINUOUS_INDICES = np.asarray(
    [
        EGO_SPEED,
        EGO_X,
        EGO_Y,

        LEFT_X,
        LEFT_SPEED,

        RIGHT_X,
        RIGHT_SPEED,
    ],
    dtype=np.int64,
)

CONTINUOUS_SIZE = len(
    CONTINUOUS_INDICES
)


def increment_age(age):
    return float(
        min(
            MAX_NORMALIZED_AGE,
            float(age) + 1.0 / AGE_SCALE,
        )
    )


# ============================================================
# ACTION ENCODING
# ============================================================

def encode_action(action):

    encoded = np.zeros(
        ACTION_SIZE,
        dtype=np.float32,
    )

    encoded[int(action)] = 1.0

    return encoded


def make_model_input(
    knowledge_state,
    action,
):

    return np.concatenate(
        [
            np.asarray(
                knowledge_state,
                dtype=np.float32,
            ),
            encode_action(
                action
            ),
        ]
    ).astype(
        np.float32
    )


# ============================================================
# TRUE PHYSICAL STATE
# ============================================================

def get_true_state(env):
    """
    Full simulator state.

    This function is used only for:
        dataset construction
        training targets
        oracle/debugging

    It is NOT automatically given to the ego.
    """

    ego = env.controlled_vehicles[0]

    left = env.get_true_traffic_state(
        "left"
    )

    right = env.get_true_traffic_state(
        "right"
    )

    return {
        "ego_speed":
            float(
                ego.speed
            ),

        "ego_x":
            float(
                ego.position[0]
            ),

        "ego_y":
            float(
                ego.position[1]
            ),

        "left_x":
            float(
                left["position"]
            ),

        "left_speed":
            float(
                left["speed"]
            ),

        "left_behavior":
            left["behavior"],

        "left_visible":
            bool(
                left["visible"]
            ),

        "left_occlusion":
            left["occlusion"],

        "right_x":
            float(
                right["position"]
            ),

        "right_speed":
            float(
                right["speed"]
            ),

        "right_behavior":
            right["behavior"],

        "right_visible":
            bool(
                right["visible"]
            ),

        "right_occlusion":
            right["occlusion"],
    }


# ============================================================
# NORMALIZATION
# ============================================================

def normalize_x(x):

    return float(x) / 100.0


def normalize_speed(speed):

    return float(speed) / 15.0


def normalize_ego_y(y):

    return float(y) / 120.0


def encode_behavior(
    behavior,
):

    return float(
        BEHAVIOR_TO_VALUE[
            behavior
        ]
    )


# ============================================================
# INFORMATION / BELIEF DESCRIPTION
# ============================================================

def make_information_state(
    left_request=False,
    right_request=False,
):
    """
    Describe which communication replies have been obtained.

    These are NOT hard-coded driving decisions.

    During training-data generation we expose the world model
    to multiple possible information conditions so it learns
    what predictions are possible with different messages.

    A request means:

        PARTIAL side:
            behavior becomes known

        FULL side:
            x + speed become known

    Local sensing is handled separately and always applies
    whenever traffic is actually visible.
    """

    return {
        "left_request":
            bool(
                left_request
            ),

        "right_request":
            bool(
                right_request
            ),
    }


INFORMATION_CASES = (
    make_information_state(
        False,
        False,
    ),
    make_information_state(
        True,
        False,
    ),
    make_information_state(
        False,
        True,
    ),
    make_information_state(
        True,
        True,
    ),
)


# ============================================================
# KNOWLEDGE STATE CONSTRUCTION
# ============================================================

def make_knowledge_state(
    env,
    information_state,
):
    """
    Construct an INITIAL ego belief.

    This helper is mainly kept for compatibility with planner
    and evaluation code.

    At the instant this state is constructed:
        visible local measurements have age 0
        requested messages have age 0
        unknown information has age 0 and known flag 0

    Persistent aging/propagation across WAIT steps is handled
    by collect_dataset() and apply_state_delta().
    """

    true_state = get_true_state(
        env
    )

    left_requested = bool(
        information_state[
            "left_request"
        ]
    )

    right_requested = bool(
        information_state[
            "right_request"
        ]
    )

    left_partial = (
        true_state[
            "left_occlusion"
        ]
        == "partial"
    )

    right_partial = (
        true_state[
            "right_occlusion"
        ]
        == "partial"
    )

    left_visible = bool(
        true_state[
            "left_visible"
        ]
    )

    right_visible = bool(
        true_state[
            "right_visible"
        ]
    )

    left_state_known = (
        left_visible
        or (
            left_requested
            and not left_partial
        )
    )

    left_behavior_known = (
        left_requested
        and left_partial
    )

    right_state_known = (
        right_visible
        or (
            right_requested
            and not right_partial
        )
    )

    right_behavior_known = (
        right_requested
        and right_partial
    )

    left_x = (
        normalize_x(
            true_state[
                "left_x"
            ]
        )
        if left_state_known
        else 0.0
    )

    left_speed = (
        normalize_speed(
            true_state[
                "left_speed"
            ]
        )
        if left_state_known
        else 0.0
    )

    left_behavior = (
        encode_behavior(
            true_state[
                "left_behavior"
            ]
        )
        if left_behavior_known
        else 0.0
    )

    right_x = (
        normalize_x(
            true_state[
                "right_x"
            ]
        )
        if right_state_known
        else 0.0
    )

    right_speed = (
        normalize_speed(
            true_state[
                "right_speed"
            ]
        )
        if right_state_known
        else 0.0
    )

    right_behavior = (
        encode_behavior(
            true_state[
                "right_behavior"
            ]
        )
        if right_behavior_known
        else 0.0
    )

    return np.asarray(
        [
            normalize_speed(
                true_state[
                    "ego_speed"
                ]
            ),
            normalize_x(
                true_state[
                    "ego_x"
                ]
            ),
            normalize_ego_y(
                true_state[
                    "ego_y"
                ]
            ),

            env.get_occlusion_level(
                "left"
            ),
            float(
                left_visible
            ),
            float(
                left_state_known
            ),
            left_x,
            left_speed,
            0.0,
            float(
                left_behavior_known
            ),
            left_behavior,
            0.0,

            env.get_occlusion_level(
                "right"
            ),
            float(
                right_visible
            ),
            float(
                right_state_known
            ),
            right_x,
            right_speed,
            0.0,
            float(
                right_behavior_known
            ),
            right_behavior,
            0.0,
        ],
        dtype=np.float32,
    )


# ============================================================
# STATE DELTA
# ============================================================

def make_state_delta(
    current_knowledge,
    next_knowledge,
):
    """
    Predict changes rather than absolute next state.

    If a physical traffic state is unknown, its x/speed delta
    is forced to zero.

    This prevents the model from inventing hidden state.
    """

    current_knowledge = np.asarray(
        current_knowledge,
        dtype=np.float32,
    )

    next_knowledge = np.asarray(
        next_knowledge,
        dtype=np.float32,
    )

    delta = (
        next_knowledge[
            CONTINUOUS_INDICES
        ]
        -
        current_knowledge[
            CONTINUOUS_INDICES
        ]
    ).astype(
        np.float32
    )

    # LEFT x/speed occupy positions 3 and 4 in the continuous
    # delta vector.
    if (
        current_knowledge[
            LEFT_STATE_KNOWN
        ]
        < 0.5
    ):

        delta[3] = 0.0
        delta[4] = 0.0

    # RIGHT x/speed occupy positions 5 and 6.
    if (
        current_knowledge[
            RIGHT_STATE_KNOWN
        ]
        < 0.5
    ):

        delta[5] = 0.0
        delta[6] = 0.0

    return delta


# ============================================================
# APPLY PREDICTED DELTA
# ============================================================

def apply_state_delta(
    knowledge_state,
    predicted_delta,
):
    """
    Apply learned physical dynamics to the ego's belief.

    The learned model predicts physical motion.

    Freshness is updated deterministically:
        known state age += 1 decision step
        known behavior age += 1 decision step

    A later real sensor observation or communication reply can
    reset the relevant age to zero.

    This function never decides whether to communicate.
    """

    next_state = np.asarray(
        knowledge_state,
        dtype=np.float32,
    ).copy()

    predicted_delta = np.asarray(
        predicted_delta,
        dtype=np.float32,
    )

    next_state[
        CONTINUOUS_INDICES
    ] += predicted_delta

    # Static episode descriptors.
    next_state[
        LEFT_OCCLUSION
    ] = knowledge_state[
        LEFT_OCCLUSION
    ]

    next_state[
        RIGHT_OCCLUSION
    ] = knowledge_state[
        RIGHT_OCCLUSION
    ]

    # Preserve acquired knowledge.
    next_state[
        LEFT_STATE_KNOWN
    ] = knowledge_state[
        LEFT_STATE_KNOWN
    ]

    next_state[
        RIGHT_STATE_KNOWN
    ] = knowledge_state[
        RIGHT_STATE_KNOWN
    ]

    next_state[
        LEFT_BEHAVIOR_KNOWN
    ] = knowledge_state[
        LEFT_BEHAVIOR_KNOWN
    ]

    next_state[
        RIGHT_BEHAVIOR_KNOWN
    ] = knowledge_state[
        RIGHT_BEHAVIOR_KNOWN
    ]

    next_state[
        LEFT_BEHAVIOR
    ] = knowledge_state[
        LEFT_BEHAVIOR
    ]

    next_state[
        RIGHT_BEHAVIOR
    ] = knowledge_state[
        RIGHT_BEHAVIOR
    ]

    # Age remembered information by one imagined decision step.
    if (
        next_state[
            LEFT_STATE_KNOWN
        ]
        >= 0.5
    ):
        next_state[
            LEFT_STATE_AGE
        ] = increment_age(
            knowledge_state[
                LEFT_STATE_AGE
            ]
        )
    else:
        next_state[
            LEFT_STATE_AGE
        ] = 0.0

    if (
        next_state[
            RIGHT_STATE_KNOWN
        ]
        >= 0.5
    ):
        next_state[
            RIGHT_STATE_AGE
        ] = increment_age(
            knowledge_state[
                RIGHT_STATE_AGE
            ]
        )
    else:
        next_state[
            RIGHT_STATE_AGE
        ] = 0.0

    if (
        next_state[
            LEFT_BEHAVIOR_KNOWN
        ]
        >= 0.5
    ):
        next_state[
            LEFT_BEHAVIOR_AGE
        ] = increment_age(
            knowledge_state[
                LEFT_BEHAVIOR_AGE
            ]
        )
    else:
        next_state[
            LEFT_BEHAVIOR_AGE
        ] = 0.0

    if (
        next_state[
            RIGHT_BEHAVIOR_KNOWN
        ]
        >= 0.5
    ):
        next_state[
            RIGHT_BEHAVIOR_AGE
        ] = increment_age(
            knowledge_state[
                RIGHT_BEHAVIOR_AGE
            ]
        )
    else:
        next_state[
            RIGHT_BEHAVIOR_AGE
        ] = 0.0

    # Infer current visibility only when a physical position
    # belief exists. This is geometry, not a request rule.
    if (
        next_state[
            LEFT_STATE_KNOWN
        ]
        >= 0.5
    ):
        left_x = float(
            next_state[
                LEFT_X
            ]
            * 100.0
        )

        left_boundary = (
            35.0
            if next_state[
                LEFT_OCCLUSION
            ] < 0.75
            else 11.0
        )

        next_state[
            LEFT_VISIBLE
        ] = float(
            -left_boundary
            <= left_x
            <= left_boundary
        )
    else:
        next_state[
            LEFT_VISIBLE
        ] = 0.0

    if (
        next_state[
            RIGHT_STATE_KNOWN
        ]
        >= 0.5
    ):
        right_x = float(
            next_state[
                RIGHT_X
            ]
            * 100.0
        )

        right_boundary = (
            35.0
            if next_state[
                RIGHT_OCCLUSION
            ] < 0.75
            else 11.0
        )

        next_state[
            RIGHT_VISIBLE
        ] = float(
            -right_boundary
            <= right_x
            <= right_boundary
        )
    else:
        next_state[
            RIGHT_VISIBLE
        ] = 0.0

    # Unknown values stay clean.
    if (
        next_state[
            LEFT_STATE_KNOWN
        ]
        < 0.5
    ):
        next_state[
            LEFT_X
        ] = 0.0
        next_state[
            LEFT_SPEED
        ] = 0.0
        next_state[
            LEFT_STATE_AGE
        ] = 0.0

    if (
        next_state[
            RIGHT_STATE_KNOWN
        ]
        < 0.5
    ):
        next_state[
            RIGHT_X
        ] = 0.0
        next_state[
            RIGHT_SPEED
        ] = 0.0
        next_state[
            RIGHT_STATE_AGE
        ] = 0.0

    if (
        next_state[
            LEFT_BEHAVIOR_KNOWN
        ]
        < 0.5
    ):
        next_state[
            LEFT_BEHAVIOR
        ] = 0.0
        next_state[
            LEFT_BEHAVIOR_AGE
        ] = 0.0

    if (
        next_state[
            RIGHT_BEHAVIOR_KNOWN
        ]
        < 0.5
    ):
        next_state[
            RIGHT_BEHAVIOR
        ] = 0.0
        next_state[
            RIGHT_BEHAVIOR_AGE
        ] = 0.0

    return next_state


# ============================================================
# COMPLETE TURN EXECUTION
# ============================================================

def execute_complete_turn(
    env,
    max_steps=20,
):
    """
    Execute the ego's complete left turn in the REAL simulator.

    This is used only to obtain the actual task outcome for
    world-model training/evaluation.

    No safety rule is used.

    Once TURN is selected, the ego executes the maneuver.
    """

    driving_actions = (
        env.action_type.actions_indexes
    )

    terminated = False
    truncated = False

    returned_reward = 0.0

    for _ in range(
        max_steps
    ):

        (
            _,
            returned_reward,
            terminated,
            truncated,
            _,
        ) = env.step(
            driving_actions[
                "FASTER"
            ]
        )

        ego = (
            env.controlled_vehicles[0]
        )

        if ego.crashed:

            return (
                False,
                True,
                returned_reward,
            )

        # Once the ego has moved sufficiently through the turn
        # and onto the destination road, count it as success.
        #
        # This is an outcome detector, not a safe-turn rule.
        if (
            ego.position[0]
            < -8.0
        ):

            return (
                True,
                False,
                returned_reward,
            )

        if (
            terminated
            or truncated
        ):

            break

    ego = (
        env.controlled_vehicles[0]
    )

    collision = bool(
        ego.crashed
    )

    success = bool(
        not collision
        and ego.position[0] < -8.0
    )

    return (
        success,
        collision,
        returned_reward,
    )


# ============================================================
# TERMINAL REWARD
# ============================================================

def get_terminal_reward(
    success,
    collision,
    returned_reward,
):

    if collision:

        return -100.0

    if success:

        return 100.0

    if np.isscalar(
        returned_reward
    ):

        return float(
            np.clip(
                float(
                    returned_reward
                ),
                -REWARD_SCALE,
                REWARD_SCALE,
            )
        )

    return 0.0


# ============================================================
# DATA COLLECTION
# ============================================================

def collect_dataset(
    episodes,
    seed,
):
    """
    Collect experience from the randomized intersection.

    Four parallel information histories are used only to give
    the world model broad coverage:

        NONE
        LEFT
        RIGHT
        BOTH

    For LEFT/RIGHT/BOTH, the corresponding communication
    message is received ONCE at the beginning of the history.
    It is not silently refreshed every WAIT.

    Afterward:
        local sensing can refresh x/speed when visible
        remembered x/speed is propagated while hidden
        state age increases while no fresh state arrives
        behavior age increases while no fresh behavior arrives

    This is dataset coverage, not a learned request policy.
    """

    env = OccludedIntersectionEnv(
        render_mode=None
    )

    driving_actions = (
        env.action_type.actions_indexes
    )

    rng = np.random.default_rng(
        seed
    )

    inputs = []
    state_deltas = []
    rewards = []
    terminals = []

    physical_waits = 0
    physical_turns = 0
    successful_turns = 0
    collisions = 0

    partial_left_count = 0
    full_left_count = 0
    partial_right_count = 0
    full_right_count = 0

    behavior_counts = {
        "constant": 0,
        "accelerate": 0,
        "decelerate": 0,
    }

    print(
        "\n========================================"
    )
    print(
        "COLLECTING AGE-AWARE PERSISTENT-BELIEF DATA"
    )
    print(
        "========================================"
    )

    def refresh_from_real_world(
        belief,
        information_state=None,
        apply_communication=False,
    ):
        """
        Fuse legitimate fresh information into a propagated
        belief.

        The belief is expected to have already been propagated
        through the previous WAIT when this is called after an
        environment step.

        Local sensing always refreshes visible x/speed.

        Communication is applied only when
        apply_communication=True. In this dataset collector that
        happens at history initialization, so messages can age.
        """

        true_state = get_true_state(
            env
        )

        if belief is None:
            belief = np.zeros(
                STATE_SIZE,
                dtype=np.float32,
            )
        else:
            belief = np.asarray(
                belief,
                dtype=np.float32,
            ).copy()

        belief[
            EGO_SPEED
        ] = normalize_speed(
            true_state[
                "ego_speed"
            ]
        )
        belief[
            EGO_X
        ] = normalize_x(
            true_state[
                "ego_x"
            ]
        )
        belief[
            EGO_Y
        ] = normalize_ego_y(
            true_state[
                "ego_y"
            ]
        )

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

        left_visible = bool(
            true_state[
                "left_visible"
            ]
        )
        right_visible = bool(
            true_state[
                "right_visible"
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

        # Fresh local sensing.
        if left_visible:
            belief[
                LEFT_STATE_KNOWN
            ] = 1.0
            belief[
                LEFT_X
            ] = normalize_x(
                true_state[
                    "left_x"
                ]
            )
            belief[
                LEFT_SPEED
            ] = normalize_speed(
                true_state[
                    "left_speed"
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
                true_state[
                    "right_x"
                ]
            )
            belief[
                RIGHT_SPEED
            ] = normalize_speed(
                true_state[
                    "right_speed"
                ]
            )
            belief[
                RIGHT_STATE_AGE
            ] = 0.0

        # Optional fresh communication event.
        if (
            apply_communication
            and information_state is not None
        ):
            left_requested = bool(
                information_state[
                    "left_request"
                ]
            )
            right_requested = bool(
                information_state[
                    "right_request"
                ]
            )

            left_partial = (
                true_state[
                    "left_occlusion"
                ]
                == "partial"
            )
            right_partial = (
                true_state[
                    "right_occlusion"
                ]
                == "partial"
            )

            if left_requested:
                if left_partial:
                    belief[
                        LEFT_BEHAVIOR_KNOWN
                    ] = 1.0
                    belief[
                        LEFT_BEHAVIOR
                    ] = encode_behavior(
                        true_state[
                            "left_behavior"
                        ]
                    )
                    belief[
                        LEFT_BEHAVIOR_AGE
                    ] = 0.0
                else:
                    belief[
                        LEFT_STATE_KNOWN
                    ] = 1.0
                    belief[
                        LEFT_X
                    ] = normalize_x(
                        true_state[
                            "left_x"
                        ]
                    )
                    belief[
                        LEFT_SPEED
                    ] = normalize_speed(
                        true_state[
                            "left_speed"
                        ]
                    )
                    belief[
                        LEFT_STATE_AGE
                    ] = 0.0

            if right_requested:
                if right_partial:
                    belief[
                        RIGHT_BEHAVIOR_KNOWN
                    ] = 1.0
                    belief[
                        RIGHT_BEHAVIOR
                    ] = encode_behavior(
                        true_state[
                            "right_behavior"
                        ]
                    )
                    belief[
                        RIGHT_BEHAVIOR_AGE
                    ] = 0.0
                else:
                    belief[
                        RIGHT_STATE_KNOWN
                    ] = 1.0
                    belief[
                        RIGHT_X
                    ] = normalize_x(
                        true_state[
                            "right_x"
                        ]
                    )
                    belief[
                        RIGHT_SPEED
                    ] = normalize_speed(
                        true_state[
                            "right_speed"
                        ]
                    )
                    belief[
                        RIGHT_STATE_AGE
                    ] = 0.0

        # Keep unknown fields clean.
        if (
            belief[
                LEFT_STATE_KNOWN
            ] < 0.5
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
            ] < 0.5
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

        if (
            belief[
                LEFT_BEHAVIOR_KNOWN
            ] < 0.5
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
            ] < 0.5
        ):
            belief[
                RIGHT_BEHAVIOR
            ] = 0.0
            belief[
                RIGHT_BEHAVIOR_AGE
            ] = 0.0

        return belief

    def propagate_belief_target(
        belief,
    ):
        """
        Construct the target belief after one WAIT without
        leaking hidden future truth.

        This uses simple belief propagation for the TRAINING
        TARGET:
            x <- x +/- speed * one decision step

        The neural world model still learns this transition
        from examples; the final planner does not call this
        helper.

        Behavior labels affect speed belief when known:
            accelerate  -> +0.6 m/s per decision step
            decelerate  -> -0.6 m/s per decision step
            constant    -> unchanged

        Direction:
            left traffic moves toward +x
            right traffic moves toward -x
        """

        next_belief = np.asarray(
            belief,
            dtype=np.float32,
        ).copy()

        # Age all remembered information first.
        if (
            next_belief[
                LEFT_STATE_KNOWN
            ] >= 0.5
        ):
            next_belief[
                LEFT_STATE_AGE
            ] = increment_age(
                next_belief[
                    LEFT_STATE_AGE
                ]
            )

            left_speed = float(
                next_belief[
                    LEFT_SPEED
                ] * 15.0
            )

            if (
                next_belief[
                    LEFT_BEHAVIOR_KNOWN
                ] >= 0.5
            ):
                behavior = float(
                    next_belief[
                        LEFT_BEHAVIOR
                    ]
                )
                left_speed = float(
                    np.clip(
                        left_speed + 0.6 * behavior,
                        1.0,
                        12.0,
                    )
                )

            left_x = float(
                next_belief[
                    LEFT_X
                ] * 100.0
            )

            left_x += left_speed

            next_belief[
                LEFT_X
            ] = left_x / 100.0
            next_belief[
                LEFT_SPEED
            ] = left_speed / 15.0

        if (
            next_belief[
                RIGHT_STATE_KNOWN
            ] >= 0.5
        ):
            next_belief[
                RIGHT_STATE_AGE
            ] = increment_age(
                next_belief[
                    RIGHT_STATE_AGE
                ]
            )

            right_speed = float(
                next_belief[
                    RIGHT_SPEED
                ] * 15.0
            )

            if (
                next_belief[
                    RIGHT_BEHAVIOR_KNOWN
                ] >= 0.5
            ):
                behavior = float(
                    next_belief[
                        RIGHT_BEHAVIOR
                    ]
                )
                right_speed = float(
                    np.clip(
                        right_speed + 0.6 * behavior,
                        1.0,
                        12.0,
                    )
                )

            right_x = float(
                next_belief[
                    RIGHT_X
                ] * 100.0
            )

            right_x -= right_speed

            next_belief[
                RIGHT_X
            ] = right_x / 100.0
            next_belief[
                RIGHT_SPEED
            ] = right_speed / 15.0

        if (
            next_belief[
                LEFT_BEHAVIOR_KNOWN
            ] >= 0.5
        ):
            next_belief[
                LEFT_BEHAVIOR_AGE
            ] = increment_age(
                next_belief[
                    LEFT_BEHAVIOR_AGE
                ]
            )

        if (
            next_belief[
                RIGHT_BEHAVIOR_KNOWN
            ] >= 0.5
        ):
            next_belief[
                RIGHT_BEHAVIOR_AGE
            ] = increment_age(
                next_belief[
                    RIGHT_BEHAVIOR_AGE
                ]
            )

        return next_belief

    for episode in range(
        episodes
    ):
        env.reset(
            seed=(
                seed
                + episode
            )
        )

        scenario = (
            env.get_scenario_description()
        )

        if (
            scenario[
                "left"
            ][
                "occlusion"
            ] == "partial"
        ):
            partial_left_count += 1
        else:
            full_left_count += 1

        if (
            scenario[
                "right"
            ][
                "occlusion"
            ] == "partial"
        ):
            partial_right_count += 1
        else:
            full_right_count += 1

        behavior_counts[
            scenario[
                "left"
            ][
                "behavior"
            ]
        ] += 1

        behavior_counts[
            scenario[
                "right"
            ][
                "behavior"
            ]
        ] += 1

        terminated = False
        truncated = False

        # Initialize four histories. Communication is a fresh
        # event here and will then age unless local sensing
        # refreshes the physical state.
        beliefs = []

        for information_state in INFORMATION_CASES:
            belief = refresh_from_real_world(
                belief=None,
                information_state=
                    information_state,
                apply_communication=True,
            )
            beliefs.append(
                belief
            )

        # Random driving exploration only for dataset coverage.
        turn_after_waits = int(
            rng.integers(
                0,
                9,
            )
        )

        waits_completed = 0

        while not (
            terminated
            or truncated
        ):
            if (
                waits_completed
                >= turn_after_waits
            ):
                current_beliefs = [
                    belief.copy()
                    for belief
                    in beliefs
                ]

                (
                    success,
                    collision,
                    returned_reward,
                ) = execute_complete_turn(
                    env
                )

                terminal_reward = (
                    get_terminal_reward(
                        success=
                            success,
                        collision=
                            collision,
                        returned_reward=
                            returned_reward,
                    )
                )

                normalized_reward = (
                    terminal_reward
                    / REWARD_SCALE
                )

                for knowledge_state in current_beliefs:
                    inputs.append(
                        make_model_input(
                            knowledge_state=
                                knowledge_state,
                            action=
                                TURN,
                        )
                    )
                    state_deltas.append(
                        np.zeros(
                            CONTINUOUS_SIZE,
                            dtype=np.float32,
                        )
                    )
                    rewards.append(
                        normalized_reward
                    )
                    terminals.append(
                        1.0
                    )

                physical_turns += 1
                successful_turns += int(
                    success
                )
                collisions += int(
                    collision
                )
                break

            current_beliefs = [
                belief.copy()
                for belief
                in beliefs
            ]

            # First build belief predictions from information
            # available BEFORE the real environment advances.
            propagated_beliefs = [
                propagate_belief_target(
                    belief
                )
                for belief
                in current_beliefs
            ]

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

            # Fuse only legitimate fresh LOCAL observations.
            # No automatic communication refresh occurs here.
            next_beliefs = []

            for propagated in propagated_beliefs:
                updated = refresh_from_real_world(
                    belief=propagated,
                    information_state=None,
                    apply_communication=False,
                )
                next_beliefs.append(
                    updated
                )

            terminal = float(
                terminated
                or truncated
            )

            normalized_reward = (
                WAIT_TIME_COST
                / REWARD_SCALE
            )

            for (
                current_belief,
                next_belief,
            ) in zip(
                current_beliefs,
                next_beliefs,
            ):
                inputs.append(
                    make_model_input(
                        knowledge_state=
                            current_belief,
                        action=
                            WAIT,
                    )
                )

                state_deltas.append(
                    make_state_delta(
                        current_knowledge=
                            current_belief,
                        next_knowledge=
                            next_belief,
                    )
                )

                rewards.append(
                    normalized_reward
                )
                terminals.append(
                    terminal
                )

            beliefs = next_beliefs
            physical_waits += 1
            waits_completed += 1

            if (
                terminated
                or truncated
            ):
                break

        if (
            (episode + 1)
            % 100 == 0
        ):
            print(
                f"Episodes collected: "
                f"{episode + 1}/{episodes}",
                flush=True,
            )

    env.close()

    inputs = np.asarray(
        inputs,
        dtype=np.float32,
    )

    state_deltas = np.asarray(
        state_deltas,
        dtype=np.float32,
    )

    rewards = np.asarray(
        rewards,
        dtype=np.float32,
    ).reshape(
        -1,
        1,
    )

    terminals = np.asarray(
        terminals,
        dtype=np.float32,
    ).reshape(
        -1,
        1,
    )

    print(
        "\nDataset complete."
    )
    print(
        "Physical WAIT transitions:",
        physical_waits,
    )
    print(
        "Physical TURN attempts:",
        physical_turns,
    )
    print(
        "Successful turns:",
        successful_turns,
    )
    print(
        "Collisions:",
        collisions,
    )

    if physical_turns > 0:
        print(
            "Turn success rate:",
            f"{100.0 * successful_turns / physical_turns:.2f}%",
        )
        print(
            "Turn collision rate:",
            f"{100.0 * collisions / physical_turns:.2f}%",
        )

    print(
        "\nScenario coverage:"
    )
    print(
        "  LEFT partial:",
        partial_left_count,
    )
    print(
        "  LEFT full:",
        full_left_count,
    )
    print(
        "  RIGHT partial:",
        partial_right_count,
    )
    print(
        "  RIGHT full:",
        full_right_count,
    )
    print(
        "  constant behavior:",
        behavior_counts[
            "constant"
        ],
    )
    print(
        "  accelerate behavior:",
        behavior_counts[
            "accelerate"
        ],
    )
    print(
        "  decelerate behavior:",
        behavior_counts[
            "decelerate"
        ],
    )
    print(
        "\nWAIT task reward:",
        WAIT_TIME_COST,
    )
    print(
        "Total training examples:",
        len(
            inputs
        ),
    )

    return (
        inputs,
        state_deltas,
        rewards,
        terminals,
    )


# ============================================================
# DRIVING WORLD MODEL
# ============================================================

class DrivingWorldModel(nn.Module):
    """
    Learned world model.

    Input:
        ego knowledge state
        +
        WAIT/TURN action

    Output:
        continuous physical-state delta
        normalized reward
        terminal logit
    """

    def __init__(self):

        super().__init__()

        self.backbone = nn.Sequential(

            nn.Linear(
                MODEL_INPUT_SIZE,
                256,
            ),

            nn.ReLU(),

            nn.Linear(
                256,
                256,
            ),

            nn.ReLU(),

            nn.Linear(
                256,
                256,
            ),

            nn.ReLU(),

            nn.Linear(
                256,
                128,
            ),

            nn.ReLU(),
        )

        self.delta_head = nn.Linear(
            128,
            CONTINUOUS_SIZE,
        )

        self.reward_head = nn.Linear(
            128,
            1,
        )

        self.terminal_head = nn.Linear(
            128,
            1,
        )

    def forward(
        self,
        model_input,
    ):

        hidden = self.backbone(
            model_input
        )

        predicted_delta = (
            self.delta_head(
                hidden
            )
        )

        # Keep normalized reward in [-1, 1].
        predicted_reward = torch.tanh(
            self.reward_head(
                hidden
            )
        )

        predicted_terminal_logit = (
            self.terminal_head(
                hidden
            )
        )

        return (
            predicted_delta,
            predicted_reward,
            predicted_terminal_logit,
        )


# ============================================================
# TRAIN / VALIDATION SPLIT
# ============================================================

def split_indices(
    count,
    seed,
):

    indices = np.arange(
        count
    )

    rng = np.random.default_rng(
        seed
    )

    rng.shuffle(
        indices
    )

    split = int(
        count * 0.8
    )

    return (
        indices[:split],
        indices[split:],
    )


# ============================================================
# TRAIN MODEL
# ============================================================

def train_model(
    inputs,
    state_deltas,
    rewards,
    terminals,
    epochs,
    batch_size,
    model_path,
    seed,
):

    torch.manual_seed(
        seed
    )

    (
        train_indices,
        validation_indices,
    ) = split_indices(
        len(
            inputs
        ),
        seed,
    )

    train_dataset = TensorDataset(

        torch.from_numpy(
            inputs[
                train_indices
            ]
        ),

        torch.from_numpy(
            state_deltas[
                train_indices
            ]
        ),

        torch.from_numpy(
            rewards[
                train_indices
            ]
        ),

        torch.from_numpy(
            terminals[
                train_indices
            ]
        ),
    )

    validation_dataset = TensorDataset(

        torch.from_numpy(
            inputs[
                validation_indices
            ]
        ),

        torch.from_numpy(
            state_deltas[
                validation_indices
            ]
        ),

        torch.from_numpy(
            rewards[
                validation_indices
            ]
        ),

        torch.from_numpy(
            terminals[
                validation_indices
            ]
        ),
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
    )

    validation_loader = DataLoader(
        validation_dataset,
        batch_size=batch_size,
        shuffle=False,
    )

    model = DrivingWorldModel()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=1e-3,
    )

    reward_loss_function = (
        nn.MSELoss()
    )

    train_terminal_values = (
        terminals[
            train_indices
        ].reshape(
            -1
        )
    )

    terminal_positive = max(
        float(
            train_terminal_values.sum()
        ),
        1.0,
    )

    terminal_negative = max(
        float(
            len(
                train_terminal_values
            )
            -
            train_terminal_values.sum()
        ),
        1.0,
    )

    terminal_positive_weight = (
        terminal_negative
        / terminal_positive
    )

    terminal_loss_function = (
        nn.BCEWithLogitsLoss(
            pos_weight=torch.tensor(
                terminal_positive_weight,
                dtype=torch.float32,
            )
        )
    )

    print(
        "\n========================================"
    )

    print(
        "TRAINING DRIVING WORLD MODEL"
    )

    print(
        "========================================"
    )

    print(
        "State size:",
        STATE_SIZE,
    )

    print(
        "Model input size:",
        MODEL_INPUT_SIZE,
    )

    print(
        "Training samples:",
        len(
            train_dataset
        ),
    )

    print(
        "Validation samples:",
        len(
            validation_dataset
        ),
    )

    print(
        "Terminal positive weight:",
        round(
            terminal_positive_weight,
            3,
        ),
    )

    for epoch in range(
        epochs
    ):

        # ====================================================
        # TRAIN
        # ====================================================

        model.train()

        total_loss = 0.0
        total_delta_loss = 0.0
        total_reward_loss = 0.0
        total_terminal_loss = 0.0

        for (
            input_batch,
            delta_batch,
            reward_batch,
            terminal_batch,
        ) in train_loader:

            optimizer.zero_grad()

            (
                predicted_delta,
                predicted_reward,
                predicted_terminal_logit,
            ) = model(
                input_batch
            )

            # Dynamics matter only for WAIT/nonterminal data.
            nonterminal_mask = (
                1.0
                - terminal_batch
            )

            delta_error = (
                predicted_delta
                - delta_batch
            ) ** 2

            delta_error = (
                delta_error.mean(
                    dim=1,
                    keepdim=True,
                )
            )

            delta_loss = (
                (
                    delta_error
                    * nonterminal_mask
                ).sum()
                /
                (
                    nonterminal_mask.sum()
                    + 1e-6
                )
            )

            reward_loss = (
                reward_loss_function(
                    predicted_reward,
                    reward_batch,
                )
            )

            terminal_loss = (
                terminal_loss_function(
                    predicted_terminal_logit,
                    terminal_batch,
                )
            )

            loss = (
                delta_loss
                + reward_loss
                + terminal_loss
            )

            loss.backward()

            optimizer.step()

            batch_count = len(
                input_batch
            )

            total_loss += (
                loss.item()
                * batch_count
            )

            total_delta_loss += (
                delta_loss.item()
                * batch_count
            )

            total_reward_loss += (
                reward_loss.item()
                * batch_count
            )

            total_terminal_loss += (
                terminal_loss.item()
                * batch_count
            )

        total_loss /= len(
            train_dataset
        )

        total_delta_loss /= len(
            train_dataset
        )

        total_reward_loss /= len(
            train_dataset
        )

        total_terminal_loss /= len(
            train_dataset
        )

        # ====================================================
        # VALIDATION
        # ====================================================

        model.eval()

        delta_squared_error = 0.0
        delta_count = 0

        reward_squared_error = 0.0
        reward_count = 0

        terminal_correct = 0
        terminal_count = 0

        with torch.no_grad():

            for (
                input_batch,
                delta_batch,
                reward_batch,
                terminal_batch,
            ) in validation_loader:

                (
                    predicted_delta,
                    predicted_reward,
                    predicted_terminal_logit,
                ) = model(
                    input_batch
                )

                nonterminal = (
                    terminal_batch[
                        :,
                        0
                    ]
                    < 0.5
                )

                if nonterminal.any():

                    error = (
                        predicted_delta[
                            nonterminal
                        ]
                        -
                        delta_batch[
                            nonterminal
                        ]
                    ) ** 2

                    delta_squared_error += float(
                        error.sum().item()
                    )

                    delta_count += (
                        error.numel()
                    )

                reward_error = (
                    predicted_reward
                    - reward_batch
                ) ** 2

                reward_squared_error += float(
                    reward_error.sum().item()
                )

                reward_count += (
                    reward_error.numel()
                )

                terminal_prediction = (
                    torch.sigmoid(
                        predicted_terminal_logit
                    )
                    >= 0.5
                ).float()

                terminal_correct += int(
                    (
                        terminal_prediction
                        == terminal_batch
                    )
                    .sum()
                    .item()
                )

                terminal_count += len(
                    terminal_batch
                )

        validation_delta_mse = (
            delta_squared_error
            /
            max(
                delta_count,
                1,
            )
        )

        validation_reward_mse = (
            reward_squared_error
            /
            max(
                reward_count,
                1,
            )
        )

        terminal_accuracy = (
            terminal_correct
            /
            max(
                terminal_count,
                1,
            )
        )

        if (
            epoch == 0
            or
            (epoch + 1) % 5 == 0
            or
            epoch == epochs - 1
        ):

            print(
                f"Epoch "
                f"{epoch + 1:3d}/{epochs} | "
                f"loss={total_loss:.6f} | "
                f"delta={total_delta_loss:.6f} | "
                f"reward={total_reward_loss:.6f} | "
                f"terminal={total_terminal_loss:.6f} | "
                f"val_delta_mse="
                f"{validation_delta_mse:.6f} | "
                f"val_reward_mse="
                f"{validation_reward_mse:.6f} | "
                f"terminal_acc="
                f"{terminal_accuracy:.2%}"
            )

    directory = os.path.dirname(
        model_path
    )

    if directory:

        os.makedirs(
            directory,
            exist_ok=True,
        )

    torch.save(
        model.state_dict(),
        model_path,
    )

    print(
        "\nSaved driving world model:",
        model_path,
    )

    return model


# ============================================================
# INFORMATION-LEVEL EVALUATION
# ============================================================

def evaluate_information_levels(
    model,
    inputs,
    rewards,
    terminals,
):

    names = (
        "NONE",
        "LEFT",
        "RIGHT",
        "BOTH",
    )

    model.eval()

    print(
        "\n========================================"
    )

    print(
        "ERROR BY INFORMATION CONDITION"
    )

    print(
        "========================================"
    )

    with torch.no_grad():

        for offset, name in enumerate(
            names
        ):

            indices = np.arange(
                offset,
                len(
                    inputs
                ),
                4,
            )

            input_tensor = (
                torch.from_numpy(
                    inputs[
                        indices
                    ]
                )
            )

            (
                _,
                predicted_reward,
                predicted_terminal_logit,
            ) = model(
                input_tensor
            )

            predicted_reward = (
                predicted_reward[
                    :,
                    0
                ]
                .cpu()
                .numpy()
            )

            true_reward = (
                rewards[
                    indices,
                    0
                ]
            )

            reward_mse = float(
                np.mean(
                    (
                        predicted_reward
                        - true_reward
                    ) ** 2
                )
            )

            predicted_terminal = (
                torch.sigmoid(
                    predicted_terminal_logit[
                        :,
                        0
                    ]
                )
                .cpu()
                .numpy()
                >= 0.5
            )

            true_terminal = (
                terminals[
                    indices,
                    0
                ]
                >= 0.5
            )

            terminal_accuracy = float(
                np.mean(
                    predicted_terminal
                    == true_terminal
                )
            )

            print(
                f"{name:<8} | "
                f"reward_mse="
                f"{reward_mse:.6f} | "
                f"terminal_acc="
                f"{terminal_accuracy:.2%}"
            )


# ============================================================
# SHOW EXAMPLES
# ============================================================

def show_examples(
    model,
    inputs,
    state_deltas,
    rewards,
    terminals,
    examples,
):

    model.eval()

    rng = np.random.default_rng(
        12345
    )

    sample_count = min(
        examples,
        len(
            inputs
        ),
    )

    indices = rng.choice(
        len(
            inputs
        ),
        size=sample_count,
        replace=False,
    )

    print(
        "\n========================================"
    )

    print(
        "DRIVING WORLD-MODEL EXAMPLES"
    )

    print(
        "========================================"
    )

    with torch.no_grad():

        for number, index in enumerate(
            indices,
            start=1,
        ):

            model_input = (
                inputs[
                    index
                ]
            )

            knowledge_state = (
                model_input[
                    :STATE_SIZE
                ]
            )

            tensor = (
                torch.from_numpy(
                    model_input[
                        None,
                        :
                    ]
                )
            )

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

            actual_delta = (
                state_deltas[
                    index
                ]
            )

            actual_next_state = (
                apply_state_delta(
                    knowledge_state=
                        knowledge_state,

                    predicted_delta=
                        actual_delta,
                )
            )

            predicted_reward_value = float(
                predicted_reward[
                    0,
                    0
                ].item()
                * REWARD_SCALE
            )

            actual_reward_value = float(
                rewards[
                    index,
                    0
                ]
                * REWARD_SCALE
            )

            predicted_terminal_probability = float(
                torch.sigmoid(
                    predicted_terminal_logit[
                        0,
                        0
                    ]
                ).item()
            )

            action = int(
                np.argmax(
                    model_input[
                        STATE_SIZE:
                    ]
                )
            )

            action_name = (
                "WAIT"
                if action == WAIT
                else "TURN"
            )

            print(
                f"\nExample {number}"
            )

            print(
                "Action:",
                action_name,
            )

            print(
                (
                    "LEFT: "
                    f"occ={knowledge_state[LEFT_OCCLUSION]:.1f}, "
                    f"visible={int(knowledge_state[LEFT_VISIBLE])}, "
                    f"state_known={int(knowledge_state[LEFT_STATE_KNOWN])}, "
                    f"state_age={knowledge_state[LEFT_STATE_AGE] * AGE_SCALE:.0f}, "
                    f"behavior_known="
                    f"{int(knowledge_state[LEFT_BEHAVIOR_KNOWN])}, "
                    f"behavior_age={knowledge_state[LEFT_BEHAVIOR_AGE] * AGE_SCALE:.0f}"
                )
            )

            if (
                knowledge_state[
                    LEFT_STATE_KNOWN
                ]
                >= 0.5
            ):

                print(
                    (
                        "  x="
                        f"{knowledge_state[LEFT_X] * 100:.2f}, "
                        "v="
                        f"{knowledge_state[LEFT_SPEED] * 15:.2f}"
                    )
                )

            if (
                knowledge_state[
                    LEFT_BEHAVIOR_KNOWN
                ]
                >= 0.5
            ):

                behavior_value = int(
                    round(
                        float(
                            knowledge_state[
                                LEFT_BEHAVIOR
                            ]
                        )
                    )
                )

                print(
                    "  behavior=",
                    VALUE_TO_BEHAVIOR.get(
                        behavior_value,
                        "unknown",
                    ),
                )

            print(
                (
                    "RIGHT: "
                    f"occ={knowledge_state[RIGHT_OCCLUSION]:.1f}, "
                    f"visible={int(knowledge_state[RIGHT_VISIBLE])}, "
                    f"state_known={int(knowledge_state[RIGHT_STATE_KNOWN])}, "
                    f"state_age={knowledge_state[RIGHT_STATE_AGE] * AGE_SCALE:.0f}, "
                    f"behavior_known="
                    f"{int(knowledge_state[RIGHT_BEHAVIOR_KNOWN])}, "
                    f"behavior_age={knowledge_state[RIGHT_BEHAVIOR_AGE] * AGE_SCALE:.0f}"
                )
            )

            if (
                knowledge_state[
                    RIGHT_STATE_KNOWN
                ]
                >= 0.5
            ):

                print(
                    (
                        "  x="
                        f"{knowledge_state[RIGHT_X] * 100:.2f}, "
                        "v="
                        f"{knowledge_state[RIGHT_SPEED] * 15:.2f}"
                    )
                )

            if (
                knowledge_state[
                    RIGHT_BEHAVIOR_KNOWN
                ]
                >= 0.5
            ):

                behavior_value = int(
                    round(
                        float(
                            knowledge_state[
                                RIGHT_BEHAVIOR
                            ]
                        )
                    )
                )

                print(
                    "  behavior=",
                    VALUE_TO_BEHAVIOR.get(
                        behavior_value,
                        "unknown",
                    ),
                )

            print(
                "Actual reward:",
                round(
                    actual_reward_value,
                    3,
                ),
            )

            print(
                "Predicted reward:",
                round(
                    predicted_reward_value,
                    3,
                ),
            )

            print(
                "Actual terminal:",
                bool(
                    terminals[
                        index,
                        0
                    ]
                ),
            )

            print(
                "Predicted terminal probability:",
                round(
                    predicted_terminal_probability,
                    3,
                ),
            )

            if (
                terminals[
                    index,
                    0
                ]
                < 0.5
            ):

                if (
                    knowledge_state[
                        LEFT_STATE_KNOWN
                    ]
                    >= 0.5
                ):

                    print(
                        (
                            "Actual next LEFT: "
                            f"x={actual_next_state[LEFT_X] * 100:.2f}, "
                            f"v={actual_next_state[LEFT_SPEED] * 15:.2f}"
                        )
                    )

                    print(
                        (
                            "Pred next LEFT:   "
                            f"x={predicted_next_state[LEFT_X] * 100:.2f}, "
                            f"v={predicted_next_state[LEFT_SPEED] * 15:.2f}"
                        )
                    )

                if (
                    knowledge_state[
                        RIGHT_STATE_KNOWN
                    ]
                    >= 0.5
                ):

                    print(
                        (
                            "Actual next RIGHT: "
                            f"x={actual_next_state[RIGHT_X] * 100:.2f}, "
                            f"v={actual_next_state[RIGHT_SPEED] * 15:.2f}"
                        )
                    )

                    print(
                        (
                            "Pred next RIGHT:   "
                            f"x={predicted_next_state[RIGHT_X] * 100:.2f}, "
                            f"v={predicted_next_state[RIGHT_SPEED] * 15:.2f}"
                        )
                    )


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--episodes",
        type=int,
        default=500,
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=10,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=256,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=0,
    )

    parser.add_argument(
        "--model",
        default=(
            "models/"
            "driving_world_model_mixed.pt"
        ),
    )

    parser.add_argument(
        "--examples",
        type=int,
        default=10,
    )

    args = parser.parse_args()

    (
        inputs,
        state_deltas,
        rewards,
        terminals,
    ) = collect_dataset(
        episodes=
            args.episodes,

        seed=
            args.seed,
    )

    if len(
        inputs
    ) == 0:

        raise RuntimeError(
            "No training examples collected."
        )

    model = train_model(
        inputs=
            inputs,

        state_deltas=
            state_deltas,

        rewards=
            rewards,

        terminals=
            terminals,

        epochs=
            args.epochs,

        batch_size=
            args.batch_size,

        model_path=
            args.model,

        seed=
            args.seed,
    )

    evaluate_information_levels(
        model=
            model,

        inputs=
            inputs,

        rewards=
            rewards,

        terminals=
            terminals,
    )

    show_examples(
        model=
            model,

        inputs=
            inputs,

        state_deltas=
            state_deltas,

        rewards=
            rewards,

        terminals=
            terminals,

        examples=
            args.examples,
    )


if __name__ == "__main__":
    main()