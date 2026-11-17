import argparse
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from envs.intersection_env_four_car import OccludedIntersectionEnv


# CONSTANTS
# Keeps the same two driving actions and reward scale as the original world model

WAIT = 0
TURN = 1

ACTION_SIZE = 2

REWARD_SCALE = 100.0

# Waiting remains costly so the planner is incentivized to turn
# at the earliest point that TURN is predicted to be safe.
WAIT_TIME_COST = -1.0

# Age is normalized over 20 decision steps.
# This prevents state/behavior age from saturating at only 10 steps,
# while still keeping the normalized age bounded in [0, 1].
AGE_SCALE = 20.0
MAX_NORMALIZED_AGE = 1.0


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


# FOUR-CAR BELIEF
# Ego keeps 3 fields, each side keeps one occlusion field,
# and each traffic car keeps 8 belief fields

EGO_SPEED = 0
EGO_X = 1
EGO_Y = 2

LEFT_OCCLUSION = 3


VEHICLES = (
    "left_front",
    "left_rear",
    "right_front",
    "right_rear",
)


VEHICLE_SIDE = {
    "left_front": "left",
    "left_rear": "left",
    "right_front": "right",
    "right_rear": "right",
}


VEHICLE_DIRECTION = {
    "left_front": 1.0,
    "left_rear": 1.0,
    "right_front": -1.0,
    "right_rear": -1.0,
}


# Each vehicle block contains:
# visible,
# state_known,
# x,
# speed,
# state_age,
# behavior_known,
# behavior,
# behavior_age

VEHICLE_INDICES = {}

_cursor = 4

for _name in (
    "left_front",
    "left_rear",
):

    VEHICLE_INDICES[
        _name
    ] = {
        "visible":
            _cursor,

        "state_known":
            _cursor + 1,

        "x":
            _cursor + 2,

        "speed":
            _cursor + 3,

        "state_age":
            _cursor + 4,

        "behavior_known":
            _cursor + 5,

        "behavior":
            _cursor + 6,

        "behavior_age":
            _cursor + 7,
    }

    _cursor += 8


RIGHT_OCCLUSION = _cursor

_cursor += 1


for _name in (
    "right_front",
    "right_rear",
):

    VEHICLE_INDICES[
        _name
    ] = {
        "visible":
            _cursor,

        "state_known":
            _cursor + 1,

        "x":
            _cursor + 2,

        "speed":
            _cursor + 3,

        "state_age":
            _cursor + 4,

        "behavior_known":
            _cursor + 5,

        "behavior":
            _cursor + 6,

        "behavior_age":
            _cursor + 7,
    }

    _cursor += 8


STATE_SIZE = _cursor

MODEL_INPUT_SIZE = (
    STATE_SIZE
    + ACTION_SIZE
)


CONTINUOUS_INDICES = np.asarray(
    [
        EGO_SPEED,
        EGO_X,
        EGO_Y,
    ]
    + [
        VEHICLE_INDICES[
            name
        ][
            field
        ]

        for name in VEHICLES

        for field in (
            "x",
            "speed",
        )
    ],
    dtype=np.int64,
)


CONTINUOUS_SIZE = len(
    CONTINUOUS_INDICES
)


def increment_age(
    age,
):

    return float(
        min(
            MAX_NORMALIZED_AGE,
            float(
                age
            )
            + 1.0
            / AGE_SCALE,
        )
    )


def encode_action(
    action,
):

    encoded = np.zeros(
        ACTION_SIZE,
        dtype=np.float32,
    )

    encoded[
        int(
            action
        )
    ] = 1.0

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


def normalize_x(
    x,
):

    return float(
        x
    ) / 100.0


def normalize_speed(
    speed,
):

    return float(
        speed
    ) / 15.0


def normalize_ego_y(
    y,
):

    return float(
        y
    ) / 120.0


def encode_behavior(
    behavior,
):

    return float(
        BEHAVIOR_TO_VALUE[
            behavior
        ]
    )


# TRUE PHYSICAL STATE
# Reads simulator truth only for dataset labels,
# communication coverage, and debugging

def get_true_state(
    env,
):

    ego = (
        env.controlled_vehicles[
            0
        ]
    )

    result = {
        "ego_speed":
            float(
                ego.speed
            ),

        "ego_x":
            float(
                ego.position[
                    0
                ]
            ),

        "ego_y":
            float(
                ego.position[
                    1
                ]
            ),

        "left_occlusion":
            env.left_occlusion,

        "right_occlusion":
            env.right_occlusion,
    }

    for name in VEHICLES:

        result[
            name
        ] = (
            env.get_true_traffic_state(
                name
            )
        )

    return result


# INFORMATION CASES
# Balanced coverage avoids the full 4^4=256 Cartesian
# product while treating all four vehicles symmetrically

def empty_information_case():

    return {
        name: {
            "state": False,
            "behavior": False,
        }

        for name in VEHICLES
    }


def make_information_case(
    **modes,
):

    case = (
        empty_information_case()
    )

    for name, mode in (
        modes.items()
    ):

        if mode not in (
            "none",
            "behavior",
            "state",
            "both",
        ):

            raise ValueError(
                (
                    "Unknown information "
                    f"mode: {mode}"
                )
            )

        case[
            name
        ][
            "state"
        ] = (
            mode
            in (
                "state",
                "both",
            )
        )

        case[
            name
        ][
            "behavior"
        ] = (
            mode
            in (
                "behavior",
                "both",
            )
        )

    return case


def build_information_cases():

    cases = [
        empty_information_case()
    ]

    # Every vehicle receives each possible
    # message combination by itself

    for name in VEHICLES:

        for mode in (
            "behavior",
            "state",
            "both",
        ):

            cases.append(
                make_information_case(
                    **{
                        name:
                            mode
                    }
                )
            )

    # Symmetric multi-vehicle coverage across
    # same-side and front/rear combinations

    pair_groups = (
        (
            "left_front",
            "left_rear",
        ),
        (
            "right_front",
            "right_rear",
        ),
        (
            "left_front",
            "right_front",
        ),
        (
            "left_rear",
            "right_rear",
        ),
    )

    for a, b in pair_groups:

        cases.append(
            make_information_case(
                **{
                    a:
                        "behavior",
                    b:
                        "behavior",
                }
            )
        )

        cases.append(
            make_information_case(
                **{
                    a:
                        "state",
                    b:
                        "state",
                }
            )
        )

        cases.append(
            make_information_case(
                **{
                    a:
                        "both",
                    b:
                        "both",
                }
            )
        )

    return tuple(
        cases
    )


INFORMATION_CASES = (
    build_information_cases()
)


# BELIEF CONSTRUCTION
# Builds a 37-D persistent belief from legitimate
# local sensing plus optional initial messages

def make_empty_belief():

    return np.zeros(
        STATE_SIZE,
        dtype=np.float32,
    )


def refresh_from_real_world(
    env,
    belief,
    information_case=None,
    apply_communication=False,
):

    truth = get_true_state(
        env
    )

    if belief is None:

        belief = (
            make_empty_belief()
        )

    else:

        belief = np.asarray(
            belief,
            dtype=np.float32,
        ).copy()

    belief[
        EGO_SPEED
    ] = normalize_speed(
        truth[
            "ego_speed"
        ]
    )

    belief[
        EGO_X
    ] = normalize_x(
        truth[
            "ego_x"
        ]
    )

    belief[
        EGO_Y
    ] = normalize_ego_y(
        truth[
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

    for name in VEHICLES:

        idx = (
            VEHICLE_INDICES[
                name
            ]
        )

        state = (
            truth[
                name
            ]
        )

        visible = bool(
            state[
                "visible"
            ]
        )

        belief[
            idx[
                "visible"
            ]
        ] = float(
            visible
        )

        # LOCAL SENSING
        # Visible traffic provides current
        # position and speed without communication

        if visible:

            belief[
                idx[
                    "state_known"
                ]
            ] = 1.0

            belief[
                idx[
                    "x"
                ]
            ] = normalize_x(
                state[
                    "position"
                ]
            )

            belief[
                idx[
                    "speed"
                ]
            ] = normalize_speed(
                state[
                    "speed"
                ]
            )

            belief[
                idx[
                    "state_age"
                ]
            ] = 0.0

        # OPTIONAL COMMUNICATION
        # Communication reveals only the requested
        # information product for the selected vehicle

        if (
            apply_communication
            and information_case
            is not None
        ):

            info = (
                information_case[
                    name
                ]
            )

            if info[
                "state"
            ]:

                belief[
                    idx[
                        "state_known"
                    ]
                ] = 1.0

                belief[
                    idx[
                        "x"
                    ]
                ] = normalize_x(
                    state[
                        "position"
                    ]
                )

                belief[
                    idx[
                        "speed"
                    ]
                ] = normalize_speed(
                    state[
                        "speed"
                    ]
                )

                belief[
                    idx[
                        "state_age"
                    ]
                ] = 0.0

            if info[
                "behavior"
            ]:

                belief[
                    idx[
                        "behavior_known"
                    ]
                ] = 1.0

                belief[
                    idx[
                        "behavior"
                    ]
                ] = encode_behavior(
                    state[
                        "behavior"
                    ]
                )

                belief[
                    idx[
                        "behavior_age"
                    ]
                ] = 0.0

        if (
            belief[
                idx[
                    "state_known"
                ]
            ]
            < 0.5
        ):

            belief[
                idx[
                    "x"
                ]
            ] = 0.0

            belief[
                idx[
                    "speed"
                ]
            ] = 0.0

            belief[
                idx[
                    "state_age"
                ]
            ] = 0.0

        if (
            belief[
                idx[
                    "behavior_known"
                ]
            ]
            < 0.5
        ):

            belief[
                idx[
                    "behavior"
                ]
            ] = 0.0

            belief[
                idx[
                    "behavior_age"
                ]
            ] = 0.0

    return belief


def make_knowledge_state(
    env,
    information_case,
):

    return refresh_from_real_world(
        env,
        belief=None,
        information_case=
            information_case,
        apply_communication=True,
    )


# BELIEF PROPAGATION TARGET
# Propagates remembered kinematics one decision
# step without leaking hidden future truth

def propagate_belief_target(
    belief,
):

    next_belief = np.asarray(
        belief,
        dtype=np.float32,
    ).copy()

    for name in VEHICLES:

        idx = (
            VEHICLE_INDICES[
                name
            ]
        )

        if (
            next_belief[
                idx[
                    "state_known"
                ]
            ]
            >= 0.5
        ):

            next_belief[
                idx[
                    "state_age"
                ]
            ] = increment_age(
                next_belief[
                    idx[
                        "state_age"
                    ]
                ]
            )

            speed = float(
                next_belief[
                    idx[
                        "speed"
                    ]
                ]
                * 15.0
            )

            if (
                next_belief[
                    idx[
                        "behavior_known"
                    ]
                ]
                >= 0.5
            ):

                behavior = float(
                    next_belief[
                        idx[
                            "behavior"
                        ]
                    ]
                )

                speed = float(
                    np.clip(
                        speed
                        + 0.6
                        * behavior,
                        1.0,
                        12.0,
                    )
                )

            x = float(
                next_belief[
                    idx[
                        "x"
                    ]
                ]
                * 100.0
            )

            x += (
                VEHICLE_DIRECTION[
                    name
                ]
                * speed
            )

            next_belief[
                idx[
                    "x"
                ]
            ] = (
                x
                / 100.0
            )

            next_belief[
                idx[
                    "speed"
                ]
            ] = (
                speed
                / 15.0
            )

        if (
            next_belief[
                idx[
                    "behavior_known"
                ]
            ]
            >= 0.5
        ):

            next_belief[
                idx[
                    "behavior_age"
                ]
            ] = increment_age(
                next_belief[
                    idx[
                        "behavior_age"
                    ]
                ]
            )

    return next_belief


# STATE DELTA
# Learns only continuous physical motion while
# knowledge flags and ages remain deterministic

def make_state_delta(
    current_knowledge,
    next_knowledge,
):

    current_knowledge = (
        np.asarray(
            current_knowledge,
            dtype=np.float32,
        )
    )

    next_knowledge = (
        np.asarray(
            next_knowledge,
            dtype=np.float32,
        )
    )

    delta = (
        next_knowledge[
            CONTINUOUS_INDICES
        ]
        - current_knowledge[
            CONTINUOUS_INDICES
        ]
    ).astype(
        np.float32
    )

    # First three outputs are ego dynamics.
    # Each vehicle then contributes x/speed.

    for vehicle_number, name in (
        enumerate(
            VEHICLES
        )
    ):

        idx = (
            VEHICLE_INDICES[
                name
            ]
        )

        if (
            current_knowledge[
                idx[
                    "state_known"
                ]
            ]
            < 0.5
        ):

            offset = (
                3
                + 2
                * vehicle_number
            )

            delta[
                offset
            ] = 0.0

            delta[
                offset
                + 1
            ] = 0.0

    return delta


# APPLY PREDICTED DELTA
# Reconstructs the next persistent belief from
# learned motion plus deterministic information bookkeeping

def apply_state_delta(
    knowledge_state,
    predicted_delta,
):

    next_state = np.asarray(
        knowledge_state,
        dtype=np.float32,
    ).copy()

    next_state[
        CONTINUOUS_INDICES
    ] += np.asarray(
        predicted_delta,
        dtype=np.float32,
    )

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

    for name in VEHICLES:

        idx = (
            VEHICLE_INDICES[
                name
            ]
        )

        for field in (
            "state_known",
            "behavior_known",
            "behavior",
        ):

            next_state[
                idx[
                    field
                ]
            ] = knowledge_state[
                idx[
                    field
                ]
            ]

        if (
            next_state[
                idx[
                    "state_known"
                ]
            ]
            >= 0.5
        ):

            next_state[
                idx[
                    "state_age"
                ]
            ] = increment_age(
                knowledge_state[
                    idx[
                        "state_age"
                    ]
                ]
            )

            x = float(
                next_state[
                    idx[
                        "x"
                    ]
                ]
                * 100.0
            )

            side = (
                VEHICLE_SIDE[
                    name
                ]
            )

            if side == "left":

                occlusion_index = (
                    LEFT_OCCLUSION
                )

            else:

                occlusion_index = (
                    RIGHT_OCCLUSION
                )

            if (
                next_state[
                    occlusion_index
                ]
                < 0.75
            ):

                boundary = 35.0

            else:

                boundary = 11.0

            next_state[
                idx[
                    "visible"
                ]
            ] = float(
                -boundary
                <= x
                <= boundary
            )

        else:

            next_state[
                idx[
                    "visible"
                ]
            ] = 0.0

            next_state[
                idx[
                    "x"
                ]
            ] = 0.0

            next_state[
                idx[
                    "speed"
                ]
            ] = 0.0

            next_state[
                idx[
                    "state_age"
                ]
            ] = 0.0

        if (
            next_state[
                idx[
                    "behavior_known"
                ]
            ]
            >= 0.5
        ):

            next_state[
                idx[
                    "behavior_age"
                ]
            ] = increment_age(
                knowledge_state[
                    idx[
                        "behavior_age"
                    ]
                ]
            )

        else:

            next_state[
                idx[
                    "behavior"
                ]
            ] = 0.0

            next_state[
                idx[
                    "behavior_age"
                ]
            ] = 0.0

    return next_state


# COMPLETE TURN EXECUTION
# Executes the same real left-turn maneuver used
# by the original trainer to obtain terminal outcomes

def execute_complete_turn(
    env,
    max_steps=20,
):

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
            env.controlled_vehicles[
                0
            ]
        )

        if ego.crashed:

            return (
                False,
                True,
                returned_reward,
            )

        if (
            ego.position[
                0
            ]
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
        env.controlled_vehicles[
            0
        ]
    )

    collision = bool(
        ego.crashed
    )

    success = bool(
        not collision
        and ego.position[
            0
        ]
        < -8.0
    )

    return (
        success,
        collision,
        returned_reward,
    )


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


# DATA COLLECTION
# Uses balanced parallel information histories while
# each physical episode is simulated only once

def collect_dataset(
    episodes,
    seed,
):

    env = (
        OccludedIntersectionEnv(
            render_mode=None
        )
    )

    driving_actions = (
        env.action_type.actions_indexes
    )

    rng = (
        np.random.default_rng(
            seed
        )
    )

    inputs = []
    state_deltas = []
    rewards = []
    terminals = []

    physical_waits = 0
    physical_turns = 0

    successful_turns = 0
    collisions = 0

    turn_wait_counts = {
        wait:
            0
        for wait in range(
            16
        )
    }

    occlusion_counts = {
        "left_partial": 0,
        "left_full": 0,
        "right_partial": 0,
        "right_full": 0,
    }

    behavior_counts = {
        name: {
            "constant": 0,
            "accelerate": 0,
            "decelerate": 0,
        }

        for name in VEHICLES
    }

    print(
        "\n"
        "========================================"
    )

    print(
        "COLLECTING FOUR-CAR AGE-AWARE BELIEF DATA"
    )

    print(
        "========================================"
    )

    print(
        "Belief size:",
        STATE_SIZE,
    )

    print(
        "Continuous outputs:",
        CONTINUOUS_SIZE,
    )

    print(
        "Information histories per episode:",
        len(
            INFORMATION_CASES
        ),
    )

    print(
        "Age scale:",
        AGE_SCALE,
    )

    print(
        "TURN timing coverage: 0 through 15 waits"
    )

    for episode in range(
        episodes
    ):

        env.reset(
            seed=
                seed
                + episode
        )

        scenario = (
            env.get_scenario_description()
        )

        occlusion_counts[
            f"left_{scenario['left']['occlusion']}"
        ] += 1

        occlusion_counts[
            f"right_{scenario['right']['occlusion']}"
        ] += 1

        for side in (
            "left",
            "right",
        ):

            for position in (
                "front",
                "rear",
            ):

                name = (
                    f"{side}_{position}"
                )

                behavior_counts[
                    name
                ][
                    scenario[
                        side
                    ][
                        position
                    ][
                        "behavior"
                    ]
                ] += 1

        beliefs = [
            make_knowledge_state(
                env,
                information_case,
            )

            for information_case
            in INFORMATION_CASES
        ]

        terminated = False
        truncated = False

        # TURN-TIMING COVERAGE
        # Uniformly samples the full range of TURN states
        # that the planner may reasonably encounter.
        #
        # This does NOT tell the planner when to turn.
        # It only teaches the world model what happens if
        # TURN is evaluated at different points in time.
        #
        # WAIT still costs -1, so MPC remains incentivized
        # to choose the earliest genuinely safe TURN.

        turn_after_waits = int(
            rng.integers(
                0,
                16,
            )
        )

        turn_wait_counts[
            turn_after_waits
        ] += 1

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

                normalized_reward = (
                    get_terminal_reward(
                        success,
                        collision,
                        returned_reward,
                    )
                    / REWARD_SCALE
                )

                for knowledge_state in (
                    current_beliefs
                ):

                    inputs.append(
                        make_model_input(
                            knowledge_state,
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

            propagated_beliefs = [
                propagate_belief_target(
                    belief
                )

                for belief
                in current_beliefs
            ]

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

            next_beliefs = [
                refresh_from_real_world(
                    env,
                    belief=
                        propagated,
                    information_case=None,
                    apply_communication=False,
                )

                for propagated
                in propagated_beliefs
            ]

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
                        current_belief,
                        WAIT,
                    )
                )

                state_deltas.append(
                    make_state_delta(
                        current_belief,
                        next_belief,
                    )
                )

                rewards.append(
                    normalized_reward
                )

                terminals.append(
                    terminal
                )

            beliefs = (
                next_beliefs
            )

            physical_waits += 1

            waits_completed += 1

            if (
                terminated
                or truncated
            ):

                break

        if (
            episode
            + 1
        ) % 100 == 0:

            print(
                (
                    "Episodes collected: "
                    f"{episode + 1}/"
                    f"{episodes}"
                ),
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
        "\nDataset complete"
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
            (
                f"{100.0 * successful_turns / physical_turns:.2f}%"
            ),
        )

        print(
            "Turn collision rate:",
            (
                f"{100.0 * collisions / physical_turns:.2f}%"
            ),
        )

    print(
        "\nTURN timing coverage:"
    )

    for wait in range(
        16
    ):

        print(
            (
                f"  wait {wait:2d}: "
                f"{turn_wait_counts[wait]}"
            )
        )

    print(
        "\nScenario coverage:"
    )

    for key, value in (
        occlusion_counts.items()
    ):

        print(
            f"  {key}: {value}"
        )

    for name in VEHICLES:

        print(
            (
                f"  {name} behaviors: "
                f"{behavior_counts[name]}"
            )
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


# DRIVING WORLD MODEL
# Keeps the original network structure while expanding
# input and delta dimensions automatically

class DrivingWorldModel(
    nn.Module
):

    def __init__(
        self,
    ):

        super().__init__()

        self.backbone = (
            nn.Sequential(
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
        )

        self.delta_head = (
            nn.Linear(
                128,
                CONTINUOUS_SIZE,
            )
        )

        self.reward_head = (
            nn.Linear(
                128,
                1,
            )
        )

        self.terminal_head = (
            nn.Linear(
                128,
                1,
            )
        )

    def forward(
        self,
        model_input,
    ):

        hidden = (
            self.backbone(
                model_input
            )
        )

        predicted_delta = (
            self.delta_head(
                hidden
            )
        )

        predicted_reward = (
            torch.tanh(
                self.reward_head(
                    hidden
                )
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


def split_indices(
    count,
    seed,
):

    indices = np.arange(
        count
    )

    rng = (
        np.random.default_rng(
            seed
        )
    )

    rng.shuffle(
        indices
    )

    split = int(
        count
        * 0.8
    )

    return (
        indices[
            :split
        ],
        indices[
            split:
        ],
    )


# TRAIN MODEL
# Uses the same delta, reward, and terminal losses
# as the original two-car trainer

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

    train_dataset = (
        TensorDataset(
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
    )

    validation_dataset = (
        TensorDataset(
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
    )

    train_loader = (
        DataLoader(
            train_dataset,
            batch_size=
                batch_size,
            shuffle=True,
        )
    )

    validation_loader = (
        DataLoader(
            validation_dataset,
            batch_size=
                batch_size,
            shuffle=False,
        )
    )

    model = (
        DrivingWorldModel()
    )

    optimizer = (
        torch.optim.Adam(
            model.parameters(),
            lr=1e-3,
        )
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
            - train_terminal_values.sum()
        ),
        1.0,
    )

    terminal_positive_weight = (
        terminal_negative
        / terminal_positive
    )

    terminal_loss_function = (
        nn.BCEWithLogitsLoss(
            pos_weight=
                torch.tensor(
                    terminal_positive_weight,
                    dtype=torch.float32,
                )
        )
    )

    print(
        "\n"
        "========================================"
    )

    print(
        "TRAINING FOUR-CAR DRIVING WORLD MODEL"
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
        "Continuous output size:",
        CONTINUOUS_SIZE,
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

            nonterminal_mask = (
                1.0
                - terminal_batch
            )

            delta_error = (
                (
                    predicted_delta
                    - delta_batch
                )
                ** 2
            ).mean(
                dim=1,
                keepdim=True,
            )

            delta_loss = (
                (
                    delta_error
                    * nonterminal_mask
                ).sum()
                / (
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

                if (
                    nonterminal.any()
                ):

                    error = (
                        predicted_delta[
                            nonterminal
                        ]
                        - delta_batch[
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
                    ).sum().item()
                )

                terminal_count += len(
                    terminal_batch
                )

        validation_delta_mse = (
            delta_squared_error
            / max(
                delta_count,
                1,
            )
        )

        validation_reward_mse = (
            reward_squared_error
            / max(
                reward_count,
                1,
            )
        )

        terminal_accuracy = (
            terminal_correct
            / max(
                terminal_count,
                1,
            )
        )

        if (
            epoch == 0
            or (
                epoch
                + 1
            ) % 5 == 0
            or epoch
            == epochs
            - 1
        ):

            print(
                (
                    f"Epoch {epoch + 1:3d}/{epochs} | "
                    f"loss={total_loss:.6f} | "
                    f"delta={total_delta_loss:.6f} | "
                    f"reward={total_reward_loss:.6f} | "
                    f"terminal={total_terminal_loss:.6f} | "
                    f"val_delta_mse={validation_delta_mse:.6f} | "
                    f"val_reward_mse={validation_reward_mse:.6f} | "
                    f"terminal_acc={terminal_accuracy:.2%}"
                )
            )

    directory = (
        os.path.dirname(
            model_path
        )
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
        "\nSaved four-car driving world model:",
        model_path,
    )

    return model


# INFORMATION-LEVEL EVALUATION
# Reports reward and terminal prediction quality
# for every balanced information history

def evaluate_information_levels(
    model,
    inputs,
    rewards,
    terminals,
):

    model.eval()

    print(
        "\n"
        "========================================"
    )

    print(
        "ERROR BY FOUR-CAR INFORMATION CONDITION"
    )

    print(
        "========================================"
    )

    with torch.no_grad():

        for offset in range(
            len(
                INFORMATION_CASES
            )
        ):

            indices = np.arange(
                offset,
                len(
                    inputs
                ),
                len(
                    INFORMATION_CASES
                ),
            )

            if (
                len(
                    indices
                )
                == 0
            ):

                continue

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
                    )
                    ** 2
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
                (
                    f"CASE_{offset:02d} | "
                    f"reward_mse={reward_mse:.6f} | "
                    f"terminal_acc={terminal_accuracy:.2%}"
                )
            )


# SHOW EXAMPLES
# Prints compact four-car belief examples so
# learned predictions can be sanity checked

def show_examples(
    model,
    inputs,
    state_deltas,
    rewards,
    terminals,
    examples,
):

    model.eval()

    rng = (
        np.random.default_rng(
            12345
        )
    )

    sample_count = min(
        examples,
        len(
            inputs
        ),
    )

    indices = (
        rng.choice(
            len(
                inputs
            ),
            size=
                sample_count,
            replace=False,
        )
    )

    print(
        "\n"
        "========================================"
    )

    print(
        "FOUR-CAR DRIVING WORLD-MODEL EXAMPLES"
    )

    print(
        "========================================"
    )

    with torch.no_grad():

        for number, index in (
            enumerate(
                indices,
                start=1,
            )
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
                    knowledge_state,
                    predicted_delta,
                )
            )

            actual_next_state = (
                apply_state_delta(
                    knowledge_state,
                    state_deltas[
                        index
                    ],
                )
            )

            action = int(
                np.argmax(
                    model_input[
                        STATE_SIZE:
                    ]
                )
            )

            if action == WAIT:

                action_name = "WAIT"

            else:

                action_name = "TURN"

            print(
                (
                    f"\nExample {number} | "
                    f"Action: {action_name}"
                )
            )

            for name in VEHICLES:

                idx = (
                    VEHICLE_INDICES[
                        name
                    ]
                )

                line = (
                    f"{name.upper()}: "
                    f"visible="
                    f"{int(knowledge_state[idx['visible']])}, "
                    f"state_known="
                    f"{int(knowledge_state[idx['state_known']])}, "
                    f"state_age="
                    f"{knowledge_state[idx['state_age']] * AGE_SCALE:.0f}, "
                    f"behavior_known="
                    f"{int(knowledge_state[idx['behavior_known']])}, "
                    f"behavior_age="
                    f"{knowledge_state[idx['behavior_age']] * AGE_SCALE:.0f}"
                )

                print(
                    line
                )

                if (
                    knowledge_state[
                        idx[
                            "state_known"
                        ]
                    ]
                    >= 0.5
                ):

                    print(
                        (
                            f"  x="
                            f"{knowledge_state[idx['x']] * 100:.2f}, "
                            f"v="
                            f"{knowledge_state[idx['speed']] * 15:.2f} | "
                            f"actual_next_x="
                            f"{actual_next_state[idx['x']] * 100:.2f}, "
                            f"pred_next_x="
                            f"{predicted_next_state[idx['x']] * 100:.2f}"
                        )
                    )

                if (
                    knowledge_state[
                        idx[
                            "behavior_known"
                        ]
                    ]
                    >= 0.5
                ):

                    value = int(
                        round(
                            float(
                                knowledge_state[
                                    idx[
                                        "behavior"
                                    ]
                                ]
                            )
                        )
                    )

                    print(
                        "  behavior=",
                        VALUE_TO_BEHAVIOR.get(
                            value,
                            "unknown",
                        ),
                    )

            print(
                "Actual reward:",
                round(
                    float(
                        rewards[
                            index,
                            0
                        ]
                        * REWARD_SCALE
                    ),
                    3,
                ),
            )

            print(
                "Predicted reward:",
                round(
                    float(
                        predicted_reward[
                            0,
                            0
                        ].item()
                        * REWARD_SCALE
                    ),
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
                    float(
                        torch.sigmoid(
                            predicted_terminal_logit[
                                0,
                                0
                            ]
                        ).item()
                    ),
                    3,
                ),
            )


def main():

    parser = (
        argparse.ArgumentParser()
    )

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
            "driving_world_model_four_car_extended_age.pt"
        ),
    )

    parser.add_argument(
        "--examples",
        type=int,
        default=10,
    )

    args = (
        parser.parse_args()
    )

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

    if (
        len(
            inputs
        )
        == 0
    ):

        raise RuntimeError(
            "No training examples collected"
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