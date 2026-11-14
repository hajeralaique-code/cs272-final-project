import argparse
import sys
import time
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from gymnasium import spaces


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

    BEHAVIOR_TO_VALUE,

    normalize_x,
    normalize_speed,
    normalize_ego_y,

    make_model_input,
    apply_state_delta,

    execute_complete_turn,
)


# ============================================================
# PPO REQUEST ENVIRONMENT
# ============================================================

class RequestPolicyEnv(gym.Env):
    """
    PPO learns ONLY communication.

    PPO actions:
        0 = NONE
        1 = LEFT_BEHAVIOR
        2 = LEFT_STATE
        3 = RIGHT_BEHAVIOR
        4 = RIGHT_STATE

    Driving:
        frozen learned world model + MPC
        chooses WAIT / TURN

    Local sensing:
        traffic state is available only when genuinely visible.

    Communication:
        PPO explicitly chooses the information type.

        behavior message:
            semantic behavior label
            cost multiplier = 0.5

        state message:
            x + speed
            cost multiplier = 1.0

        Occlusion affects local sensing, not message selection.

    Belief:
        persistent
        age-aware
        propagated through learned world model

    IMPORTANT:

        PPO is NOT told when to request.

        There is no:
            if hidden -> request
            if old -> request
            TTC rule
            safe-distance threshold
            forced request
            forced turn
            REQUEST_BOTH action
    """

    metadata = {
        "render_modes": [
            None,
            "human",
        ]
    }

    REQUEST_NONE = 0
    REQUEST_LEFT_BEHAVIOR = 1
    REQUEST_LEFT_STATE = 2
    REQUEST_RIGHT_BEHAVIOR = 3
    REQUEST_RIGHT_STATE = 4

    REQUEST_NAMES = {
        REQUEST_NONE:
            "NONE",

        REQUEST_LEFT_BEHAVIOR:
            "LEFT_BEHAVIOR",

        REQUEST_LEFT_STATE:
            "LEFT_STATE",

        REQUEST_RIGHT_BEHAVIOR:
            "RIGHT_BEHAVIOR",

        REQUEST_RIGHT_STATE:
            "RIGHT_STATE",
    }

    def __init__(
        self,
        world_model_path,
        communication_cost=0.20,
        planning_horizon=6,
        planner_gamma=0.99,
        max_decisions=30,
        success_reward=100.0,
        collision_penalty=100.0,
        timeout_penalty=30.0,
        render_mode=None,
    ):

        super().__init__()

        self.render_mode = render_mode

        # ====================================================
        # REAL ENVIRONMENT
        # ====================================================

        self.sim = OccludedIntersectionEnv(
            render_mode=render_mode
        )

        self.driving_actions = (
            self.sim.action_type.actions_indexes
        )

        # ====================================================
        # FROZEN DRIVING WORLD MODEL
        # ====================================================

        self.world_model = DrivingWorldModel()

        state_dict = torch.load(
            world_model_path,
            map_location="cpu",
        )

        self.world_model.load_state_dict(
            state_dict
        )

        self.world_model.eval()

        for parameter in (
            self.world_model.parameters()
        ):

            parameter.requires_grad = False

        # ====================================================
        # SETTINGS
        # ====================================================

        self.communication_cost = float(
            communication_cost
        )

        self.planning_horizon = int(
            planning_horizon
        )

        self.planner_gamma = float(
            planner_gamma
        )

        self.max_decisions = int(
            max_decisions
        )

        self.success_reward = float(
            success_reward
        )

        self.collision_penalty = float(
            collision_penalty
        )

        self.timeout_penalty = float(
            timeout_penalty
        )

        # ====================================================
        # PPO ACTION SPACE
        # ====================================================

        self.action_space = spaces.Discrete(
            5
        )

        # ====================================================
        # PPO OBSERVATION
        # ====================================================
        #
        # PPO receives the CURRENT EGO BELIEF, not hidden truth.
        #
        # 21 values:
        #     complete age-aware belief
        #
        # + 1:
        #     previous request
        #
        # + 3 planner features:
        #     best predicted return
        #     TURN-NOW reward
        #     best wait count
        #
        # Total = 25
        #
        # Planner features are calculated only from the
        # current belief + learned world model.
        # ====================================================

        self.PPO_OBSERVATION_SIZE = (
            STATE_SIZE
            + 4
        )

        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(
                self.PPO_OBSERVATION_SIZE,
            ),
            dtype=np.float32,
        )

        # ====================================================
        # BELIEF
        # ====================================================

        self.belief = np.zeros(
            STATE_SIZE,
            dtype=np.float32,
        )

        self.previous_request = (
            self.REQUEST_NONE
        )

        # ====================================================
        # METRICS
        # ====================================================

        self.requests = 0

        self.initial_requests = 0

        self.refresh_requests = 0

        self.none_actions = 0

        self.left_requests = 0

        self.right_requests = 0

        self.behavior_requests = 0

        self.state_requests = 0

        self.waits = 0

        self.decisions = 0

        self.total_communication_cost = 0.0

        self.total_message_units = 0.0

        self.total_episode_reward = 0.0


    # ========================================================
    # LOCAL BELIEF UPDATE
    # ========================================================

    def _fuse_local_observation(self):
        """
        Fuse legitimate current sensor information.

        This does NOT use hidden traffic except through the
        environment's visibility determination.

        If a traffic vehicle is visible:
            fresh x/speed measurement
            state age -> 0

        If hidden:
            old belief is retained.

        Local sensing does NOT reveal behavior.
        """

        ego = self.sim.controlled_vehicles[0]

        left_true = (
            self.sim.get_true_traffic_state(
                "left"
            )
        )

        right_true = (
            self.sim.get_true_traffic_state(
                "right"
            )
        )

        # ====================================================
        # EGO STATE
        # ====================================================

        self.belief[
            EGO_SPEED
        ] = normalize_speed(
            ego.speed
        )

        self.belief[
            EGO_X
        ] = normalize_x(
            ego.position[0]
        )

        self.belief[
            EGO_Y
        ] = normalize_ego_y(
            ego.position[1]
        )

        # ====================================================
        # OCCLUSION
        # ====================================================

        self.belief[
            LEFT_OCCLUSION
        ] = self.sim.get_occlusion_level(
            "left"
        )

        self.belief[
            RIGHT_OCCLUSION
        ] = self.sim.get_occlusion_level(
            "right"
        )

        # ====================================================
        # VISIBILITY
        # ====================================================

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

        self.belief[
            LEFT_VISIBLE
        ] = float(
            left_visible
        )

        self.belief[
            RIGHT_VISIBLE
        ] = float(
            right_visible
        )

        # ====================================================
        # LEFT LOCAL MEASUREMENT
        # ====================================================

        if left_visible:

            self.belief[
                LEFT_STATE_KNOWN
            ] = 1.0

            self.belief[
                LEFT_X
            ] = normalize_x(
                left_true[
                    "position"
                ]
            )

            self.belief[
                LEFT_SPEED
            ] = normalize_speed(
                left_true[
                    "speed"
                ]
            )

            self.belief[
                LEFT_STATE_AGE
            ] = 0.0

        # ====================================================
        # RIGHT LOCAL MEASUREMENT
        # ====================================================

        if right_visible:

            self.belief[
                RIGHT_STATE_KNOWN
            ] = 1.0

            self.belief[
                RIGHT_X
            ] = normalize_x(
                right_true[
                    "position"
                ]
            )

            self.belief[
                RIGHT_SPEED
            ] = normalize_speed(
                right_true[
                    "speed"
                ]
            )

            self.belief[
                RIGHT_STATE_AGE
            ] = 0.0

        # ====================================================
        # CLEAN UNKNOWN VALUES
        # ====================================================

        if (
            self.belief[
                LEFT_STATE_KNOWN
            ]
            < 0.5
        ):

            self.belief[
                LEFT_X
            ] = 0.0

            self.belief[
                LEFT_SPEED
            ] = 0.0

            self.belief[
                LEFT_STATE_AGE
            ] = 0.0

        if (
            self.belief[
                RIGHT_STATE_KNOWN
            ]
            < 0.5
        ):

            self.belief[
                RIGHT_X
            ] = 0.0

            self.belief[
                RIGHT_SPEED
            ] = 0.0

            self.belief[
                RIGHT_STATE_AGE
            ] = 0.0

        if (
            self.belief[
                LEFT_BEHAVIOR_KNOWN
            ]
            < 0.5
        ):

            self.belief[
                LEFT_BEHAVIOR
            ] = 0.0

            self.belief[
                LEFT_BEHAVIOR_AGE
            ] = 0.0

        if (
            self.belief[
                RIGHT_BEHAVIOR_KNOWN
            ]
            < 0.5
        ):

            self.belief[
                RIGHT_BEHAVIOR
            ] = 0.0

            self.belief[
                RIGHT_BEHAVIOR_AGE
            ] = 0.0


    # ========================================================
    # WORLD MODEL STEP
    # ========================================================

    def _predict_step(
        self,
        knowledge_state,
        action,
    ):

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
            ) = self.world_model(
                tensor
            )

        predicted_delta = (
            predicted_delta[
                0
            ]
            .cpu()
            .numpy()
        )

        next_state = (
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

        terminal_probability = float(
            torch.sigmoid(
                predicted_terminal_logit[
                    0,
                    0
                ]
            ).item()
        )

        return (
            next_state,
            predicted_reward,
            terminal_probability,
        )


    # ========================================================
    # MPC PLAN EVALUATION
    # ========================================================

    def _evaluate_plan(
        self,
        initial_state,
        waits_before_turn,
    ):

        state = np.asarray(
            initial_state,
            dtype=np.float32,
        ).copy()

        total_return = 0.0

        discount = 1.0

        # ====================================================
        # IMAGINED WAIT STEPS
        # ====================================================

        for _ in range(
            waits_before_turn
        ):

            (
                state,
                _predicted_wait_reward,
                _,
            ) = self._predict_step(
                knowledge_state=
                    state,

                action=
                    WAIT,
            )

            # Known task-level time cost.
            wait_reward = (
                WAIT_TIME_COST
                / REWARD_SCALE
            )

            total_return += (
                discount
                * wait_reward
            )

            discount *= (
                self.planner_gamma
            )

        # ====================================================
        # IMAGINED TURN
        # ====================================================

        (
            _,
            turn_reward,
            terminal_probability,
        ) = self._predict_step(
            knowledge_state=
                state,

            action=
                TURN,
        )

        total_return += (
            discount
            * turn_reward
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
                    turn_reward
                ),

            "terminal_probability":
                float(
                    terminal_probability
                ),
        }


    # ========================================================
    # MPC CHOOSE WAIT / TURN
    # ========================================================

    def _choose_drive_action(self):

        candidates = []

        for waits in range(
            self.planning_horizon + 1
        ):

            candidate = (
                self._evaluate_plan(
                    initial_state=
                        self.belief,

                    waits_before_turn=
                        waits,
                )
            )

            candidates.append(
                candidate
            )

        best_candidate = max(
            candidates,
            key=lambda item:
                item[
                    "return"
                ],
        )

        if (
            best_candidate[
                "waits"
            ]
            == 0
        ):

            drive_action = "TURN"

        else:

            drive_action = "WAIT"

        return (
            drive_action,
            best_candidate,
            candidates,
        )


    # ========================================================
    # PPO OBSERVATION
    # ========================================================

    def _get_observation(self):
        """
        PPO sees:
            current ego belief
            previous request
            learned planner features

        Hidden truth is NOT included.
        """

        candidates = []

        for waits in range(
            self.planning_horizon + 1
        ):

            candidate = (
                self._evaluate_plan(
                    initial_state=
                        self.belief,

                    waits_before_turn=
                        waits,
                )
            )

            candidates.append(
                candidate
            )

        best_candidate = max(
            candidates,
            key=lambda item:
                item[
                    "return"
                ],
        )

        turn_now_candidate = (
            candidates[
                0
            ]
        )

        planner_best_return = float(
            best_candidate[
                "return"
            ]
        )

        turn_now_reward = float(
            turn_now_candidate[
                "turn_reward"
            ]
        )

        planner_best_waits = (
            float(
                best_candidate[
                    "waits"
                ]
            )
            /
            max(
                float(
                    self.planning_horizon
                ),
                1.0,
            )
        )

        previous_request_normalized = (
            float(
                self.previous_request
            )
            / 4.0
        )

        return np.concatenate(
            [
                self.belief.astype(
                    np.float32
                ),

                np.asarray(
                    [
                        previous_request_normalized,
                        planner_best_return,
                        turn_now_reward,
                        planner_best_waits,
                    ],
                    dtype=np.float32,
                ),
            ]
        ).astype(
            np.float32
        )


    # ========================================================
    # COMMUNICATION
    # ========================================================

    def _apply_request(
        self,
        request_action,
    ):
        """
        Apply the PPO communication action.

        PPO learns:
            WHEN to request:
                NONE versus a communication action

            WHO to request:
                LEFT versus RIGHT

            WHAT to request:
                BEHAVIOR versus STATE

        Message costs:
            BEHAVIOR = 0.5 message units
            STATE = 1.0 message unit

        Every request pays its cost, so request frequency still
        directly affects cumulative communication cost.
        """

        request_action = int(
            request_action
        )

        request_cost = 0.0
        received = None
        request_type = "NONE"
        message_type = "none"
        requested_message_type = None
        side = None

        # ====================================================
        # DECODE PPO ACTION
        # ====================================================

        if (
            request_action
            == self.REQUEST_NONE
        ):

            self.none_actions += 1

        elif (
            request_action
            == self.REQUEST_LEFT_BEHAVIOR
        ):

            side = "left"
            requested_message_type = "behavior"
            self.left_requests += 1

        elif (
            request_action
            == self.REQUEST_LEFT_STATE
        ):

            side = "left"
            requested_message_type = "state"
            self.left_requests += 1

        elif (
            request_action
            == self.REQUEST_RIGHT_BEHAVIOR
        ):

            side = "right"
            requested_message_type = "behavior"
            self.right_requests += 1

        elif (
            request_action
            == self.REQUEST_RIGHT_STATE
        ):

            side = "right"
            requested_message_type = "state"
            self.right_requests += 1

        else:

            raise ValueError(
                f"Invalid request action: "
                f"{request_action}"
            )

        # ====================================================
        # ACTUAL REQUEST
        # ====================================================

        if side is not None:

            # Track WHAT information PPO chose to request.
            if requested_message_type == "behavior":

                self.behavior_requests += 1

            elif requested_message_type == "state":

                self.state_requests += 1

            message = (
                self.sim.get_communication_message(
                    side,
                    requested_message_type,
                )
            )

            message_type = (
                message[
                    "message_type"
                ]
            )

            message_units = float(
                self.sim.get_message_cost_multiplier(
                    requested_message_type
                )
            )

            request_cost = (
                self.communication_cost
                * message_units
            )

            self.total_message_units += (
                message_units
            )

            self.total_communication_cost += (
                request_cost
            )

            self.requests += 1

            # =================================================
            # LEFT MESSAGE
            # =================================================

            if side == "left":

                if requested_message_type == "state":

                    state_was_known = bool(
                        self.belief[
                            LEFT_STATE_KNOWN
                        ]
                        >= 0.5
                    )

                    self.belief[
                        LEFT_STATE_KNOWN
                    ] = 1.0

                    self.belief[
                        LEFT_X
                    ] = normalize_x(
                        message[
                            "position"
                        ]
                    )

                    self.belief[
                        LEFT_SPEED
                    ] = normalize_speed(
                        message[
                            "speed"
                        ]
                    )

                    self.belief[
                        LEFT_STATE_AGE
                    ] = 0.0

                    received = {
                        "message_type":
                            "full_state",

                        "position":
                            float(
                                message[
                                    "position"
                                ]
                            ),

                        "speed":
                            float(
                                message[
                                    "speed"
                                ]
                            ),
                    }

                    if state_was_known:

                        self.refresh_requests += 1

                        request_type = (
                            "REFRESH_LEFT_STATE"
                        )

                    else:

                        self.initial_requests += 1

                        request_type = (
                            "INITIAL_LEFT_STATE"
                        )

                else:

                    behavior_was_known = bool(
                        self.belief[
                            LEFT_BEHAVIOR_KNOWN
                        ]
                        >= 0.5
                    )

                    self.belief[
                        LEFT_BEHAVIOR_KNOWN
                    ] = 1.0

                    self.belief[
                        LEFT_BEHAVIOR
                    ] = float(
                        BEHAVIOR_TO_VALUE[
                            message[
                                "behavior"
                            ]
                        ]
                    )

                    self.belief[
                        LEFT_BEHAVIOR_AGE
                    ] = 0.0

                    received = {
                        "message_type":
                            "behavior",

                        "behavior":
                            message[
                                "behavior"
                            ],
                    }

                    if behavior_was_known:

                        self.refresh_requests += 1

                        request_type = (
                            "REFRESH_LEFT_BEHAVIOR"
                        )

                    else:

                        self.initial_requests += 1

                        request_type = (
                            "INITIAL_LEFT_BEHAVIOR"
                        )

            # =================================================
            # RIGHT MESSAGE
            # =================================================

            else:

                if requested_message_type == "state":

                    state_was_known = bool(
                        self.belief[
                            RIGHT_STATE_KNOWN
                        ]
                        >= 0.5
                    )

                    self.belief[
                        RIGHT_STATE_KNOWN
                    ] = 1.0

                    self.belief[
                        RIGHT_X
                    ] = normalize_x(
                        message[
                            "position"
                        ]
                    )

                    self.belief[
                        RIGHT_SPEED
                    ] = normalize_speed(
                        message[
                            "speed"
                        ]
                    )

                    self.belief[
                        RIGHT_STATE_AGE
                    ] = 0.0

                    received = {
                        "message_type":
                            "full_state",

                        "position":
                            float(
                                message[
                                    "position"
                                ]
                            ),

                        "speed":
                            float(
                                message[
                                    "speed"
                                ]
                            ),
                    }

                    if state_was_known:

                        self.refresh_requests += 1

                        request_type = (
                            "REFRESH_RIGHT_STATE"
                        )

                    else:

                        self.initial_requests += 1

                        request_type = (
                            "INITIAL_RIGHT_STATE"
                        )

                else:

                    behavior_was_known = bool(
                        self.belief[
                            RIGHT_BEHAVIOR_KNOWN
                        ]
                        >= 0.5
                    )

                    self.belief[
                        RIGHT_BEHAVIOR_KNOWN
                    ] = 1.0

                    self.belief[
                        RIGHT_BEHAVIOR
                    ] = float(
                        BEHAVIOR_TO_VALUE[
                            message[
                                "behavior"
                            ]
                        ]
                    )

                    self.belief[
                        RIGHT_BEHAVIOR_AGE
                    ] = 0.0

                    received = {
                        "message_type":
                            "behavior",

                        "behavior":
                            message[
                                "behavior"
                            ],
                    }

                    if behavior_was_known:

                        self.refresh_requests += 1

                        request_type = (
                            "REFRESH_RIGHT_BEHAVIOR"
                        )

                    else:

                        self.initial_requests += 1

                        request_type = (
                            "INITIAL_RIGHT_BEHAVIOR"
                        )

        self.previous_request = (
            request_action
        )

        return (
            request_cost,
            received,
            request_type,
            message_type,
        )


    # ========================================================
    # ADVANCE BELIEF AFTER REAL WAIT
    # ========================================================

    def _advance_belief_after_wait(
        self,
        belief_before_wait,
    ):
        """
        Propagate the belief using ONLY the learned world model.

        Fresh local sensing is fused separately after the real
        environment advances.
        """

        (
            predicted_next_state,
            _,
            _,
        ) = self._predict_step(
            knowledge_state=
                belief_before_wait,

            action=
                WAIT,
        )

        self.belief = (
            predicted_next_state
        )


    # ========================================================
    # RESET
    # ========================================================

    def reset(
        self,
        *,
        seed=None,
        options=None,
    ):

        super().reset(
            seed=seed
        )

        self.sim.reset(
            seed=seed
        )

        # ====================================================
        # EMPTY BELIEF
        # ====================================================

        self.belief = np.zeros(
            STATE_SIZE,
            dtype=np.float32,
        )

        # Fuse legitimate initial local observation.
        self._fuse_local_observation()

        self.previous_request = (
            self.REQUEST_NONE
        )

        # ====================================================
        # METRICS
        # ====================================================

        self.requests = 0

        self.initial_requests = 0

        self.refresh_requests = 0

        self.none_actions = 0

        self.left_requests = 0

        self.right_requests = 0

        self.behavior_requests = 0

        self.state_requests = 0

        self.waits = 0

        self.decisions = 0

        self.total_communication_cost = 0.0

        self.total_message_units = 0.0

        self.total_episode_reward = 0.0

        return (
            self._get_observation(),
            {},
        )


    # ========================================================
    # STEP
    # ========================================================

    def step(
        self,
        action,
    ):

        action = int(
            np.asarray(
                action
            ).item()
        )

        self.decisions += 1

        # ====================================================
        # 1. FUSE CURRENT LOCAL SENSING
        # ====================================================

        self._fuse_local_observation()

        # ====================================================
        # 2. PPO REQUEST
        # ====================================================

        (
            request_cost,
            received,
            request_type,
            message_type,
        ) = self._apply_request(
            action
        )

        # ====================================================
        # 3. RE-RUN MPC AFTER MESSAGE
        # ====================================================

        (
            drive_action,
            best_plan,
            candidates,
        ) = self._choose_drive_action()

        # ====================================================
        # PPO REWARD
        # ====================================================
        #
        # Communication penalty is paid immediately.
        #
        # There is NO manually assigned reward saying:
        #     requesting while hidden is good
        #     requesting while visible is bad
        #
        # PPO must discover that from driving outcomes.
        # ====================================================

        reward = (
            -request_cost
        )

        terminated = False

        truncated = False

        success = False

        collision = False

        # ====================================================
        # 4A. REAL WAIT
        # ====================================================

        if (
            drive_action
            == "WAIT"
        ):

            self.waits += 1

            reward += (
                WAIT_TIME_COST
            )

            belief_before_wait = (
                self.belief.copy()
            )

            (
                _,
                _environment_reward,
                terminated,
                truncated,
                _,
            ) = self.sim.step(
                self.driving_actions[
                    "SLOWER"
                ]
            )

            # Propagate what the ego believed before WAIT.
            self._advance_belief_after_wait(
                belief_before_wait
            )

            # Then fuse only legitimate fresh local sensing.
            self._fuse_local_observation()

            if (
                self.decisions
                >= self.max_decisions
                and not terminated
            ):

                truncated = True

        # ====================================================
        # 4B. REAL TURN
        # ====================================================

        else:

            (
                success,
                collision,
                _returned_reward,
            ) = execute_complete_turn(
                self.sim
            )

            terminated = True

        # ====================================================
        # 5. REAL OUTCOME REWARD
        # ====================================================

        if collision:

            reward -= (
                self.collision_penalty
            )

        elif success:

            reward += (
                self.success_reward
            )

        if (
            truncated
            and not success
            and not collision
        ):

            reward -= (
                self.timeout_penalty
            )

        self.total_episode_reward += (
            reward
        )

        # ====================================================
        # INFO
        # ====================================================

        info = {
            "request_action":
                self.REQUEST_NAMES[
                    action
                ],

            "request_type":
                request_type,

            "message_type":
                message_type,

            "received_message":
                received,

            "drive_action":
                drive_action,

            "planner_best_waits":
                best_plan[
                    "waits"
                ],

            "planner_return":
                (
                    best_plan[
                        "return"
                    ]
                    * REWARD_SCALE
                ),

            "planner_turn_reward":
                (
                    best_plan[
                        "turn_reward"
                    ]
                    * REWARD_SCALE
                ),

            "success":
                bool(
                    success
                ),

            "collision":
                bool(
                    collision
                ),

            "requests":
                self.requests,

            "initial_requests":
                self.initial_requests,

            "refresh_requests":
                self.refresh_requests,

            "none_actions":
                self.none_actions,

            "left_requests":
                self.left_requests,

            "right_requests":
                self.right_requests,

            "behavior_requests":
                self.behavior_requests,

            "state_requests":
                self.state_requests,

            "waits":
                self.waits,

            "decisions":
                self.decisions,

            "communication_cost":
                self.total_communication_cost,

            "message_units":
                self.total_message_units,

            "episode_reward":
                self.total_episode_reward,

            "belief":
                self.belief.copy(),

            "candidates":
                candidates,
        }

        return (
            self._get_observation(),

            float(
                reward
            ),

            bool(
                terminated
            ),

            bool(
                truncated
            ),

            info,
        )


    # ========================================================
    # CLOSE
    # ========================================================

    def close(self):

        self.sim.close()


# ============================================================
# TRAIN PPO
# ============================================================

def train_request_policy(
    PPO,
    Monitor,
    args,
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

    env = Monitor(
        env
    )

    print(
        "\n========================================"
    )

    print(
        "TRAINING PPO REQUEST POLICY"
    )

    print(
        "========================================"
    )

    print(
        "World model:",
        args.world_model,
    )

    print(
        "\nActions:"
    )

    print(
        "  0 = NONE"
    )

    print(
        "  1 = LEFT_BEHAVIOR"
    )

    print(
        "  2 = LEFT_STATE"
    )

    print(
        "  3 = RIGHT_BEHAVIOR"
    )

    print(
        "  4 = RIGHT_STATE"
    )

    print(
        "\nCommunication base cost:",
        args.communication_cost,
    )

    print(
        (
            "Actual request penalty = "
            "base cost x message-size multiplier"
        )
    )

    print(
        "\nDriving:"
    )

    print(
        "  frozen learned world model + MPC"
    )

    print(
        "\nPPO observation:"
    )

    print(
        "  21-D age-aware belief + planner features"
    )

    print(
        "\nNo hardcoded request rule."
    )

    model = PPO(
        "MlpPolicy",
        env,

        verbose=1,

        seed=
            args.seed,

        learning_rate=
            3e-4,

        n_steps=
            128,

        batch_size=
            64,

        gamma=
            0.99,

        ent_coef=
            0.01,
    )

    model.learn(
        total_timesteps=
            args.timesteps
    )

    model.save(
        args.output_model
    )

    env.close()

    print(
        "\nSaved PPO request policy:",
        args.output_model,
    )

    return model


# ============================================================
# PRINT MESSAGE
# ============================================================

def print_received_message(
    message,
):

    if message is None:

        return

    if (
        message[
            "message_type"
        ]
        == "full_state"
    ):

        print(
            (
                "    RECEIVED: "
                "full_state, "
                f"x={message['position']:.2f}, "
                f"v={message['speed']:.2f}"
            )
        )

    elif (
        message[
            "message_type"
        ]
        == "behavior"
    ):

        print(
            (
                "    RECEIVED: "
                "behavior="
                f"{message['behavior']}"
            )
        )


# ============================================================
# PRINT BELIEF
# ============================================================

def print_policy_belief(
    belief,
):

    if (
        belief[
            LEFT_STATE_KNOWN
        ]
        >= 0.5
    ):

        left_state = (
            f"x={belief[LEFT_X] * 100:.2f}, "
            f"v={belief[LEFT_SPEED] * 15:.2f}, "
            f"age="
            f"{belief[LEFT_STATE_AGE] * AGE_SCALE:.0f}"
        )

    else:

        left_state = "state=UNKNOWN"

    if (
        belief[
            LEFT_BEHAVIOR_KNOWN
        ]
        >= 0.5
    ):

        left_behavior = (
            f"behavior="
            f"{belief[LEFT_BEHAVIOR]:.0f}, "
            f"behavior_age="
            f"{belief[LEFT_BEHAVIOR_AGE] * AGE_SCALE:.0f}"
        )

    else:

        left_behavior = (
            "behavior=UNKNOWN"
        )

    if (
        belief[
            RIGHT_STATE_KNOWN
        ]
        >= 0.5
    ):

        right_state = (
            f"x={belief[RIGHT_X] * 100:.2f}, "
            f"v={belief[RIGHT_SPEED] * 15:.2f}, "
            f"age="
            f"{belief[RIGHT_STATE_AGE] * AGE_SCALE:.0f}"
        )

    else:

        right_state = "state=UNKNOWN"

    if (
        belief[
            RIGHT_BEHAVIOR_KNOWN
        ]
        >= 0.5
    ):

        right_behavior = (
            f"behavior="
            f"{belief[RIGHT_BEHAVIOR]:.0f}, "
            f"behavior_age="
            f"{belief[RIGHT_BEHAVIOR_AGE] * AGE_SCALE:.0f}"
        )

    else:

        right_behavior = (
            "behavior=UNKNOWN"
        )

    print(
        (
            "    LEFT BELIEF: "
            f"occ="
            f"{belief[LEFT_OCCLUSION]:.1f}, "
            f"visible="
            f"{int(belief[LEFT_VISIBLE])}, "
            f"{left_state}, "
            f"{left_behavior}"
        )
    )

    print(
        (
            "    RIGHT BELIEF: "
            f"occ="
            f"{belief[RIGHT_OCCLUSION]:.1f}, "
            f"visible="
            f"{int(belief[RIGHT_VISIBLE])}, "
            f"{right_state}, "
            f"{right_behavior}"
        )
    )


# ============================================================
# EVALUATE PPO
# ============================================================

def evaluate_policy(
    model,
    args,
):

    render_mode = (
        "human"
        if args.render
        else None
    )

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

        render_mode=
            render_mode,
    )

    successes = 0

    collisions = 0

    timeouts = 0

    total_requests = 0

    total_initial_requests = 0

    total_refresh_requests = 0

    total_none_actions = 0

    total_left_requests = 0

    total_right_requests = 0

    total_behavior_requests = 0

    total_state_requests = 0

    total_waits = 0

    total_decisions = 0

    total_message_units = 0.0

    total_communication_cost = 0.0

    total_episode_reward = 0.0

    print(
        "\n========================================"
    )

    print(
        "PPO REQUEST POLICY EVALUATION"
    )

    print(
        "========================================"
    )

    try:

        for episode in range(
            args.eval_episodes
        ):

            (
                observation,
                _,
            ) = env.reset(
                seed=(
                    args.seed
                    + 10000
                    + episode
                )
            )

            terminated = False

            truncated = False

            info = {}

            verbose = (
                episode
                < args.verbose_eval_episodes
            )

            if verbose:

                print(
                    (
                        f"\n--- Episode "
                        f"{episode + 1} ---"
                    )
                )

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

                (
                    observation,
                    reward,
                    terminated,
                    truncated,
                    info,
                ) = env.step(
                    action
                )

                if verbose:

                    print(
                        (
                            f"\nDecision "
                            f"{info['decisions'] - 1}"
                        )
                    )

                    print(
                        "    PPO REQUEST:",
                        info[
                            "request_action"
                        ],
                    )

                    print(
                        "    REQUEST TYPE:",
                        info[
                            "request_type"
                        ],
                    )

                    print_received_message(
                        info[
                            "received_message"
                        ]
                    )

                    print_policy_belief(
                        info[
                            "belief"
                        ]
                    )

                    print(
                        "    PLANNER:",
                        info[
                            "drive_action"
                        ],
                    )

                    print(
                        (
                            "    best plan waits="
                            f"{info['planner_best_waits']}, "
                            "return="
                            f"{info['planner_return']:.2f}, "
                            "turn_reward="
                            f"{info['planner_turn_reward']:.2f}"
                        )
                    )

                    print(
                        (
                            "    requests="
                            f"{info['requests']}, "
                            "initial="
                            f"{info['initial_requests']}, "
                            "refresh="
                            f"{info['refresh_requests']}, "
                            "NONE="
                            f"{info['none_actions']}"
                        )
                    )

                    print(
                        (
                            "    message units="
                            f"{info['message_units']:.2f}, "
                            "comm cost="
                            f"{info['communication_cost']:.3f}"
                        )
                    )

                    print(
                        "    waits=",
                        info[
                            "waits"
                        ],
                    )

                    print(
                        "    step reward=",
                        round(
                            reward,
                            3,
                        ),
                    )

                    if args.render:

                        time.sleep(
                            0.75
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

            total_requests += (
                info[
                    "requests"
                ]
            )

            total_initial_requests += (
                info[
                    "initial_requests"
                ]
            )

            total_refresh_requests += (
                info[
                    "refresh_requests"
                ]
            )

            total_none_actions += (
                info[
                    "none_actions"
                ]
            )

            total_left_requests += (
                info[
                    "left_requests"
                ]
            )

            total_right_requests += (
                info[
                    "right_requests"
                ]
            )

            total_behavior_requests += (
                info[
                    "behavior_requests"
                ]
            )

            total_state_requests += (
                info[
                    "state_requests"
                ]
            )

            total_waits += (
                info[
                    "waits"
                ]
            )

            total_decisions += (
                info[
                    "decisions"
                ]
            )

            total_message_units += (
                info[
                    "message_units"
                ]
            )

            total_communication_cost += (
                info[
                    "communication_cost"
                ]
            )

            total_episode_reward += (
                info[
                    "episode_reward"
                ]
            )

            if verbose:

                print(
                    "\nEpisode result:"
                )

                print(
                    "    Success:",
                    info[
                        "success"
                    ],
                )

                print(
                    "    Collision:",
                    info[
                        "collision"
                    ],
                )

                print(
                    "    Requests:",
                    info[
                        "requests"
                    ],
                )

                print(
                    "    Initial requests:",
                    info[
                        "initial_requests"
                    ],
                )

                print(
                    "    Refresh requests:",
                    info[
                        "refresh_requests"
                    ],
                )

                print(
                    "    NONE actions:",
                    info[
                        "none_actions"
                    ],
                )

                print(
                    "    Left requests:",
                    info[
                        "left_requests"
                    ],
                )

                print(
                    "    Right requests:",
                    info[
                        "right_requests"
                    ],
                )

                print(
                    "    Behavior requests:",
                    info[
                        "behavior_requests"
                    ],
                )

                print(
                    "    State requests:",
                    info[
                        "state_requests"
                    ],
                )

                print(
                    "    Waits:",
                    info[
                        "waits"
                    ],
                )

                print(
                    "    Decisions:",
                    info[
                        "decisions"
                    ],
                )

                print(
                    "    Message units:",
                    round(
                        info[
                            "message_units"
                        ],
                        3,
                    ),
                )

                print(
                    "    Communication cost:",
                    round(
                        info[
                            "communication_cost"
                        ],
                        3,
                    ),
                )

                print(
                    "    Episode reward:",
                    round(
                        info[
                            "episode_reward"
                        ],
                        3,
                    ),
                )

    finally:

        env.close()

    episodes = float(
        args.eval_episodes
    )

    print(
        "\n========================================"
    )

    print(
        "PPO REQUEST POLICY SUMMARY"
    )

    print(
        "========================================"
    )

    print(
        "Episodes:",
        args.eval_episodes,
    )

    print(
        "Success rate:",
        f"{successes / episodes:.2%}",
    )

    print(
        "Collision rate:",
        f"{collisions / episodes:.2%}",
    )

    print(
        "Timeout rate:",
        f"{timeouts / episodes:.2%}",
    )

    print(
        "Average requests:",
        f"{total_requests / episodes:.2f}",
    )

    print(
        "Average initial requests:",
        (
            f"{total_initial_requests / episodes:.2f}"
        ),
    )

    print(
        "Average refresh requests:",
        (
            f"{total_refresh_requests / episodes:.2f}"
        ),
    )

    print(
        "Average NONE actions:",
        (
            f"{total_none_actions / episodes:.2f}"
        ),
    )

    print(
        "Average left requests:",
        (
            f"{total_left_requests / episodes:.2f}"
        ),
    )

    print(
        "Average right requests:",
        (
            f"{total_right_requests / episodes:.2f}"
        ),
    )

    print(
        "Average behavior requests:",
        (
            f"{total_behavior_requests / episodes:.2f}"
        ),
    )

    print(
        "Average state requests:",
        (
            f"{total_state_requests / episodes:.2f}"
        ),
    )

    print(
        "Average waits:",
        f"{total_waits / episodes:.2f}",
    )

    print(
        "Average decisions:",
        (
            f"{total_decisions / episodes:.2f}"
        ),
    )

    print(
        "Average message units:",
        (
            f"{total_message_units / episodes:.2f}"
        ),
    )

    print(
        "Average communication cost:",
        (
            f"{total_communication_cost / episodes:.3f}"
        ),
    )

    print(
        "Average PPO episode reward:",
        (
            f"{total_episode_reward / episodes:.2f}"
        ),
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
            "driving_world_model_final_2k.pt"
        ),
    )

    parser.add_argument(
        "--output-model",
        default=(
            "models/"
            "request_policy_message_choice"
        ),
    )

    parser.add_argument(
        "--timesteps",
        type=int,
        default=10000,
    )

    parser.add_argument(
        "--eval-episodes",
        type=int,
        default=50,
    )

    parser.add_argument(
        "--verbose-eval-episodes",
        type=int,
        default=5,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=0,
    )

    parser.add_argument(
        "--communication-cost",
        type=float,
        default=0.20,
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
        "--render",
        action="store_true",
    )

    args = parser.parse_args()

    try:

        from stable_baselines3 import (
            PPO,
        )

        from stable_baselines3.common.monitor import (
            Monitor,
        )

    except ImportError as error:

        raise SystemExit(
            "Install Stable-Baselines3 first:\n"
            "pip install stable-baselines3"
        ) from error

    model = train_request_policy(
        PPO=PPO,
        Monitor=Monitor,
        args=args,
    )

    evaluate_policy(
        model=model,
        args=args,
    )


if __name__ == "__main__":
    main()