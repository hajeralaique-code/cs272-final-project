import argparse
import sys
import time
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from gymnasium import spaces


# PROJECT IMPORTS
# Adds the project folders to Python's import path
# Imports the four-car environment and shared world-model helpers

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1]),
)

sys.path.insert(
    0,
    str(Path(__file__).resolve().parent),
)

from envs.intersection_env_four_car import (
    OccludedIntersectionEnv,
)

from train_driving_world_model_four_car import (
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
    RIGHT_OCCLUSION,

    VEHICLES,
    VEHICLE_SIDE,
    VEHICLE_INDICES,

    BEHAVIOR_TO_VALUE,

    normalize_x,
    normalize_speed,
    normalize_ego_y,

    make_model_input,
    apply_state_delta,

    execute_complete_turn,
)


# PPO REQUEST ENVIRONMENT
# PPO learns communication while the frozen world model and MPC control driving
# The policy chooses whether to request, which vehicle to ask, and what information to request

class RequestPolicyEnv(gym.Env):

    metadata = {
        "render_modes": [
            None,
            "human",
        ]
    }

    REQUEST_NONE = 0
    REQUEST_LEFT_FRONT_BEHAVIOR = 1
    REQUEST_LEFT_FRONT_STATE = 2
    REQUEST_LEFT_REAR_BEHAVIOR = 3
    REQUEST_LEFT_REAR_STATE = 4
    REQUEST_RIGHT_FRONT_BEHAVIOR = 5
    REQUEST_RIGHT_FRONT_STATE = 6
    REQUEST_RIGHT_REAR_BEHAVIOR = 7
    REQUEST_RIGHT_REAR_STATE = 8

    REQUEST_NAMES = {
        REQUEST_NONE:
            "NONE",

        REQUEST_LEFT_FRONT_BEHAVIOR:
            "LEFT_FRONT_BEHAVIOR",

        REQUEST_LEFT_FRONT_STATE:
            "LEFT_FRONT_STATE",

        REQUEST_LEFT_REAR_BEHAVIOR:
            "LEFT_REAR_BEHAVIOR",

        REQUEST_LEFT_REAR_STATE:
            "LEFT_REAR_STATE",

        REQUEST_RIGHT_FRONT_BEHAVIOR:
            "RIGHT_FRONT_BEHAVIOR",

        REQUEST_RIGHT_FRONT_STATE:
            "RIGHT_FRONT_STATE",

        REQUEST_RIGHT_REAR_BEHAVIOR:
            "RIGHT_REAR_BEHAVIOR",

        REQUEST_RIGHT_REAR_STATE:
            "RIGHT_REAR_STATE",
    }

    REQUEST_DECODING = {
        REQUEST_LEFT_FRONT_BEHAVIOR:
            (
                "left_front",
                "behavior",
            ),

        REQUEST_LEFT_FRONT_STATE:
            (
                "left_front",
                "state",
            ),

        REQUEST_LEFT_REAR_BEHAVIOR:
            (
                "left_rear",
                "behavior",
            ),

        REQUEST_LEFT_REAR_STATE:
            (
                "left_rear",
                "state",
            ),

        REQUEST_RIGHT_FRONT_BEHAVIOR:
            (
                "right_front",
                "behavior",
            ),

        REQUEST_RIGHT_FRONT_STATE:
            (
                "right_front",
                "state",
            ),

        REQUEST_RIGHT_REAR_BEHAVIOR:
            (
                "right_rear",
                "behavior",
            ),

        REQUEST_RIGHT_REAR_STATE:
            (
                "right_rear",
                "state",
            ),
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

        # REAL ENVIRONMENT
        # Creates the corrected four-car simulator used for each PPO episode
        # The simulator provides physical traffic, local sensing, and truthful replies

        self.sim = OccludedIntersectionEnv(
            render_mode=render_mode
        )

        self.driving_actions = (
            self.sim.action_type.actions_indexes
        )

        # FROZEN DRIVING WORLD MODEL
        # Loads the pretrained four-car world model used by MPC
        # Its weights stay frozen so PPO learns only communication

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

        # SETTINGS
        # Stores communication, planning, episode, and reward settings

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

        # PPO ACTION SPACE
        # Defines no request plus behavior/state requests for all four connected vehicles

        self.action_space = spaces.Discrete(
            9
        )

        # PPO OBSERVATION
        # Contains the 37-D belief plus previous request and planner features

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

        # BELIEF
        # Stores the ego's current four-car age-aware belief

        self.belief = np.zeros(
            STATE_SIZE,
            dtype=np.float32,
        )

        self.previous_request = (
            self.REQUEST_NONE
        )

        self._reset_metrics()

    # METRICS
    # Resets counters used for training diagnostics and final evaluation

    def _reset_metrics(self):

        self.requests = 0
        self.initial_requests = 0
        self.refresh_requests = 0
        self.none_actions = 0

        self.left_requests = 0
        self.right_requests = 0
        self.front_requests = 0
        self.rear_requests = 0

        self.behavior_requests = 0
        self.state_requests = 0

        self.target_requests = {
            target: 0
            for target in VEHICLES
        }

        self.waits = 0
        self.decisions = 0

        self.total_communication_cost = 0.0
        self.total_message_units = 0.0
        self.total_episode_reward = 0.0

    # LOCAL BELIEF UPDATE
    # Fuses only information the ego can legitimately observe from local sensing
    # Visible vehicle state becomes fresh while hidden information remains stored or unknown

    def _fuse_local_observation(self):

        ego = self.sim.controlled_vehicles[0]

        # EGO STATE
        # Updates the ego portion of the belief from the real ego vehicle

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

        # OCCLUSION
        # Stores sensing conditions without revealing hidden traffic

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

        # FOUR TRAFFIC VEHICLES
        # Each vehicle has its own visibility, state knowledge, and age

        for target in VEHICLES:

            indices = (
                VEHICLE_INDICES[
                    target
                ]
            )

            true_state = (
                self.sim.get_true_traffic_state(
                    target
                )
            )

            visible = bool(
                true_state[
                    "visible"
                ]
            )

            self.belief[
                indices[
                    "visible"
                ]
            ] = float(
                visible
            )

            if visible:

                self.belief[
                    indices[
                        "state_known"
                    ]
                ] = 1.0

                self.belief[
                    indices[
                        "x"
                    ]
                ] = normalize_x(
                    true_state[
                        "position"
                    ]
                )

                self.belief[
                    indices[
                        "speed"
                    ]
                ] = normalize_speed(
                    true_state[
                        "speed"
                    ]
                )

                self.belief[
                    indices[
                        "state_age"
                    ]
                ] = 0.0

            # CLEAN UNKNOWN STATE
            # Unknown state fields remain zero instead of acting like real measurements

            if (
                self.belief[
                    indices[
                        "state_known"
                    ]
                ]
                < 0.5
            ):

                self.belief[
                    indices[
                        "x"
                    ]
                ] = 0.0

                self.belief[
                    indices[
                        "speed"
                    ]
                ] = 0.0

                self.belief[
                    indices[
                        "state_age"
                    ]
                ] = 0.0

            # CLEAN UNKNOWN BEHAVIOR
            # Local sensing never reveals semantic behavior

            if (
                self.belief[
                    indices[
                        "behavior_known"
                    ]
                ]
                < 0.5
            ):

                self.belief[
                    indices[
                        "behavior"
                    ]
                ] = 0.0

                self.belief[
                    indices[
                        "behavior_age"
                    ]
                ] = 0.0

    # WORLD MODEL STEP
    # Uses the frozen world model to predict one future belief transition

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

        next_state = apply_state_delta(
            knowledge_state=
                knowledge_state,

            predicted_delta=
                predicted_delta,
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

    # MPC PLAN EVALUATION
    # Scores one candidate driving plan consisting of waits followed by a turn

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

        # IMAGINED WAIT STEPS
        # Rolls the belief forward through the requested number of hypothetical waits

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

        # IMAGINED TURN
        # Predicts the terminal outcome after the candidate wait sequence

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

    # MPC CHOOSE WAIT / TURN
    # Evaluates all wait-then-turn plans within the planning horizon

    def _choose_drive_action(self):

        candidates = []

        for waits in range(
            self.planning_horizon
            + 1
        ):

            candidates.append(
                self._evaluate_plan(
                    initial_state=
                        self.belief,

                    waits_before_turn=
                        waits,
                )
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

    # PPO OBSERVATION
    # PPO sees the current belief, previous request, and learned planner features
    # Hidden simulator truth is never included

    def _get_observation(self):

        candidates = []

        for waits in range(
            self.planning_horizon
            + 1
        ):

            candidates.append(
                self._evaluate_plan(
                    initial_state=
                        self.belief,

                    waits_before_turn=
                        waits,
                )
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
            / 8.0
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

    # COMMUNICATION
    # Applies PPO's communication choice and updates only the requested vehicle belief
    # No target or message type is selected by a hardcoded safety rule

    def _apply_request(
        self,
        request_action,
    ):

        request_action = int(
            request_action
        )

        request_cost = 0.0
        received = None
        request_type = "NONE"
        message_type = "none"
        requested_message_type = None
        target = None

        # DECODE PPO ACTION
        # NONE sends no message while every other action selects one vehicle and one product

        if (
            request_action
            == self.REQUEST_NONE
        ):

            self.none_actions += 1

        elif (
            request_action
            in self.REQUEST_DECODING
        ):

            (
                target,
                requested_message_type,
            ) = self.REQUEST_DECODING[
                request_action
            ]

        else:

            raise ValueError(
                f"Invalid request action: "
                f"{request_action}"
            )

        # ACTUAL REQUEST
        # Sends the selected request and updates only information actually returned

        if target is not None:

            indices = (
                VEHICLE_INDICES[
                    target
                ]
            )

            side = (
                VEHICLE_SIDE[
                    target
                ]
            )

            if side == "left":

                self.left_requests += 1

            else:

                self.right_requests += 1

            if target.endswith(
                "_front"
            ):

                self.front_requests += 1

            else:

                self.rear_requests += 1

            self.target_requests[
                target
            ] += 1

            if (
                requested_message_type
                == "behavior"
            ):

                self.behavior_requests += 1

            else:

                self.state_requests += 1

            message = (
                self.sim.get_communication_message(
                    target,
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

            # STATE MESSAGE
            # Refreshes x and speed for exactly one selected vehicle

            if (
                requested_message_type
                == "state"
            ):

                was_known = bool(
                    self.belief[
                        indices[
                            "state_known"
                        ]
                    ]
                    >= 0.5
                )

                self.belief[
                    indices[
                        "state_known"
                    ]
                ] = 1.0

                self.belief[
                    indices[
                        "x"
                    ]
                ] = normalize_x(
                    message[
                        "position"
                    ]
                )

                self.belief[
                    indices[
                        "speed"
                    ]
                ] = normalize_speed(
                    message[
                        "speed"
                    ]
                )

                self.belief[
                    indices[
                        "state_age"
                    ]
                ] = 0.0

                received = {
                    "target":
                        target,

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

                suffix = "STATE"

            # BEHAVIOR MESSAGE
            # Refreshes semantic behavior for exactly one selected vehicle

            else:

                was_known = bool(
                    self.belief[
                        indices[
                            "behavior_known"
                        ]
                    ]
                    >= 0.5
                )

                self.belief[
                    indices[
                        "behavior_known"
                    ]
                ] = 1.0

                self.belief[
                    indices[
                        "behavior"
                    ]
                ] = float(
                    BEHAVIOR_TO_VALUE[
                        message[
                            "behavior"
                        ]
                    ]
                )

                self.belief[
                    indices[
                        "behavior_age"
                    ]
                ] = 0.0

                received = {
                    "target":
                        target,

                    "message_type":
                        "behavior",

                    "behavior":
                        message[
                            "behavior"
                        ],
                }

                suffix = "BEHAVIOR"

            if was_known:

                self.refresh_requests += 1
                prefix = "REFRESH"

            else:

                self.initial_requests += 1
                prefix = "INITIAL"

            request_type = (
                f"{prefix}_"
                f"{target.upper()}_"
                f"{suffix}"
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

    # ADVANCE BELIEF AFTER REAL WAIT
    # Propagates the pre-wait belief through the frozen world model

    def _advance_belief_after_wait(
        self,
        belief_before_wait,
    ):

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

    # RESET
    # Starts a new physical scenario and rebuilds belief from legitimate sensing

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

        self.belief = np.zeros(
            STATE_SIZE,
            dtype=np.float32,
        )

        self._fuse_local_observation()

        self.previous_request = (
            self.REQUEST_NONE
        )

        self._reset_metrics()

        return (
            self._get_observation(),
            {},
        )

    # STEP
    # Runs one complete communication and driving decision cycle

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

        # 1 LOCAL SENSING
        # Refreshes any traffic state that is currently visible

        self._fuse_local_observation()

        # 2 PPO COMMUNICATION
        # PPO independently chooses no request or one of eight information products

        (
            request_cost,
            received,
            request_type,
            message_type,
        ) = self._apply_request(
            action
        )

        # 3 MPC AFTER MESSAGE
        # New information can immediately change the WAIT or TURN decision

        (
            drive_action,
            best_plan,
            candidates,
        ) = self._choose_drive_action()

        reward = (
            -request_cost
        )

        terminated = False
        truncated = False
        success = False
        collision = False

        # 4A REAL WAIT
        # Executes one real wait and then predicts and corrects the persistent belief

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

            self._advance_belief_after_wait(
                belief_before_wait
            )

            self._fuse_local_observation()

            if (
                self.decisions
                >= self.max_decisions
                and not terminated
            ):

                truncated = True

        # 4B REAL TURN
        # Executes the complete real turn when MPC decides to act

        else:

            (
                success,
                collision,
                _returned_reward,
            ) = execute_complete_turn(
                self.sim
            )

            terminated = True

        # 5 REAL OUTCOME REWARD
        # PPO receives the real driving outcome minus communication and waiting costs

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

            "front_requests":
                self.front_requests,

            "rear_requests":
                self.rear_requests,

            "behavior_requests":
                self.behavior_requests,

            "state_requests":
                self.state_requests,

            "target_requests":
                dict(
                    self.target_requests
                ),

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

    # CLOSE
    # Closes the underlying HighwayEnv simulator

    def close(self):

        self.sim.close()


# TRAIN PPO
# Creates the request environment and trains the communication policy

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
        "TRAINING FOUR-CAR PPO REQUEST POLICY"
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

    for action in range(
        9
    ):

        print(
            f"  {action} = "
            f"{RequestPolicyEnv.REQUEST_NAMES[action]}"
        )

    print(
        "\nCommunication base cost:",
        args.communication_cost,
    )

    print(
        "Actual request penalty = "
        "base cost x message-size multiplier"
    )

    print(
        "\nDriving:"
    )

    print(
        "  frozen learned four-car world model + MPC"
    )

    print(
        "\nPPO observation:"
    )

    print(
        "  37-D age-aware belief + 4 planner/request features"
    )

    print(
        "\nNo hardcoded request rule"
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


# PRINT MESSAGE
# Prints the contents of a received behavior or state message during evaluation

def print_received_message(
    message,
):

    if message is None:

        return

    target = (
        message.get(
            "target",
            "unknown",
        )
    )

    if (
        message[
            "message_type"
        ]
        == "full_state"
    ):

        print(
            (
                f"    RECEIVED from {target}: "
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
                f"    RECEIVED from {target}: "
                "behavior="
                f"{message['behavior']}"
            )
        )


# PRINT BELIEF
# Prints all four vehicle-specific belief blocks in a readable format

def print_policy_belief(
    belief,
):

    print(
        (
            "    OCCLUSION: "
            f"left={belief[LEFT_OCCLUSION]:.1f}, "
            f"right={belief[RIGHT_OCCLUSION]:.1f}"
        )
    )

    for target in VEHICLES:

        indices = (
            VEHICLE_INDICES[
                target
            ]
        )

        if (
            belief[
                indices[
                    "state_known"
                ]
            ]
            >= 0.5
        ):

            state_text = (
                f"x={belief[indices['x']] * 100:.2f}, "
                f"v={belief[indices['speed']] * 15:.2f}, "
                f"state_age="
                f"{belief[indices['state_age']] * AGE_SCALE:.0f}"
            )

        else:

            state_text = (
                "state=UNKNOWN"
            )

        if (
            belief[
                indices[
                    "behavior_known"
                ]
            ]
            >= 0.5
        ):

            behavior_text = (
                "behavior="
                f"{belief[indices['behavior']]:.0f}, "
                "behavior_age="
                f"{belief[indices['behavior_age']] * AGE_SCALE:.0f}"
            )

        else:

            behavior_text = (
                "behavior=UNKNOWN"
            )

        print(
            (
                f"    {target.upper()} BELIEF: "
                f"visible="
                f"{int(belief[indices['visible']])}, "
                f"{state_text}, "
                f"{behavior_text}"
            )
        )


# EVALUATE PPO
# Runs the trained policy without further learning and reports communication behavior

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
    total_front_requests = 0
    total_rear_requests = 0

    total_behavior_requests = 0
    total_state_requests = 0

    total_target_requests = {
        target: 0
        for target in VEHICLES
    }

    total_waits = 0
    total_decisions = 0

    total_message_units = 0.0
    total_communication_cost = 0.0
    total_episode_reward = 0.0

    print(
        "\n========================================"
    )

    print(
        "FOUR-CAR PPO REQUEST POLICY EVALUATION"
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
                            "    front="
                            f"{info['front_requests']}, "
                            "rear="
                            f"{info['rear_requests']}, "
                            "behavior="
                            f"{info['behavior_requests']}, "
                            "state="
                            f"{info['state_requests']}"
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

            total_front_requests += (
                info[
                    "front_requests"
                ]
            )

            total_rear_requests += (
                info[
                    "rear_requests"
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

            for target in VEHICLES:

                total_target_requests[
                    target
                ] += (
                    info[
                        "target_requests"
                    ][
                        target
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
                    "    Target requests:",
                    info[
                        "target_requests"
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
        "FOUR-CAR PPO REQUEST POLICY SUMMARY"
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
        f"{total_initial_requests / episodes:.2f}",
    )

    print(
        "Average refresh requests:",
        f"{total_refresh_requests / episodes:.2f}",
    )

    print(
        "Average NONE actions:",
        f"{total_none_actions / episodes:.2f}",
    )

    print(
        "Average left requests:",
        f"{total_left_requests / episodes:.2f}",
    )

    print(
        "Average right requests:",
        f"{total_right_requests / episodes:.2f}",
    )

    print(
        "Average front requests:",
        f"{total_front_requests / episodes:.2f}",
    )

    print(
        "Average rear requests:",
        f"{total_rear_requests / episodes:.2f}",
    )

    print(
        "Average behavior requests:",
        f"{total_behavior_requests / episodes:.2f}",
    )

    print(
        "Average state requests:",
        f"{total_state_requests / episodes:.2f}",
    )

    for target in VEHICLES:

        print(
            f"Average {target} requests:",
            (
                f"{total_target_requests[target] / episodes:.2f}"
            ),
        )

    print(
        "Average waits:",
        f"{total_waits / episodes:.2f}",
    )

    print(
        "Average decisions:",
        f"{total_decisions / episodes:.2f}",
    )

    print(
        "Average message units:",
        f"{total_message_units / episodes:.2f}",
    )

    print(
        "Average communication cost:",
        f"{total_communication_cost / episodes:.3f}",
    )

    print(
        "Average PPO episode reward:",
        f"{total_episode_reward / episodes:.2f}",
    )


# MAIN
# Defines command-line settings then trains and evaluates the four-car request policy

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
        "--output-model",
        default=(
            "models/"
            "request_policy_four_car"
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
