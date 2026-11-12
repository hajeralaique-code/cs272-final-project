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
    make_model_input,
    apply_state_delta,
)


# ============================================================
# PPO REQUEST ENVIRONMENT
# ============================================================

class RequestPolicyEnv(gym.Env):
    """
    PPO learns ONLY communication.

    PPO actions:
        0 = NONE
        1 = REQUEST_LEFT
        2 = REQUEST_RIGHT

    Driving:
        frozen learned world model + MPC
        chooses WAIT / TURN

    Full obstruction:
        LEFT and RIGHT are initially UNKNOWN.

    Communication:
        requesting a vehicle reveals its current
        position and speed.

    No TTC.
    No safe-distance rule.
    No forced communication.
    No forced turn.
    No "request both" rule.
    """

    metadata = {
        "render_modes": [
            None,
            "human",
        ]
    }

    REQUEST_NONE = 0
    REQUEST_LEFT = 1
    REQUEST_RIGHT = 2

    REQUEST_NAMES = {
        0: "NONE",
        1: "REQUEST_LEFT",
        2: "REQUEST_RIGHT",
    }

    def __init__(
        self,
        world_model_path,
        communication_cost=0.20,
        planning_horizon=6,
        gamma=0.99,
        max_decisions=30,
        success_reward=100.0,
        collision_penalty=100.0,
        timeout_penalty=30.0,
        render_mode=None,
    ):

        super().__init__()

        self.render_mode = render_mode

        # ====================================================
        # REAL HIGHWAYENV
        # ====================================================

        self.sim = AcceleratingWorldModelEnv(
            render_mode=render_mode
        )

        self.driving_actions = (
            self.sim.action_type.actions_indexes
        )

        # ====================================================
        # FROZEN DRIVING WORLD MODEL
        # ====================================================

        self.world_model = DrivingWorldModel()

        self.world_model.load_state_dict(
            torch.load(
                world_model_path,
                map_location="cpu",
            )
        )

        self.world_model.eval()

        for parameter in self.world_model.parameters():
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

        self.gamma = float(
            gamma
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
        # PPO ACTIONS
        # ====================================================

        self.action_space = spaces.Discrete(
            3
        )

        # ====================================================
        # PPO OBSERVATION
        # ====================================================
        #
        # 0  ego speed
        #
        # 1  left known
        # 2  left believed x
        # 3  left believed speed
        # 4  left information age
        #
        # 5  right known
        # 6  right believed x
        # 7  right believed speed
        # 8  right information age
        #
        # 9  previous request
        #
        # 10 planner best predicted return
        # 11 TURN-NOW predicted reward
        # 12 planner best wait count
        #
        # Planner features use ONLY the ego's current belief
        # and the learned world model.
        #
        # Hidden true traffic is NOT exposed to PPO.
        # ====================================================

        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(13,),
            dtype=np.float32,
        )

        # ====================================================
        # BELIEF
        # ====================================================

        self.left_known = False
        self.right_known = False

        self.left_belief_x = 0.0
        self.left_belief_speed = 0.0

        self.right_belief_x = 0.0
        self.right_belief_speed = 0.0

        self.left_age = 0
        self.right_age = 0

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

        self.waits = 0
        self.decisions = 0

        self.total_communication_cost = 0.0

    # ========================================================
    # CURRENT KNOWLEDGE STATE
    # ========================================================

    def _planner_state(self):

        ego = self.sim.controlled_vehicles[0]

        return np.asarray(
            [
                ego.speed / 10.0,
                ego.position[0] / 100.0,
                ego.position[1] / 120.0,

                float(
                    self.left_known
                ),

                (
                    self.left_belief_x
                    / 100.0
                    if self.left_known
                    else 0.0
                ),

                (
                    self.left_belief_speed
                    / 15.0
                    if self.left_known
                    else 0.0
                ),

                float(
                    self.right_known
                ),

                (
                    self.right_belief_x
                    / 100.0
                    if self.right_known
                    else 0.0
                ),

                (
                    self.right_belief_speed
                    / 15.0
                    if self.right_known
                    else 0.0
                ),
            ],
            dtype=np.float32,
        )

    # ========================================================
    # WORLD MODEL STEP
    # ========================================================

    def _predict_step(
        self,
        knowledge_state,
        action,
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
            ) = self.world_model(
                tensor
            )

        predicted_delta = (
            predicted_delta[0]
            .cpu()
            .numpy()
        )

        next_state = apply_state_delta(
            knowledge_state=knowledge_state,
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
        # IMAGINED WAITS
        # ====================================================

        for _ in range(
            waits_before_turn
        ):

            (
                next_state,
                _predicted_wait_reward,
                _,
            ) = self._predict_step(
                knowledge_state=state,
                action=WAIT,
            )

            # WAIT_TIME_COST is the task-level time cost.
            wait_reward = (
                WAIT_TIME_COST
                / REWARD_SCALE
            )

            total_return += (
                discount
                * wait_reward
            )

            discount *= self.gamma

            state = next_state

        # ====================================================
        # IMAGINED TURN
        # ====================================================

        (
            _,
            turn_reward,
            terminal_probability,
        ) = self._predict_step(
            knowledge_state=state,
            action=TURN,
        )

        total_return += (
            discount
            * turn_reward
        )

        return {
            "waits":
                waits_before_turn,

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

        current_state = (
            self._planner_state()
        )

        candidates = []

        for waits in range(
            self.planning_horizon + 1
        ):

            candidate = self._evaluate_plan(
                initial_state=current_state,
                waits_before_turn=waits,
            )

            candidates.append(
                candidate
            )

        best_candidate = max(
            candidates,
            key=lambda item:
                item["return"],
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

        ego = self.sim.controlled_vehicles[0]

        max_age = 10.0

        left_age_normalized = (
            min(
                float(self.left_age),
                max_age,
            )
            / max_age
            if self.left_known
            else 1.0
        )

        right_age_normalized = (
            min(
                float(self.right_age),
                max_age,
            )
            / max_age
            if self.right_known
            else 1.0
        )

        # ====================================================
        # CURRENT WORLD-MODEL / MPC INFORMATION
        # ====================================================
        #
        # This planner calculation uses ONLY the current
        # belief.
        #
        # Unknown traffic remains unknown.
        # No hidden true traffic is accessed here.
        # ====================================================

        current_state = (
            self._planner_state()
        )

        candidates = []

        for waits in range(
            self.planning_horizon + 1
        ):

            candidate = self._evaluate_plan(
                initial_state=current_state,
                waits_before_turn=waits,
            )

            candidates.append(
                candidate
            )

        best_candidate = max(
            candidates,
            key=lambda item:
                item["return"],
        )

        # Candidate 0 is always TURN NOW.
        turn_now_candidate = (
            candidates[0]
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

        return np.asarray(
            [
                # EGO
                ego.speed / 10.0,

                # LEFT
                float(
                    self.left_known
                ),

                (
                    self.left_belief_x
                    / 100.0
                    if self.left_known
                    else 0.0
                ),

                (
                    self.left_belief_speed
                    / 15.0
                    if self.left_known
                    else 0.0
                ),

                left_age_normalized,

                # RIGHT
                float(
                    self.right_known
                ),

                (
                    self.right_belief_x
                    / 100.0
                    if self.right_known
                    else 0.0
                ),

                (
                    self.right_belief_speed
                    / 15.0
                    if self.right_known
                    else 0.0
                ),

                right_age_normalized,

                # PREVIOUS REQUEST
                float(
                    self.previous_request
                )
                / 2.0,

                # LEARNED PLANNER FEATURES
                planner_best_return,
                turn_now_reward,
                planner_best_waits,
            ],
            dtype=np.float32,
        )

    # ========================================================
    # COMMUNICATION
    # ========================================================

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

        # ====================================================
        # NONE
        # ====================================================

        if (
            request_action
            == self.REQUEST_NONE
        ):

            self.none_actions += 1

        # ====================================================
        # LEFT
        # ====================================================

        elif (
            request_action
            == self.REQUEST_LEFT
        ):

            was_known = (
                self.left_known
            )

            self.left_belief_x = float(
                self.sim.left_traffic.position[0]
            )

            self.left_belief_speed = float(
                self.sim.left_traffic.speed
            )

            self.left_known = True
            self.left_age = 0

            self.requests += 1

            request_cost = (
                self.communication_cost
            )

            received = (
                self.left_belief_x,
                self.left_belief_speed,
            )

            if was_known:

                self.refresh_requests += 1
                request_type = "REFRESH_LEFT"

            else:

                self.initial_requests += 1
                request_type = "INITIAL_LEFT"

        # ====================================================
        # RIGHT
        # ====================================================

        elif (
            request_action
            == self.REQUEST_RIGHT
        ):

            was_known = (
                self.right_known
            )

            self.right_belief_x = float(
                self.sim.right_traffic.position[0]
            )

            self.right_belief_speed = float(
                self.sim.right_traffic.speed
            )

            self.right_known = True
            self.right_age = 0

            self.requests += 1

            request_cost = (
                self.communication_cost
            )

            received = (
                self.right_belief_x,
                self.right_belief_speed,
            )

            if was_known:

                self.refresh_requests += 1
                request_type = "REFRESH_RIGHT"

            else:

                self.initial_requests += 1
                request_type = "INITIAL_RIGHT"

        self.previous_request = (
            request_action
        )

        self.total_communication_cost += (
            request_cost
        )

        return (
            request_cost,
            received,
            request_type,
        )

    # ========================================================
    # ADVANCE BELIEF AFTER REAL WAIT
    # ========================================================

    def _advance_belief_after_wait(
        self,
        belief_before_wait,
    ):

        (
            predicted_next_state,
            _,
            _,
        ) = self._predict_step(
            knowledge_state=belief_before_wait,
            action=WAIT,
        )

        if self.left_known:

            self.left_belief_x = float(
                predicted_next_state[4]
                * 100.0
            )

            self.left_belief_speed = float(
                predicted_next_state[5]
                * 15.0
            )

            self.left_age += 1

        if self.right_known:

            self.right_belief_x = float(
                predicted_next_state[7]
                * 100.0
            )

            self.right_belief_speed = float(
                predicted_next_state[8]
                * 15.0
            )

            self.right_age += 1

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

        # FULL OBSTRUCTION
        self.left_known = False
        self.right_known = False

        self.left_belief_x = 0.0
        self.left_belief_speed = 0.0

        self.right_belief_x = 0.0
        self.right_belief_speed = 0.0

        self.left_age = 0
        self.right_age = 0

        self.previous_request = (
            self.REQUEST_NONE
        )

        self.requests = 0
        self.initial_requests = 0
        self.refresh_requests = 0
        self.none_actions = 0

        self.waits = 0
        self.decisions = 0

        self.total_communication_cost = 0.0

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
        # 1. PPO REQUEST
        # ====================================================

        (
            request_cost,
            received,
            request_type,
        ) = self._apply_request(
            action
        )

        # ====================================================
        # 2. MPC DRIVING DECISION
        # ====================================================

        (
            drive_action,
            best_plan,
            candidates,
        ) = self._choose_drive_action()

        # PPO reward starts with communication cost.
        reward = -request_cost

        terminated = False
        truncated = False

        success = False
        collision = False

        # ====================================================
        # 3A. REAL WAIT
        # ====================================================

        if drive_action == "WAIT":

            self.waits += 1

            # Task-level waiting cost.
            reward += (
                WAIT_TIME_COST
            )

            belief_before_wait = (
                self._planner_state()
            )

            (
                _,
                _,
                terminated,
                truncated,
                _,
            ) = self.sim.step(
                self.driving_actions[
                    "SLOWER"
                ]
            )

            # Hidden traffic is NOT read here.
            # Belief evolves through the learned world model.
            self._advance_belief_after_wait(
                belief_before_wait
            )

            if (
                self.decisions
                >= self.max_decisions
            ):

                truncated = True

        # ====================================================
        # 3B. REAL TURN
        # ====================================================

        else:

            (
                success,
                collision,
                _,
            ) = execute_complete_turn(
                self.sim
            )

            terminated = True

        # ====================================================
        # 4. REAL OUTCOME REWARD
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
        ):

            reward -= (
                self.timeout_penalty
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

            "received_message":
                received,

            "drive_action":
                drive_action,

            "planner_best_waits":
                best_plan[
                    "waits"
                ],

            "planner_return":
                best_plan[
                    "return"
                ]
                * REWARD_SCALE,

            "planner_turn_reward":
                best_plan[
                    "turn_reward"
                ]
                * REWARD_SCALE,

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

            "waits":
                self.waits,

            "decisions":
                self.decisions,

            "communication_cost":
                self.total_communication_cost,

            "left_known":
                self.left_known,

            "right_known":
                self.right_known,

            "left_belief":
                (
                    (
                        self.left_belief_x,
                        self.left_belief_speed,
                    )
                    if self.left_known
                    else None
                ),

            "right_belief":
                (
                    (
                        self.right_belief_x,
                        self.right_belief_speed,
                    )
                    if self.right_known
                    else None
                ),

            "left_age":
                self.left_age,

            "right_age":
                self.right_age,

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

        gamma=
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
        "Actions:"
    )

    print(
        "  0 = NONE"
    )

    print(
        "  1 = REQUEST_LEFT"
    )

    print(
        "  2 = REQUEST_RIGHT"
    )

    print(
        "Communication cost:",
        args.communication_cost,
    )

    print(
        "Full obstruction: ENABLED"
    )

    print(
        "Driving policy: learned world model + MPC"
    )

    print(
        "PPO observation: belief + planner features"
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

        gamma=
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
    total_waits = 0
    total_decisions = 0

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

            observation, _ = env.reset(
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
                    f"\n--- Episode "
                    f"{episode + 1} ---"
                )

            while not (
                terminated
                or truncated
            ):

                action, _ = model.predict(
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
                        f"\nDecision "
                        f"{info['decisions'] - 1}"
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

                    if (
                        info[
                            "received_message"
                        ]
                        is not None
                    ):

                        (
                            position,
                            speed,
                        ) = info[
                            "received_message"
                        ]

                        print(
                            (
                                "    RECEIVED: "
                                f"x={position:.2f}, "
                                f"v={speed:.2f}"
                            )
                        )

                    if info[
                        "left_known"
                    ]:

                        (
                            left_x,
                            left_speed,
                        ) = info[
                            "left_belief"
                        ]

                        print(
                            (
                                "    LEFT BELIEF: "
                                f"x={left_x:.2f}, "
                                f"v={left_speed:.2f}, "
                                f"age="
                                f"{info['left_age']}"
                            )
                        )

                    else:

                        print(
                            "    LEFT BELIEF: UNKNOWN"
                        )

                    if info[
                        "right_known"
                    ]:

                        (
                            right_x,
                            right_speed,
                        ) = info[
                            "right_belief"
                        ]

                        print(
                            (
                                "    RIGHT BELIEF: "
                                f"x={right_x:.2f}, "
                                f"v={right_speed:.2f}, "
                                f"age="
                                f"{info['right_age']}"
                            )
                        )

                    else:

                        print(
                            "    RIGHT BELIEF: UNKNOWN"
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
                        "    waits=",
                        info[
                            "waits"
                        ],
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
                    "    Communication cost:",
                    round(
                        info[
                            "communication_cost"
                        ],
                        3,
                    ),
                )

    finally:

        env.close()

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
        (
            f"{successes / args.eval_episodes:.2%}"
        ),
    )

    print(
        "Collision rate:",
        (
            f"{collisions / args.eval_episodes:.2%}"
        ),
    )

    print(
        "Timeout rate:",
        (
            f"{timeouts / args.eval_episodes:.2%}"
        ),
    )

    print(
        "Average requests:",
        (
            f"{total_requests / args.eval_episodes:.2f}"
        ),
    )

    print(
        "Average initial requests:",
        (
            f"{total_initial_requests / args.eval_episodes:.2f}"
        ),
    )

    print(
        "Average refresh requests:",
        (
            f"{total_refresh_requests / args.eval_episodes:.2f}"
        ),
    )

    print(
        "Average NONE actions:",
        (
            f"{total_none_actions / args.eval_episodes:.2f}"
        ),
    )

    print(
        "Average waits:",
        (
            f"{total_waits / args.eval_episodes:.2f}"
        ),
    )

    print(
        "Average decisions:",
        (
            f"{total_decisions / args.eval_episodes:.2f}"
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
            "driving_world_model.pt"
        ),
    )

    parser.add_argument(
        "--output-model",
        default=(
            "models/"
            "request_policy_ppo_final"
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

        from stable_baselines3 import PPO

        from stable_baselines3.common.monitor import (
            Monitor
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