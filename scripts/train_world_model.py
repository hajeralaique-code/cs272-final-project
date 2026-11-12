import argparse
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1]),
)

from envs.intersection_env import OccludedIntersectionEnv
from highway_env.road.road import Road


# ============================================================
# FAST PHYSICAL ENVIRONMENT
# ============================================================

class AcceleratingWorldModelEnv(OccludedIntersectionEnv):
    """
    Fast environment for learning intersection dynamics.

    Traffic:
        - random starting distance
        - random starting speed
        - independently randomized acceleration
        - full visual obstruction

    IMPORTANT:
    Acceleration exists in the physical environment but is NOT
    supplied to the world model.

    The model must learn traffic behavior from experience.

    No TTC.
    No safe-gap formula.
    No hand-written prediction.
    """

    traffic_max_speed = 12.0

    min_initial_speed = 1.0
    max_initial_speed = 8.0

    min_start_distance = 10.0
    max_start_distance = 80.0

    # Independent acceleration range.
    min_acceleration = 0.0
    max_acceleration = 1.2

    @classmethod
    def default_config(cls):

        config = super().default_config()

        config.update(
            {
                "duration": 30,

                "simulation_frequency": 5,
                "policy_frequency": 1,

                "action": {
                    "type": "DiscreteMetaAction",
                    "longitudinal": True,
                    "lateral": False,

                    "target_speeds": [
                        0.0,
                        2.0,
                        4.0,
                        6.0,
                        8.0,
                    ],
                },
            }
        )

        return config

    def _make_road(self):

        super()._make_road()

        old_road = self.road

        # Keep fast non-regulated road for data collection.
        self.road = Road(
            network=old_road.network,
            np_random=self.np_random,
            record_history=False,
        )

    def _make_vehicles(
        self,
        vehicle_count=0,
    ):

        ego_lane = self.road.network.get_lane(
            ("o0", "ir0", 0)
        )

        ego = self.action_type.vehicle_class(
            self.road,

            ego_lane.position(
                60.0,
                0.0,
            ),

            speed=ego_lane.speed_limit,

            heading=ego_lane.heading_at(
                60.0
            ),
        )

        self.controlled_vehicles = [ego]

        self.road.vehicles.append(
            ego
        )

    def _reset(self):

        super()._reset()

        ego = self.controlled_vehicles[0]

        ego.speed_index = ego.speed_to_index(
            0.0
        )

        # ----------------------------------------------------
        # RANDOM LEFT TRAFFIC
        # ----------------------------------------------------

        left_distance = self.np_random.uniform(
            self.min_start_distance,
            self.max_start_distance,
        )

        left_speed = self.np_random.uniform(
            self.min_initial_speed,
            self.max_initial_speed,
        )

        self.left_acceleration = float(
            self.np_random.uniform(
                self.min_acceleration,
                self.max_acceleration,
            )
        )

        self.left_traffic.position[0] = (
            -left_distance
        )

        self.left_traffic.speed = (
            left_speed
        )

        # ----------------------------------------------------
        # RANDOM RIGHT TRAFFIC
        # ----------------------------------------------------

        right_distance = self.np_random.uniform(
            self.min_start_distance,
            self.max_start_distance,
        )

        right_speed = self.np_random.uniform(
            self.min_initial_speed,
            self.max_initial_speed,
        )

        self.right_acceleration = float(
            self.np_random.uniform(
                self.min_acceleration,
                self.max_acceleration,
            )
        )

        self.right_traffic.position[0] = (
            right_distance
        )

        self.right_traffic.speed = (
            right_speed
        )

    def is_traffic_visible(
        self,
        vehicle,
    ):

        # Full obstruction for current experiment.
        return False

    def step(
        self,
        action,
    ):

        # Acceleration is hidden environment physics.
        left_acceleration_step = (
            self.left_acceleration
            / self.config["policy_frequency"]
        )

        right_acceleration_step = (
            self.right_acceleration
            / self.config["policy_frequency"]
        )

        self.left_traffic.speed = min(
            self.left_traffic.speed
            + left_acceleration_step,

            self.traffic_max_speed,
        )

        self.right_traffic.speed = min(
            self.right_traffic.speed
            + right_acceleration_step,

            self.traffic_max_speed,
        )

        return super().step(
            action
        )


# ============================================================
# WORLD STATE
# ============================================================

def get_world_state(env):
    """
    Ground-truth training state.

    During data collection HighwayEnv is the teacher.

    The model receives:

        ego speed
        ego x
        ego y

        left x
        left speed

        right x
        right speed

    Notice:
        acceleration is intentionally NOT included.
    """

    ego = env.controlled_vehicles[0]

    return np.asarray(
        [
            ego.speed / 10.0,
            ego.position[0] / 100.0,
            ego.position[1] / 120.0,

            env.left_traffic.position[0] / 100.0,
            env.left_traffic.speed / 15.0,

            env.right_traffic.position[0] / 100.0,
            env.right_traffic.speed / 15.0,
        ],
        dtype=np.float32,
    )


# ============================================================
# COMPLETE TURN
# ============================================================

def execute_complete_turn(
    env,
    max_steps=30,
):
    """
    Commit ego to the turn.

    Once TURN is chosen, there are no more decisions.

    Returns:
        success
        collision
        final state
    """

    driving_actions = (
        env.action_type.actions_indexes
    )

    terminated = False
    truncated = False

    rollout_steps = 0

    while not (
        terminated
        or truncated
    ):

        (
            _,
            _,
            terminated,
            truncated,
            _,
        ) = env.step(
            driving_actions[
                "FASTER"
            ]
        )

        rollout_steps += 1

        if rollout_steps >= max_steps:
            truncated = True
            break

    ego = env.controlled_vehicles[0]

    collision = bool(
        ego.crashed
    )

    success = bool(
        terminated
        and not collision
    )

    final_state = get_world_state(
        env
    )

    return (
        success,
        collision,
        final_state,
    )


# ============================================================
# DATA COLLECTION
# ============================================================

def collect_dataset(
    episodes,
    seed,
):
    """
    Collect two types of samples.

    WAIT sample:
        state
        WAIT
        state one second later

    TURN sample:
        state
        TURN
        complete maneuver
        success/collision

    We deliberately attempt turns at many different moments.

    HighwayEnv determines whether each turn succeeds.

    There is NO manually defined safe/unsafe condition.
    """

    env = AcceleratingWorldModelEnv()

    driving_actions = (
        env.action_type.actions_indexes
    )

    rng = np.random.default_rng(
        seed
    )

    # --------------------------------------------------------
    # WAIT DYNAMICS DATA
    # --------------------------------------------------------

    wait_states = []
    wait_next_states = []

    # --------------------------------------------------------
    # TURN OUTCOME DATA
    # --------------------------------------------------------

    turn_states = []
    turn_successes = []
    turn_collisions = []

    print(
        "\n========================================"
    )

    print(
        "COLLECTING WORLD-MODEL DATA"
    )

    print(
        "========================================"
    )

    for episode in range(
        episodes
    ):

        env.reset(
            seed=seed + episode
        )

        terminated = False
        truncated = False

        # ----------------------------------------------------
        # CHOOSE RANDOM TURN ATTEMPT TIME
        # ----------------------------------------------------
        #
        # This is DATA COLLECTION ONLY.
        #
        # It ensures the dataset contains turns attempted:
        #   immediately
        #   after a short wait
        #   after a longer wait
        #
        # It is NOT telling the model which time is safe.
        # ----------------------------------------------------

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

            state = get_world_state(
                env
            )

            # ------------------------------------------------
            # TURN NOW
            # ------------------------------------------------

            if (
                waits_completed
                >= turn_after_waits
            ):

                (
                    success,
                    collision,
                    final_state,
                ) = execute_complete_turn(
                    env
                )

                turn_states.append(
                    state
                )

                turn_successes.append(
                    float(success)
                )

                turn_collisions.append(
                    float(collision)
                )

                break

            # ------------------------------------------------
            # WAIT ONE DECISION WINDOW
            # ------------------------------------------------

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

            next_state = get_world_state(
                env
            )

            wait_states.append(
                state
            )

            wait_next_states.append(
                next_state
            )

            waits_completed += 1

            # If something ended unexpectedly while waiting,
            # simply end this episode.
            if (
                terminated
                or truncated
            ):
                break

        if (
            (episode + 1) % 500
            == 0
        ):

            print(
                f"Episodes collected: "
                f"{episode + 1}/{episodes}"
            )

    env.close()

    wait_states = np.asarray(
        wait_states,
        dtype=np.float32,
    )

    wait_next_states = np.asarray(
        wait_next_states,
        dtype=np.float32,
    )

    turn_states = np.asarray(
        turn_states,
        dtype=np.float32,
    )

    turn_successes = np.asarray(
        turn_successes,
        dtype=np.float32,
    )

    turn_collisions = np.asarray(
        turn_collisions,
        dtype=np.float32,
    )

    print(
        "\nDataset complete."
    )

    print(
        "WAIT transitions:",
        len(wait_states),
    )

    print(
        "TURN attempts:",
        len(turn_states),
    )

    if len(turn_states) > 0:

        print(
            "Successful turns:",
            int(
                turn_successes.sum()
            ),
        )

        print(
            "Collisions:",
            int(
                turn_collisions.sum()
            ),
        )

        print(
            "Turn success rate:",
            (
                f"{100.0 * turn_successes.mean():.2f}%"
            ),
        )

        print(
            "Turn collision rate:",
            (
                f"{100.0 * turn_collisions.mean():.2f}%"
            ),
        )

    return (
        wait_states,
        wait_next_states,
        turn_states,
        turn_successes,
        turn_collisions,
    )


# ============================================================
# WAIT DYNAMICS MODEL
# ============================================================

class WaitDynamicsModel(nn.Module):
    """
    Predicts traffic state after WAITING one decision window.
    """

    def __init__(
        self,
        state_size=7,
    ):

        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(
                state_size,
                128,
            ),

            nn.ReLU(),

            nn.Linear(
                128,
                128,
            ),

            nn.ReLU(),

            nn.Linear(
                128,
                64,
            ),

            nn.ReLU(),

            nn.Linear(
                64,
                state_size,
            ),
        )

    def forward(
        self,
        state,
    ):

        return self.network(
            state
        )


# ============================================================
# TURN OUTCOME MODEL
# ============================================================

class TurnOutcomeModel(nn.Module):
    """
    Predicts the outcome of committing to TURN now.

    Input:
        current state

    Outputs:
        success probability
        collision probability

    No hand-written safety rule is used.
    """

    def __init__(
        self,
        state_size=7,
    ):

        super().__init__()

        self.backbone = nn.Sequential(
            nn.Linear(
                state_size,
                128,
            ),

            nn.ReLU(),

            nn.Linear(
                128,
                128,
            ),

            nn.ReLU(),

            nn.Linear(
                128,
                64,
            ),

            nn.ReLU(),
        )

        self.success_head = nn.Linear(
            64,
            1,
        )

        self.collision_head = nn.Linear(
            64,
            1,
        )

    def forward(
        self,
        state,
    ):

        hidden = self.backbone(
            state
        )

        success_logit = (
            self.success_head(
                hidden
            ).squeeze(1)
        )

        collision_logit = (
            self.collision_head(
                hidden
            ).squeeze(1)
        )

        return (
            success_logit,
            collision_logit,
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
# TRAIN WAIT MODEL
# ============================================================

def train_wait_model(
    states,
    next_states,
    epochs,
    batch_size,
    model_path,
    seed,
):

    torch.manual_seed(
        seed
    )

    train_indices, validation_indices = (
        split_indices(
            len(states),
            seed,
        )
    )

    train_dataset = TensorDataset(
        torch.from_numpy(
            states[
                train_indices
            ]
        ),

        torch.from_numpy(
            next_states[
                train_indices
            ]
        ),
    )

    validation_dataset = TensorDataset(
        torch.from_numpy(
            states[
                validation_indices
            ]
        ),

        torch.from_numpy(
            next_states[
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

    model = WaitDynamicsModel()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=1e-3,
    )

    loss_function = (
        nn.MSELoss()
    )

    print(
        "\n========================================"
    )

    print(
        "TRAINING WAIT DYNAMICS MODEL"
    )

    print(
        "========================================"
    )

    for epoch in range(
        epochs
    ):

        model.train()

        total_loss = 0.0

        for (
            state_batch,
            next_state_batch,
        ) in train_loader:

            optimizer.zero_grad()

            prediction = model(
                state_batch
            )

            loss = loss_function(
                prediction,
                next_state_batch,
            )

            loss.backward()

            optimizer.step()

            total_loss += (
                loss.item()
                * len(state_batch)
            )

        total_loss /= len(
            train_dataset
        )

        model.eval()

        validation_loss = 0.0
        validation_count = 0

        with torch.no_grad():

            for (
                state_batch,
                next_state_batch,
            ) in validation_loader:

                prediction = model(
                    state_batch
                )

                loss = loss_function(
                    prediction,
                    next_state_batch,
                )

                validation_loss += (
                    loss.item()
                    * len(state_batch)
                )

                validation_count += len(
                    state_batch
                )

        validation_loss /= (
            validation_count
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
                f"train_mse="
                f"{total_loss:.6f} | "
                f"val_mse="
                f"{validation_loss:.6f}"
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
        "\nSaved WAIT model:",
        model_path,
    )

    return model


# ============================================================
# TRAIN TURN MODEL
# ============================================================

def train_turn_model(
    states,
    successes,
    collisions,
    epochs,
    batch_size,
    model_path,
    seed,
):

    torch.manual_seed(
        seed
    )

    train_indices, validation_indices = (
        split_indices(
            len(states),
            seed,
        )
    )

    train_dataset = TensorDataset(
        torch.from_numpy(
            states[
                train_indices
            ]
        ),

        torch.from_numpy(
            successes[
                train_indices
            ]
        ),

        torch.from_numpy(
            collisions[
                train_indices
            ]
        ),
    )

    validation_dataset = TensorDataset(
        torch.from_numpy(
            states[
                validation_indices
            ]
        ),

        torch.from_numpy(
            successes[
                validation_indices
            ]
        ),

        torch.from_numpy(
            collisions[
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

    model = TurnOutcomeModel()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=1e-3,
    )

    # Balance success examples.
    train_successes = (
        successes[
            train_indices
        ]
    )

    success_positive = max(
        float(
            train_successes.sum()
        ),
        1.0,
    )

    success_negative = max(
        float(
            len(train_successes)
            - train_successes.sum()
        ),
        1.0,
    )

    success_weight = (
        success_negative
        / success_positive
    )

    # Balance collision examples.
    train_collisions = (
        collisions[
            train_indices
        ]
    )

    collision_positive = max(
        float(
            train_collisions.sum()
        ),
        1.0,
    )

    collision_negative = max(
        float(
            len(train_collisions)
            - train_collisions.sum()
        ),
        1.0,
    )

    collision_weight = (
        collision_negative
        / collision_positive
    )

    success_loss_function = (
        nn.BCEWithLogitsLoss(
            pos_weight=torch.tensor(
                success_weight,
                dtype=torch.float32,
            )
        )
    )

    collision_loss_function = (
        nn.BCEWithLogitsLoss(
            pos_weight=torch.tensor(
                collision_weight,
                dtype=torch.float32,
            )
        )
    )

    print(
        "\n========================================"
    )

    print(
        "TRAINING TURN OUTCOME MODEL"
    )

    print(
        "========================================"
    )

    print(
        "Success weight:",
        round(
            success_weight,
            2,
        ),
    )

    print(
        "Collision weight:",
        round(
            collision_weight,
            2,
        ),
    )

    for epoch in range(
        epochs
    ):

        model.train()

        total_loss = 0.0

        for (
            state_batch,
            success_batch,
            collision_batch,
        ) in train_loader:

            optimizer.zero_grad()

            (
                success_logit,
                collision_logit,
            ) = model(
                state_batch
            )

            success_loss = (
                success_loss_function(
                    success_logit,
                    success_batch,
                )
            )

            collision_loss = (
                collision_loss_function(
                    collision_logit,
                    collision_batch,
                )
            )

            loss = (
                success_loss
                + collision_loss
            )

            loss.backward()

            optimizer.step()

            total_loss += (
                loss.item()
                * len(state_batch)
            )

        total_loss /= len(
            train_dataset
        )

        # ----------------------------------------------------
        # VALIDATION
        # ----------------------------------------------------

        model.eval()

        success_correct = 0
        collision_correct = 0
        validation_count = 0

        with torch.no_grad():

            for (
                state_batch,
                success_batch,
                collision_batch,
            ) in validation_loader:

                (
                    success_logit,
                    collision_logit,
                ) = model(
                    state_batch
                )

                success_prediction = (
                    torch.sigmoid(
                        success_logit
                    )
                    >= 0.5
                ).float()

                collision_prediction = (
                    torch.sigmoid(
                        collision_logit
                    )
                    >= 0.5
                ).float()

                success_correct += (
                    success_prediction
                    == success_batch
                ).sum().item()

                collision_correct += (
                    collision_prediction
                    == collision_batch
                ).sum().item()

                validation_count += len(
                    state_batch
                )

        success_accuracy = (
            success_correct
            / validation_count
        )

        collision_accuracy = (
            collision_correct
            / validation_count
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
                f"train_loss="
                f"{total_loss:.5f} | "
                f"success_acc="
                f"{success_accuracy:.2%} | "
                f"collision_acc="
                f"{collision_accuracy:.2%}"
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
        "\nSaved TURN model:",
        model_path,
    )

    return model


# ============================================================
# TEST MODELS
# ============================================================

def test_models(
    wait_model,
    turn_model,
    wait_states,
    wait_next_states,
    turn_states,
    turn_successes,
    turn_collisions,
    examples,
):

    wait_model.eval()
    turn_model.eval()

    rng = np.random.default_rng(
        12345
    )

    print(
        "\n========================================"
    )

    print(
        "WAIT MODEL EXAMPLES"
    )

    print(
        "========================================"
    )

    wait_count = min(
        examples,
        len(wait_states),
    )

    if wait_count > 0:

        indices = rng.choice(
            len(wait_states),
            size=wait_count,
            replace=False,
        )

        with torch.no_grad():

            for number, index in enumerate(
                indices,
                start=1,
            ):

                state = torch.from_numpy(
                    wait_states[
                        index:index + 1
                    ]
                )

                prediction = (
                    wait_model(
                        state
                    )[0].numpy()
                )

                print(
                    f"\nWAIT Example {number}"
                )

                print(
                    (
                        "Current LEFT:  "
                        f"x="
                        f"{wait_states[index][3] * 100:.2f}, "
                        f"v="
                        f"{wait_states[index][4] * 15:.2f}"
                    )
                )

                print(
                    (
                        "Actual LEFT:   "
                        f"x="
                        f"{wait_next_states[index][3] * 100:.2f}, "
                        f"v="
                        f"{wait_next_states[index][4] * 15:.2f}"
                    )
                )

                print(
                    (
                        "Predicted LEFT:"
                        f" x="
                        f"{prediction[3] * 100:.2f}, "
                        f"v="
                        f"{prediction[4] * 15:.2f}"
                    )
                )

                print(
                    (
                        "Current RIGHT: "
                        f"x="
                        f"{wait_states[index][5] * 100:.2f}, "
                        f"v="
                        f"{wait_states[index][6] * 15:.2f}"
                    )
                )

                print(
                    (
                        "Actual RIGHT:  "
                        f"x="
                        f"{wait_next_states[index][5] * 100:.2f}, "
                        f"v="
                        f"{wait_next_states[index][6] * 15:.2f}"
                    )
                )

                print(
                    (
                        "Predicted RIGHT:"
                        f" x="
                        f"{prediction[5] * 100:.2f}, "
                        f"v="
                        f"{prediction[6] * 15:.2f}"
                    )
                )

    print(
        "\n========================================"
    )

    print(
        "TURN MODEL EXAMPLES"
    )

    print(
        "========================================"
    )

    turn_count = min(
        examples,
        len(turn_states),
    )

    if turn_count > 0:

        indices = rng.choice(
            len(turn_states),
            size=turn_count,
            replace=False,
        )

        with torch.no_grad():

            for number, index in enumerate(
                indices,
                start=1,
            ):

                state = torch.from_numpy(
                    turn_states[
                        index:index + 1
                    ]
                )

                (
                    success_logit,
                    collision_logit,
                ) = turn_model(
                    state
                )

                success_probability = float(
                    torch.sigmoid(
                        success_logit[0]
                    ).item()
                )

                collision_probability = float(
                    torch.sigmoid(
                        collision_logit[0]
                    ).item()
                )

                print(
                    f"\nTURN Example {number}"
                )

                print(
                    (
                        "LEFT:  "
                        f"x="
                        f"{turn_states[index][3] * 100:.2f}, "
                        f"v="
                        f"{turn_states[index][4] * 15:.2f}"
                    )
                )

                print(
                    (
                        "RIGHT: "
                        f"x="
                        f"{turn_states[index][5] * 100:.2f}, "
                        f"v="
                        f"{turn_states[index][6] * 15:.2f}"
                    )
                )

                print(
                    "Actual success:",
                    bool(
                        turn_successes[index]
                    ),
                )

                print(
                    "Actual collision:",
                    bool(
                        turn_collisions[index]
                    ),
                )

                print(
                    (
                        "Predicted success probability: "
                        f"{success_probability:.3f}"
                    )
                )

                print(
                    (
                        "Predicted collision probability: "
                        f"{collision_probability:.3f}"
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
        default=5000,
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=30,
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
        "--wait-model",
        default=(
            "models/"
            "wait_world_model.pt"
        ),
    )

    parser.add_argument(
        "--turn-model",
        default=(
            "models/"
            "turn_world_model.pt"
        ),
    )

    parser.add_argument(
        "--examples",
        type=int,
        default=10,
    )

    args = parser.parse_args()

    (
        wait_states,
        wait_next_states,
        turn_states,
        turn_successes,
        turn_collisions,
    ) = collect_dataset(
        episodes=args.episodes,
        seed=args.seed,
    )

    if len(wait_states) == 0:

        raise RuntimeError(
            "No WAIT transitions were collected."
        )

    if len(turn_states) == 0:

        raise RuntimeError(
            "No TURN attempts were collected."
        )

    wait_model = train_wait_model(
        states=wait_states,

        next_states=wait_next_states,

        epochs=args.epochs,

        batch_size=args.batch_size,

        model_path=(
            args.wait_model
        ),

        seed=args.seed,
    )

    turn_model = train_turn_model(
        states=turn_states,

        successes=turn_successes,

        collisions=turn_collisions,

        epochs=args.epochs,

        batch_size=args.batch_size,

        model_path=(
            args.turn_model
        ),

        seed=(
            args.seed + 1
        ),
    )

    test_models(
        wait_model=wait_model,

        turn_model=turn_model,

        wait_states=wait_states,

        wait_next_states=wait_next_states,

        turn_states=turn_states,

        turn_successes=turn_successes,

        turn_collisions=turn_collisions,

        examples=args.examples,
    )


if __name__ == "__main__":
    main()