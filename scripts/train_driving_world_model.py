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

from train_world_model import (
    AcceleratingWorldModelEnv,
    execute_complete_turn,
)


# ============================================================
# CONSTANTS
# ============================================================

# Knowledge state:
#
# 0 ego speed
# 1 ego x
# 2 ego y
#
# 3 left known
# 4 left x
# 5 left speed
#
# 6 right known
# 7 right x
# 8 right speed

STATE_SIZE = 9

WAIT = 0
TURN = 1

ACTION_SIZE = 2

MODEL_INPUT_SIZE = (
    STATE_SIZE
    + ACTION_SIZE
)

# Real task reward scale.
REWARD_SCALE = 100.0

# Small task-level time cost.
#
# This does NOT tell the car when it is safe.
# It only says:
#
#     if two choices eventually succeed equally,
#     finishing sooner is better.
#
# -1 physical reward becomes -0.01 normalized reward.
WAIT_TIME_COST = -1.0


# ============================================================
# TRUE PHYSICAL STATE
# ============================================================

def get_true_state(env):
    """
    Full physical state.

    Used only for simulator data collection and labels.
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
# KNOWLEDGE STATE
# ============================================================

def make_knowledge_state(
    true_state,
    left_known,
    right_known,
):
    """
    Build what the ego actually knows.

    Unknown traffic is represented as:

        known = 0
        x = 0
        speed = 0

    Known traffic is represented using its communicated /
    observed state.
    """

    ego_speed = true_state[0]
    ego_x = true_state[1]
    ego_y = true_state[2]

    if left_known:

        left_x = true_state[3]
        left_speed = true_state[4]

    else:

        left_x = 0.0
        left_speed = 0.0

    if right_known:

        right_x = true_state[5]
        right_speed = true_state[6]

    else:

        right_x = 0.0
        right_speed = 0.0

    return np.asarray(
        [
            ego_speed,
            ego_x,
            ego_y,

            float(left_known),
            left_x,
            left_speed,

            float(right_known),
            right_x,
            right_speed,
        ],
        dtype=np.float32,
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
            knowledge_state,
            encode_action(action),
        ]
    ).astype(
        np.float32
    )


# ============================================================
# INFORMATION CASES
# ============================================================

INFORMATION_CASES = (
    (False, False),  # NONE
    (True, False),   # LEFT
    (False, True),   # RIGHT
    (True, True),    # BOTH
)


# ============================================================
# CONTINUOUS STATE INDICES
# ============================================================

# We do NOT learn deltas for:
#
# index 3 = left known
# index 6 = right known
#
# Those are information-mask variables controlled by sensing /
# communication, not physical dynamics.

CONTINUOUS_INDICES = np.asarray(
    [
        0,  # ego speed
        1,  # ego x
        2,  # ego y

        4,  # left x
        5,  # left speed

        7,  # right x
        8,  # right speed
    ],
    dtype=np.int64,
)

CONTINUOUS_SIZE = len(
    CONTINUOUS_INDICES
)


# ============================================================
# STATE DELTA
# ============================================================

def make_state_delta(
    current_knowledge,
    next_knowledge,
):
    """
    Predict physical CHANGE rather than absolute next state.

    This makes recursive world-model rollouts substantially
    more stable.

    Unknown sides receive zero delta because their hidden state
    is not part of the ego's belief.
    """

    current_continuous = (
        current_knowledge[
            CONTINUOUS_INDICES
        ]
    )

    next_continuous = (
        next_knowledge[
            CONTINUOUS_INDICES
        ]
    )

    return (
        next_continuous
        - current_continuous
    ).astype(
        np.float32
    )


# ============================================================
# APPLY PREDICTED DELTA
# ============================================================

def apply_state_delta(
    knowledge_state,
    predicted_delta,
):
    """
    Convert model-predicted delta into a new knowledge state.

    Known/unknown flags are carried forward exactly.

    Unknown sides remain zero.
    """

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

    left_known = bool(
        knowledge_state[3]
        >= 0.5
    )

    right_known = bool(
        knowledge_state[6]
        >= 0.5
    )

    # Preserve exact information flags.
    next_state[3] = float(
        left_known
    )

    next_state[6] = float(
        right_known
    )

    # Unknown information must stay unknown.
    if not left_known:

        next_state[4] = 0.0
        next_state[5] = 0.0

    if not right_known:

        next_state[7] = 0.0
        next_state[8] = 0.0

    return next_state


# ============================================================
# TERMINAL REWARD
# ============================================================

def get_terminal_reward(
    success,
    collision,
    returned_reward,
):
    """
    Use actual observed task outcome.

    We intentionally keep terminal reward inside [-100, 100].
    """

    if collision:

        return -100.0

    if success:

        return 100.0

    # If helper returned a sensible scalar reward, preserve it.
    if np.isscalar(
        returned_reward
    ):

        value = float(
            returned_reward
        )

        return float(
            np.clip(
                value,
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
    Collect real HighwayEnv experience.

    Model learns:

        knowledge state
        + driving action

            ->

        continuous state delta
        + normalized reward
        + terminal probability

    Full obstruction is still supported.

    NONE means neither traffic vehicle is known.
    LEFT / RIGHT / BOTH represent information obtained through
    communication.

    No TTC.
    No safe-gap rule.
    No hand-coded safe-turn rule.
    """

    env = AcceleratingWorldModelEnv()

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

    print(
        "\n========================================"
    )

    print(
        "COLLECTING DRIVING WORLD-MODEL DATA"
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
        # RANDOM EXPLORATION
        # ----------------------------------------------------
        #
        # This is for DATA COLLECTION only.
        #
        # It does not define the final driving strategy.
        #
        # Different random WAIT counts give us TURN outcomes
        # from many traffic configurations.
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

            current_true_state = (
                get_true_state(
                    env
                )
            )

            # =================================================
            # TURN EXPERIENCE
            # =================================================

            if (
                waits_completed
                >= turn_after_waits
            ):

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

                for (
                    left_known,
                    right_known,
                ) in INFORMATION_CASES:

                    knowledge_state = (
                        make_knowledge_state(
                            true_state=
                                current_true_state,

                            left_known=
                                left_known,

                            right_known=
                                right_known,
                        )
                    )

                    model_input = (
                        make_model_input(
                            knowledge_state=
                                knowledge_state,

                            action=
                                TURN,
                        )
                    )

                    # TURN is terminal, so dynamics output is
                    # ignored during training.
                    dummy_delta = np.zeros(
                        CONTINUOUS_SIZE,
                        dtype=np.float32,
                    )

                    inputs.append(
                        model_input
                    )

                    state_deltas.append(
                        dummy_delta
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

            # =================================================
            # WAIT EXPERIENCE
            # =================================================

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

            next_true_state = (
                get_true_state(
                    env
                )
            )

            terminal = float(
                terminated
                or truncated
            )

            # -------------------------------------------------
            # TIME COST
            # -------------------------------------------------
            #
            # This is a task objective, not a safety heuristic.
            #
            # The agent is rewarded for successful completion
            # and penalized for collision, but among equally
            # successful choices it should prefer less delay.
            # -------------------------------------------------

            wait_reward = (
                WAIT_TIME_COST
            )

            normalized_reward = (
                wait_reward
                / REWARD_SCALE
            )

            for (
                left_known,
                right_known,
            ) in INFORMATION_CASES:

                current_knowledge = (
                    make_knowledge_state(
                        true_state=
                            current_true_state,

                        left_known=
                            left_known,

                        right_known=
                            right_known,
                    )
                )

                next_knowledge = (
                    make_knowledge_state(
                        true_state=
                            next_true_state,

                        left_known=
                            left_known,

                        right_known=
                            right_known,
                    )
                )

                state_delta = (
                    make_state_delta(
                        current_knowledge=
                            current_knowledge,

                        next_knowledge=
                            next_knowledge,
                    )
                )

                model_input = (
                    make_model_input(
                        knowledge_state=
                            current_knowledge,

                        action=
                            WAIT,
                    )
                )

                inputs.append(
                    model_input
                )

                state_deltas.append(
                    state_delta
                )

                rewards.append(
                    normalized_reward
                )

                terminals.append(
                    terminal
                )

            physical_waits += 1

            waits_completed += 1

            if (
                terminated
                or truncated
            ):

                break

        if (
            (episode + 1)
            % 500
            == 0
        ):

            print(
                f"Episodes collected: "
                f"{episode + 1}/{episodes}"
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
        "WAIT task reward:",
        WAIT_TIME_COST,
    )

    print(
        "Total training examples:",
        len(inputs),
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
    Learned driving world model.

    Input:
        current knowledge state
        +
        driving action

    Outputs:
        physical state delta
        bounded normalized reward
        terminal logit

    Reward is explicitly bounded to [-1, 1] with tanh.

    Therefore after multiplying by REWARD_SCALE, the model can
    never invent rewards outside [-100, 100].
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

        # CRITICAL:
        # reward prediction cannot leave [-1, 1].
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
# DATA SPLIT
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
        len(inputs),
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
        "Training samples:",
        len(train_dataset),
    )

    print(
        "Validation samples:",
        len(validation_dataset),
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

            # ------------------------------------------------
            # DELTA LOSS
            # ------------------------------------------------
            #
            # Dynamics matter only for nonterminal transitions.
            # ------------------------------------------------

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

            # ------------------------------------------------
            # REWARD LOSS
            # ------------------------------------------------

            reward_loss = (
                reward_loss_function(
                    predicted_reward,
                    reward_batch,
                )
            )

            # ------------------------------------------------
            # TERMINAL LOSS
            # ------------------------------------------------

            terminal_loss = (
                terminal_loss_function(
                    predicted_terminal_logit,
                    terminal_batch,
                )
            )

            # ------------------------------------------------
            # TOTAL
            # ------------------------------------------------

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
                    terminal_batch[:, 0]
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

    # ========================================================
    # SAVE
    # ========================================================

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
        "LEFT ONLY",
        "RIGHT ONLY",
        "BOTH",
    )

    model.eval()

    print(
        "\n========================================"
    )

    print(
        "REWARD ERROR BY INFORMATION LEVEL"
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
                len(inputs),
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
                f"{name:<12} | "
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
        len(inputs),
    )

    indices = rng.choice(
        len(inputs),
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
                "Knowledge:"
            )

            if (
                knowledge_state[3]
                >= 0.5
            ):

                print(
                    (
                        "  LEFT:  "
                        f"x={knowledge_state[4] * 100:.2f}, "
                        f"v={knowledge_state[5] * 15:.2f}"
                    )
                )

            else:

                print(
                    "  LEFT:  UNKNOWN"
                )

            if (
                knowledge_state[6]
                >= 0.5
            ):

                print(
                    (
                        "  RIGHT: "
                        f"x={knowledge_state[7] * 100:.2f}, "
                        f"v={knowledge_state[8] * 15:.2f}"
                    )
                )

            else:

                print(
                    "  RIGHT: UNKNOWN"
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
                    knowledge_state[3]
                    >= 0.5
                ):

                    print(
                        (
                            "Actual next LEFT:  "
                            f"x={actual_next_state[4] * 100:.2f}, "
                            f"v={actual_next_state[5] * 15:.2f}"
                        )
                    )

                    print(
                        (
                            "Predicted next LEFT: "
                            f"x={predicted_next_state[4] * 100:.2f}, "
                            f"v={predicted_next_state[5] * 15:.2f}"
                        )
                    )

                else:

                    print(
                        "Next LEFT: UNKNOWN"
                    )

                if (
                    knowledge_state[6]
                    >= 0.5
                ):

                    print(
                        (
                            "Actual next RIGHT:  "
                            f"x={actual_next_state[7] * 100:.2f}, "
                            f"v={actual_next_state[8] * 15:.2f}"
                        )
                    )

                    print(
                        (
                            "Predicted next RIGHT: "
                            f"x={predicted_next_state[7] * 100:.2f}, "
                            f"v={predicted_next_state[8] * 15:.2f}"
                        )
                    )

                else:

                    print(
                        "Next RIGHT: UNKNOWN"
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
            "driving_world_model.pt"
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

    if len(inputs) == 0:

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