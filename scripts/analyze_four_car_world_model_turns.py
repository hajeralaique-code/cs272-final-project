import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch


# PROJECT PATHS
# Adds the project and scripts folders so this diagnostic
# can reuse the exact four-car environment and world-model code

PROJECT_ROOT = Path(
    __file__
).resolve().parents[1]

sys.path.insert(
    0,
    str(
        PROJECT_ROOT
    ),
)

sys.path.insert(
    0,
    str(
        PROJECT_ROOT
        / "scripts"
    ),
)


from envs.intersection_env_four_car import (
    OccludedIntersectionEnv,
)

from train_driving_world_model_four_car import (
    DrivingWorldModel,

    TURN,

    REWARD_SCALE,

    VEHICLES,

    empty_information_case,
    make_information_case,
    make_knowledge_state,
    refresh_from_real_world,
    propagate_belief_target,

    make_model_input,

    execute_complete_turn,
)


# MODEL AND RESULT PATHS
# Loads the corrected four-car world model and saves
# detailed predictions plus aggregate diagnostic results

WORLD_MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "driving_world_model_four_car_extended_age.pt"
)

RESULTS_DIR = (
    PROJECT_ROOT
    / "results"
)

DETAIL_CSV = (
    RESULTS_DIR
    / "four_car_world_model_turn_analysis.csv"
)

SUMMARY_CSV = (
    RESULTS_DIR
    / "four_car_world_model_turn_summary.csv"
)

WAIT_SUMMARY_CSV = (
    RESULTS_DIR
    / "four_car_world_model_turn_wait_summary.csv"
)


# INFORMATION CONDITIONS
# Tests local sensing, individual state messages, broad
# behavior/state knowledge, and full oracle information

INFORMATION_CONDITIONS = {
    "LOCAL_ONLY":
        empty_information_case(),

    "LEFT_FRONT_STATE":
        make_information_case(
            left_front="state"
        ),

    "LEFT_REAR_STATE":
        make_information_case(
            left_rear="state"
        ),

    "RIGHT_FRONT_STATE":
        make_information_case(
            right_front="state"
        ),

    "RIGHT_REAR_STATE":
        make_information_case(
            right_rear="state"
        ),

    "ALL_BEHAVIOR":
        make_information_case(
            left_front="behavior",
            left_rear="behavior",
            right_front="behavior",
            right_rear="behavior",
        ),

    "ALL_STATE":
        make_information_case(
            left_front="state",
            left_rear="state",
            right_front="state",
            right_rear="state",
        ),

    "ALL_STATE_AND_BEHAVIOR":
        make_information_case(
            left_front="both",
            left_rear="both",
            right_front="both",
            right_rear="both",
        ),
}


# WAIT TIMES
# Includes the original training range from 0 through 8
# plus longer waits that the learned MPC uses during evaluation

WAIT_COUNTS = (
    0,
    2,
    4,
    6,
    8,
    10,
    12,
    15,
)


def wait_bucket(
    waits,
):

    # WAIT BUCKET
    # Groups turn timing into training-range and
    # out-of-distribution timing regions

    if waits <= 2:

        return "0-2"

    if waits <= 5:

        return "3-5"

    if waits <= 8:

        return "6-8"

    if waits <= 12:

        return "9-12"

    return "13+"


def load_world_model():

    # WORLD MODEL
    # Loads the frozen four-car model without modifying
    # any of its learned parameters

    if not WORLD_MODEL_PATH.exists():

        raise FileNotFoundError(
            (
                "Missing world model: "
                f"{WORLD_MODEL_PATH}"
            )
        )

    model = DrivingWorldModel()

    state_dict = torch.load(
        WORLD_MODEL_PATH,
        map_location="cpu",
    )

    model.load_state_dict(
        state_dict
    )

    model.eval()

    for parameter in (
        model.parameters()
    ):

        parameter.requires_grad = False

    return model


def predict_turn(
    model,
    belief,
):

    # TURN PREDICTION
    # Queries the frozen model for its predicted reward
    # and terminal probability if ego turns now

    model_input = make_model_input(
        knowledge_state=
            belief,

        action=
            TURN,
    )

    tensor = torch.tensor(
        model_input,
        dtype=torch.float32,
    ).unsqueeze(
        0
    )

    with torch.no_grad():

        (
            _,
            predicted_reward,
            predicted_terminal_logit,
        ) = model(
            tensor
        )

    predicted_reward = float(
        predicted_reward[
            0,
            0
        ].item()
        * REWARD_SCALE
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
        predicted_reward,
        terminal_probability,
    )


def build_initial_beliefs(
    env,
):

    # INITIAL BELIEFS
    # Creates one belief for every information condition
    # from the exact same physical scenario

    return {
        name:
            make_knowledge_state(
                env,
                information_case,
            )

        for name, information_case
        in INFORMATION_CONDITIONS.items()
    }


def advance_beliefs_after_wait(
    env,
    beliefs,
):

    # BELIEF PROPAGATION
    # Advances remembered information one decision step
    # and refreshes only legitimate local sensing

    next_beliefs = {}

    for name, belief in (
        beliefs.items()
    ):

        propagated = (
            propagate_belief_target(
                belief
            )
        )

        next_beliefs[
            name
        ] = refresh_from_real_world(
            env,
            belief=propagated,
            information_case=None,
            apply_communication=False,
        )

    return next_beliefs


def get_true_snapshot(
    env,
):

    # TRUE STATE
    # Records simulator truth only for offline analysis
    # and never provides it to the world model

    snapshot = {}

    for target in VEHICLES:

        state = (
            env.get_true_traffic_state(
                target
            )
        )

        snapshot[
            f"{target}_true_x"
        ] = float(
            state[
                "position"
            ]
        )

        snapshot[
            f"{target}_true_speed"
        ] = float(
            state[
                "speed"
            ]
        )

        snapshot[
            f"{target}_true_behavior"
        ] = state[
            "behavior"
        ]

        snapshot[
            f"{target}_true_visible"
        ] = int(
            bool(
                state[
                    "visible"
                ]
            )
        )

    return snapshot


def collect_turn_analysis(
    model,
    episodes,
    seed,
):

    # TURN DATA COLLECTION
    # Replays each physical scenario separately for every
    # requested wait count so all conditions share one real outcome

    rows = []

    driving_env = (
        OccludedIntersectionEnv(
            render_mode=None
        )
    )

    driving_actions = (
        driving_env.action_type.actions_indexes
    )

    try:

        for episode in range(
            episodes
        ):

            scenario_seed = (
                seed
                + episode
            )

            for waits_before_turn in (
                WAIT_COUNTS
            ):

                driving_env.reset(
                    seed=scenario_seed
                )

                beliefs = (
                    build_initial_beliefs(
                        driving_env
                    )
                )

                terminated = False
                truncated = False
                waits_completed = 0

                # REAL WAIT HISTORY
                # Executes the same SLOWER action used by
                # the world-model dataset and request-policy planner

                while (
                    waits_completed
                    < waits_before_turn
                    and not terminated
                    and not truncated
                ):

                    (
                        _,
                        _,
                        terminated,
                        truncated,
                        _,
                    ) = driving_env.step(
                        driving_actions[
                            "SLOWER"
                        ]
                    )

                    waits_completed += 1

                    beliefs = (
                        advance_beliefs_after_wait(
                            driving_env,
                            beliefs,
                        )
                    )

                # SKIP PREMATURE TERMINATION
                # A TURN prediction is meaningful only if the
                # scenario is still active after the wait history

                if (
                    terminated
                    or truncated
                ):

                    continue

                true_snapshot = (
                    get_true_snapshot(
                        driving_env
                    )
                )

                predictions = {}

                for (
                    information_name,
                    belief,
                ) in beliefs.items():

                    (
                        predicted_reward,
                        terminal_probability,
                    ) = predict_turn(
                        model,
                        belief,
                    )

                    predictions[
                        information_name
                    ] = {
                        "predicted_reward":
                            predicted_reward,

                        "terminal_probability":
                            terminal_probability,
                    }

                # REAL TURN OUTCOME
                # Executes one physical turn after all model
                # predictions have been recorded

                (
                    success,
                    collision,
                    returned_reward,
                ) = execute_complete_turn(
                    driving_env
                )

                if collision:

                    actual_reward = -100.0
                    outcome = "COLLISION"

                elif success:

                    actual_reward = 100.0
                    outcome = "SUCCESS"

                else:

                    actual_reward = float(
                        np.clip(
                            returned_reward,
                            -REWARD_SCALE,
                            REWARD_SCALE,
                        )
                    )

                    outcome = "OTHER"

                # ONE ROW PER INFORMATION CONDITION
                # Every row shares the same physical TURN outcome

                for (
                    information_name,
                    prediction,
                ) in predictions.items():

                    row = {
                        "episode":
                            int(
                                episode
                            ),

                        "scenario_seed":
                            int(
                                scenario_seed
                            ),

                        "waits":
                            int(
                                waits_completed
                            ),

                        "wait_bucket":
                            wait_bucket(
                                waits_completed
                            ),

                        "information_condition":
                            information_name,

                        "actual_outcome":
                            outcome,

                        "actual_reward":
                            float(
                                actual_reward
                            ),

                        "predicted_turn_reward":
                            float(
                                prediction[
                                    "predicted_reward"
                                ]
                            ),

                        "predicted_terminal_probability":
                            float(
                                prediction[
                                    "terminal_probability"
                                ]
                            ),

                        **true_snapshot,
                    }

                    rows.append(
                        row
                    )

            if (
                episode
                + 1
            ) % 25 == 0:

                print(
                    (
                        "Episodes analyzed: "
                        f"{episode + 1}/{episodes}"
                    ),
                    flush=True,
                )

    finally:

        driving_env.close()

    return rows


def save_rows(
    rows,
):

    # DETAILED CSV
    # Saves every world-model prediction alongside
    # its actual physical TURN outcome

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    if not rows:

        raise RuntimeError(
            "No TURN analysis rows were collected"
        )

    with open(
        DETAIL_CSV,
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(
                rows[
                    0
                ].keys()
            ),
        )

        writer.writeheader()

        writer.writerows(
            rows
        )


def summarize_group(
    rows,
    information_condition,
):

    # INFORMATION SUMMARY
    # Separates actual successful and colliding turns
    # and measures false confidence on real collisions

    condition_rows = [
        row
        for row in rows
        if row[
            "information_condition"
        ]
        == information_condition
    ]

    success_rows = [
        row
        for row in condition_rows
        if row[
            "actual_outcome"
        ]
        == "SUCCESS"
    ]

    collision_rows = [
        row
        for row in condition_rows
        if row[
            "actual_outcome"
        ]
        == "COLLISION"
    ]

    success_predictions = np.asarray(
        [
            row[
                "predicted_turn_reward"
            ]
            for row in success_rows
        ],
        dtype=np.float64,
    )

    collision_predictions = np.asarray(
        [
            row[
                "predicted_turn_reward"
            ]
            for row in collision_rows
        ],
        dtype=np.float64,
    )

    success_terminal = np.asarray(
        [
            row[
                "predicted_terminal_probability"
            ]
            for row in success_rows
        ],
        dtype=np.float64,
    )

    collision_terminal = np.asarray(
        [
            row[
                "predicted_terminal_probability"
            ]
            for row in collision_rows
        ],
        dtype=np.float64,
    )

    row = {
        "information_condition":
            information_condition,

        "successes":
            len(
                success_rows
            ),

        "collisions":
            len(
                collision_rows
            ),
    }

    if len(
        success_predictions
    ) > 0:

        row.update(
            {
                "success_predicted_reward_mean":
                    float(
                        np.mean(
                            success_predictions
                        )
                    ),

                "success_predicted_reward_std":
                    float(
                        np.std(
                            success_predictions,
                            ddof=1,
                        )
                    )
                    if len(
                        success_predictions
                    ) > 1
                    else 0.0,

                "success_predicted_positive_rate":
                    float(
                        np.mean(
                            success_predictions
                            > 0.0
                        )
                    ),

                "success_predicted_ge80_rate":
                    float(
                        np.mean(
                            success_predictions
                            >= 80.0
                        )
                    ),

                "success_predicted_ge95_rate":
                    float(
                        np.mean(
                            success_predictions
                            >= 95.0
                        )
                    ),

                "success_terminal_probability_mean":
                    float(
                        np.mean(
                            success_terminal
                        )
                    ),
            }
        )

    else:

        row.update(
            {
                "success_predicted_reward_mean":
                    np.nan,

                "success_predicted_reward_std":
                    np.nan,

                "success_predicted_positive_rate":
                    np.nan,

                "success_predicted_ge80_rate":
                    np.nan,

                "success_predicted_ge95_rate":
                    np.nan,

                "success_terminal_probability_mean":
                    np.nan,
            }
        )

    if len(
        collision_predictions
    ) > 0:

        row.update(
            {
                "collision_predicted_reward_mean":
                    float(
                        np.mean(
                            collision_predictions
                        )
                    ),

                "collision_predicted_reward_std":
                    float(
                        np.std(
                            collision_predictions,
                            ddof=1,
                        )
                    )
                    if len(
                        collision_predictions
                    ) > 1
                    else 0.0,

                "collision_false_positive_rate":
                    float(
                        np.mean(
                            collision_predictions
                            > 0.0
                        )
                    ),

                "collision_false_ge80_rate":
                    float(
                        np.mean(
                            collision_predictions
                            >= 80.0
                        )
                    ),

                "collision_false_ge95_rate":
                    float(
                        np.mean(
                            collision_predictions
                            >= 95.0
                        )
                    ),

                "collision_terminal_probability_mean":
                    float(
                        np.mean(
                            collision_terminal
                        )
                    ),
            }
        )

    else:

        row.update(
            {
                "collision_predicted_reward_mean":
                    np.nan,

                "collision_predicted_reward_std":
                    np.nan,

                "collision_false_positive_rate":
                    np.nan,

                "collision_false_ge80_rate":
                    np.nan,

                "collision_false_ge95_rate":
                    np.nan,

                "collision_terminal_probability_mean":
                    np.nan,
            }
        )

    return row


def build_information_summary(
    rows,
):

    # INFORMATION CONDITION SUMMARY
    # Compares model calibration under local, partial,
    # state-rich, and full oracle information

    return [
        summarize_group(
            rows,
            information_condition,
        )

        for information_condition
        in INFORMATION_CONDITIONS
    ]


def save_summary(
    summary_rows,
):

    # INFORMATION SUMMARY CSV
    # Saves aggregate success/collision predictions
    # for each information condition

    with open(
        SUMMARY_CSV,
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(
                summary_rows[
                    0
                ].keys()
            ),
        )

        writer.writeheader()

        writer.writerows(
            summary_rows
        )


def build_wait_summary(
    rows,
):

    # WAIT-TIMING SUMMARY
    # Tests whether TURN prediction quality degrades after
    # the 0 through 8 wait range used during training

    summary_rows = []

    buckets = (
        "0-2",
        "3-5",
        "6-8",
        "9-12",
        "13+",
    )

    for information_condition in (
        INFORMATION_CONDITIONS
    ):

        for bucket in buckets:

            bucket_rows = [
                row
                for row in rows
                if (
                    row[
                        "information_condition"
                    ]
                    == information_condition
                    and row[
                        "wait_bucket"
                    ]
                    == bucket
                )
            ]

            collisions = [
                row
                for row in bucket_rows
                if row[
                    "actual_outcome"
                ]
                == "COLLISION"
            ]

            successes = [
                row
                for row in bucket_rows
                if row[
                    "actual_outcome"
                ]
                == "SUCCESS"
            ]

            collision_predictions = (
                np.asarray(
                    [
                        row[
                            "predicted_turn_reward"
                        ]
                        for row in collisions
                    ],
                    dtype=np.float64,
                )
            )

            success_predictions = (
                np.asarray(
                    [
                        row[
                            "predicted_turn_reward"
                        ]
                        for row in successes
                    ],
                    dtype=np.float64,
                )
            )

            summary_rows.append(
                {
                    "information_condition":
                        information_condition,

                    "wait_bucket":
                        bucket,

                    "successes":
                        len(
                            successes
                        ),

                    "collisions":
                        len(
                            collisions
                        ),

                    "success_reward_mean":
                        float(
                            np.mean(
                                success_predictions
                            )
                        )
                        if len(
                            success_predictions
                        ) > 0
                        else np.nan,

                    "collision_reward_mean":
                        float(
                            np.mean(
                                collision_predictions
                            )
                        )
                        if len(
                            collision_predictions
                        ) > 0
                        else np.nan,

                    "collision_false_positive_rate":
                        float(
                            np.mean(
                                collision_predictions
                                > 0.0
                            )
                        )
                        if len(
                            collision_predictions
                        ) > 0
                        else np.nan,

                    "collision_false_ge80_rate":
                        float(
                            np.mean(
                                collision_predictions
                                >= 80.0
                            )
                        )
                        if len(
                            collision_predictions
                        ) > 0
                        else np.nan,

                    "collision_false_ge95_rate":
                        float(
                            np.mean(
                                collision_predictions
                                >= 95.0
                            )
                        )
                        if len(
                            collision_predictions
                        ) > 0
                        else np.nan,
                }
            )

    return summary_rows


def save_wait_summary(
    summary_rows,
):

    # WAIT SUMMARY CSV
    # Saves model calibration as a function of
    # how long ego waited before turning

    with open(
        WAIT_SUMMARY_CSV,
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(
                summary_rows[
                    0
                ].keys()
            ),
        )

        writer.writeheader()

        writer.writerows(
            summary_rows
        )


def print_information_summary(
    summary_rows,
):

    print(
        "\n"
        "=============================================================================================="
    )

    print(
        "WORLD MODEL TURN DIAGNOSTIC BY INFORMATION CONDITION"
    )

    print(
        "=============================================================================================="
    )

    print(
        (
            f"{'Condition':>25} "
            f"{'Success pred':>13} "
            f"{'Collision pred':>15} "
            f"{'Coll >0':>9} "
            f"{'Coll >=80':>10} "
            f"{'Coll >=95':>10}"
        )
    )

    print(
        "-" * 90
    )

    for row in summary_rows:

        print(
            (
                f"{row['information_condition']:>25} "
                f"{row['success_predicted_reward_mean']:>13.2f} "
                f"{row['collision_predicted_reward_mean']:>15.2f} "
                f"{row['collision_false_positive_rate']:>8.1%} "
                f"{row['collision_false_ge80_rate']:>9.1%} "
                f"{row['collision_false_ge95_rate']:>9.1%}"
            )
        )


def print_wait_summary(
    summary_rows,
):

    print(
        "\n"
        "=============================================================================================="
    )

    print(
        "WORLD MODEL COLLISION PREDICTIONS BY WAIT RANGE"
    )

    print(
        "=============================================================================================="
    )

    print(
        (
            f"{'Condition':>25} "
            f"{'Waits':>7} "
            f"{'Collisions':>10} "
            f"{'Coll pred':>11} "
            f"{'Coll >0':>9} "
            f"{'Coll >=80':>10} "
            f"{'Coll >=95':>10}"
        )
    )

    print(
        "-" * 94
    )

    for row in summary_rows:

        if (
            row[
                "collisions"
            ]
            == 0
        ):

            continue

        print(
            (
                f"{row['information_condition']:>25} "
                f"{row['wait_bucket']:>7} "
                f"{row['collisions']:>10d} "
                f"{row['collision_reward_mean']:>11.2f} "
                f"{row['collision_false_positive_rate']:>8.1%} "
                f"{row['collision_false_ge80_rate']:>9.1%} "
                f"{row['collision_false_ge95_rate']:>9.1%}"
            )
        )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--episodes",
        type=int,
        default=200,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=20000,
    )

    args = parser.parse_args()

    print(
        "\n"
        "=========================================="
    )

    print(
        "FOUR-CAR WORLD MODEL TURN DIAGNOSTIC"
    )

    print(
        "=========================================="
    )

    print(
        "World model:",
        WORLD_MODEL_PATH,
    )

    print(
        "Episodes:",
        args.episodes,
    )

    print(
        "Scenario seed:",
        args.seed,
    )

    print(
        "Wait counts:",
        WAIT_COUNTS,
    )

    print(
        "Information conditions:",
        tuple(
            INFORMATION_CONDITIONS.keys()
        ),
    )

    model = load_world_model()

    rows = collect_turn_analysis(
        model=model,
        episodes=
            args.episodes,
        seed=
            args.seed,
    )

    save_rows(
        rows
    )

    information_summary = (
        build_information_summary(
            rows
        )
    )

    save_summary(
        information_summary
    )

    wait_summary = (
        build_wait_summary(
            rows
        )
    )

    save_wait_summary(
        wait_summary
    )

    print_information_summary(
        information_summary
    )

    print_wait_summary(
        wait_summary
    )

    print(
        "\n"
        "=========================================="
    )

    print(
        "TURN DIAGNOSTIC COMPLETE"
    )

    print(
        "=========================================="
    )

    print(
        "\nDetailed predictions:"
    )

    print(
        DETAIL_CSV
    )

    print(
        "\nInformation summary:"
    )

    print(
        SUMMARY_CSV
    )

    print(
        "\nWait-range summary:"
    )

    print(
        WAIT_SUMMARY_CSV
    )


if __name__ == "__main__":
    main()