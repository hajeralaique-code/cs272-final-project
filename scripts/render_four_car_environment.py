import sys
import time
from pathlib import Path

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1]),
)

from envs.intersection_env_four_car import (
    OccludedIntersectionEnv
)


TARGETS = (
    "left_front",
    "left_rear",
    "right_front",
    "right_rear",
)


def print_traffic(env):

    print(
        "\nTRAFFIC:"
    )

    for target in TARGETS:

        state = (
            env.get_true_traffic_state(
                target
            )
        )

        print(
            f"{target:12} "
            f"x={state['position']:7.2f}  "
            f"speed={state['speed']:5.2f}  "
            f"behavior={state['behavior']:10}  "
            f"visible={state['visible']}"
        )


def run_seed(
    seed,
    steps=20,
):

    print(
        "\n"
        "=========================================="
    )

    print(
        f"RENDERING SEED {seed}"
    )

    print(
        "=========================================="
    )

    env = OccludedIntersectionEnv(
        render_mode="human"
    )

    try:

        env.reset(
            seed=seed
        )

        print(
            "\nSCENARIO:"
        )

        print(
            env.get_scenario_description()
        )

        print_traffic(
            env
        )

        env.render()

        # Hold the initial scene briefly so the four
        # traffic vehicles can be visually inspected

        time.sleep(
            2.0
        )

        driving_actions = (
            env.action_type.actions_indexes
        )

        for step in range(
            steps
        ):

            # Keep ego waiting while cross traffic moves
            # through the intersection

            env.step(
                driving_actions[
                    "SLOWER"
                ]
            )

            env.render()

            print(
                f"\nSTEP {step + 1}"
            )

            print_traffic(
                env
            )

            time.sleep(
                0.15
            )

        # Hold the final scene briefly before closing

        time.sleep(
            2.0
        )

    finally:

        env.close()


def main():

    # SEED 0
    # Previously exposed the incorrect opposite-direction
    # IDM neighbor assignment

    run_seed(
        seed=0,
        steps=20,
    )

    # Small pause between rendered scenarios

    time.sleep(
        1.0
    )

    # SEED 2
    # Includes a faster rear vehicle and provides a useful
    # visual check of IDM front/rear following

    run_seed(
        seed=2,
        steps=20,
    )


if __name__ == "__main__":
    main()