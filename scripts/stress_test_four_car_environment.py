import sys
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


def get_vehicle(
    env,
    target,
):

    return {
        "left_front":
            env.left_front_traffic,

        "left_rear":
            env.left_rear_traffic,

        "right_front":
            env.right_front_traffic,

        "right_rear":
            env.right_rear_traffic,
    }[target]


def print_scenario(
    env,
    seed,
    step,
    reason,
):

    print(
        "\n"
        "=========================================="
    )

    print(
        "FAILURE"
    )

    print(
        "=========================================="
    )

    print(
        "seed:",
        seed,
    )

    print(
        "step:",
        step,
    )

    print(
        "reason:",
        reason,
    )

    print(
        "\nSCENARIO:"
    )

    print(
        env.get_scenario_description()
    )

    print(
        "\nTRAFFIC:"
    )

    for target in TARGETS:

        state = (
            env.get_true_traffic_state(
                target
            )
        )

        vehicle = get_vehicle(
            env,
            target,
        )

        print(
            f"{target:12} "
            f"x={state['position']:8.3f}  "
            f"speed={state['speed']:8.3f}  "
            f"behavior={state['behavior']:10}  "
            f"visible={state['visible']}  "
            f"crashed={vehicle.crashed}"
        )


def main():

    # STRESS TEST SETTINGS
    # Runs many randomized scenarios to find rare dynamics problems
    # that may not appear in the small five-seed smoke test

    number_of_seeds = 500
    steps_per_seed = 40

    env = OccludedIntersectionEnv(
        render_mode=None
    )

    negative_speed_failures = []
    collision_failures = []
    small_gap_events = []

    minimum_left_gap = float(
        "inf"
    )

    minimum_right_gap = float(
        "inf"
    )

    try:

        driving_actions = (
            env.action_type.actions_indexes
        )

        for seed in range(
            number_of_seeds
        ):

            env.reset(
                seed=seed
            )

            for step in range(
                steps_per_seed
            ):

                env.step(
                    driving_actions[
                        "SLOWER"
                    ]
                )

                states = {
                    target:
                        env.get_true_traffic_state(
                            target
                        )
                    for target
                    in TARGETS
                }

                vehicles = {
                    target:
                        get_vehicle(
                            env,
                            target,
                        )
                    for target
                    in TARGETS
                }

                # NEGATIVE SPEED
                # Traffic should never reverse direction because its
                # semantic behaviors only describe forward driving

                negative_targets = [
                    target
                    for target
                    in TARGETS
                    if states[
                        target
                    ][
                        "speed"
                    ] < -1e-6
                ]

                if negative_targets:

                    negative_speed_failures.append(
                        (
                            seed,
                            step,
                            tuple(
                                negative_targets
                            ),
                        )
                    )

                    print_scenario(
                        env=env,
                        seed=seed,
                        step=step,
                        reason=(
                            "NEGATIVE SPEED: "
                            + ", ".join(
                                negative_targets
                            )
                        ),
                    )

                    break

                # TRAFFIC COLLISION
                # Checks whether any of the four connected traffic
                # vehicles becomes involved in a collision

                crashed_targets = [
                    target
                    for target
                    in TARGETS
                    if vehicles[
                        target
                    ].crashed
                ]

                if crashed_targets:

                    collision_failures.append(
                        (
                            seed,
                            step,
                            tuple(
                                crashed_targets
                            ),
                        )
                    )

                    print_scenario(
                        env=env,
                        seed=seed,
                        step=step,
                        reason=(
                            "TRAFFIC COLLISION: "
                            + ", ".join(
                                crashed_targets
                            )
                        ),
                    )

                    break

                # FRONT / REAR GAPS
                # Uses x separation while both cars remain on their
                # approach to detect dangerously close following

                left_front_x = states[
                    "left_front"
                ][
                    "position"
                ]

                left_rear_x = states[
                    "left_rear"
                ][
                    "position"
                ]

                right_front_x = states[
                    "right_front"
                ][
                    "position"
                ]

                right_rear_x = states[
                    "right_rear"
                ][
                    "position"
                ]

                left_gap = abs(
                    left_front_x
                    - left_rear_x
                )

                right_gap = abs(
                    right_front_x
                    - right_rear_x
                )

                minimum_left_gap = min(
                    minimum_left_gap,
                    left_gap,
                )

                minimum_right_gap = min(
                    minimum_right_gap,
                    right_gap,
                )

                # Record close approaches for diagnosis
                # This is not automatically counted as a failure

                if left_gap < 7.0:

                    small_gap_events.append(
                        (
                            seed,
                            step,
                            "left",
                            left_gap,
                        )
                    )

                if right_gap < 7.0:

                    small_gap_events.append(
                        (
                            seed,
                            step,
                            "right",
                            right_gap,
                        )
                    )

            if (
                (seed + 1)
                % 50
                == 0
            ):

                print(
                    f"Seeds tested: "
                    f"{seed + 1}/"
                    f"{number_of_seeds}"
                )

    finally:

        env.close()

    # SUMMARY
    # Reports whether rare negative-speed or collision failures
    # occurred across the full randomized stress test

    print(
        "\n"
        "=========================================="
    )

    print(
        "FOUR-CAR STRESS TEST SUMMARY"
    )

    print(
        "=========================================="
    )

    print(
        "Seeds tested:",
        number_of_seeds,
    )

    print(
        "Steps per seed:",
        steps_per_seed,
    )

    print(
        "Total possible simulation steps:",
        number_of_seeds
        * steps_per_seed,
    )

    print(
        "\nNegative-speed failures:",
        len(
            negative_speed_failures
        ),
    )

    print(
        "Traffic-collision failures:",
        len(
            collision_failures
        ),
    )

    print(
        "Close-gap events (< 7 m):",
        len(
            small_gap_events
        ),
    )

    print(
        "\nMinimum observed left gap:",
        round(
            minimum_left_gap,
            3,
        ),
    )

    print(
        "Minimum observed right gap:",
        round(
            minimum_right_gap,
            3,
        ),
    )

    if negative_speed_failures:

        print(
            "\nFirst negative-speed failures:"
        )

        for failure in (
            negative_speed_failures[
                :10
            ]
        ):

            print(
                failure
            )

    if collision_failures:

        print(
            "\nFirst collision failures:"
        )

        for failure in (
            collision_failures[
                :10
            ]
        ):

            print(
                failure
            )

    if small_gap_events:

        smallest_events = sorted(
            small_gap_events,
            key=lambda item:
                item[3],
        )

        print(
            "\nSmallest front/rear gaps:"
        )

        for event in (
            smallest_events[
                :10
            ]
        ):

            print(
                (
                    f"seed={event[0]} "
                    f"step={event[1]} "
                    f"side={event[2]} "
                    f"gap={event[3]:.3f}"
                )
            )

    # FINAL RESULT
    # Negative speed or a traffic collision means the physical
    # traffic model still needs to be corrected before PPO training

    if (
        negative_speed_failures
        or collision_failures
    ):

        print(
            "\nSTRESS TEST: FAIL"
        )

    else:

        print(
            "\nSTRESS TEST: PASS"
        )


if __name__ == "__main__":
    main()