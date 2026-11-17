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

    vehicles = {
        "left_front":
            env.left_front_traffic,

        "left_rear":
            env.left_rear_traffic,

        "right_front":
            env.right_front_traffic,

        "right_rear":
            env.right_rear_traffic,
    }

    return vehicles[
        target
    ]


def print_vehicle(
    env,
    target,
):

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
        f"x={state['position']:7.2f}  "
        f"speed={state['speed']:5.2f}  "
        f"behavior={state['behavior']:10}  "
        f"visible={state['visible']}  "
        f"crashed={vehicle.crashed}"
    )


def main():

    env = OccludedIntersectionEnv(
        render_mode=None
    )

    try:

        # TEST MULTIPLE SCENARIOS
        # Runs several seeds so we can verify that all four vehicles
        # receive different randomized speeds and behaviors

        for seed in range(5):

            print(
                "\n"
                "=========================================="
            )

            print(
                f"SEED {seed}"
            )

            print(
                "=========================================="
            )

            env.reset(
                seed=seed
            )

            # BASIC VEHICLE CHECK
            # Confirms that all four traffic vehicles were created

            assert (
                env.left_front_traffic
                is not None
            )

            assert (
                env.left_rear_traffic
                is not None
            )

            assert (
                env.right_front_traffic
                is not None
            )

            assert (
                env.right_rear_traffic
                is not None
            )

            print(
                "\nFOUR TRAFFIC VEHICLES: PASS"
            )

            # SCENARIO
            # Shows the independently sampled behavior and speed
            # for every connected traffic vehicle

            print(
                "\nTRAFFIC:"
            )

            for target in TARGETS:

                print_vehicle(
                    env,
                    target,
                )

            # INITIAL GAP CHECK
            # Confirms that rear vehicles begin behind the
            # front vehicles with a reasonable separation

            left_front = (
                env.get_true_traffic_state(
                    "left_front"
                )
            )

            left_rear = (
                env.get_true_traffic_state(
                    "left_rear"
                )
            )

            right_front = (
                env.get_true_traffic_state(
                    "right_front"
                )
            )

            right_rear = (
                env.get_true_traffic_state(
                    "right_rear"
                )
            )

            # LEFT FRONT / REAR GAP
            # Left-side traffic moves from left to right so the
            # front vehicle has a larger x position

            left_gap = (
                left_front[
                    "position"
                ]
                - left_rear[
                    "position"
                ]
            )

            # RIGHT FRONT / REAR GAP
            # Right-side traffic moves from right to left so the
            # rear vehicle has a larger x position

            right_gap = (
                right_rear[
                    "position"
                ]
                - right_front[
                    "position"
                ]
            )

            print(
                "\nINITIAL GAPS:"
            )

            print(
                "left front/rear gap:",
                round(
                    left_gap,
                    2,
                ),
            )

            print(
                "right front/rear gap:",
                round(
                    right_gap,
                    2,
                ),
            )

            assert (
                left_gap
                > 15.0
            )

            assert (
                right_gap
                > 15.0
            )

            print(
                "INITIAL GAP CHECK: PASS"
            )

            # LOCAL OBSERVATION
            # The four-car environment exposes a 15-D local
            # observation containing ego and traffic sensing

            local_observation = (
                env.observe_local()
            )

            print(
                "\nLOCAL OBSERVATION:"
            )

            print(
                local_observation
            )

            print(
                "shape:",
                local_observation.shape,
            )

            assert (
                local_observation.shape
                == (15,)
            )

            print(
                "15-D OBSERVATION: PASS"
            )

            # COMMUNICATION
            # Tests behavior and state messages for every
            # connected traffic vehicle

            print(
                "\nCOMMUNICATION:"
            )

            for target in TARGETS:

                behavior_message = (
                    env.get_communication_message(
                        target,
                        "behavior",
                    )
                )

                state_message = (
                    env.get_communication_message(
                        target,
                        "state",
                    )
                )

                print(
                    target
                )

                print(
                    "  behavior:",
                    behavior_message,
                )

                print(
                    "  state:",
                    state_message,
                )

                assert (
                    behavior_message[
                        "target"
                    ]
                    == target
                )

                assert (
                    behavior_message[
                        "message_type"
                    ]
                    == "behavior"
                )

                assert (
                    state_message[
                        "target"
                    ]
                    == target
                )

                assert (
                    state_message[
                        "message_type"
                    ]
                    == "full_state"
                )

            print(
                "ALL 8 MESSAGE OPTIONS: PASS"
            )

            # MESSAGE COST
            # Confirms that behavior remains cheaper than state

            assert (
                env.get_message_cost_multiplier(
                    "behavior"
                )
                == 0.5
            )

            assert (
                env.get_message_cost_multiplier(
                    "state"
                )
                == 1.0
            )

            print(
                "MESSAGE COSTS: PASS"
            )

            # SHORT DYNAMICS TEST
            # Advances the real simulator and checks whether any
            # of the four traffic vehicles becomes involved in a crash

            driving_actions = (
                env.action_type.actions_indexes
            )

            crashed = False

            for step in range(40):

                env.step(
                    driving_actions[
                        "SLOWER"
                    ]
                )

                traffic = (
                    env.left_front_traffic,
                    env.left_rear_traffic,
                    env.right_front_traffic,
                    env.right_rear_traffic,
                )

                if any(
                    vehicle.crashed
                    for vehicle in traffic
                ):

                    crashed = True

                    print(
                        "\nTRAFFIC CRASH AT STEP:",
                        step,
                    )

                    # CRASH DIAGNOSTIC
                    # Prints every traffic vehicle at the crash step
                    # so we can identify exactly which pair collided

                    print(
                        "\nTRAFFIC STATE AT CRASH:"
                    )

                    for target in TARGETS:

                        print_vehicle(
                            env,
                            target,
                        )

                    # PAIRWISE X DISTANCES
                    # Gives us an additional clue about whether
                    # the crash was a front/rear following failure

                    left_front_state = (
                        env.get_true_traffic_state(
                            "left_front"
                        )
                    )

                    left_rear_state = (
                        env.get_true_traffic_state(
                            "left_rear"
                        )
                    )

                    right_front_state = (
                        env.get_true_traffic_state(
                            "right_front"
                        )
                    )

                    right_rear_state = (
                        env.get_true_traffic_state(
                            "right_rear"
                        )
                    )

                    current_left_gap = abs(
                        left_front_state[
                            "position"
                        ]
                        - left_rear_state[
                            "position"
                        ]
                    )

                    current_right_gap = abs(
                        right_front_state[
                            "position"
                        ]
                        - right_rear_state[
                            "position"
                        ]
                    )

                    print(
                        "\nGAPS AT CRASH:"
                    )

                    print(
                        "left front/rear:",
                        round(
                            current_left_gap,
                            2,
                        ),
                    )

                    print(
                        "right front/rear:",
                        round(
                            current_right_gap,
                            2,
                        ),
                    )

                    break

            if crashed:

                print(
                    "\n40-STEP TRAFFIC SAFETY: FAIL"
                )

            else:

                print(
                    "40-STEP TRAFFIC SAFETY: PASS"
                )

        print(
            "\n"
            "=========================================="
        )

        print(
            "FOUR-CAR ENVIRONMENT TEST COMPLETE"
        )

        print(
            "=========================================="
        )

    finally:

        env.close()


if __name__ == "__main__":
    main()