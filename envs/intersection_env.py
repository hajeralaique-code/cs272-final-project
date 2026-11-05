from highway_env.envs.intersection_env import IntersectionEnv


class OccludedIntersectionEnv(IntersectionEnv):
    """
    Custom intersection environment for the CS 272 final project.

    Baseline V1:
    - Left-turn intersection
    - One approaching vehicle
    - No communication
    - No varying complexity yet

    Later:
    - Add parked vehicles
    - Add observation masking / occlusion
    - Add communication
    - Add world model
    """

    @classmethod
    def default_config(cls):
        config = super().default_config()

        config.update(
            {
                # Keep baseline traffic simple
                "initial_vehicle_count": 1,
                "spawn_probability": 0,

                # Give the ego enough time
                "duration": 20,

                # One controlled ego vehicle
                "controlled_vehicles": 1,

                # Fixed destination for the left turn
                "destination": "o1",

                # Observation
                "observation": {
                    "type": "Kinematics",
                    "vehicles_count": 2,
                    "features": [
                        "presence",
                        "x",
                        "y",
                        "vx",
                        "vy",
                    ],
                    "absolute": True,
                    "flatten": False,
                },
            }
        )

        return config