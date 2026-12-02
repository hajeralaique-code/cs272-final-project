import numpy as np

from train_request_policy_four_car import RequestPolicyEnv
from train_driving_world_model_four_car import VEHICLES


OCCLUSION_CASES = (
    ("partial", "full"),
    ("partial", "partial"),
    ("full", "partial"),
)


def sample_scenario(seed=None):
    rng = np.random.default_rng(seed)
    accelerating_count = int(rng.integers(1, 3))
    accelerating = tuple(
        rng.choice(
            np.asarray(VEHICLES),
            size=accelerating_count,
            replace=False,
        ).tolist()
    )
    left_occlusion, right_occlusion = OCCLUSION_CASES[
        int(rng.integers(len(OCCLUSION_CASES)))
    ]

    config = {
        "left_occlusion": left_occlusion,
        "right_occlusion": right_occlusion,
        "left_behavior": "constant",
        "right_behavior": "constant",
        "left_front_behavior": "constant",
        "left_rear_behavior": "constant",
        "right_front_behavior": "constant",
        "right_rear_behavior": "constant",
    }

    for target in accelerating:
        config[f"{target}_behavior"] = "accelerate"

    return config, accelerating, left_occlusion, right_occlusion


class AcceleratingOcclusionRequestPolicyEnv(RequestPolicyEnv):
    """RequestPolicyEnv with reset-time scenario randomization only."""

    def reset(self, *, seed=None, options=None):
        (
            config,
            accelerating,
            left_occlusion,
            right_occlusion,
        ) = sample_scenario(seed)

        self.sim.config.update(config)
        self.scenario = {
            "accelerating_vehicles": "+".join(accelerating),
            "left_occlusion": left_occlusion,
            "right_occlusion": right_occlusion,
        }

        return super().reset(seed=seed, options=options)
