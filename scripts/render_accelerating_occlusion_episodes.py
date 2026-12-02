import argparse
import sys
import time
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

import train_request_policy_four_car as policy_base
from accelerating_occlusion_scenario import (
    AcceleratingOcclusionRequestPolicyEnv,
)


policy_base.RequestPolicyEnv = AcceleratingOcclusionRequestPolicyEnv


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument(
        "--world-model",
        default="models/driving_world_model_four_car_extended_age.pt",
    )
    parser.add_argument("--lambda", dest="communication_cost", type=float, default=5.0)
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--seed", type=int, default=10000)
    parser.add_argument("--delay", type=float, default=0.75)
    args = parser.parse_args()

    from stable_baselines3 import PPO

    model = PPO.load(args.model)
    env = policy_base.RequestPolicyEnv(
        world_model_path=args.world_model,
        communication_cost=args.communication_cost,
        planning_horizon=6,
        planner_gamma=0.99,
        max_decisions=30,
        success_reward=100.0,
        collision_penalty=100.0,
        timeout_penalty=30.0,
        render_mode="human",
    )

    try:
        for episode in range(args.episodes):
            observation, _ = env.reset(seed=args.seed + episode)
            terminated = False
            truncated = False
            info = {}

            print(f"\nEpisode {episode + 1}")
            print("Scenario:", env.scenario)

            while not (terminated or truncated):
                action, _ = model.predict(observation, deterministic=True)
                observation, reward, terminated, truncated, info = env.step(
                    int(np.asarray(action).item())
                )
                print(
                    f"request={info['request_action']} "
                    f"drive={info['drive_action']} "
                    f"waits={info['waits']} "
                    f"success={info['success']} "
                    f"collision={info['collision']}"
                )
                time.sleep(args.delay)

            print(
                "Result:",
                "success" if info.get("success") else (
                    "collision" if info.get("collision") else "timeout"
                ),
            )
    finally:
        env.close()


if __name__ == "__main__":
    main()
