import argparse
import os
import sys
import time
from pathlib import Path

import gymnasium as gym
import numpy as np
from gymnasium import spaces

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from envs.intersection_env import OccludedIntersectionEnv


class AcceleratingOccludedIntersectionEnv(OccludedIntersectionEnv):
    """Baseline intersection with stricter occlusion and accelerating traffic."""

    traffic_acceleration = 0.6
    traffic_max_speed = 12.0
    traffic_initial_speed = 3.0
    visibility_limit = 8.5

    @classmethod
    def default_config(cls):
        config = super().default_config()
        config.update(
            {
                "duration": 30,
                "action": {
                    "type": "DiscreteMetaAction",
                    "longitudinal": True,
                    "lateral": False,
                    "target_speeds": [0.0, 2.0, 4.0, 6.0, 8.0],
                },
            }
        )
        return config

    def _make_vehicles(self, vehicle_count=0):
        ego_lane = self.road.network.get_lane(("o0", "ir0", 0))
        ego = self.action_type.vehicle_class(
            self.road,
            ego_lane.position(60.0, 0.0),
            speed=ego_lane.speed_limit,
            heading=ego_lane.heading_at(60.0),
        )
        self.controlled_vehicles = [ego]
        self.road.vehicles.append(ego)

    def _reset(self):
        super()._reset()
        ego = self.controlled_vehicles[0]
        ego.speed_index = ego.speed_to_index(0.0)
        self.left_traffic.speed = self.traffic_initial_speed
        self.right_traffic.speed = self.traffic_initial_speed

    def is_traffic_visible(self, vehicle):
        if vehicle is self.left_traffic or vehicle is self.right_traffic:
            return abs(vehicle.position[0]) <= self.visibility_limit
        return False

    def step(self, action):
        acceleration = self.traffic_acceleration / self.config["policy_frequency"]
        for vehicle in (self.left_traffic, self.right_traffic):
            vehicle.speed = min(
                vehicle.speed + acceleration,
                self.traffic_max_speed,
            )
        return super().step(action)


class CommunicationMPCEnv(gym.Env):
    """PPO requests traffic intent; finite-horizon MPC plans ego speed."""

    metadata = {"render_modes": ["human"], "render_fps": 1}
    communication_penalty = 0.03
    message_timeout = 3.0
    ego_max_speed = 8.0
    observation_size = 16
    mpc_horizon = 8.0
    mpc_step = 0.25
    conflict_half_width = 15.0
    ego_conflict_length = 22.0

    def __init__(self, render_mode=None):
        super().__init__()
        self.render_mode = render_mode
        self.sim = AcceleratingOccludedIntersectionEnv(render_mode=render_mode)
        self.action_space = spaces.Discrete(2)  # 0: no request, 1: request intent
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(self.observation_size,),
            dtype=np.float32,
        )
        self._messages = None
        self._message_age = self.message_timeout + 1
        self._committed = False
        self._policy_dt = 1.0 / self.sim.config["policy_frequency"]
        self._mpc_actions = self.sim.action_type.actions_indexes

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        _, info = self.sim.reset(seed=seed, options=options)
        self._messages = None
        self._message_age = self.message_timeout + 1
        self._committed = False
        self.communication_count = 0
        self.communication_cost_total = 0.0
        return self._observation(), info

    def step(self, action):
        communicated = bool(action)
        if communicated:
            self.communication_count += 1
            self.communication_cost_total += self.communication_penalty

        if communicated:
            self._messages = {
                "left": (
                    float(self.sim.left_traffic.position[0]),
                    float(self.sim.left_traffic.speed),
                ),
                "right": (
                    float(self.sim.right_traffic.position[0]),
                    float(self.sim.right_traffic.speed),
                ),
            }
            self._message_age = 0.0

        ego = self.sim.controlled_vehicles[0]
        if ego.position[1] <= 11.0 or ego.position[0] < -11.0:
            self._committed = True

        local = self.sim.observe_local()
        mpc_action, reason = self._mpc_action(local)
        _, _, terminated, truncated, info = self.sim.step(mpc_action)
        self._message_age += self._policy_dt

        crashed = bool(ego.crashed)
        success = bool(terminated and not crashed)
        reward = -0.02
        if reason == "unknown_traffic" and not communicated:
            reward -= 0.10
        if communicated:
            reward -= self.communication_penalty
        if crashed:
            reward -= 100.0
        elif success:
            reward += 100.0
        if truncated:
            reward -= 10.0

        info.update(
            {
                "communicated": communicated,
                "mpc_action": self.sim.action_type.actions[mpc_action],
                "mpc_reason": reason,
                "is_success": success,
            }
        )
        if communicated:
            info["traffic_intents"] = {
                "left": "continue through intersection",
                "right": "continue through intersection",
            }
        info["communication_cost"] = (
            self.communication_penalty if communicated else 0.0
        )
        if terminated or truncated:
            info["episode_communication_count"] = self.communication_count
            info["episode_communication_cost"] = self.communication_cost_total
        return self._observation(), reward, terminated, truncated, info

    def _estimated_traffic(self, local, visible_index, message_key, direction):
        if local[visible_index]:
            return float(local[visible_index + 1]), float(
                local[visible_index + 2]
            )

        if self._messages is None or self._message_age > self.message_timeout:
            return None

        position, speed = self._messages[message_key]
        age = self._message_age
        acceleration = self.sim.traffic_acceleration
        time_to_limit = max(
            0.0,
            (self.sim.traffic_max_speed - speed) / acceleration,
        )
        accelerating_time = min(age, time_to_limit)
        distance = speed * accelerating_time
        distance += 0.5 * acceleration * accelerating_time**2
        if age > time_to_limit:
            distance += self.sim.traffic_max_speed * (age - time_to_limit)
        return (
            position + direction * distance,
            min(speed + acceleration * age, self.sim.traffic_max_speed),
        )

    def _mpc_action(self, local):
        ego = self.sim.controlled_vehicles[0]
        if self._committed:
            return self._mpc_actions["FASTER"], "committed"

        traffic = (
            self._estimated_traffic(local, 1, "left", 1.0),
            self._estimated_traffic(local, 4, "right", -1.0),
        )
        if any(state is None for state in traffic):
            return self._mpc_actions["SLOWER"], "unknown_traffic"

        stop_distance = max(0.0, float(ego.position[1]) - 11.0)
        clear_distance = stop_distance + self.ego_conflict_length
        speed_index = ego.speed_index
        target_speeds = ego.target_speeds
        candidates = (
            ("SLOWER", target_speeds[max(0, speed_index - 1)]),
            ("IDLE", target_speeds[speed_index]),
            (
                "FASTER",
                target_speeds[min(len(target_speeds) - 1, speed_index + 1)],
            ),
        )
        best_action = None
        best_cost = float("inf")

        for action_name, target_speed in candidates:
            distance = 0.0
            speed = float(ego.speed)
            safe = True
            steps = int(self.mpc_horizon / self.mpc_step)

            for step in range(steps):
                speed += float(
                    np.clip(
                        target_speed - speed,
                        -2.5 * self.mpc_step,
                        2.5 * self.mpc_step,
                    )
                )
                distance += speed * self.mpc_step
                if stop_distance <= distance <= clear_distance:
                    future_time = (step + 1) * self.mpc_step
                    for traffic_state, direction in zip(traffic, (1.0, -1.0)):
                        position = self._project_traffic(
                            traffic_state[0],
                            traffic_state[1],
                            direction,
                            future_time,
                        )
                        if abs(position) <= self.conflict_half_width:
                            safe = False
                            break
                if not safe:
                    break

            if safe:
                cost = -distance + 0.01 * target_speed**2
                if cost < best_cost:
                    best_action = action_name
                    best_cost = cost

        if best_action is None:
            return self._mpc_actions["SLOWER"], "collision_constraint"
        return self._mpc_actions[best_action], "planned"

    def _project_traffic(self, position, speed, direction, time):
        acceleration = self.sim.traffic_acceleration
        time_to_limit = max(
            0.0,
            (self.sim.traffic_max_speed - speed) / acceleration,
        )
        accelerating_time = min(time, time_to_limit)
        distance = speed * accelerating_time
        distance += 0.5 * acceleration * accelerating_time**2
        if time > time_to_limit:
            distance += self.sim.traffic_max_speed * (time - time_to_limit)
        return position + direction * distance

    def _observation(self):
        local = self.sim.observe_local()
        ego = self.sim.controlled_vehicles[0]
        message_valid = (
            self._messages is not None
            and self._message_age <= self.message_timeout
        )
        left_message = self._messages["left"] if message_valid else (0.0, 0.0)
        right_message = self._messages["right"] if message_valid else (0.0, 0.0)
        return np.asarray(
            [
                ego.speed / self.ego_max_speed,
                ego.position[0] / 100.0,
                ego.position[1] / 120.0,
                local[1],
                local[2] / 100.0,
                local[3] / 15.0,
                local[4],
                local[5] / 100.0,
                local[6] / 15.0,
                float(message_valid),
                min(self._message_age, self.message_timeout) / self.message_timeout,
                left_message[0] / 100.0,
                left_message[1] / 15.0,
                right_message[0] / 100.0,
                right_message[1] / 15.0,
                float(self._committed),
            ],
            dtype=np.float32,
        )

    def close(self):
        self.sim.close()

    def render(self):
        return self.sim.render()


def main():
    parser = argparse.ArgumentParser(
        description="Train PPO communication decisions with an MPC safety gate."
    )
    parser.add_argument("--timesteps", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--render",
        action="store_true",
        help="Render separate evaluation episodes after training.",
    )
    parser.add_argument(
        "--eval-episodes",
        type=int,
        default=1,
        help="Number of evaluation episodes to run with --render.",
    )
    parser.add_argument(
        "--render-sample",
        action="store_true",
        help="Render one stochastic policy sample after training.",
    )
    parser.add_argument(
        "--plot",
        default=None,
        help="Training plot path (default: <model>_training.png).",
    )
    parser.add_argument(
        "--model",
        default="models/mpc_communication_ppo",
        help="Output path for the trained Stable-Baselines3 model.",
    )
    args = parser.parse_args()
    if args.eval_episodes < 1:
        parser.error("--eval-episodes must be at least 1")

    try:
        from stable_baselines3 import PPO
        from stable_baselines3.common.callbacks import BaseCallback
    except ImportError as error:
        raise SystemExit(
            "Training requires Stable-Baselines3. Install it with "
            "`pip install stable-baselines3`."
        ) from error

    class EpisodeMetricsCallback(BaseCallback):
        def __init__(self):
            super().__init__(verbose=0)
            self.episodes = []

        def _on_step(self):
            for done, info in zip(self.locals["dones"], self.locals["infos"]):
                if done and "episode" in info:
                    self.episodes.append(
                        {
                            "return": float(info["episode"]["r"]),
                            "success": bool(info.get("is_success", False)),
                            "collision": bool(info.get("crashed", False)),
                            "communications": int(
                                info.get("episode_communication_count", 0)
                            ),
                            "communication_cost": float(
                                info.get("episode_communication_cost", 0.0)
                            ),
                        }
                    )
            return True

    env = CommunicationMPCEnv()
    metrics_callback = EpisodeMetricsCallback()
    model = PPO(
        "MlpPolicy",
        env,
        verbose=1,
        seed=args.seed,
        n_steps=1024,
        batch_size=64,
        learning_rate=3e-4,
        gamma=0.99,
    )
    model.learn(total_timesteps=args.timesteps, callback=metrics_callback)

    output_directory = os.path.dirname(args.model)
    if output_directory:
        os.makedirs(output_directory, exist_ok=True)
    model.save(args.model)
    env.close()
    print("Saved model to:", args.model)
    plot_path = args.plot or f"{args.model}_training.png"
    save_training_plot(metrics_callback.episodes, plot_path)

    if args.render or args.render_sample:
        evaluation_env = CommunicationMPCEnv(render_mode="human")
        try:
            evaluation_jobs = []
            if args.render:
                evaluation_jobs.extend(
                    (
                        f"Evaluation episode {episode + 1}",
                        args.seed + episode,
                        True,
                    )
                    for episode in range(args.eval_episodes)
                )
            if args.render_sample:
                random_seed = int(
                    np.random.SeedSequence().generate_state(1)[0]
                )
                evaluation_jobs.append(
                    ("Stochastic policy sample", random_seed, False)
                )

            for label, seed, deterministic in evaluation_jobs:
                observation, _ = evaluation_env.reset(seed=seed)
                total_return = 0.0
                steps = 0
                terminated = False
                truncated = False
                info = {}

                while not (terminated or truncated):
                    action, _ = model.predict(
                        observation,
                        deterministic=deterministic,
                    )
                    observation, reward, terminated, truncated, info = (
                        evaluation_env.step(int(np.asarray(action).item()))
                    )
                    total_return += reward
                    steps += 1
                    time.sleep(0.15)

                communication_count = evaluation_env.communication_count
                communication_cost = evaluation_env.communication_cost_total
                print(f"{label}:")
                print(f"  Total return: {total_return:.2f}")
                print(f"  Steps: {steps}")
                print(f"  Successful: {info['is_success']}")
                print(f"  Collision: {info['crashed']}")
                print(f"  Communication requests: {communication_count}")
                print(f"  Communication cost: {communication_cost:.2f}")
                print(
                    "  Cost per communication: "
                    f"{evaluation_env.communication_penalty:.2f}"
                )
        finally:
            evaluation_env.close()


def save_training_plot(episodes, path):
    if not episodes:
        print("No completed training episodes; training plot was not created.")
        return

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    indices = np.arange(1, len(episodes) + 1)
    window = min(20, len(episodes))

    def rolling_mean(values):
        return np.asarray(
            [
                np.mean(values[max(0, index - window + 1) : index + 1])
                for index in range(len(values))
            ]
        )

    returns = np.asarray([episode["return"] for episode in episodes])
    successes = np.asarray([episode["success"] for episode in episodes], dtype=float)
    communications = np.asarray(
        [episode["communications"] for episode in episodes], dtype=float
    )
    communication_costs = np.asarray(
        [episode["communication_cost"] for episode in episodes]
    )

    figure, axes = plt.subplots(2, 2, figsize=(12, 8))
    plots = (
        (axes[0, 0], returns, "Episode return", "Return"),
        (axes[0, 1], successes, "Success rate", "Success"),
        (axes[1, 0], communications, "Communication requests", "Requests"),
        (
            axes[1, 1],
            communication_costs,
            "Communication cost (0.03 per request)",
            "Reward penalty",
        ),
    )
    for axis, values, title, ylabel in plots:
        axis.plot(indices, values, alpha=0.25, label="Episode")
        axis.plot(indices, rolling_mean(values), label=f"{window}-episode mean")
        axis.set_title(title)
        axis.set_xlabel("Episode")
        axis.set_ylabel(ylabel)
        axis.legend()
        axis.grid(True, alpha=0.3)

    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)
    print("Saved training plot to:", path)


if __name__ == "__main__":
    main()
