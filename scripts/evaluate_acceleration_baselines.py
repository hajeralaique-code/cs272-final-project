"""
Acceleration-only baseline evaluation.

Same as scripts/evaluate_baselines.py, with ONE change to the scenario:

    every reset uses accelerating traffic on BOTH sides
    (never constant, never decelerating).

Everything else is reused unchanged from the baseline code:
    - RequestPolicyEnv (rewards, communication costs, belief, MPC)
    - run_normal_episode / run_full_oracle_episode
    - the five methods (no comm, full oracle, random, PPO, plan-value*)
    - the same scenario seeds (default start seed 50000)

Occlusion is sampled randomly per side at every reset (partial or full),
exactly as in the baseline environment, so all four combinations occur:
    partial/partial, partial/full, full/partial, full/full   (left/right)

Optional --distance-mode close_far additionally samples each side's start
as "close" or "far" at every reset.

Place this file in scripts/ and run from the repo root.
"""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from envs.intersection_env import OccludedIntersectionEnv
from train_request_policy import RequestPolicyEnv
from evaluate_baselines import (
    METHODS,
    FULL_ORACLE,
    PPO_POLICY,
    run_normal_episode,
    run_full_oracle_episode,
    make_metrics,
    add_result,
    summarize_metrics,
    method_name,
)


# ============================================================
# ACCELERATION-ONLY ENVIRONMENT
# ============================================================

class AccelerationIntersectionEnv(OccludedIntersectionEnv):
    """
    Same road, vehicles, visibility rules and messages as the baseline
    environment. Only the traffic behavior is forced to "accelerate".

    The behavior draw of the parent class is still consumed, so every
    other random draw (occlusion, speed class, start position) matches
    the baseline environment at the same seed.
    """

    def __init__(self, *args, distance_mode="baseline", **kwargs):

        if distance_mode not in ("baseline", "close_far"):
            raise ValueError(
                "distance_mode must be 'baseline' or 'close_far'."
            )

        # Set before super().__init__, which may call reset().
        self.distance_mode = distance_mode
        self.left_distance_class = None
        self.right_distance_class = None

        super().__init__(*args, **kwargs)

    def _sample_behavior(self, configured_value):

        # Consume the same random draw as the baseline.
        super()._sample_behavior(configured_value)

        if configured_value not in (None, "accelerate"):
            raise ValueError(
                "Acceleration scenario requires behavior 'accelerate'."
            )

        return "accelerate"

    def _start_from_distance_class(self, distance_class):
        # Position along the approach lane.
        # LARGER = CLOSER to the intersection.
        if distance_class == "far":
            return float(self.np_random.uniform(55.0, 70.0))

        return float(self.np_random.uniform(78.0, 90.0))

    def _reset(self):

        super()._reset()

        if self.distance_mode != "close_far":
            self.left_distance_class = None
            self.right_distance_class = None
            return

        self.left_distance_class = str(
            self.np_random.choice(["close", "far"])
        )
        self.right_distance_class = str(
            self.np_random.choice(["close", "far"])
        )

        placements = (
            (
                self.left_traffic,
                ("o1", "ir1", 0),
                self.left_distance_class,
            ),
            (
                self.right_traffic,
                ("o3", "ir3", 0),
                self.right_distance_class,
            ),
        )

        for vehicle, lane_key, distance_class in placements:

            lane = self.road.network.get_lane(lane_key)

            start = self._start_from_distance_class(distance_class)

            vehicle.position = lane.position(start, 0)


class AccelerationRequestPolicyEnv(RequestPolicyEnv):
    """
    The unchanged baseline RequestPolicyEnv (same rewards, costs, belief,
    MPC, 5 request actions), running on the acceleration-only simulator.
    """

    def __init__(self, *args, distance_mode="baseline", **kwargs):

        super().__init__(*args, **kwargs)

        self.sim.close()

        self.sim = AccelerationIntersectionEnv(
            render_mode=self.render_mode,
            distance_mode=distance_mode,
        )

        self.driving_actions = self.sim.action_type.actions_indexes


# ============================================================
# EVALUATION
# ============================================================

def evaluate_method(method, args, ppo_model):

    env = AccelerationRequestPolicyEnv(
        world_model_path=args.world_model,
        communication_cost=args.communication_cost,
        planning_horizon=args.planning_horizon,
        planner_gamma=args.planner_gamma,
        max_decisions=args.max_decisions,
        success_reward=args.success_reward,
        collision_penalty=args.collision_penalty,
        timeout_penalty=args.timeout_penalty,
        render_mode=None,
        distance_mode=args.distance_mode,
    )

    overall = make_metrics()
    by_combo = {}

    print("\n" + "=" * 40)
    print("EVALUATING:", method_name(method))
    print("=" * 40)

    try:

        for episode in range(args.episodes):

            episode_seed = args.seed + episode

            rng = np.random.default_rng(
                args.random_seed + episode
            )

            if method == FULL_ORACLE:

                result = run_full_oracle_episode(
                    env=env,
                    seed=episode_seed,
                )

            else:

                result = run_normal_episode(
                    env=env,
                    method=method,
                    ppo_model=ppo_model,
                    seed=episode_seed,
                    rng=rng,
                )

            sim = env.sim

            # Safety check: every episode must be an acceleration episode.
            if not (
                sim.left_behavior == "accelerate"
                and sim.right_behavior == "accelerate"
            ):
                raise RuntimeError(
                    "Non-acceleration episode detected: "
                    f"left={sim.left_behavior}, "
                    f"right={sim.right_behavior}"
                )

            combo = f"{sim.left_occlusion}/{sim.right_occlusion}"

            add_result(overall, result)

            add_result(
                by_combo.setdefault(combo, make_metrics()),
                result,
            )

            if (episode + 1) % 100 == 0:
                print(
                    f"Completed {episode + 1}/{args.episodes}",
                    flush=True,
                )

    finally:

        env.close()

    return {
        "overall": summarize_metrics(overall),
        "overall_n": overall["episodes"],
        "combos": {
            key: summarize_metrics(value)
            for key, value in by_combo.items()
        },
        "combo_n": {
            key: value["episodes"]
            for key, value in by_combo.items()
        },
    }


# ============================================================
# PRINTING
# ============================================================

HEADER = (
    f"{'METHOD':<13}"
    f"{'SUCCESS':>10}"
    f"{'COLL':>9}"
    f"{'TIMEOUT':>9}"
    f"{'REQ':>8}"
    f"{'BEHAV':>8}"
    f"{'STATE':>8}"
    f"{'WAITS':>8}"
    f"{'MSG':>8}"
    f"{'COMM$':>9}"
    f"{'REWARD':>10}"
)


def print_table(title, summaries, methods):

    print("\n" + "=" * 108)
    print(title)
    print("=" * 108)
    print(HEADER)
    print("-" * 108)

    for method in methods:

        s = summaries[method]

        print(
            f"{method_name(method):<13}"
            f"{s['success_rate']:>9.2%}"
            f"{s['collision_rate']:>9.2%}"
            f"{s['timeout_rate']:>9.2%}"
            f"{s['avg_requests']:>8.2f}"
            f"{s['avg_behavior']:>8.2f}"
            f"{s['avg_state']:>8.2f}"
            f"{s['avg_waits']:>8.2f}"
            f"{s['avg_message_units']:>8.2f}"
            f"{s['avg_communication_cost']:>9.2f}"
            f"{s['avg_episode_reward']:>10.2f}"
        )

    print("=" * 108)


def print_all(results, args):

    methods = list(args.methods)

    print_table(
        "ACCELERATION-ONLY SUMMARY (all occlusion combinations)",
        {m: results[m]["overall"] for m in methods},
        methods,
    )

    combos = sorted(
        {
            combo
            for m in methods
            for combo in results[m]["combos"]
        }
    )

    for combo in combos:

        n = results[methods[0]]["combo_n"].get(combo, 0)

        print_table(
            f"OCCLUSION (left/right) = {combo}   "
            f"[{n} episodes per method]",
            {
                m: results[m]["combos"][combo]
                for m in methods
                if combo in results[m]["combos"]
            },
            [m for m in methods if combo in results[m]["combos"]],
        )

    print("\nSettings:")
    print("  Scenario: acceleration only (both vehicles accelerate)")
    print("  Occlusion: random per side at every reset (partial/full)")
    print("  Distance mode:", args.distance_mode)
    print("  Episodes:", args.episodes)
    print("  Starting scenario seed:", args.seed)
    print("  Communication lambda:", args.communication_cost)
    print("  World model:", args.world_model)
    if PPO_POLICY in methods:
        print("  PPO model:", args.ppo_model)


def save_csv(results, args):

    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)

    rows = []

    for method in args.methods:

        entry = results[method]

        rows.append(
            {
                "scope": "overall",
                "method": method,
                "episodes": entry["overall_n"],
                **entry["overall"],
            }
        )

        for combo, summary in entry["combos"].items():

            rows.append(
                {
                    "scope": f"occlusion {combo}",
                    "method": method,
                    "episodes": entry["combo_n"][combo],
                    **summary,
                }
            )

    with open(path, "w", newline="") as file:

        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))

        writer.writeheader()
        writer.writerows(rows)

    print("\nSaved results to:", path)


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    # Defaults match scripts/evaluate_baselines.py.
    parser.add_argument(
        "--world-model",
        default="models/driving_world_model_final_2k.pt",
    )
    parser.add_argument(
        "--ppo-model",
        default="models/request_policy_lambda5p0_seed0.zip",
    )
    parser.add_argument("--episodes", type=int, default=500)
    parser.add_argument("--seed", type=int, default=50000)
    parser.add_argument("--random-seed", type=int, default=12345)
    parser.add_argument("--communication-cost", type=float, default=5.0)
    parser.add_argument("--planning-horizon", type=int, default=6)
    parser.add_argument("--planner-gamma", type=float, default=0.99)
    parser.add_argument("--max-decisions", type=int, default=30)
    parser.add_argument("--success-reward", type=float, default=100.0)
    parser.add_argument("--collision-penalty", type=float, default=100.0)
    parser.add_argument("--timeout-penalty", type=float, default=30.0)

    # New options.
    parser.add_argument(
        "--methods",
        nargs="+",
        default=list(METHODS),
        help="Subset of: " + " ".join(METHODS),
    )
    parser.add_argument(
        "--distance-mode",
        choices=["baseline", "close_far"],
        default="baseline",
        help="baseline = same start distances as the baseline env; "
        "close_far = sample each side as close or far every reset.",
    )
    parser.add_argument(
        "--output",
        default="results/acceleration_baselines.csv",
    )

    args = parser.parse_args()

    unknown = [m for m in args.methods if m not in METHODS]

    if unknown:
        raise SystemExit(
            f"Unknown methods: {unknown}. Choose from: {list(METHODS)}"
        )

    ppo_model = None

    if PPO_POLICY in args.methods:

        try:
            from stable_baselines3 import PPO
        except ImportError as error:
            raise SystemExit(
                "Install Stable-Baselines3 first:\n"
                "pip install stable-baselines3"
            ) from error

        print("\nLoading PPO:", args.ppo_model)

        ppo_model = PPO.load(args.ppo_model)

        action_count = getattr(ppo_model.action_space, "n", None)

        if action_count != 5:
            raise SystemExit(
                f"This PPO model has {action_count} actions, but the "
                "current environment uses 5 (none, left/right x "
                "behavior/state). Retrain the request policy first."
            )

        print("Loaded.")

    print("\nAcceleration-only evaluation:")
    print("  Both vehicles accelerate in every episode.")
    print("  Occlusion (partial/full) is sampled per side at every reset.")
    print("  Same rewards, costs, world model and MPC as the baseline.")

    results = {}

    for method in args.methods:

        results[method] = evaluate_method(
            method=method,
            args=args,
            ppo_model=ppo_model,
        )

    print_all(results, args)

    save_csv(results, args)


if __name__ == "__main__":
    main()
