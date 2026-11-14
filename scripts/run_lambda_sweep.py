import argparse
import csv
import re
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
TRAIN_SCRIPT = ROOT / "scripts" / "train_request_policy.py"

MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"

MODELS_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)


# ============================================================
# RUN COMMAND
# ============================================================

def run_command(command):
    print("\n" + "=" * 80)
    print("RUNNING:")
    print(" ".join(str(x) for x in command))
    print("=" * 80, flush=True)

    process = subprocess.run(
        command,
        cwd=ROOT,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )

    print(process.stdout)

    if process.returncode != 0:
        raise RuntimeError(
            f"Command failed with exit code {process.returncode}"
        )

    return process.stdout


# ============================================================
# PARSE TRAINING OUTPUT
# ============================================================

def extract(pattern, text, cast=float):
    match = re.search(pattern, text)

    if match is None:
        raise RuntimeError(
            f"Could not find expected output:\n{pattern}"
        )

    return cast(match.group(1))


def parse_summary(output):
    return {
        "success_rate": extract(
            r"Success rate:\s+([0-9.]+)%",
            output,
        ) / 100.0,

        "collision_rate": extract(
            r"Collision rate:\s+([0-9.]+)%",
            output,
        ) / 100.0,

        "timeout_rate": extract(
            r"Timeout rate:\s+([0-9.]+)%",
            output,
        ) / 100.0,

        "avg_requests": extract(
            r"Average requests:\s+([0-9.]+)",
            output,
        ),

        "avg_initial_requests": extract(
            r"Average initial requests:\s+([0-9.]+)",
            output,
        ),

        "avg_refresh_requests": extract(
            r"Average refresh requests:\s+([0-9.]+)",
            output,
        ),

        "avg_none_actions": extract(
            r"Average NONE actions:\s+([0-9.]+)",
            output,
        ),

        "avg_left_requests": extract(
            r"Average left requests:\s+([0-9.]+)",
            output,
        ),

        "avg_right_requests": extract(
            r"Average right requests:\s+([0-9.]+)",
            output,
        ),

        "avg_behavior_requests": extract(
            r"Average behavior requests:\s+([0-9.]+)",
            output,
        ),

        "avg_state_requests": extract(
            r"Average state requests:\s+([0-9.]+)",
            output,
        ),

        "avg_waits": extract(
            r"Average waits:\s+([0-9.]+)",
            output,
        ),

        "avg_decisions": extract(
            r"Average decisions:\s+([0-9.]+)",
            output,
        ),

        "avg_message_units": extract(
            r"Average message units:\s+([0-9.]+)",
            output,
        ),

        "avg_communication_cost": extract(
            r"Average communication cost:\s+([0-9.]+)",
            output,
        ),

        "avg_episode_reward": extract(
            r"Average PPO episode reward:\s+(-?[0-9.]+)",
            output,
        ),
    }


# ============================================================
# MODEL NAME
# ============================================================

def model_name(lam, seed):
    lam_string = str(lam).replace(".", "p")

    return (
        MODELS_DIR
        / f"request_policy_lambda{lam_string}_seed{seed}"
    )


# ============================================================
# RUN ONE TRAINING + EVALUATION
# ============================================================

def run_one(
    world_model,
    lam,
    seed,
    timesteps,
    eval_episodes,
):
    output_model = model_name(
        lam,
        seed,
    )

    command = [
        sys.executable,
        str(TRAIN_SCRIPT),

        "--world-model",
        str(world_model),

        "--timesteps",
        str(timesteps),

        "--eval-episodes",
        str(eval_episodes),

        "--verbose-eval-episodes",
        "0",

        "--communication-cost",
        str(lam),

        "--seed",
        str(seed),

        "--output-model",
        str(output_model),
    ]

    output = run_command(
        command
    )

    metrics = parse_summary(
        output
    )

    row = {
        "lambda": lam,
        "seed": seed,
        "timesteps": timesteps,
        "eval_episodes": eval_episodes,
        "model": str(
            output_model.relative_to(ROOT)
        ),
    }

    row.update(
        metrics
    )

    return row


# ============================================================
# CSV
# ============================================================

def write_csv(rows, output_path):
    if not rows:
        return

    with open(
        output_path,
        "w",
        newline="",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0].keys()),
        )

        writer.writeheader()
        writer.writerows(rows)


def load_existing_csv(output_path):
    """
    Load previously completed runs.

    This gives the sweep resume support.

    If the CSV does not exist, return an empty list.
    """

    if not output_path.exists():
        return []

    rows = []

    with open(
        output_path,
        "r",
        newline="",
    ) as file:
        reader = csv.DictReader(
            file
        )

        required_columns = {
            "lambda",
            "seed",
            "timesteps",
            "eval_episodes",
            "model",
            "success_rate",
            "collision_rate",
            "timeout_rate",
            "avg_requests",
            "avg_initial_requests",
            "avg_refresh_requests",
            "avg_none_actions",
            "avg_left_requests",
            "avg_right_requests",
            "avg_behavior_requests",
            "avg_state_requests",
            "avg_waits",
            "avg_decisions",
            "avg_message_units",
            "avg_communication_cost",
            "avg_episode_reward",
        }

        missing_columns = (
            required_columns
            - set(reader.fieldnames or [])
        )

        if missing_columns:
            missing = ", ".join(
                sorted(missing_columns)
            )

            raise RuntimeError(
                "Existing sweep CSV uses an older result schema. "
                f"Missing columns: {missing}. "
                "Use a new --output filename for the final 5-action "
                "message-choice sweep."
            )

        for row in reader:
            converted = {
                "lambda":
                    float(
                        row["lambda"]
                    ),

                "seed":
                    int(
                        row["seed"]
                    ),

                "timesteps":
                    int(
                        row["timesteps"]
                    ),

                "eval_episodes":
                    int(
                        row["eval_episodes"]
                    ),

                "model":
                    row["model"],

                "success_rate":
                    float(
                        row["success_rate"]
                    ),

                "collision_rate":
                    float(
                        row["collision_rate"]
                    ),

                "timeout_rate":
                    float(
                        row["timeout_rate"]
                    ),

                "avg_requests":
                    float(
                        row["avg_requests"]
                    ),

                "avg_initial_requests":
                    float(
                        row["avg_initial_requests"]
                    ),

                "avg_refresh_requests":
                    float(
                        row["avg_refresh_requests"]
                    ),

                "avg_none_actions":
                    float(
                        row["avg_none_actions"]
                    ),

                "avg_left_requests":
                    float(
                        row["avg_left_requests"]
                    ),

                "avg_right_requests":
                    float(
                        row["avg_right_requests"]
                    ),

                "avg_behavior_requests":
                    float(
                        row["avg_behavior_requests"]
                    ),

                "avg_state_requests":
                    float(
                        row["avg_state_requests"]
                    ),

                "avg_waits":
                    float(
                        row["avg_waits"]
                    ),

                "avg_decisions":
                    float(
                        row["avg_decisions"]
                    ),

                "avg_message_units":
                    float(
                        row["avg_message_units"]
                    ),

                "avg_communication_cost":
                    float(
                        row["avg_communication_cost"]
                    ),

                "avg_episode_reward":
                    float(
                        row["avg_episode_reward"]
                    ),
            }

            rows.append(
                converted
            )

    return rows


# ============================================================
# COMPLETED RUN KEY
# ============================================================

def run_key(
    lam,
    seed,
    timesteps,
    eval_episodes,
):
    """
    A run is considered completed only when all experiment
    settings match.

    This prevents a 512-step smoke test from being mistaken
    for a completed 20,000-step final run.
    """

    return (
        round(
            float(lam),
            10,
        ),
        int(seed),
        int(timesteps),
        int(eval_episodes),
    )


def completed_keys(rows):
    keys = set()

    for row in rows:
        keys.add(
            run_key(
                row["lambda"],
                row["seed"],
                row["timesteps"],
                row["eval_episodes"],
            )
        )

    return keys


# ============================================================
# PRINT SUMMARY
# ============================================================

def print_summary(rows):
    if not rows:
        return

    print("\n" + "=" * 120)
    print("LAMBDA SWEEP SUMMARY")
    print("=" * 120)

    print(
        f"{'LAMBDA':>8}"
        f"{'SEED':>8}"
        f"{'SUCCESS':>10}"
        f"{'COLL':>10}"
        f"{'REQ':>9}"
        f"{'NONE':>9}"
        f"{'LEFT':>9}"
        f"{'RIGHT':>9}"
        f"{'BEHAV':>9}"
        f"{'STATE':>9}"
        f"{'MSG':>9}"
        f"{'REWARD':>10}"
    )

    print("-" * 120)

    sorted_rows = sorted(
        rows,
        key=lambda row: (
            row["lambda"],
            row["seed"],
            row["timesteps"],
            row["eval_episodes"],
        ),
    )

    for row in sorted_rows:
        print(
            f"{row['lambda']:>8.2f}"
            f"{row['seed']:>8}"
            f"{row['success_rate']:>10.2%}"
            f"{row['collision_rate']:>10.2%}"
            f"{row['avg_requests']:>9.2f}"
            f"{row['avg_none_actions']:>9.2f}"
            f"{row['avg_left_requests']:>9.2f}"
            f"{row['avg_right_requests']:>9.2f}"
            f"{row['avg_behavior_requests']:>9.2f}"
            f"{row['avg_state_requests']:>9.2f}"
            f"{row['avg_message_units']:>9.2f}"
            f"{row['avg_episode_reward']:>10.2f}"
        )

    print("=" * 120)


# ============================================================
# MAIN
# ============================================================

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--world-model",
        default=(
            "models/"
            "driving_world_model_final_2k.pt"
        ),
    )

    parser.add_argument(
        "--lambdas",
        nargs="+",
        type=float,
        default=[
            0.2,
            1.0,
            3.0,
            5.0,
            8.0,
        ],
    )

    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=[
            0,
            1,
            2,
        ],
    )

    parser.add_argument(
        "--timesteps",
        type=int,
        default=20000,
    )

    parser.add_argument(
        "--eval-episodes",
        type=int,
        default=500,
    )

    parser.add_argument(
        "--output",
        default=(
            "results/"
            "lambda_sweep_final_message_choice.csv"
        ),
    )

    args = parser.parse_args()

    world_model = (
        ROOT
        / args.world_model
    )

    output_path = (
        ROOT
        / args.output
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    # ========================================================
    # LOAD COMPLETED RESULTS
    # ========================================================

    rows = load_existing_csv(
        output_path
    )

    done = completed_keys(
        rows
    )

    print("\nFINAL EXPERIMENT SETTINGS")
    print("-------------------------")
    print("World model:", world_model)
    print("Lambdas:", args.lambdas)
    print("Seeds:", args.seeds)
    print("Timesteps/model:", args.timesteps)
    print("Evaluation episodes/model:", args.eval_episodes)
    print("CSV:", output_path)

    total_runs = (
        len(args.lambdas)
        * len(args.seeds)
    )

    print(
        "Total requested PPO runs:",
        total_runs,
    )

    print(
        "Previously saved CSV rows:",
        len(rows),
    )

    # ========================================================
    # COUNT HOW MANY REQUESTED RUNS ARE ALREADY COMPLETE
    # ========================================================

    already_complete = 0

    for lam in args.lambdas:
        for seed in args.seeds:

            key = run_key(
                lam,
                seed,
                args.timesteps,
                args.eval_episodes,
            )

            if key in done:
                already_complete += 1

    print(
        "Requested runs already complete:",
        already_complete,
    )

    print(
        "Requested runs remaining:",
        total_runs - already_complete,
    )

    if rows:
        print(
            "\nExisting saved results:"
        )

        print_summary(
            rows
        )

    # ========================================================
    # RUN EXPERIMENTS
    # ========================================================

    run_number = 0

    for lam in args.lambdas:
        for seed in args.seeds:

            run_number += 1

            key = run_key(
                lam,
                seed,
                args.timesteps,
                args.eval_episodes,
            )

            print(
                f"\n\nRUN {run_number}/{total_runs}"
            )

            print(
                (
                    f"lambda={lam}, "
                    f"seed={seed}, "
                    f"timesteps={args.timesteps}, "
                    f"eval_episodes={args.eval_episodes}"
                )
            )

            # =================================================
            # RESUME / SKIP COMPLETED RUN
            # =================================================

            if key in done:

                print(
                    "STATUS: ALREADY COMPLETE — SKIPPING"
                )

                continue

            # =================================================
            # TRAIN + EVALUATE
            # =================================================

            row = run_one(
                world_model=world_model,
                lam=lam,
                seed=seed,
                timesteps=args.timesteps,
                eval_episodes=args.eval_episodes,
            )

            rows.append(
                row
            )

            done.add(
                key
            )

            # =================================================
            # SAVE IMMEDIATELY
            # =================================================

            write_csv(
                rows,
                output_path,
            )

            print(
                "\nSaved current results to:",
                output_path,
            )

            print_summary(
                rows
            )

    print(
        "\nAll requested experiments complete."
    )

    print(
        "Raw results:",
        output_path,
    )

    print_summary(
        rows
    )


if __name__ == "__main__":
    main()