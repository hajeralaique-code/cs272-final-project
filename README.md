# Communication-Efficient World Models for Connected Driving

CS 272 Final Project — Fall 2026

## Overview

This project studies communication-efficient cooperative sensing for autonomous driving under partial observability. We extend HighwayEnv with a T-intersection where an ego vehicle must safely complete a left turn while approaching traffic may be partially or fully occluded by parked vehicles.

The final environment contains four traffic vehicles: front and rear vehicles approaching from both the left and right. Traffic positions, speeds, behaviors, and occlusion conditions vary across episodes.

The system combines two learned components:

- **Driving world model:** predicts future traffic-state changes, driving rewards, and terminal outcomes.
- **PPO request policy:** learns when to communicate, which traffic vehicle to query, and whether to request behavior or state information.

Model Predictive Control (MPC) uses the learned world model to select the ego vehicle's driving action.

## System Overview

```text
HighwayEnv Four-Car Environment
          |
          v
Partial Local Observation
          |
          v
37-D Age-Aware Persistent Belief
          |
          v
PPO Communication Policy
          |
          |---- NONE
          |---- LEFT_FRONT_BEHAVIOR / STATE
          |---- LEFT_REAR_BEHAVIOR / STATE
          |---- RIGHT_FRONT_BEHAVIOR / STATE
          |---- RIGHT_REAR_BEHAVIOR / STATE
          |
          v
Updated Belief
          |
          v
Learned Driving World Model
          |
          v
MPC Planner
          |
          v
WAIT / TURN
          |
          v
Environment Step
```

The PPO policy controls communication only. Driving decisions are made by the learned world model and MPC planner.

## Environment

The final four-car environment is implemented in:

```text
envs/intersection_env_four_car.py
```

The ego vehicle approaches the intersection from the south and must complete a left turn across traffic.

Four traffic vehicles are modeled:

```text
left_front
left_rear
right_front
right_rear
```

Each traffic vehicle follows one of three behaviors:

```text
constant
accelerate
decelerate
```

Parked vehicles create partial or full occlusion.

Under **partial occlusion**, vehicle position and speed remain locally observable while behavior is hidden.

Under **full occlusion**, position, speed, and behavior are initially unavailable until the vehicle becomes locally visible.

## Communication Model

At each communication decision, PPO selects one of nine actions:

```text
0 = NONE

1 = LEFT_FRONT_BEHAVIOR
2 = LEFT_FRONT_STATE

3 = LEFT_REAR_BEHAVIOR
4 = LEFT_REAR_STATE

5 = RIGHT_FRONT_BEHAVIOR
6 = RIGHT_FRONT_STATE

7 = RIGHT_REAR_BEHAVIOR
8 = RIGHT_REAR_STATE
```

A **behavior request** provides the selected vehicle's semantic behavior:

```text
constant
accelerate
decelerate
```

Behavior messages cost:

```text
0.5 message units
```

A **state request** provides:

```text
position
speed
```

State messages cost:

```text
1.0 message unit
```

Communication is penalized according to:

```text
communication cost = lambda × message units
```

This allows PPO to learn both how often communication is worthwhile and what type of information is worth requesting.

## Age-Aware Belief

The ego maintains a 37-dimensional persistent belief rather than discarding information after each decision.

The belief contains ego and occlusion information together with information about all four traffic vehicles, including:

```text
visibility
state known / unknown
position
speed
state information age
behavior known / unknown
behavior
behavior information age
```

Previously obtained information remains in the belief while its age increases, allowing the system to distinguish fresh, stale, and unknown information.

## Driving World Model

The final world-model training script is:

```text
scripts/train_driving_world_model_four_car.py
```

The trained model is:

```text
models/driving_world_model_four_car_extended_age.pt
```

The world model receives the age-aware belief together with a driving action:

```text
WAIT
TURN
```

It predicts:

```text
continuous state changes
driving reward
terminal outcome
```

Knowledge flags, information ages, and other belief bookkeeping are updated deterministically.

Training data includes different traffic conditions, information states, occlusion conditions, and TURN attempts after different numbers of WAIT steps.

## Model-Predictive Driving

The MPC planner evaluates candidate plans consisting of zero or more WAIT actions followed by TURN.

For each candidate, the learned world model predicts future belief transitions and rewards. MPC computes the predicted discounted return, selects the maximum-return sequence, and executes only its first action.

Planning is repeated at the next decision using the updated belief.

## PPO Request Policy

The final four-car PPO training script is:

```text
scripts/train_request_policy_four_car.py
```

PPO observes the age-aware belief together with planner-related features and chooses one of the nine communication actions.

Communication occurs before MPC selects WAIT or TURN.

The PPO objective balances:

```text
driving outcome
waiting cost
communication cost
```

The world model remains frozen while the request policies are trained.

## Main Experiments

### Communication-Cost Sweep

Policies are evaluated over:

```text
lambda = {0.2, 1, 3, 5, 8}
```

using three random seeds:

```text
0, 1, 2
```

Final four-car PPO checkpoints are stored as:

```text
models/request_policy_four_car_extended_lambda*_seed*.zip
```

Relevant scripts:

```text
scripts/train_request_policy_four_car.py
scripts/evaluate_four_car_lambda_sweep.py
scripts/run_four_car_lambda_sweep.py
```

Final held-out results:

```text
results/four_car_final_lambda_evaluation.csv
results/four_car_final_lambda_summary.csv
```

### Communication Baselines

The final baseline evaluation is implemented in:

```text
scripts/evaluate_four_car_baselines.py
```

The evaluated communication strategies are:

- No Communication
- Full Information (Oracle)
- Random
- Planning-Value
- PPO

Final baseline data:

```text
results/four_car_baseline_results.csv
results/four_car_baseline_summary.csv
```

The methods use the same driving world model and MPC planner and differ in how communication decisions are made.

## Main Result

The final PPO policy at `lambda = 5` achieved:

```text
Task success:       82.50 ± 0.50 %
Collision rate:     16.83 ± 0.58 %
Requests/episode:    1.35 ± 0.91
Message units:       0.84 ± 0.46
```

For comparison:

```text
No Communication:
Task success:       67.67 ± 1.04 %

Full Information:
Task success:       81.00 ± 2.29 %
Message units:      33.84 ± 3.80
```

These results show that selective learned communication can maintain strong driving performance while using substantially less communication than continuously receiving complete information.

The communication-performance figure is stored at:

```text
results/communication_performance_tradeoff_plot.png
```

and generated using:

```text
scripts/communication_decision_tradeoff_plot.py
```

## Additional Four-Car Analysis

Additional diagnostic results include:

```text
results/four_car_extended_lambda5_collision_analysis.csv
results/four_car_extended_lambda5_collision_summary.csv

results/four_car_world_model_turn_summary.csv
results/four_car_world_model_turn_wait_summary.csv
```

Relevant analysis scripts include:

```text
scripts/analyze_four_car_policy_failures.py
scripts/analyze_four_car_world_model_turns.py
```

These files provide additional analysis of remaining policy failures and world-model TURN predictions.

## Acceleration and Occlusion Robustness Experiment

An additional experiment evaluates the approach under stricter acceleration and occlusion conditions.

Relevant scripts include:

```text
scripts/accelerating_occlusion_scenario.py
scripts/train_request_policy_accelerating_occlusion.py
scripts/evaluate_accelerating_occlusion_baselines.py
scripts/evaluate_accelerating_occlusion_lambda_sweep.py
scripts/run_accelerating_occlusion_lambda_sweep.py
scripts/render_accelerating_occlusion_episodes.py
```

Results are stored in:

```text
results/accelerating_occlusion_lambda_results.csv
results/accelerating_occlusion_lambda_summary.csv
results/acceleration_baselines.csv
```

This experiment is reported as an additional robustness evaluation rather than as the primary four-car experiment.

## Evaluation Metrics

Driving metrics include:

- task success rate
- collision rate
- timeout rate
- episode return
- waiting/decision count

Communication metrics include:

- requests per episode
- behavior requests
- state requests
- message units
- communication cost

The primary evaluation focuses on the tradeoff between driving performance and communication usage.

## Repository Structure

```text
cs272-final-project/
|
├── envs/
|   ├── __init__.py
|   └── intersection_env_four_car.py
|
├── models/
|   ├── driving_world_model_four_car_extended_age.pt
|   ├── request_policy_four_car_extended_lambda*_seed*.zip
|   └── acceleration/occlusion policy checkpoint(s)
|
├── results/
|   ├── four_car_baseline_results.csv
|   ├── four_car_baseline_summary.csv
|   ├── four_car_final_lambda_evaluation.csv
|   ├── four_car_final_lambda_summary.csv
|   ├── communication_performance_tradeoff_plot.png
|   └── acceleration/occlusion results
|
├── scripts/
|   ├── train_driving_world_model_four_car.py
|   ├── train_request_policy_four_car.py
|   ├── evaluate_four_car_baselines.py
|   ├── evaluate_four_car_lambda_sweep.py
|   ├── run_four_car_lambda_sweep.py
|   ├── analyze_four_car_policy_failures.py
|   ├── analyze_four_car_world_model_turns.py
|   └── acceleration/occlusion experiment scripts
|
├── README.md
├── requirements.txt
└── .gitignore
```

## Running the Project

Install dependencies:

```bash
pip install -r requirements.txt
```

Train the four-car driving world model:

```bash
python scripts/train_driving_world_model_four_car.py
```

Train a four-car PPO request policy:

```bash
python scripts/train_request_policy_four_car.py
```

Run the final four-car baseline evaluation:

```bash
python scripts/evaluate_four_car_baselines.py
```

Run the communication-cost experiments using the corresponding four-car evaluation and sweep scripts.

## Reproducibility

The repository contains:

- the final four-car HighwayEnv environment;
- world-model and PPO training code;
- trained model checkpoints;
- final held-out baseline results;
- multi-seed communication-cost results;
- additional diagnostic results;
- acceleration/occlusion robustness experiments.

The final reported four-car experiments use multiple random seeds and retain raw CSV results so reported means and standard deviations can be reproduced and inspected.
