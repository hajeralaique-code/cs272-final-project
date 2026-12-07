# Communication-Efficient World Models for Connected Driving

CS 272 Final Project - Fall 2026

Kumari Shyama and Hajera Laique

## Overview

This project studies selective vehicle-to-vehicle communication for autonomous driving under partial observability. We extend HighwayEnv with a T-intersection where an ego vehicle must complete a left turn across four traffic vehicles under partial or full occlusion.

The system combines a learned driving world model with Model Predictive Control (MPC) for WAIT/TURN decisions and a PPO request policy that learns when to communicate, which vehicle to ask, and whether to request behavior or state information.

The final communication policy has nine actions: no communication, or a behavior/state request from the left-front, left-rear, right-front, or right-rear traffic vehicle.

## Final Implementation

### Environment
`envs/intersection_env_four_car.py`

Implements the four-vehicle T-intersection, dynamic traffic behaviors, parked-vehicle occlusion, partial observability, and communication messages.

### Driving World Model
`scripts/train_driving_world_model_four_car.py`

Trains the age-aware driving world model used by MPC.

Trained model:
`models/driving_world_model_four_car_extended_age.pt`

### PPO Request Policy
`scripts/train_request_policy_four_car.py`

Trains the PPO communication policy over different communication costs $\lambda$.

Final trained policies:
`models/request_policy_four_car_extended_lambda*_seed*.zip`

### Evaluation
- `scripts/evaluate_four_car_baselines.py` — evaluates No Communication, Full Information, Random, Planning-Value, and PPO.
- `scripts/evaluate_four_car_lambda_sweep.py` — evaluates communication-cost settings.
- `scripts/run_four_car_lambda_sweep.py` — runs the multi-seed $\lambda$ experiments.

## Final Results and Raw Data

Final baseline results:
- `results/four_car_baseline_results.csv`
- `results/four_car_baseline_summary.csv`

Final communication-cost results:
- `results/four_car_final_lambda_evaluation.csv`
- `results/four_car_final_lambda_summary.csv`

Communication-performance figure:
- `results/communication_performance_tradeoff_plot.png`

The final PPO policy at $\lambda=5$ achieved **82.50 ± 0.50% task success** while using **0.84 ± 0.46 message units per episode**.

## Additional Robustness Experiment

We also evaluate the communication policy under a stricter acceleration and occlusion scenario. The pipeline remains same. Every environment rest dynamically chooses 1-2 cars to accelerate and with different occlusion levels on the left and right sides of the ego vehicle.

Relevant scripts:
- `scripts/accelerating_occlusion_scenario.py`
- `scripts/train_request_policy_accelerating_occlusion.py`
- `scripts/evaluate_accelerating_occlusion_baselines.py`
- `scripts/evaluate_accelerating_occlusion_lambda_sweep.py`
- `scripts/run_accelerating_occlusion_lambda_sweep.py`

Results:
- `results/accelerating_occlusion_lambda_results.csv`
- `results/accelerating_occlusion_lambda_summary.csv`
- `results/accelerating_occlusion_baselines.csv`
- `results/accelerating_occlusion_baselines_summary.csv`

## Running

Install dependencies:

```bash
pip install -r requirements.txt
```

Train the world model:

```bash
python scripts/train_driving_world_model_four_car.py
```

Train the request policy:

```bash
python scripts/train_request_policy_four_car.py
```

Evaluate the final baselines:

```bash
python scripts/evaluate_four_car_baselines.py
```
