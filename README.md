# Communication-Efficient World Models for Connected Driving

CS 272 Final Project — Fall 2026

## Overview

This project studies **communication-efficient cooperative sensing for autonomous driving**.

We extend HighwayEnv with a partially observable T-intersection where an ego vehicle must safely make a left turn while approaching traffic may be hidden by parked vehicles.

The ego vehicle does not automatically receive complete information about the road. Instead, it must decide whether its current local information is sufficient or whether it should request additional information from connected vehicles.

The main research question is:

> **Can an autonomous vehicle learn when and what information to request while maintaining safe driving performance and reducing unnecessary communication?**

The project combines two learned components:

1. **Driving world model** — learns how the traffic scene evolves and is used by a model-predictive controller (MPC) to choose driving actions.
2. **Request policy** — a PPO policy that learns whether to request information from the left, request information from the right, or make no request.

---

# System Overview

The complete decision process is:

```text id="20woxj"
HighwayEnv Simulator
        |
        v
Local Partial Observation
        |
        v
Age-Aware Persistent Belief
        |
        v
PPO Request Policy
   /     |      \
NONE   LEFT   RIGHT
   \     |      /
    Communication
        Reply
          |
          v
   Updated Belief
          |
          v
 Learned World Model
          |
          v
     MPC Planner
          |
      WAIT / TURN
          |
          v
  Environment Step
```

The communication policy does not receive hidden simulator state. Information that is not locally visible must either remain unknown or be obtained through communication.

---

# Environment

The main environment is implemented in:

```text id="8bqruw"
envs/intersection_env.py
```

It extends HighwayEnv with the custom intersection scenario used by the project.

## Driving Task

The ego vehicle approaches a T-intersection and must safely complete a left turn.

The driving actions used by the planner are:

```text id="5gtmbp"
WAIT
TURN
```

Traffic approaches the intersection from both the left and right.

The ego must determine when there is a sufficiently safe gap to turn.

Waiting has a cost, so the ego should not simply wait indefinitely.

---

# Partial Observability

Parked vehicles near the intersection obstruct the ego vehicle's view of approaching traffic.

The environment includes different levels of occlusion so that communication is not equally useful in every scenario.

## Partial Occlusion

Under partial occlusion, the ego has limited visibility of the approaching road.

A vehicle that is initially hidden may eventually become locally visible as the scene evolves.

In this condition, communication can provide semantic behavior information such as:

```text id="skt8cc"
constant
accelerate
decelerate
```

Because the ego may eventually obtain vehicle-state information through local sensing, requesting communication is not always necessary.

## Full Occlusion

Under full occlusion, the approaching traffic is hidden from the ego's local observation.

Communication can provide richer state information such as:

```text id="dtxmga"
position
speed
```

The difference between partial and full occlusion creates different communication needs.

---

# Traffic Variation

Approaching traffic is randomized to prevent the ego vehicle from learning one fixed turning rule.

Traffic includes different:

### Speed classes

```text id="ovj00w"
slow
fast
```

### Behaviors

```text id="1dczve"
constant
accelerate
decelerate
```

### Occlusion conditions

```text id="thaqmc"
partial
full
```

As a result, the safety of a turn depends on the current traffic situation rather than only on elapsed time.

---

# Age-Aware Persistent Belief

The ego maintains an **age-aware persistent belief** about traffic.

This is important because information should not disappear immediately after it is observed or communicated.

For example, suppose the ego requests information about a hidden left vehicle and receives:

```text id="5dsv71"
position = -40
speed = 8
```

Immediately after receiving the message:

```text id="ht3sco"
state_known = 1
state_age = 0
```

If the ego waits without requesting another message, the information remains in memory but becomes older:

```text id="x2hq43"
state_age = 1
```

and later:

```text id="z00qz5"
state_age = 2
```

The system can therefore distinguish between:

- completely unknown information;
- fresh information;
- previously observed information;
- increasingly stale information.

State information and behavior information maintain separate age values.

The final world-model belief contains 21 dimensions representing information about the ego vehicle and the traffic on both sides of the intersection.

Conceptually, each side contains information such as:

```text id="68is07"
occlusion
visibility
state known
position
speed
state age
behavior known
behavior
behavior age
```

---

# Why Persistent Belief Is Important

Without persistent belief, communication would only be useful during the exact timestep in which the message was received.

The policy might then be forced into behavior such as:

```text id="tkcajp"
REQUEST_LEFT
WAIT
REQUEST_LEFT
WAIT
REQUEST_LEFT
```

because previously received information would be forgotten.

Instead, persistent belief allows the policy to reuse information:

```text id="2pcz6i"
REQUEST_LEFT
WAIT
NONE
WAIT
NONE
```

The communication policy can therefore learn whether it needs:

- an initial request;
- no new information;
- or a refresh of previously acquired information.

Local sensing can also refresh information without communication when an approaching vehicle becomes visible.

---

# Driving World Model

The final world-model training code is:

```text id="93luef"
scripts/train_driving_world_model.py
```

This script collects age-aware persistent-belief transitions from the environment and trains the driving world model.

The world model learns a relationship of the form:

```text id="3hxnb4"
current belief
      +
driving action
      |
      v
 learned world model
      |
      +--> predicted next state
      +--> predicted reward
      +--> predicted terminal outcome
```

The world model must learn how traffic evolves under different:

- speeds;
- behaviors;
- visibility conditions;
- information conditions;
- information ages.

The final trained world model is stored in:

```text id="vx0dlr"
models/driving_world_model_age_2k.pt
```

This model is frozen when training and evaluating the final communication policy.

---

# Model-Predictive Control

The driving planner uses **Model-Predictive Control (MPC)** with the learned world model.

The relevant evaluation code is:

```text id="wrc0d8"
scripts/evaluate_driving_mpc.py
```

The planner considers candidate driving plans such as:

```text id="mm3byv"
TURN

WAIT -> TURN

WAIT -> WAIT -> TURN

WAIT -> WAIT -> WAIT -> TURN
```

Instead of executing these candidate plans in the real environment, it predicts their outcomes using the learned world model.

The planner selects the candidate with the highest predicted return and executes only its first action.

At the next decision step, planning is performed again using the updated belief.

---

# Communication Request Policy

The communication policy is implemented and trained in:

```text id="1ufb4w"
scripts/train_request_policy.py
```

The request policy uses **Proximal Policy Optimization (PPO)**.

Its action space is:

```text id="ufr11f"
0 = NONE
1 = REQUEST_LEFT
2 = REQUEST_RIGHT
```

`NONE` means the ego continues using its current local observation and persistent belief without paying for additional communication.

`REQUEST_LEFT` requests information associated with traffic approaching from the left.

`REQUEST_RIGHT` requests information associated with traffic approaching from the right.

There is no hardcoded rule that determines when communication must occur.

The policy learns request behavior from reward.

---

# Communication Cost

Every communication request has a cost.

The cost represents the bandwidth, latency, or communication resources required to obtain additional information.

Different message types can contain different amounts of information.

A small semantic behavior message is treated as cheaper than a richer state message.

Conceptually:

```text id="3i91zj"
communication penalty
      =
communication cost
      x
message-size multiplier
```

This prevents requesting information at every decision from automatically becoming the best strategy.

The policy must instead learn whether the expected benefit of additional information is worth its cost.

---

# Initial and Refresh Requests

The project distinguishes between **initial requests** and **refresh requests**.

## Initial Request

An initial request obtains information that the ego does not currently know.

Example:

```text id="7gq6ab"
UNKNOWN
   |
REQUEST
   |
KNOWN
age = 0
```

## Refresh Request

A refresh request updates information that is already stored in the persistent belief but has become older.

Example:

```text id="wcmg2h"
KNOWN
age = 4
   |
REQUEST
   |
UPDATED
age = 0
```

This distinction helps determine whether a policy is efficiently reusing previously obtained information or repeatedly requesting the same information.

---

# Planning Value of Communication

The project also includes an analytic planning-value diagnostic:

```text id="up1rlj"
scripts/diagnose_request_value.py
```

The idea is to ask:

> **How much would additional information improve the driving planner's predicted plan?**

The diagnostic compares planning under:

```text id="4sm84b"
LOCAL
LEFT
RIGHT
BOTH
```

For example, if the planner predicts a poor outcome using only local information but predicts a much safer plan after receiving LEFT information, then LEFT has high planning value.

This analysis helps determine whether communication can meaningfully change:

- predicted return;
- the immediate WAIT/TURN decision;
- the preferred amount of waiting.

It is also useful for understanding why one side may be requested more frequently than the other.

---

# Communication Baselines

The main communication evaluation is implemented in:

```text id="7iyud7"
scripts/evaluate_baselines.py
```

The script compares several communication strategies while keeping the driving system fixed.

All methods use:

- the same environment;
- the same frozen driving world model;
- the same MPC planner;
- the same sequence of scenario seeds.

Only communication behavior changes.

## No Communication

Never requests information.

This measures how well the driving system performs using local information alone.

## Full Oracle

Receives complete fresh information about both sides at every decision.

This provides an information-rich driving reference but represents the worst communication case.

## Random Request

Requests information randomly.

This tests whether simply communicating occasionally is enough or whether learned request selection matters.

## PPO Request Policy

Uses the learned PPO policy to select:

```text id="cx5fy4"
NONE
LEFT
RIGHT
```

This is the primary learned communication method.

## Plan-Value*

The Plan-Value reference uses the world-model planner to compare the value of:

```text id="hr5e1c"
NONE
LEFT
RIGHT
```

The idea is approximately:

```text id="yuh1gr"
request value
=
planning value with information
-
planning value without information
-
communication cost
```

The current implementation is labeled `PLAN-VALUE*` because it can inspect the possible actual reply before choosing which request would be most useful.

It should therefore be interpreted as an **oracle planning-value reference**, rather than a deployable communication policy.

---

# Communication-Cost Experiments

The final communication-cost experiments are automated by:

```text id="p1ghay"
scripts/run_lambda_sweep.py
```

This script trains and evaluates request policies across multiple communication costs and random seeds.

It supports:

- multiple communication-cost values;
- multiple PPO training seeds;
- automatic PPO training;
- automatic evaluation;
- CSV result storage;
- saving after each completed experiment;
- resuming an interrupted sweep.

Resume support prevents already completed configurations from being unnecessarily retrained.

---

# Raw Experimental Data

The main raw experiment file is:

```text id="vq6yge"
results/lambda_sweep_raw.csv
```

This contains the results from the final multi-cost, multi-seed PPO experiments.

The raw data is stored separately from the trained models so results can be analyzed without rerunning every PPO training job.

---

# Trained Models

The final repository includes two trained models.

## Driving World Model

```text id="r4m7ga"
models/driving_world_model_age_2k.pt
```

This is the final age-aware driving world model used by MPC.

## Request Policy

```text id="qwx44a"
models/request_policy_final.zip
```

This is a representative trained PPO communication policy.

It is included so the learned request behavior can be loaded without retraining PPO.

The final experimental conclusions should be based on the multi-seed raw results rather than only this single representative checkpoint.

---

# Repository Structure

```text id="8qz5dp"
cs272-final-project/
|
├── envs/
│   ├── __init__.py
│   └── intersection_env.py
│
├── models/
│   ├── driving_world_model_age_2k.pt
│   └── request_policy_final.zip
│
├── results/
│   └── lambda_sweep_raw.csv
│
├── scripts/
│   ├── test_intersection.py
│   ├── train_driving_world_model.py
│   ├── evaluate_driving_mpc.py
│   ├── train_request_policy.py
│   ├── diagnose_request_value.py
│   ├── evaluate_baselines.py
│   └── run_lambda_sweep.py
│
├── .gitignore
├── README.md
└── requirements.txt
```

---

# File-by-File Guide

## `envs/__init__.py`

Makes the custom environment directory importable as a Python package.

---

## `envs/intersection_env.py`

The main custom HighwayEnv environment.

Contains the intersection scenario, traffic generation, occlusion logic, local observations, traffic behavior, and communication-message generation.

This is the primary **environment code** for the project.

---

## `scripts/test_intersection.py`

Basic sanity test for the custom environment.

Used to verify that the intersection can initialize and execute correctly.

---

## `scripts/train_driving_world_model.py`

Collects age-aware persistent-belief data and trains the learned driving world model.

This is the primary **world-model training code**.

---

## `scripts/evaluate_driving_mpc.py`

Loads the learned driving world model and evaluates MPC-based WAIT/TURN planning.

This is the primary **model-based driving evaluation code**.

---

## `scripts/train_request_policy.py`

Trains the PPO communication policy that chooses `NONE`, `REQUEST_LEFT`, or `REQUEST_RIGHT`.

This is the primary **communication-agent training code**.

---

## `scripts/diagnose_request_value.py`

Analyzes the planning value of LEFT and RIGHT information.

Used to understand whether additional communication would meaningfully change the learned planner's decisions.

---

## `scripts/evaluate_baselines.py`

Evaluates No Communication, Full Oracle, Random Request, PPO, and Plan-Value communication strategies under a common driving setup.

This is the primary **baseline evaluation code**.

---

## `scripts/run_lambda_sweep.py`

Runs the multi-cost and multi-seed PPO experiment.

Automatically trains policies, evaluates them, and stores the resulting metrics in CSV format.

This is the primary **final experiment runner**.

---

## `models/driving_world_model_age_2k.pt`

Final trained age-aware driving world model.

---

## `models/request_policy_final.zip`

Representative trained PPO request policy.

---

## `results/lambda_sweep_raw.csv`

Raw multi-seed communication-cost experiment results.

---

## `.gitignore`

Prevents temporary files, generated checkpoints, and other experiment artifacts from being unintentionally committed.

---

## `requirements.txt`

Lists the Python dependencies required to run the project.

---

# Running the Main Components

## Test the Environment

```bash id="vxvwo1"
python scripts/test_intersection.py
```

## Evaluate the Driving Planner

```bash id="s7m1n7"
python scripts/evaluate_driving_mpc.py \
  --model models/driving_world_model_age_2k.pt
```

## Evaluate Communication Baselines

```bash id="35fl8e"
python scripts/evaluate_baselines.py \
  --world-model models/driving_world_model_age_2k.pt \
  --ppo-model models/request_policy_final.zip \
  --episodes 500 \
  --communication-cost 5.0
```

## Run the Communication-Cost Sweep

```bash id="j6nzyx"
python scripts/run_lambda_sweep.py \
  --lambdas 0.2 1.0 3.0 5.0 8.0 \
  --seeds 0 1 2 \
  --timesteps 20000 \
  --eval-episodes 500 \
  --output results/lambda_sweep_raw.csv
```

---

# Project Components and Assignment Requirements

The repository is organized around the major project requirements.

| Project requirement | Implementation |
|---|---|
| Extend HighwayEnv | `envs/intersection_env.py` |
| Partial observability | Occlusion and local-observation logic in the environment |
| Driving world model | `scripts/train_driving_world_model.py` |
| Trained driving model | `models/driving_world_model_age_2k.pt` |
| Model-based driving planner | `scripts/evaluate_driving_mpc.py` |
| Learned request policy | `scripts/train_request_policy.py` |
| Trained request policy | `models/request_policy_final.zip` |
| No-communication baseline | `scripts/evaluate_baselines.py` |
| Full-information baseline | `scripts/evaluate_baselines.py` |
| Random-request baseline | `scripts/evaluate_baselines.py` |
| Planning-value reference | `scripts/diagnose_request_value.py`, `scripts/evaluate_baselines.py` |
| Communication-cost sweep | `scripts/run_lambda_sweep.py` |
| Multiple training seeds | `scripts/run_lambda_sweep.py` |
| Raw experiment data | `results/lambda_sweep_raw.csv` |

---

# Summary

The repository implements a complete selective-communication driving pipeline:

```text id="r86zds"
PARTIALLY OBSERVABLE ENVIRONMENT
              |
              v
     AGE-AWARE BELIEF
              |
              v
      PPO COMMUNICATION
              |
              v
       WORLD MODEL
              |
              v
            MPC
              |
              v
        WAIT / TURN
```

The world model handles driving prediction, MPC handles driving decisions, and PPO learns whether additional information is worth requesting.

Together, these components allow the project to study the central question of **when and what an autonomous vehicle should communicate under limited visibility and communication cost**.
