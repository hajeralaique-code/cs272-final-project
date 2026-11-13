# Communication-Efficient World Models for Connected Driving

**CS 272 Final Project — Fall 2026**

## Overview

This project studies communication-efficient cooperative sensing for autonomous driving.

We extend HighwayEnv with a partially observable T-intersection where an ego vehicle must safely make a left turn while approaching traffic may be partially or fully occluded by parked vehicles.

The ego vehicle does not automatically receive complete information about surrounding traffic. Instead, it maintains a persistent belief about the scene and can selectively request additional information from connected vehicles.

The main research question is:

> **Can an autonomous vehicle learn when, who, and what information to request while maintaining safe driving performance and reducing unnecessary communication?**

The project combines two learned components:

1. **Driving world model** — learns how the traffic scene evolves and is used by a model-predictive controller (MPC) to choose driving actions.
2. **Communication request policy** — a PPO policy that learns whether communication is necessary, which neighboring vehicle to query, and what type of information to request.

---

# System Overview

The complete decision process is:

```text
HighwayEnv Simulator
        |
        v
Local Partial Observation
        |
        v
Age-Aware Persistent Belief
        |
        v
PPO Communication Policy
        |
        +-----------------------------+
        |              |              |
       NONE        LEFT/RIGHT     LEFT/RIGHT
                   BEHAVIOR          STATE
        |              |              |
        +--------------+--------------+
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
                       v
                  WAIT / TURN
                       |
                       v
                Environment Step
```

The PPO policy never receives hidden simulator ground truth.

Information unavailable through local sensing remains unknown unless it has previously been observed or is explicitly obtained through communication.

---

# Environment

The main environment is implemented in:

```text
envs/intersection_env.py
```

It extends HighwayEnv with the custom T-intersection used throughout the project.

## Driving Task

The ego vehicle starts on the south approach of a T-intersection and must safely complete a left turn.

Traffic approaches from:

- the left;
- the right.

The driving planner chooses between:

```text
WAIT
TURN
```

Waiting has a time penalty, so simply waiting forever is not an effective strategy.

The ego must determine when a sufficiently safe gap exists to complete the turn.

---

# Traffic Variation

Approaching traffic is randomized so that the ego cannot solve the task using one fixed timing rule.

Each side independently varies in:

### Speed class

```text
slow
fast
```

### Behavior

```text
constant
accelerate
decelerate
```

### Occlusion

```text
partial
full
```

Traffic behavior affects how vehicle speed evolves over time.

For example:

```text
constant
    → approximately maintain speed

accelerate
    → increase speed while approaching

decelerate
    → decrease speed while approaching
```

Therefore, a vehicle's current position and speed do not necessarily completely determine what it will do next.

---

# Partial Observability

Parked vehicles near the intersection create different information conditions.

The purpose of partial observability is to make communication potentially valuable while ensuring that communication is not always necessary.

## Partial Occlusion

Under partial occlusion, the ego can locally observe the approaching vehicle's:

```text
position
speed
```

However, the vehicle's underlying behavior remains unknown:

```text
constant
accelerate
decelerate
```

Conceptually:

```text
PARTIAL OCCLUSION

position    = KNOWN
speed       = KNOWN
behavior    = UNKNOWN
```

The ego may therefore already possess enough kinematic information to drive safely without communication.

If behavior information would improve planning, it can request the cheaper semantic behavior message.

The policy is still allowed to request state information, but doing so may be redundant because position and speed are already locally available.

Importantly, this redundancy is **not hardcoded into the policy**. PPO must learn whether paying for the information is worthwhile.

## Full Occlusion

Under full occlusion, approaching traffic is initially hidden.

Conceptually:

```text
FULL OCCLUSION

position    = UNKNOWN
speed       = UNKNOWN
behavior    = UNKNOWN
```

The traffic vehicle eventually becomes locally observable when it emerges near the intersection.

Before that happens, communication can provide information that is unavailable through local sensing.

---

# Communication Model

Communication is selective and costly.

At every communication decision, PPO chooses one of five actions:

```text
0 = NONE
1 = LEFT_BEHAVIOR
2 = LEFT_STATE
3 = RIGHT_BEHAVIOR
4 = RIGHT_STATE
```

This means the learned policy jointly determines:

### When to communicate

```text
NONE
vs.
REQUEST
```

Repeated requests accumulate additional communication cost, so the policy also implicitly learns **how frequently to communicate**.

### Who to query

```text
LEFT
vs.
RIGHT
```

### What to request

```text
BEHAVIOR
vs.
STATE
```

The environment does not automatically choose the message type based on occlusion.

That choice belongs to PPO.

---

# Message Types

Two communication products are available.

## Behavior Message

A behavior request returns a semantic label:

```text
constant
accelerate
decelerate
```

It is intentionally compact and inexpensive.

Communication size:

```text
0.5 message units
```

## State Message

A state request returns:

```text
position
speed
```

It contains richer kinematic information and is more expensive.

Communication size:

```text
1.0 message unit
```

The communication penalty is:

```text
communication penalty
        =
communication-cost lambda
        ×
message units
```

For example, if:

```text
lambda = 5
```

then:

```text
BEHAVIOR request
0.5 × 5 = 2.5 cost

STATE request
1.0 × 5 = 5.0 cost
```

Making multiple requests causes these costs to accumulate.

This creates two communication tradeoffs simultaneously:

```text
How often should I communicate?

How much information should I purchase when I communicate?
```

---

# Why Message Type Is Learned

The communication protocol deliberately does not contain a rule such as:

```text
if partial:
    request behavior

if full:
    request state
```

Instead, both message types remain available.

For example, under partial occlusion:

```text
Local information:
position = known
speed = known
behavior = unknown
```

PPO could choose:

```text
NONE
BEHAVIOR
STATE
```

A STATE request may be redundant and expensive, while BEHAVIOR may provide useful new information for half the message cost.

The policy must discover this relationship through reward.

Under full occlusion:

```text
position = unknown
speed = unknown
behavior = unknown
```

PPO may decide that:

- no communication is necessary;
- cheap behavior information is sufficient;
- or richer state information is worth its larger cost.

This directly implements the project's central question of **when and what information should be requested**.

---

# Age-Aware Persistent Belief

The ego maintains a persistent belief rather than forgetting information after each decision.

This is important because communicated or locally observed information remains useful after the timestep in which it was acquired.

For example, suppose a state message reports:

```text
position = -40
speed = 8
```

Immediately afterward:

```text
state_known = 1
state_age = 0
```

After waiting:

```text
state_known = 1
state_age = 1
```

and later:

```text
state_known = 1
state_age = 2
```

The ego therefore distinguishes among:

- completely unknown information;
- newly acquired information;
- previously acquired information;
- increasingly stale information.

State and behavior maintain **separate ages**.

For example:

```text
state_known = 1
state_age = 5

behavior_known = 1
behavior_age = 1
```

means that the ego has relatively old kinematic information but comparatively fresh behavior information.

This allows PPO to potentially learn which information needs refreshing.

---

# 21-Dimensional Belief State

The world model operates on a 21-dimensional age-aware belief.

The belief contains ego information plus separate information for LEFT and RIGHT traffic.

Conceptually, each traffic side contains:

```text
occlusion
visibility

state_known
position
speed
state_age

behavior_known
behavior
behavior_age
```

The representation explicitly separates:

```text
state knowledge
```

from:

```text
behavior knowledge
```

This is important because communication can now independently acquire either type.

---

# Initial and Refresh Requests

The system distinguishes between obtaining information for the first time and refreshing information that is already stored.

## Initial Request

Example:

```text
state_known = 0
        |
        | STATE request
        v
state_known = 1
state_age = 0
```

or:

```text
behavior_known = 0
        |
        | BEHAVIOR request
        v
behavior_known = 1
behavior_age = 0
```

## Refresh Request

Suppose:

```text
state_known = 1
state_age = 5
```

A new STATE request produces:

```text
state_known = 1
state_age = 0
```

The same mechanism exists independently for behavior.

This makes it possible to analyze whether the learned policy efficiently reuses stored information or repeatedly pays to refresh it.

---

# Driving World Model

The driving world model is trained by:

```text
scripts/train_driving_world_model.py
```

The world model predicts:

```text
current belief
      +
driving action
      |
      v
LEARNED WORLD MODEL
      |
      +--> next belief/state change
      +--> driving reward
      +--> terminal outcome
```

The driving action is:

```text
WAIT
or
TURN
```

The world model is trained using transitions collected from the real HighwayEnv-based simulator.

It learns across variation in:

- traffic speed;
- traffic behavior;
- partial/full occlusion;
- local visibility;
- state knowledge;
- behavior knowledge;
- state age;
- behavior age;
- WAIT/TURN actions.

---

# Independent Information Training

Because PPO can independently request STATE or BEHAVIOR, the world model must understand beliefs containing different combinations of information.

Each traffic side can conceptually be in one of four communicated-information states:

```text
NONE
BEHAVIOR
STATE
STATE + BEHAVIOR
```

Across LEFT and RIGHT, the training procedure covers the resulting information combinations.

Examples include:

```text
LEFT state known
RIGHT unknown
```

```text
LEFT behavior known
RIGHT state known
```

```text
LEFT state + behavior known
RIGHT behavior known
```

```text
both sides unknown
```

This prevents the world model from assuming that a particular message type must correspond to a particular occlusion condition.

---

# Model-Predictive Control

Driving decisions are made using Model-Predictive Control (MPC).

Relevant code includes:

```text
scripts/evaluate_driving_mpc.py
```

and the planner used by:

```text
scripts/train_request_policy.py
```

The planner considers candidate plans such as:

```text
TURN

WAIT → TURN

WAIT → WAIT → TURN

WAIT → WAIT → WAIT → TURN

...
```

Rather than testing these plans in the real environment, MPC rolls them forward using the learned world model.

Each candidate receives a predicted return.

The planner chooses the candidate with the highest predicted return and executes only the first real driving action.

Then the process repeats using the updated belief.

This is a receding-horizon planning approach.

---

# PPO Communication Policy

The communication policy is implemented in:

```text
scripts/train_request_policy.py
```

It uses Proximal Policy Optimization (PPO).

The policy receives:

```text
21-D age-aware belief
+
previous communication action
+
world-model planner features
```

The action space is:

```text
NONE
LEFT_BEHAVIOR
LEFT_STATE
RIGHT_BEHAVIOR
RIGHT_STATE
```

The policy does **not** receive hidden simulator ground truth.

There is no hardcoded:

```text
if hidden → request

if partial → behavior

if full → state

if old → refresh

if TTC is small → request
```

Instead, communication behavior is learned from the final reward.

---

# PPO Reward

Communication cost is paid immediately when a request is made.

The policy then receives the consequences of the real driving outcome.

Conceptually:

```text
reward
=
driving outcome
-
communication cost
-
waiting cost
```

Successful driving is rewarded.

Collisions are strongly penalized.

Waiting incurs a smaller time penalty.

Communication incurs:

```text
lambda × message units
```

Therefore PPO must balance:

```text
SAFETY
    vs.
WAITING
    vs.
COMMUNICATION
```

---

# Planning Value of Communication

The repository includes:

```text
scripts/diagnose_request_value.py
```

This diagnostic asks:

> How much could additional information improve the world-model planner's predicted driving plan?

Planning value is conceptually:

```text
value with additional information
-
value without additional information
```

The diagnostic can help determine whether communication changes:

- predicted driving return;
- the immediate WAIT/TURN decision;
- the preferred number of waits;
- which information source appears most valuable.

This is useful for understanding why the learned policy prefers particular requests.

---

# Communication Baselines

The main baseline evaluation is implemented in:

```text
scripts/evaluate_baselines.py
```

The goal is to compare communication strategies while holding the driving system fixed.

All methods should use:

- the same environment;
- the same frozen driving world model;
- the same MPC planner;
- the same scenario seeds.

Only communication behavior changes.

## No Communication

Never requests information.

Purpose:

> Measure how well the vehicle can drive using only local sensing and persistent belief.

## Full Oracle

Provides complete fresh information.

Purpose:

> Provide an information-rich driving upper reference while representing a communication-heavy strategy.

## Random Communication

Chooses communication without using the learned PPO policy.

Purpose:

> Test whether simply sending messages is enough, or whether learned selection matters.

## PPO Request Policy

The proposed learned communication method.

It chooses among:

```text
NONE
LEFT_BEHAVIOR
LEFT_STATE
RIGHT_BEHAVIOR
RIGHT_STATE
```

## Plan-Value*

The project also uses a planning-value reference based on the world-model planner.

The `*` is important.

The current planning-value implementation may inspect the actual possible reply before deciding which communication action would be best.

It therefore has oracle information during request selection.

For that reason, `PLAN-VALUE*` should be interpreted as an **oracle/reference policy**, not a deployable communication policy.

---

# Communication-Cost Experiments

The communication tradeoff is evaluated across multiple values of:

```text
lambda
```

where larger lambda makes communication more expensive.

The experiment runner is:

```text
scripts/run_lambda_sweep.py
```

The sweep supports:

- multiple communication costs;
- multiple PPO training seeds;
- automatic policy training;
- automatic evaluation;
- CSV result storage;
- saving completed runs incrementally.

The final experiment is intended to answer:

> As communication becomes more expensive, does PPO learn to communicate less or choose cheaper information while maintaining useful driving performance?

---

# Evaluation Metrics

Driving metrics include:

```text
success rate
collision rate
timeout rate
episode return
waiting decisions
```

Communication metrics include:

```text
requests per episode
NONE actions
LEFT requests
RIGHT requests
initial requests
refresh requests
message units
communication cost
```

With the learned message-type action space, communication behavior can additionally be analyzed by:

```text
BEHAVIOR requests
STATE requests
```

The most important result is not simply minimizing messages.

The objective is to obtain **better driving performance for a given communication budget**.

---

# Multi-Seed Evaluation

Final experiments are run across multiple PPO random seeds.

This is important because reinforcement-learning performance can vary between training runs.

Results should therefore be summarized using statistics such as:

```text
mean
standard deviation
```

rather than drawing conclusions from one trained PPO checkpoint.

---

# Raw Experimental Data

Experiment results are stored under:

```text
results/
```

The final multi-cost/multi-seed experiment CSV is generated by:

```text
scripts/run_lambda_sweep.py
```

Raw experimental data is kept separate from trained model checkpoints so results can be analyzed without rerunning every training job.

---

# Trained Models

Trained checkpoints are stored under:

```text
models/
```

The project uses two major learned components:

```text
Driving world model
PPO communication policy
```

The exact final checkpoint filenames should correspond to the models used for the final reported experiments.

Intermediate and smoke-test checkpoints are development artifacts and should not be interpreted as final experimental models.

---

# Repository Structure

```text
cs272-final-project/
|
├── envs/
│   ├── __init__.py
│   └── intersection_env.py
│
├── models/
│   ├── <final driving world model>
│   └── <representative final PPO request policy>
│
├── results/
│   └── <final multi-seed experiment data>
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

## `envs/intersection_env.py`

The main custom HighwayEnv environment.

Contains:

- T-intersection construction;
- ego vehicle setup;
- approaching traffic generation;
- slow/fast traffic;
- constant/accelerate/decelerate behavior;
- parked obstruction vehicles;
- partial/full sensing logic;
- local observations;
- truthful communication replies;
- behavior/state message generation;
- message-size definitions.

This is the primary environment implementation.

## `scripts/test_intersection.py`

Basic environment sanity testing.

Used to verify that the custom intersection initializes and executes correctly.

## `scripts/train_driving_world_model.py`

Collects age-aware persistent-belief transitions and trains the driving world model.

It trains the model across independent combinations of STATE and BEHAVIOR information.

This is the primary world-model training script.

## `scripts/evaluate_driving_mpc.py`

Evaluates model-based WAIT/TURN planning using the learned world model.

This is the main driving-planner evaluation script.

## `scripts/train_request_policy.py`

Trains the PPO communication policy.

PPO chooses:

```text
NONE
LEFT_BEHAVIOR
LEFT_STATE
RIGHT_BEHAVIOR
RIGHT_STATE
```

This is the primary communication-agent training script.

## `scripts/diagnose_request_value.py`

Analyzes the planning value of additional information.

Used to understand when communication could meaningfully change the world-model planner's decision.

## `scripts/evaluate_baselines.py`

Evaluates the project's communication baselines under a common driving setup.

This is the primary baseline evaluation script.

## `scripts/run_lambda_sweep.py`

Runs communication-cost experiments across multiple lambda values and PPO seeds.

Automatically trains policies, evaluates them, and stores metrics in CSV format.

This is the main final experiment runner.

## `.gitignore`

Prevents temporary files, experimental checkpoints, caches, and other unwanted generated artifacts from being committed accidentally.

## `requirements.txt`

Lists the Python dependencies required to run the project.

---

# Project Requirements Mapping

| Project requirement | Implementation |
|---|---|
| Extend HighwayEnv | `envs/intersection_env.py` |
| Partial observability | Partial/full sensing in `intersection_env.py` |
| Dynamic traffic behavior | Constant/accelerate/decelerate traffic |
| Driving world model | `scripts/train_driving_world_model.py` |
| Model-based driving | Learned world model + MPC |
| Request-policy RL | PPO in `scripts/train_request_policy.py` |
| Learn when to request | `NONE` versus request actions |
| Learn who to request | LEFT versus RIGHT |
| Learn what to request | BEHAVIOR versus STATE |
| Different message costs | 0.5 behavior units / 1.0 state unit |
| Persistent information | 21-D age-aware belief |
| Communication refresh | Separate state/behavior ages |
| No-communication baseline | `scripts/evaluate_baselines.py` |
| Full-information reference | `scripts/evaluate_baselines.py` |
| Random communication | `scripts/evaluate_baselines.py` |
| Planning-value reference | `scripts/diagnose_request_value.py` |
| Communication-cost sweep | `scripts/run_lambda_sweep.py` |
| Multiple random seeds | `scripts/run_lambda_sweep.py` |
| Raw experimental data | `results/` |
| Trained models | `models/` |

---

# Summary

The repository implements a selective-communication autonomous-driving pipeline:

```text
PARTIALLY OBSERVABLE
HIGHWAYENV SCENARIO
        |
        v
LOCAL KINEMATIC SENSING
        |
        v
AGE-AWARE PERSISTENT BELIEF
        |
        v
PPO COMMUNICATION POLICY
        |
        |---- NONE
        |---- LEFT_BEHAVIOR
        |---- LEFT_STATE
        |---- RIGHT_BEHAVIOR
        |---- RIGHT_STATE
        |
        v
UPDATED BELIEF
        |
        v
LEARNED WORLD MODEL
        |
        v
MPC PLANNER
        |
        v
WAIT / TURN
```

The world model predicts how the road scene evolves.

MPC uses those predictions to choose driving actions.

PPO learns whether additional information is worth its communication cost, which vehicle should be queried, and whether inexpensive semantic behavior information or richer kinematic state information is needed.

Together, these components allow the project to study communication-efficient cooperative sensing under partial observability, stale information, dynamic traffic behavior, and limited communication resources.
