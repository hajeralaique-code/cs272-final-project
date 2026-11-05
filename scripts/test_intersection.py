import time

from envs.intersection_env import OccludedIntersectionEnv


env = OccludedIntersectionEnv(
    render_mode="human"
)

_, info = env.reset(seed=0)

ego = env.controlled_vehicles[0]

terminated = False
truncated = False
step = 0

print("\n=== NO-COMMUNICATION BASELINE ===")

while not (terminated or truncated):

    # The ego can ONLY use its local observation.
    local_obs = env.observe_local()

    left_visible = bool(local_obs[1])
    right_visible = bool(local_obs[4])

    # Baseline driving policy:
    # visible traffic -> wait
    # no visible traffic -> go
    if left_visible or right_visible:
        action = 0
        decision = "WAIT"
    else:
        action = 2
        decision = "GO"

    _, reward, terminated, truncated, info = env.step(
        action
    )

    print(
        f"Step {step}: "
        f"decision={decision} | "
        f"local_obs={local_obs} | "
        f"reward={reward:.2f}"
    )

    step += 1

    time.sleep(0.25)


print("\n=== EPISODE FINISHED ===")
print("Crashed:", ego.crashed)
print("Final position:", ego.position)

env.close()