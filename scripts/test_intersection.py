from envs.intersection_env import OccludedIntersectionEnv
import time


env = OccludedIntersectionEnv(render_mode="human")

obs, info = env.reset(seed=0)

print("=== CUSTOM ENVIRONMENT ===")
print("Observation shape:", obs.shape)

ego = env.controlled_vehicles[0]

print("\nEgo:")
print("position:", ego.position)
print("speed:", ego.speed)
print("route:", ego.route)

terminated = False
truncated = False
step = 0

while not (terminated or truncated):
    # For THIS visualization test only:
    # let HighwayEnv choose a neutral action
    action = env.action_space.sample()

    obs, reward, terminated, truncated, info = env.step(action)

    print(
        f"Step {step}:",
        f"position={ego.position}",
        f"speed={ego.speed:.2f}",
        f"reward={reward:.2f}",
    )

    step += 1
    time.sleep(0.1)

env.close()

print("Episode finished.")