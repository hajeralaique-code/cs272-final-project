import numpy as np
import matplotlib.pyplot as plt

# Communication-cost settings
lambdas = ["0.2", "1", "3", "5", "8"]

# Mean across seeds 0, 1, 2
initial_requests = [1.33, 1.16, 1.08, 0.86, 0.48]
refresh_requests = [5.17, 5.14, 2.80, 0.49, 0.18]

x = np.arange(len(lambdas))
width = 0.35

fig, ax = plt.subplots(figsize=(9, 5))

bars1 = ax.bar(
    x - width/2,
    initial_requests,
    width,
    label="Initial Requests"
)

bars2 = ax.bar(
    x + width/2,
    refresh_requests,
    width,
    label="Refresh Requests"
)

ax.set_xlabel("Communication Cost (λ)")
ax.set_ylabel("Average Requests per Episode")
ax.set_title("How Selective Is the PPO Policy?")
ax.set_xticks(x)
ax.set_xticklabels(lambdas)
ax.legend()

# Add values above bars
ax.bar_label(bars1, fmt="%.2f", padding=3)
ax.bar_label(bars2, fmt="%.2f", padding=3)

plt.tight_layout()
plt.savefig("ppo_request_selectivity.png", dpi=300, bbox_inches="tight")
plt.show()