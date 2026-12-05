import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

csv_path = Path("results") / "four_car_final_lambda_summary.csv"
df = pd.read_csv(csv_path)

df = df.sort_values("avg_message_units_mean")

colors = plt.cm.viridis(
    (df["lambda"] - df["lambda"].min()) /
    (df["lambda"].max() - df["lambda"].min())
)

fig, ax = plt.subplots(figsize=(5.6, 3.5))

ax.errorbar(
    df["avg_message_units_mean"],
    df["success_rate_mean"] * 100,
    yerr=df["success_rate_std"] * 100,
    fmt="none",
    ecolor="0.35",
    elinewidth=1.0,
    capsize=3,
    zorder=2,
)

ax.scatter(
    df["avg_message_units_mean"],
    df["success_rate_mean"] * 100,
    c=colors,
    s=65,
    edgecolors="black",
    linewidths=0.6,
    zorder=3,
)

label_offsets = {
    0.2: (7, 7),
    1.0: (7, -14),
    3.0: (7, 7),
    5.0: (7, 7),
    8.0: (7, -14),
}

for _, row in df.iterrows():
    dx, dy = label_offsets[float(row["lambda"])]
    ax.annotate(
        rf"$\lambda={row['lambda']:g}$",
        (
            row["avg_message_units_mean"],
            row["success_rate_mean"] * 100,
        ),
        xytext=(dx, dy),
        textcoords="offset points",
        fontsize=9,
        bbox=dict(
            boxstyle="round,pad=0.18",
            facecolor="white",
            edgecolor="none",
            alpha=0.85,
        ),
    )

ax.set_xlabel("Average message units per episode", fontsize=10)
ax.set_ylabel("Task success rate (\%)", fontsize=10)

ax.set_xlim(0, 6.2)
ax.set_ylim(75.5, 86.5)

ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.45)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

plt.tight_layout()
plt.savefig("communication_tradeoff.pdf", bbox_inches="tight")
plt.savefig("communication_tradeoff.png", dpi=300, bbox_inches="tight")
plt.show()