import os
import pandas as pd
import matplotlib.pyplot as plt

RESULTS_CSV = os.path.join("results", "month2_active_learning_results.csv")
OUT_PLOT = os.path.join("results", "month2_learning_curves.png")


def main():
    df = pd.read_csv(RESULTS_CSV)
    categories = ["bottle", "metal_nut", "capsule"]

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(1, 3, figsize=(16, 5), sharey=False)

    for idx, category in enumerate(categories):
        ax = axes[idx]
        cat_df = df[df["Category"] == category]

        for strategy, color, marker in [
            ("Uncertainty Sampling", "#1f77b4", "o"),
            ("Random Sampling", "#ff7f0e", "s"),
        ]:
            sub = cat_df[cat_df["Strategy"] == strategy].sort_values("Budget_Ratio (%)")
            ax.plot(
                sub["Budget_Ratio (%)"],
                sub["Holdout_Image_AUROC (%)"],
                label=strategy,
                color=color,
                marker=marker,
                linewidth=2.3,
                markersize=7,
            )

        ax.set_title(f"Category: {category}", fontsize=12, fontweight="bold")
        ax.set_xlabel("Labeling Budget (%)", fontsize=10)
        if idx == 0:
            ax.set_ylabel("Hold-out Image AUROC (%)", fontsize=10)
        ax.set_xticks([0, 10, 25, 40])
        ax.legend(loc="lower right", fontsize=9)

    fig.suptitle(
        "Active Learning Performance Recovery (Uncertainty vs. Random Sampling)",
        fontsize=14,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    plt.savefig(OUT_PLOT, dpi=300, bbox_inches="tight")
    print(f"Learning curve plot saved to '{OUT_PLOT}'.")


if __name__ == "__main__":
    main()