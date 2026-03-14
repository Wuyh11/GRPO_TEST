"""从本地 metrics.csv 重新绘制训练曲线。

示例：
python -m grpo.plot_metrics --metrics-csv runs/xxx/metrics.csv
"""

from dataclasses import dataclass
from pathlib import Path
import csv

import matplotlib.pyplot as plt
import tyro


@dataclass
class PlotConfig:
    metrics_csv: str
    output_png: str | None = None


def plot_metrics(metrics_csv: str, output_png: str | None = None) -> Path:
    csv_path = Path(metrics_csv)
    if not csv_path.exists():
        raise FileNotFoundError(f"metrics.csv 不存在: {csv_path}")

    rows = []
    with csv_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)

    if not rows:
        raise ValueError("metrics.csv 为空")
    if "optimizer_step" not in rows[0]:
        raise ValueError("metrics.csv 缺少 optimizer_step 列")

    x = [float(r["optimizer_step"]) for r in rows]
    fig, axes = plt.subplots(2, 3, figsize=(16, 8))
    axes = axes.flatten()

    plot_items = [
        ("train/loss", "Loss"),
        ("train/reward_mean", "Reward Mean"),
        ("train/reward_std", "Reward Std"),
        ("train/entropy", "Entropy"),
        ("train/grad_norm", "Grad Norm"),
        ("train/clip_frac", "Clip Fraction"),
    ]

    for ax, (key, title) in zip(axes, plot_items):
        if key in rows[0]:
            y = [float(r[key]) for r in rows]
            ax.plot(x, y)
        ax.set_title(title)
        ax.set_xlabel("optimizer_step")
        ax.grid(True, alpha=0.3)

    fig.suptitle("GRPO Training Metrics")
    fig.tight_layout()

    if output_png is None:
        output_path = csv_path.parent / "training_metrics_replot.png"
    else:
        output_path = Path(output_png)

    fig.savefig(output_path, dpi=200)
    plt.close(fig)
    return output_path


def main(cfg: PlotConfig) -> None:
    out = plot_metrics(cfg.metrics_csv, cfg.output_png)
    print(f"Saved plot: {out}")


if __name__ == "__main__":
    cli_cfg = tyro.cli(PlotConfig)
    main(cli_cfg)
