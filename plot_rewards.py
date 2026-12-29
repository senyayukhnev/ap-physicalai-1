"""Графики средней награды из логов TensorBoard."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


RUNS = {
    "baseline": ("default", "Базовый запуск"),
    "scale_half": ("default", "512 параллельных сред"),
    "learning_rate_half": ("default", "Начальный learning rate 0,0005"),
    "box_target_strong": ("box", "Вес box_target = 40"),
    "qpos_strong": ("qpos", "Вес robot_target_qpos = 30"),
}


def main() -> None:
    figure, axes = plt.subplot_mosaic([["default", "default"], ["box", "qpos"]],
                                     figsize=(10, 7), layout="constrained")
    results = Path("results")
    results.mkdir(exist_ok=True)
    with (results / "learning-curves.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("experiment", "iteration", "mean_reward"))
        for name, (panel, title) in RUNS.items():
            accumulator = EventAccumulator(str(Path("logs") / name), size_guidance={"scalars": 0})
            accumulator.Reload()
            events = accumulator.Scalars("Training/mean_reward")
            writer.writerows((name, event.step + 1, event.value) for event in events)
            axes[panel].plot([event.step + 1 for event in events], [event.value for event in events], label=title)

    figure.suptitle("Средняя награда при обучении PandaPickCube")
    for axis in axes.values():
        axis.set(xlabel="Итерация", ylabel="Средняя награда")
        axis.grid(alpha=0.25)
        axis.legend()
    figure.savefig("results/learning-curves.png", dpi=140)


if __name__ == "__main__":
    main()
