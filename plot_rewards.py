"""Графики средней награды из логов TensorBoard."""

import csv
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from run_practice import ROOT

RUNS = {
    "baseline": ("default", "Базовый запуск"),
    "max_iters_500": ("default", "500 итераций"),
    "learning_rate_half": ("default", "Начальный learning rate 0,0005"),
    "box_target_strong": ("box", "Вес box_target = 40"),
    "qpos_strong": ("qpos", "Вес robot_target_qpos = 30"),
}


def read_curve(name):
    accumulator = EventAccumulator(str(ROOT / name), size_guidance={"scalars": 0})
    accumulator.Reload()
    events = accumulator.Scalars("Training/mean_reward")
    values = {event.step + 1: event.value for event in events}
    log = (ROOT / f"{name}.train.log").read_text(encoding="utf-8-sig")
    for block in log.split("Learning iteration ")[1:]:
        iteration = int(block.split("/", 1)[0]) + 1
        match = re.search(r"Mean reward:\s*([+-]?[\d.]+)", block)
        if match:
            # В некоторых версиях RSL-RL последний скаляр остаётся в буфере.
            value = float(match[1])
            # В консоли два знака, в TensorBoard — float32 с 24 значащими битами.
            tolerance = 0.005 + abs(value) * 2**-24
            if abs(values.setdefault(iteration, value) - value) > tolerance:
                raise ValueError(f"{name}, итерация {iteration}: журнал расходится с TensorBoard")
    return sorted(values.items())


def main() -> None:
    figure, axes = plt.subplot_mosaic([["default", "default"], ["box", "qpos"]],
                                     figsize=(10, 7), layout="constrained")
    results = Path("results")
    results.mkdir(exist_ok=True)
    with (results / "learning-curves.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("experiment", "iteration", "mean_reward"))
        for name, (panel, title) in RUNS.items():
            curve = read_curve(name)
            writer.writerows((name, step, reward) for step, reward in curve)
            steps, rewards = zip(*curve)
            axes[panel].plot(steps, rewards, label=title, linewidth=1.3, alpha=0.85)

    figure.suptitle("Средняя награда при обучении PandaPickCube")
    for axis in axes.values():
        axis.set(xlabel="Итерация", ylabel="Средняя награда")
        axis.grid(alpha=0.25)
        axis.legend()
    figure.savefig("results/learning-curves.png", dpi=140)


if __name__ == "__main__":
    main()
