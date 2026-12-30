"""Проверка полных запусков и сбор результатов для отчёта."""

import csv
import json
import math
import re
from copy import deepcopy
from pathlib import Path
from statistics import mean

from run_practice import ROOT, RUNS


def expected_configuration(baseline, name):
    expected = deepcopy(baseline)
    if name == "max_iters_500":
        expected["max_iterations"] = 500
    elif name == "box_target_strong":
        expected["reward_scales"]["box_target"] = 40.0
    elif name == "qpos_strong":
        expected["reward_scales"]["robot_target_qpos"] = 30.0
    elif name == "learning_rate_half":
        expected["algorithm"]["learning_rate"] = 0.0005
    return expected


def check_run(name, baseline):
    run = ROOT / name
    config = json.loads((run / "config.json").read_text())
    if config != expected_configuration(baseline, name):
        raise ValueError(f"{name}: конфигурация не соответствует плану")
    iterations = config["max_iterations"]
    checkpoint = run / f"model_{iterations - 1}.pt"
    train = (ROOT / f"{name}.train.log").read_text(encoding="utf-8-sig")
    evaluation = (ROOT / f"{name}.eval.log").read_text(encoding="utf-8-sig")
    if not checkpoint.stat().st_size or f"Загрузка чекпоинта: {checkpoint.as_posix()}" not in evaluation:
        raise ValueError(f"{name}: проверьте чекпоинт инференса")
    steps = re.findall(r"Total steps:\s*(\d+)", train)
    if len(steps) != iterations or int(steps[-1]) != iterations * config["num_envs"] * config["num_steps_per_env"]:
        raise ValueError(f"{name}: обучение не завершено")
    rewards = re.findall(r"Mean reward:\s*([+-]?[\d.]+)", train)
    duration = re.search(r"Обучение завершено за\s+(\d+) с", train)
    if not rewards or not duration:
        raise ValueError(f"{name}: не хватает метрик обучения")
    episodes = json.loads((run / "episodes.json").read_text())
    if [ep["seed"] for ep in episodes] != list(range(42, 52)):
        raise ValueError(f"{name}: ожидались десять эпизодов с seed 42–51")
    for ep in episodes:
        if not all(math.isfinite(value) for value in ep.values()):
            raise ValueError(f"{name}: некорректное значение в эпизоде {ep['seed']}")
        if ep["success"] != (ep["final_distance_m"] < 0.05) or ep["grasp"] != (ep["max_cube_z_m"] > 0.2):
            raise ValueError(f"{name}: неверная оценка эпизода {ep['seed']}")
    successes = sum(ep["success"] for ep in episodes)
    grasps = sum(ep["grasp"] for ep in episodes)
    if f"захватов {grasps}/10, success rate = {successes}/10" not in evaluation:
        raise ValueError(f"{name}: результаты эпизодов расходятся с журналом")
    summary = {
        "experiment": name,
        "final_train_mean_reward": float(rewards[-1]),
        "successes_of_10": successes,
        "grasps_of_10": grasps,
        "reached_of_10": sum(ep["reached_box"] for ep in episodes),
        "eval_mean_reward": round(mean(ep["reward"] for ep in episodes), 2),
        "train_seconds": int(duration[1]),
    }
    return config, summary, episodes


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main():
    baseline = json.loads((ROOT / "baseline/config.json").read_text())
    if not (
        baseline["num_envs"] == 4096
        and baseline["max_iterations"] == 1001
        and baseline["seed"] == 1
        and baseline["algorithm"]["learning_rate"] == 0.001
        and baseline["reward_scales"]["box_target"] == 8.0
        and baseline["reward_scales"]["robot_target_qpos"] == 0.3
        and baseline["reset_reached_box"]
        and baseline["actor"]["obs_normalization"]
        and baseline["critic"]["obs_normalization"]
    ):
        raise ValueError("Неожиданные параметры базового запуска")
    runs = {name: check_run(name, baseline) for name in RUNS}
    reference = runs["baseline"][1]
    output = Path("results")
    configs = output / "configs"
    configs.mkdir(parents=True, exist_ok=True)
    records = []
    summary = []
    for name, (config, metrics, episodes) in runs.items():
        metrics["delta_mean_reward"] = round(metrics["final_train_mean_reward"] - reference["final_train_mean_reward"], 2)
        metrics["delta_sr_pp"] = 10 * (metrics["successes_of_10"] - reference["successes_of_10"])
        summary.append(metrics)
        records.extend({"experiment": name, **episode} for episode in episodes)
        (configs / f"{name}.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    write_csv(output / "summary.csv", summary)
    write_csv(output / "episodes.csv", records)


if __name__ == "__main__":
    main()
