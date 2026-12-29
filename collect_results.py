"""Сбор метрик и проверка конфигураций пяти запусков практики."""

import csv
import json
import re
from copy import deepcopy
from pathlib import Path


EXPERIMENTS = {
    "baseline": None,
    "scale_half": (("num_envs",), 512),
    "box_target_strong": (("reward_scales", "box_target"), 40.0),
    "qpos_strong": (("reward_scales", "robot_target_qpos"), 30.0),
    "learning_rate_half": (("algorithm", "learning_rate"), 0.0005),
}


def main() -> None:
    output = Path("results")
    configs_dir = output / "configs"
    configs_dir.mkdir(parents=True, exist_ok=True)
    baseline = json.loads(Path("logs/baseline/config.json").read_text())
    summary = []
    episodes = []

    for name, change in EXPERIMENTS.items():
        logdir = Path("logs") / name
        config = json.loads((logdir / "config.json").read_text())
        expected = deepcopy(baseline)
        if change:
            path, value = change
            node = expected
            for key in path[:-1]:
                node = node[key]
            node[path[-1]] = value
        if config != expected:
            raise ValueError(f"Конфигурация {name} отличается от запланированной")

        if not (logdir / "model_299.pt").stat().st_size:
            raise ValueError(f"Пустой финальный чекпоинт {name}")
        train = (output / f"{name}.train.log").read_text(encoding="utf-8-sig")
        evaluation = (output / f"{name}.eval.log").read_text(encoding="utf-8-sig")
        rewards = re.findall(r"Mean reward:\s*([+-]?[\d.]+)", train)
        duration = re.search(r"Обучение завершено за\s+(\d+) с", train)
        total = re.search(r"захватов (\d+)/10, success rate = (\d+)/10, средняя награда ([\d.]+)", evaluation)
        if not (rewards and duration and total):
            raise ValueError(f"Нет итоговых метрик для {name}")
        rows = re.findall(r"Эпизод (\d+)/10: reward = ([+-]?[\d.]+), захват: ([✔✘]), успех: ([✔✘]) "
                          r"\(расстояние до цели = ([\d.]+) м", evaluation)
        if len(rows) != 10:
            raise ValueError(f"Инференс {name} не содержит десяти эпизодов")
        summary.append((name, rewards[-1], int(total[2]), int(total[1]), total[3], int(duration[1])))
        episodes.extend((name, 41 + int(ep), reward, int(grasp == "✔"), int(success == "✔"), error)
                        for ep, reward, grasp, success, error in rows)
        (configs_dir / f"{name}.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")

    for filename, header, rows in (
        ("summary.csv", ("experiment", "final_train_mean_reward", "successes_of_10", "grasps_of_10",
                         "eval_mean_reward", "train_seconds"), summary),
        ("episodes.csv", ("experiment", "seed", "reward", "grasp", "success", "final_distance_m"), episodes),
    ):
        with (output / filename).open("w", encoding="utf-8", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(header)
            writer.writerows(rows)


if __name__ == "__main__":
    main()
