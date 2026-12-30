"""Полная серия из пяти экспериментов Практики 2. Запуск из корня проекта."""

import subprocess
import sys
from pathlib import Path


RUNS = {
    "baseline": [],
    "max_iters_500": ["--max_iters", "500"],
    "box_target_strong": ["--reward-scale", "box_target", "40"],
    "qpos_strong": ["--reward-scale", "robot_target_qpos", "30"],
    "learning_rate_half": ["--learning-rate", "0.0005"],
}
ROOT = Path("logs/full")


def run_script(script, arguments, log):
    print(script, *arguments, flush=True)
    with log.open("x", encoding="utf-8") as stream:
        subprocess.run([sys.executable, "-u", script, *arguments], check=True,
                       stdout=stream, stderr=subprocess.STDOUT)


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    for name, changes in RUNS.items():
        run = ROOT / name
        last = 499 if name == "max_iters_500" else 1000
        checkpoint = run / f"model_{last}.pt"
        training_log = ROOT / f"{name}.train.log"
        if not training_log.exists():
            if run.exists():
                raise FileExistsError(f"В каталоге {run} уже есть данные")
            run_script("train.py", ["--exp_name", f"full/{name}", *changes], training_log)

        if not checkpoint.is_file() or "Обучение завершено за" not in training_log.read_text(encoding="utf-8"):
            raise RuntimeError(f"Незавершённое обучение {name}. Проверьте {training_log}")
        evaluation_log = ROOT / f"{name}.eval.log"
        metrics = run / "episodes.json"
        if not evaluation_log.exists():
            run_script("inference.py", [
                "--checkpoint", str(checkpoint), "--headless", "--episodes", "10",
                "--seed", "42", "--metrics", str(metrics),
            ], evaluation_log)
        if not metrics.is_file() or "success rate =" not in evaluation_log.read_text(encoding="utf-8"):
            raise RuntimeError(f"Незавершённая оценка {name}. Проверьте {evaluation_log}")
        print(evaluation_log.read_text(encoding="utf-8").strip().splitlines()[-1], flush=True)


if __name__ == "__main__":
    main()
