"""Проверка положения куба и шума наблюдений на одном чекпоинте."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import torch
from mujoco_playground import registry

from config import ENV_NAME
from inference import build_runner, run_evaluation


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    parser.add_argument("--record", action="store_true", help="Записать по одному эпизоду")
    options = parser.parse_args()
    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)

    env_cfg = registry.get_default_config(ENV_NAME)
    env = registry.load(ENV_NAME, config=env_cfg)
    runner = build_runner(options.checkpoint, "cuda:0")
    policy = runner.get_inference_policy(device="cuda:0")
    is_dict_obs = isinstance(env.observation_size, dict)

    def evaluate(name, *, cube_x=None, cube_y=None, obs_noise=0.0, seed=42, record=None):
        print(f"\n--- {name} ---")
        torch.manual_seed(seed)
        args = SimpleNamespace(episodes=1 if record else 10, seed=seed, record=record,
                               cube_x=cube_x, cube_y=cube_y, obs_noise=obs_noise)
        metrics = run_evaluation(env, policy, args, env_cfg, is_dict_obs)
        return {"cube_x": cube_x, "cube_y": cube_y, "obs_noise": obs_noise, **metrics}

    baseline = evaluate("baseline")
    metric = "solved" if baseline["solved"] else "grasped"
    half_successes = baseline[metric] / 2
    cases = {
        "cube_position": [
            {"cube_x": 0.15, "cube_y": 0.10},
            {"cube_x": 0.25, "cube_y": 0.15},
            {"cube_x": 0.35, "cube_y": 0.25},
            {"cube_x": 0.40, "cube_y": 0.35},
        ],
        "observation_noise": [{"obs_noise": value} for value in (0.02, 0.05, 0.10, 0.20, 0.40)],
    }
    results = {"checkpoint": options.checkpoint, "baseline": baseline, "focus_metric": metric}
    recordings = {"baseline": baseline}
    for name, settings in cases.items():
        trials = []
        # Нулевой исходный показатель позволяет проверить возмущение, но не измерить его падение.
        for values in settings if baseline[metric] else settings[:1]:
            trial = evaluate(f"{name} {values}", **values)
            trials.append(trial)
            if baseline[metric] and abs(trial[metric] - half_successes) <= 1:
                break
        results[name] = trials
        recordings[name] = min(trials, key=lambda row: abs(row[metric] - half_successes))

    (results_dir / "robustness.json").write_text(json.dumps(results, indent=2) + "\n")
    if options.record and baseline["grasped"]:
        for name, trial in recordings.items():
            keys = ("cube_x", "cube_y", "obs_noise")
            # Для baseline показываем успешный эпизод, если он был.
            episode = next((i for i, err in enumerate(trial["final_errors_m"]) if err < 0.05), 0)
            evaluate(name, **{key: trial[key] for key in keys}, seed=42 + episode,
                     record=str(results_dir / f"{name}.mp4"))


if __name__ == "__main__":
    main()
