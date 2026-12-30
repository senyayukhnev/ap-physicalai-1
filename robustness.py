"""Проверка положения куба и шума наблюдений на одном чекпоинте."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import torch
from mujoco_playground import registry

from config import ENV_NAME
from device_utils import apply_mjx_overrides_to_playground_cfg, default_torch_device
from inference import build_runner, run_evaluation


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    parser.add_argument("--record", action="store_true", help="Записать по одному эпизоду")
    options = parser.parse_args()
    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)

    env_cfg = registry.get_default_config(ENV_NAME)
    apply_mjx_overrides_to_playground_cfg(env_cfg)
    env = registry.load(ENV_NAME, config=env_cfg)
    device = default_torch_device()
    runner = build_runner(options.checkpoint, device)
    policy = runner.get_inference_policy(device=device)
    is_dict_obs = isinstance(env.observation_size, dict)

    def evaluate(name, *, cube_x=None, cube_y=None, obs_noise=0.0, seed=42, record=None):
        print(f"\n--- {name} ---")
        torch.manual_seed(seed)
        args = SimpleNamespace(episodes=1 if record else 10, seed=seed, record=record,
                               cube_x=cube_x, cube_y=cube_y, obs_noise=obs_noise)
        metrics = run_evaluation(env, policy, args, env_cfg, is_dict_obs)
        return {"cube_x": cube_x, "cube_y": cube_y, "obs_noise": obs_noise, **metrics}

    baseline = evaluate("baseline")
    # В практике 1 измеряется подъём, в практике 2 — доставка к цели.
    metric = "grasped"
    half_successes = baseline[metric] / 2
    cases = {
        "cube_position": [{"cube_x": x} for x in (0.6, 0.5, 0.47, 0.44, 0.40, 0.35, 0.30)],
        "observation_noise": [{"obs_noise": value} for value in (0.005, 0.01, 0.02, 0.03, 0.05, 0.10, 0.20)],
    }
    results = {"checkpoint": options.checkpoint, "baseline": baseline, "focus_metric": metric}
    recordings = {"baseline": baseline}
    for name, settings in cases.items():
        trials = []
        # Нулевой исходный показатель позволяет проверить возмущение, но не измерить его падение.
        for values in settings if baseline[metric] else settings[:1]:
            trial = evaluate(f"{name} {values}", **values)
            trials.append(trial)
            if len(trials) >= 2 and trial[metric] <= half_successes:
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
