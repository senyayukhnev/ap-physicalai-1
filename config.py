"""Общий конфиг среды и RSL-RL для PandaPickCube.

Импортируется из train.py и inference.py — изменения здесь
автоматически применяются к обоим скриптам.
"""

from pathlib import Path

from mujoco_playground.config import manipulation_params

ENV_NAME = "PandaPickCube"

# Гиперпараметры сети (меняйте здесь)
ACTOR_HIDDEN_DIMS  = [512, 256, 128]
CRITIC_HIDDEN_DIMS = [512, 256, 128]
ACTIVATION         = "elu"
INIT_NOISE_STD     = 1.0


def build_runner_cfg(obs_size, *, checkpoint=None) -> dict:
    """Строит конфиг OnPolicyRunner для RSL-RL 6.1.

    Args:
        obs_size: raw_env.observation_size — int или dict (асимметричные obs).
        checkpoint: при загрузке учитывает, какие слои сохранены в весах.

    Returns:
        Словарь, готовый для передачи в OnPolicyRunner(..., train_cfg=...).
    """
    cfg = manipulation_params.rsl_rl_config(ENV_NAME).to_dict()

    # В RSL-RL 6 нормализация задаётся отдельно для каждой модели.
    cfg.pop("policy", None)
    normalize = cfg["empirical_normalization"]
    if checkpoint is not None:
        import torch

        weights = torch.load(Path(checkpoint), map_location="cpu", weights_only=True)
        normalize = any(key.startswith("obs_normalizer.") for key in weights["actor_state_dict"])
        cfg["empirical_normalization"] = normalize
    cfg["actor"] = {
        "obs_normalization": normalize,
        "class_name": "rsl_rl.models.mlp_model.MLPModel",
        "hidden_dims": ACTOR_HIDDEN_DIMS,
        "activation": ACTIVATION,
        "distribution_cfg": {
            "class_name": "rsl_rl.modules.distribution.GaussianDistribution",
            "init_std": INIT_NOISE_STD,
        },
    }
    cfg["critic"] = {
        "obs_normalization": normalize,
        "class_name": "rsl_rl.models.mlp_model.MLPModel",
        "hidden_dims": CRITIC_HIDDEN_DIMS,
        "activation": ACTIVATION,
    }

    if isinstance(obs_size, dict):
        cfg["obs_groups"] = {"actor": ["state"], "critic": ["privileged_state"]}
    else:
        cfg["obs_groups"] = {"actor": ["state"], "critic": ["state"]}
    return cfg
