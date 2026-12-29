# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import gymnasium as gym
from . import agents

##
# Register Gym environments.
##

# old混合
gym.register(
    id="Spider",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.spider_env_cfg:SpiderEnvCfg",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_ppo_cfg.yaml",
    },
)

# 純 CPG
gym.register(
    id="SpiderPureCPG",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.spider_env_cfg_pure_cpg:SpiderEnvCfg",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_ppo_cfg_pure_cpg.yaml",
    },
)

# 純 RL
gym.register(
    id="SpiderPureRL",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.spider_env_cfg_pure_rl:SpiderEnvCfg",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_ppo_cfg_pure_rl.yaml",
    },
)
# 混合（修正版 CPG）
gym.register(
    id="SpiderHybrid",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.spider_env_cfg_hybrid:SpiderEnvCfg",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_ppo_cfg_hybrid.yaml",
    },
)

# 純 RL vs Hybrid 對照實驗：共用環境與 PPO 設定，只差 CPG 有無與 RL 權重
for _name, _cfg in {
    "SpiderCmpHybridLow": "HybridLowCfg",  # 有 CPG，權重 0.1
    "SpiderCmpHybridHigh": "HybridHighCfg",  # 有 CPG，權重 0.5
    "SpiderCmpPureRLLow": "PureRLLowCfg",  # 無 CPG，權重 0.1
    "SpiderCmpPureRLHigh": "PureRLHighCfg",  # 無 CPG，權重 0.5
    "SpiderCmpPureCPG": "PureCPGCfg",  # 只有 CPG，不訓練
}.items():
    gym.register(
        id=_name,
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.spider_env_cfg_compare:{_cfg}",
            "skrl_cfg_entry_point": f"{agents.__name__}:skrl_ppo_cfg_compare.yaml",
        },
    )
