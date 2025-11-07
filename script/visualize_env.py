#!/usr/bin/env python3
import time
import numpy as np
import sys
import os
import torch
import hydra
from omegaconf import OmegaConf
from dppo.env.gym_utils import make_async

@hydra.main(
    config_name=None,
    config_path=os.path.join(os.getcwd(), "cfg"),
)
def main(cfg: OmegaConf):
    OmegaConf.resolve(cfg)
    env_type = cfg.env.get("env_type", None)

    print("=" * 80)
    print(f"{env_type}环境可视化")
    print("=" * 80)

    env = make_async(
        cfg.env.name,
        env_type=env_type,
        num_envs=cfg.env.n_envs,
        asynchronous=True,
        max_episode_steps=cfg.env.max_episode_steps,
        wrappers=cfg.env.get("wrappers", None),
        robomimic_env_cfg_path=cfg.get("robomimic_env_cfg_path", None),
        shape_meta=cfg.get("shape_meta", None),
        use_image_obs=cfg.env.get("use_image_obs", False),
        render=True,
        render_offscreen=False,
        obs_dim=cfg.get("obs_dim", 0),
        action_dim=cfg.get("action_dim", 0),
        **(cfg.env.specific if "specific" in cfg.env else {}),
        **({"easysim_envs_cfg": cfg.easysim_envs} if "easysim_envs" in cfg else {}),
    )
    
    obs = env.reset()
    print(f"   观测空间键: {list(obs.keys())}")
    try:
        print(f"   动作空间维度: {env._NUM_ACTIONS}")
    except Exception:
        pass
    
    print("\n" + "=" * 80)
    print("运行环境（初始化渲染）...")
    print("=" * 80)
    # 兼容不同 env 对动作维度的定义
    num_envs = cfg.env.n_envs if "env" in cfg and "n_envs" in cfg.env else 1
    action_dim = getattr(env, "_NUM_ACTIONS", cfg.get("action_dim", 0))
    act_steps = cfg.get("act_steps", 1)
    if action_dim == 0:
        # 回退到向量环境的 action_space
        try:
            action_dim = env.single_action_space.shape[0]
        except Exception:
            action_dim = 1
    action = torch.zeros((num_envs, act_steps, action_dim))
    
    obs_venv, reward_venv, terminated_venv, truncated_venv, info_venv = env.step(action)

    update_frequency = 2.0 # Hz
    period = 5 # s
    samples = int(update_frequency * period * act_steps)

    action_min = 0
    action_max = 0.8

    # [1,250,26]
    action_wave = np.zeros((num_envs, action_dim, samples))
    print(f"action_wave shape: {action_wave.shape}")

    # [1,250]
    action_value = np.array([0.4 + 0.8 * np.sin(2 * np.pi / samples * iter) for iter in range(samples)])
    print(f"action_value shape: {action_value.shape}")

    action_wave[:,7:13,:] = action_value
    action_wave[:,20:26,:] = action_value

    action_wave = action_wave.transpose(0,2,1)
    print(f"action_wave shape: {action_wave.shape}")
    iter = 0
    try:
        while True:
            start_time = time.time()
            # 可以给零动作（保持当前位置），或者给一些小的随机动作

            # [1,1,26]
            action = action_wave[:,iter:iter+act_steps,:]
            print(f"action shape: {action.shape}")
            action = torch.from_numpy(action).to(torch.float32)
            #action = 0.01*torch.ones((num_envs, act_steps, action_dim))
            # 或者给一些小的随机动作来观察机器人运动
            #action = torch.randn((num_envs, action_dim)) * 0.01  # 小的随机动作
            obs_venv, reward_venv, terminated_venv, truncated_venv, info_venv = env.step(action)

            iter = (iter + act_steps) % samples
            end_time = time.time()
            sleep_time = 1.0 / update_frequency - (end_time - start_time)
            if sleep_time > 0:
                time.sleep(sleep_time)
            else:
                print(f"slower than expected, slower {sleep_time} seconds")
    except KeyboardInterrupt:
        print("\n退出可视化...")

if __name__ == "__main__":
    main()
