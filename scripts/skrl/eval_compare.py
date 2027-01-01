"""正式評估：固定階高 × 三種條件的通過率、速度誤差、能耗，以及平地步態健康度。

python scripts/skrl/eval_compare.py --task SpiderCmpHybridHigh --run logs/skrl/compare/某次訓練 --steps 50000 100000
python scripts/skrl/eval_compare.py --task SpiderCmpPureCPG        # 純 CPG 不用模型

結果存成 logs/eval/<名稱>.json。條件（一次只改一項，其餘都跟訓練相同）：
  standard  訓練時的隨機化（摩擦 0.5–1.25、每 8 秒推 ±0.2 m/s）
  push      每 4 秒推 ±0.5 m/s（比訓練強）
  slippery  摩擦係數固定 0.3（比訓練滑）
"""

import argparse
import json
import os
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", required=True)
parser.add_argument("--run", default=None, help="訓練資料夾；不給就是動作全為 0（純 CPG）")
parser.add_argument("--steps", type=int, nargs="+", default=[100000], help="要評估哪幾步的模型")
parser.add_argument("--per_cell", type=int, default=100, help="每種地形 × 條件幾台")
parser.add_argument("--seed", type=int, default=1000, help="訓練用 seed 1–5，評估要用沒看過的")
parser.add_argument("--out", default="logs/eval")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.headless = True
app = AppLauncher(args).app

import gymnasium as gym
import numpy as np
import torch
from compare_policy import load_policy

import isaaclab.terrains as terrain_gen
from isaaclab.utils.math import quat_apply
from isaaclab_tasks.utils import parse_env_cfg

import spider.tasks  # noqa: F401
from spider.tasks.manager_based.spider.spider_env_cfg_compare import FOOT_TIP

UP, DOWN = [4, 6, 8, 10, 12, 14], [6, 8, 10, 12]  # cm；14 cm 超出訓練範圍
CONDITIONS = ["standard", "push", "slippery"]
PASS_DISTANCE = 3.0  # 20 秒內離起點超過 3 m 且沒翻倒才算通過
WARMUP = 50  # 前 2 秒是起步，不算速度、能耗與步態


def stairs(cls, height):
    return cls(proportion=1.0, step_height_range=(height / 100,) * 2, step_width=0.20, platform_width=1.5)


cfg = parse_env_cfg(args.task, device="cuda:0", num_envs=1)
gen = cfg.scene.terrain.terrain_generator
flat, rough = gen.sub_terrains["flat"], gen.sub_terrains["rough"]
flat.proportion = rough.proportion = 1.0
gen.sub_terrains = {
    "flat": flat,
    "rough": rough,
    **{f"up{h}": stairs(terrain_gen.MeshInvertedPyramidStairsTerrainCfg, h) for h in UP},
    **{f"down{h}": stairs(terrain_gen.MeshPyramidStairsTerrainCfg, h) for h in DOWN},
}
TERRAINS = list(gen.sub_terrains)
gen.num_rows, gen.num_cols = 10, len(TERRAINS)
gen.difficulty_range = (1.0, 1.0)
cfg.curriculum.terrain_levels = None
cfg.events.push = None  # 由下面的迴圈依條件推
cfg.seed = args.seed
N = cfg.scene.num_envs = args.per_cell * len(TERRAINS) * len(CONDITIONS)

env = gym.make(args.task, cfg=cfg)
sim_env = env.unwrapped
robot, contact = sim_env.scene["robot"], sim_env.scene.sensors["contact_forces"]
device = sim_env.device
terrain = sim_env.scene.terrain.terrain_types
condition = torch.arange(N, device=device) % len(CONDITIONS)
cells = [[(terrain == t) & (condition == c) for c in range(len(CONDITIONS))] for t in range(len(TERRAINS))]
assert all(int(m.sum()) == args.per_cell for row in cells for m in row), "每格台數不一致"

material = robot.root_physx_view.get_material_properties()
slippery = (condition == 2).cpu()
material[slippery, :, :2] = 0.3
robot.root_physx_view.set_material_properties(material, torch.arange(N))
assert robot.root_physx_view.get_material_properties()[slippery][..., :2].max() < 0.31

feet = [robot.find_bodies(f"leg_{i}_3")[0][0] for i in range(6)]
feet_contact = [contact.find_bodies(f"leg_{i}_3")[0][0] for i in range(6)]
shin_axis = torch.nn.functional.normalize(torch.tensor(FOOT_TIP, device=device), dim=0)
weight = robot.root_physx_view.get_masses().sum(1).to(device) * 9.81


def push(mask, speed):
    vel = robot.data.root_vel_w.clone()
    vel[:, :2] += torch.empty(N, 2, device=device).uniform_(-speed, speed)
    ids = mask.nonzero().flatten()
    robot.write_root_velocity_to_sim(vel[ids], env_ids=ids)


def rollout(policy):
    torch.manual_seed(args.seed)  # 每個模型的指令與推擠都抽同一組
    obs, _ = env.reset()
    start = robot.data.root_pos_w[:, :2].clone()
    last, alive = start.clone(), torch.ones(N, dtype=torch.bool, device=device)
    err, energy, path, count = (torch.zeros(N, device=device) for _ in range(4))
    walk = cells[0][0]  # 平地、標準條件：量步態
    force_log, tilt_log = [], []
    for t in range(495):  # 19.8 秒，剛好在回合結束前
        if t and t % 200 == 0:
            push(condition != 1, 0.2)
        if t and t % 100 == 0:
            push(condition == 1, 0.5)
        command = sim_env.command_manager.get_command("base_velocity")[:, 0].clone()
        obs, _, terminated, _, _ = env.step(policy(obs["policy"]))
        alive &= ~terminated  # 翻倒後環境會自動重置，之後的資料都不算
        last[alive] = robot.data.root_pos_w[alive, :2]
        if t < WARMUP:
            continue
        speed = robot.data.root_lin_vel_b[:, 0]
        err += alive * (speed - command).abs()
        energy += alive * (robot.data.applied_torque * robot.data.joint_vel).abs().sum(1) * sim_env.step_dt
        path += alive * robot.data.root_lin_vel_w[:, :2].norm(dim=1) * sim_env.step_dt
        count += alive
        force_log.append(contact.data.net_forces_w[walk][:, feet_contact].norm(dim=-1))
        quat = robot.data.body_link_quat_w[walk][:, feet]
        tilt_log.append(torch.rad2deg(torch.acos((-quat_apply(quat, shin_axis.expand(*quat.shape[:2], 3))[..., 2]).clamp(-1, 1))))

    distance = (last - start).norm(dim=1)
    passed = (distance > PASS_DISTANCE) & alive
    result = {}
    for t, name in enumerate(TERRAINS):
        for c, cond in enumerate(CONDITIONS):
            m = cells[t][c]
            result[f"{name}/{cond}"] = {
                "pass": passed[m].float().mean().item(),
                "flip": (~alive[m]).float().mean().item(),
                "distance": distance[m].mean().item(),
                "speed_error": (err[m].sum() / count[m].sum()).item(),
                # 運輸成本：能量 / (體重 × 路徑長)，無單位，越低越省電
                "cost_of_transport": (energy[m].sum() / (weight[m] * path[m]).sum()).item(),
            }
    return result, gait(torch.stack(force_log), torch.stack(tilt_log))


def gait(force, tilt):
    """force、tilt：時間 × 機器人 × 腳。"""
    on = force > 1.0
    share = force.mean((0, 1)) / force.mean((0, 1)).sum()
    c = on.float().cpu().numpy()
    freq = np.fft.rfftfreq(len(c), sim_env.step_dt)
    power = (np.abs(np.fft.rfft(c - c.mean(0), axis=0)) ** 2).sum(2)
    power[freq < 0.3] = 0
    a, b = c[:, :, [0, 2, 5]].mean(2), c[:, :, [1, 3, 4]].mean(2)
    # 有機器人的腳全程不動時相關係數會是 NaN，略過
    with np.errstate(invalid="ignore"):
        tripod = np.nanmean([np.corrcoef(a[:, i], b[:, i])[0, 1] for i in range(c.shape[1])])
    return {
        "load_share": [round(x, 3) for x in share.tolist()],
        "tilt_median_deg": [round(tilt[..., i][on[..., i]].median().item(), 1) if on[..., i].any() else None for i in range(6)],
        "step_hz": float(np.median(freq[power.argmax(0)])),
        "tripod_correlation": float(tripod),
        "feet_on_ground": float(c.sum(2).mean()),
    }


name = Path(args.run).name.split("ppo_torch_")[-1] if args.run else args.task
output = {"task": args.task, "run": args.run, "seed": args.seed, "per_cell": args.per_cell, "steps": {}}
with torch.inference_mode():
    for step in args.steps if args.run else [0]:
        policy = load_policy(f"{args.run}/checkpoints/agent_{step}.pt", device) if args.run else (
            lambda x: torch.zeros(N, 18, device=device))
        cells_result, gait_result = rollout(policy)
        output["steps"][step] = {"cells": cells_result, "gait": gait_result}
        print(f"\nEVAL {name} step={step}  通過率 " + " / ".join(CONDITIONS))
        for t in TERRAINS:
            row = [cells_result[f"{t}/{c}"] for c in CONDITIONS]
            print(f"EVAL   {t:7s} " + "  ".join(f"{r['pass']:4.0%}" for r in row)
                  + f"   速度誤差 {row[0]['speed_error']:.3f} m/s  運輸成本 {row[0]['cost_of_transport']:.2f}")
        print("EVAL   步態", gait_result, flush=True)

Path(args.out).mkdir(parents=True, exist_ok=True)
Path(args.out, f"{name}.json").write_text(json.dumps(output, ensure_ascii=False, indent=1))
print("EVAL 完成", flush=True)
os._exit(0)  # Isaac Sim 正常關閉很慢，直接結束
