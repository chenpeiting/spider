"""三台機器人並排走同一塊地形：藍 = 純 CPG、綠 = Hybrid、紅 = 純 RL。

看視窗：python scripts/skrl/play_compare.py
錄影片：python scripts/skrl/play_compare.py --headless --video logs/run/日期_實驗編號_看到什麼_改了什麼_步數.mp4

為了看清楚差別，這裡關掉推擠與隨機化、指令速度固定，只用來觀察，不能當評估數據。
"""

import argparse
import os
import time

from isaaclab.app import AppLauncher

LOG = "logs/skrl/compare"
parser = argparse.ArgumentParser()
parser.add_argument("--hybrid", default=f"{LOG}/2026-12-30_10-25-55_ppo_torch_HybridLow_ent001_s1/checkpoints/agent_50000.pt")
parser.add_argument("--pure", default=f"{LOG}/2026-12-30_08-07-26_ppo_torch_PureRLHigh_s1/checkpoints/agent_50000.pt")
parser.add_argument("--hybrid_task", default="SpiderCmpHybridLow", help="Hybrid 的任務；權重 0.5 的模型要用 SpiderCmpHybridHigh")
parser.add_argument("--stairs", type=float, nargs=2, default=[4, 8], help="兩段上樓梯的階高 (cm)")
parser.add_argument("--speed", type=float, default=0.25, help="指令前進速度 (m/s)")
parser.add_argument("--seconds", type=float, default=15.0, help="每種地形看幾秒")
parser.add_argument("--video", default=None, help="輸出 mp4，三種地形各錄一段後結束")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.enable_cameras = args.video is not None
app = AppLauncher(args).app

import gymnasium as gym
import torch
from compare_policy import load_policy

import isaaclab.sim as sim_utils
import isaaclab.terrains as terrain_gen
from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg
from isaaclab_tasks.utils import parse_env_cfg

import spider.tasks  # noqa: F401

GROUPS = ["Pure CPG", "Hybrid", "Pure RL"]
COLORS = [(0.1, 0.3, 1.0), (0.1, 0.8, 0.2), (1.0, 0.1, 0.1)]
N = 9  # 3 種地形 × 3 組


def stairs(height):
    return terrain_gen.MeshInvertedPyramidStairsTerrainCfg(
        proportion=1.0, step_height_range=(height, height), step_width=0.20, platform_width=1.5
    )


cfg = parse_env_cfg(args.hybrid_task, device=args.device, num_envs=N)
gen = cfg.scene.terrain.terrain_generator
flat = gen.sub_terrains["flat"]
flat.proportion = 1.0
gen.sub_terrains = {"Flat": flat, **{f"Stairs up {h:g} cm": stairs(h / 100) for h in args.stairs}}
gen.num_rows, gen.num_cols = 1, 3
cfg.scene.terrain.max_init_terrain_level = 0
cfg.curriculum.terrain_levels = None
cfg.commands.base_velocity.ranges.lin_vel_x = (args.speed, args.speed)
for name in ("friction", "base_mass", "motor_gains", "push"):
    setattr(cfg.events, name, None)
cfg.events.reset_base.params["pose_range"] = {}
cfg.events.reset_joints.params["position_range"] = (0.0, 0.0)
cfg.episode_length_s = 1000.0  # 重置由下面的迴圈控制
cfg.viewer.resolution = (1280, 720)

env = gym.make(args.hybrid_task, cfg=cfg, render_mode="rgb_array" if args.video else None)
sim_env = env.unwrapped
robot, terrain = sim_env.scene["robot"], sim_env.scene.terrain
group = torch.arange(N, device=args.device) % 3
tile = torch.arange(N, device=args.device) // 3
# 同一塊地形放三台，左右錯開 0.55 m（不同環境的機器人不會互撞）
terrain.env_origins[:] = terrain.terrain_origins[0, tile]
terrain.env_origins[:, 1] += (1 - group) * 0.55

# 純 RL：拿掉 CPG、權重 0.5、看不到步態時鐘，和 SpiderCmpPureRLHigh 相同
term = sim_env.action_manager.get_term("joint_action")
hybrid_process = term.process_actions
rl = group == 2


def process_actions(actions):
    hybrid_process(actions)
    term._processed_actions[rl] = robot.data.default_joint_pos[rl][:, term._joint_ids] + 0.5 * actions[rl].clamp(-3, 3)
    term.sin_phase[rl] = 0.0
    term.cos_phase[rl] = 0.0


term.process_actions = process_actions

markers = VisualizationMarkers(VisualizationMarkersCfg(
    prim_path="/Visuals/groups",
    markers={g.replace(" ", "_"): sim_utils.SphereCfg(radius=0.03, visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=c))
             for g, c in zip(GROUPS, COLORS)},
))
hybrid_policy, pure_policy = load_policy(args.hybrid, args.device), load_policy(args.pure, args.device)
frames, steps = [], int(args.seconds / sim_env.step_dt)

with torch.inference_mode():
    segment = 0
    while app.is_running() and not (args.video and segment == 3):
        t = segment % 3
        name = list(gen.sub_terrains)[t]
        obs, _ = env.reset()
        # 重置時時鐘是新的，純 RL 那幾台要補回 0
        term.sin_phase[rl] = term.cos_phase[rl] = 0.0
        x = sim_env.observation_manager.compute()["policy"]
        start = robot.data.root_pos_w[:, 0].clone()
        c = terrain.terrain_origins[0, t].tolist()
        sim_env.sim.set_camera_view((c[0] - 1.6, c[1] - 2.6, c[2] + 1.9), (c[0] + 0.9, c[1], c[2] + 0.1))
        for _ in range(steps):
            tic = time.time()
            act = torch.zeros(N, 18, device=args.device)
            act[group == 1], act[rl] = hybrid_policy(x[group == 1]), pure_policy(x[rl])
            obs, *_ = env.step(act)
            x = obs["policy"]
            markers.visualize(robot.data.root_pos_w + torch.tensor([0, 0, 0.2], device=args.device), marker_indices=group)
            if args.video:
                frames.append((name, env.render()))
            else:
                time.sleep(max(0.0, sim_env.step_dt - (time.time() - tic)))
            if not app.is_running():
                break
        d = (robot.data.root_pos_w[:, 0] - start)[tile == t].tolist()
        print(f"[{name}] {args.seconds:.0f} s forward: " + ", ".join(f"{g} {v:.2f} m" for g, v in zip(GROUPS, d)), flush=True)
        segment += 1

if args.video:
    import imageio
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont

    font = ImageFont.load_default(size=30)
    with imageio.get_writer(args.video, fps=int(round(1 / sim_env.step_dt))) as out:
        for name, frame in frames:
            img = Image.fromarray(frame)
            draw = ImageDraw.Draw(img)
            draw.text((20, 15), name, font=font, fill="white", stroke_width=2, stroke_fill="black")
            for i, (g, col) in enumerate(zip(GROUPS, COLORS)):
                draw.text((20, 55 + 36 * i), g, font=font, fill=tuple(int(255 * v) for v in col), stroke_width=2, stroke_fill="black")
            out.append_data(np.asarray(img))
    print("video:", args.video, flush=True)
os._exit(0)  # Isaac Sim 正常關閉很慢，直接結束
