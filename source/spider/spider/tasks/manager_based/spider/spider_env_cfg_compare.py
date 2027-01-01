"""純 RL vs Hybrid 對照實驗的共用環境。

所有組別共用同一份地形、獎勵、指令、觀測維度、隨機化與 PPO 設定，
只允許兩個因素不同（見檔案最下方各組設定）：

    use_cpg    是否加入 CPG 三角步態先驗
    rl_weight  RL 動作權重，決定 RL 能把關節推離基準多遠

設計依據（完整清單見 ~/Desktop/spider_文獻參考/README.md）：
    [Kawawa22]  同款 SpiderPi 的有／無先驗比較：所有組別共用同一套獎勵；25 Hz 控制；
                步態相位只給有先驗的組別；隨機摩擦與每 8 秒推擠
    [Fu21]      以「追蹤速度 + 能耗」為主的精簡獎勵，不寫死步態，讓步態自然湧現
    [Rudin21]   地形課程、時間到的 bootstrap（在 PPO yaml 裡開啟）
    [Qu24]      六足爬樓梯：階高由低到高的課程

關節映射沿用 spider_env_cfg_hybrid.TripodActionWithLogging（模擬與實機都驗證過），這裡不重寫。
"""

import math

import torch

import isaaclab.sim as sim_utils
import isaaclab.terrains as terrain_gen
import isaaclab_tasks.manager_based.locomotion.velocity.mdp as velocity_mdp
from isaaclab.envs.mdp.actions.joint_actions import JointPositionAction
from isaaclab.envs.mdp.commands import UniformVelocityCommandCfg
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ManagerTermBase
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.sensors import RayCasterCfg, patterns
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_apply

from . import mdp
from .spider_env_cfg_hybrid import (
    ActionsCfg as HybridActionsCfg,
    ObservationsCfg as HybridObservationsCfg,
    SpiderEnvCfg as HybridEnvCfg,
    SpiderSceneCfg as HybridSceneCfg,
    TripodActionCfg,
    TripodActionWithLogging,
)

FEET = "leg_.*_3"  # 小腿 link，足端接觸力量在這裡
FOOT_TIP = (0.0, 0.0232, -0.1351)  # 足尖在小腿座標系的位置 (m)，取自 URDF 的 joint_*_eef，六隻腳差異在 1 mm 內


# ════════════════════════════════════════════════════════════════════
# 動作：關節目標 = (CPG 先驗) + rl_weight × clamp(π(obs))
# ════════════════════════════════════════════════════════════════════
class CompareAction(TripodActionWithLogging):
    """可關閉 CPG、可調 RL 權重的動作項。"""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.rl_weight = cfg.rl_weight
        self.target_rate = torch.zeros(self.num_envs, device=self.device)
        if not cfg.use_cpg:
            # 純 RL 不能看到步態時鐘，否則等於偷塞節律先驗；補 0 讓各組網路輸入維度一致
            self.cos_phase[:] = 0.0

    def process_actions(self, actions: torch.Tensor):
        prev_target = self._processed_actions.clone()
        # 沒有上下限的話 rl_weight 只是縮放，網路輸出夠大就能繞過，「RL 權限」這個因素會失去意義
        actions = actions.clamp(-self.cfg.action_limit, self.cfg.action_limit)
        if self.cfg.use_cpg:
            super().process_actions(actions)
        else:
            JointPositionAction.process_actions(self, actions * self.rl_weight)
        self.target_rate = torch.sum(torch.square(self._processed_actions - prev_target), dim=1)

    def reset(self, env_ids=None):
        super().reset(env_ids)
        if self.cfg.use_cpg:
            # 隨機起始相位，避免所有環境同步踏步
            ids = slice(None) if env_ids is None else env_ids
            self.phase[ids] = 2 * math.pi * torch.rand_like(self.phase[ids])


@configclass
class CompareActionCfg(TripodActionCfg):
    class_type: type = CompareAction
    use_cpg: bool = True
    rl_weight: float = 0.1
    action_limit: float = 3.0  # RL 最大修正量 = rl_weight × 3 rad（權重 0.1 → ±0.3；0.5 → ±1.5）


@configclass
class ActionsCfg:
    joint_action = CompareActionCfg(
        asset_name="robot", joint_names=HybridActionsCfg().joint_action.joint_names, scale=1.0
    )


# ════════════════════════════════════════════════════════════════════
# 獎勵函式
# ════════════════════════════════════════════════════════════════════
# 物理模擬偶爾會有一台機器人瞬間爆衝。懲罰沒有上限的話，一台一步就能扣到 −32 萬分，
# 價值正規化從此失靈，整個訓練慢慢垮掉（先導訓練 P6b）。上限都遠高於正常走路的數值。
# 要寫成獨立函式，不能用包裝器或 lambda：hydra 會用「模組:函式名」重新載入，包裝會悄悄消失。
def mechanical_power(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """機械功率 Σ|τ·q̇| (W)，Fu21 的能耗項。"""
    data = env.scene[asset_cfg.name].data
    return torch.sum(torch.abs(data.applied_torque * data.joint_vel), dim=1).clamp(max=200.0)


def ang_vel_xy_bounded(env) -> torch.Tensor:
    return velocity_mdp.ang_vel_xy_l2(env).clamp(max=100.0)  # (10 rad/s)²


def lin_vel_z_bounded(env) -> torch.Tensor:
    return velocity_mdp.lin_vel_z_l2(env).clamp(max=4.0)  # (2 m/s)²


def feet_slide_bounded(env, sensor_cfg: SceneEntityCfg, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    return velocity_mdp.feet_slide(env, sensor_cfg, asset_cfg).clamp(max=10.0)  # 六隻腳合計 m/s


def foot_impact_bounded(env, threshold: float, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    return velocity_mdp.contact_forces(env, threshold, sensor_cfg).clamp(max=250.0)  # 約 10 倍體重 (N)


def joint_target_rate_l2(env) -> torch.Tensor:
    """相鄰兩步「關節目標」變化量平方和 (rad²)。

    不用內建的 action_rate_l2：它算的是網路原始輸出，同樣的關節動作在 rl_weight=0.1 的組別
    會被罰得比 0.5 的組別重 25 倍。改算送進馬達的目標，各組單位才一致（CPG 的動作也一樣要付代價）。
    """
    return env.action_manager.get_term("joint_action").target_rate


def shin_tilt(env, sensor_cfg: SceneEntityCfg, asset_cfg: SceneEntityCfg, limit_deg: float) -> torch.Tensor:
    """著地時小腿斜得太多就扣分：limit_deg 以內 0 分，之後線性增加，整支平躺時每隻腳 1 分。

    環境把整支小腿都當成「腳」，沒有這一項的話，用小腿斜撐或側面著地都不會被扣分，
    純 RL 會學成跛腳（實驗紀錄 E3）。門檻不能太低：正常爬 8 cm 樓梯時也有 15% 的著地超過 40°。
    """
    sensor = env.scene.sensors[sensor_cfg.name]
    contact = sensor.data.net_forces_w[:, sensor_cfg.body_ids].norm(dim=-1) > 1.0
    quat = env.scene[asset_cfg.name].data.body_link_quat_w[:, asset_cfg.body_ids]
    axis = torch.nn.functional.normalize(torch.tensor(FOOT_TIP, device=env.device), dim=0)
    # 小腿軸線（膝 → 足尖）與鉛直向下的夾角
    tilt = torch.rad2deg(torch.acos((-quat_apply(quat, axis.expand(*quat.shape[:-1], 3))[..., 2]).clamp(-1.0, 1.0)))
    return torch.sum(contact * ((tilt - limit_deg) / (90.0 - limit_deg)).clamp(0.0, 1.0), dim=1)


class LegUnderload(ManagerTermBase):
    """某隻腳長時間幾乎不承重就扣分：完全不出力時每隻腳 1 分，承重占比達到 min_share 就不扣。

    用約 window_s 秒的移動平均，所以正常抬腳擺動不會被罰；也不規定順序、節奏或同時著地的腳數。
    """

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.load = torch.ones(env.num_envs, 6, device=env.device)

    def reset(self, env_ids=None):
        # 從平均分配開始算，剛重置時不會誤罰。數值約為每隻腳平均分到的體重 (N)
        self.load[slice(None) if env_ids is None else env_ids] = 4.0

    def __call__(self, env, sensor_cfg: SceneEntityCfg, min_share: float, window_s: float) -> torch.Tensor:
        force = env.scene.sensors[sensor_cfg.name].data.net_forces_w[:, sensor_cfg.body_ids, 2].clamp(min=0.0)
        self.load += (force - self.load) * env.step_dt / window_s
        share = self.load / self.load.sum(dim=1, keepdim=True).clamp(min=1.0)
        return torch.sum((1.0 - share / min_share).clamp(min=0.0), dim=1)


# 隨訓練步數加重的懲罰。機身傾斜、碰撞、關節極限不在內：那些要從頭到尾都有效
MOTION_PENALTIES = (
    "power", "joint_target_rate", "ang_vel_xy", "lin_vel_z", "feet_slide", "foot_impact", "shin_tilt", "leg_underload",
)


class PenaltyRamp(ManagerTermBase):
    """依訓練步數分前、中、後期調整動作類懲罰：前期很小、中期線性增加、後期為完整權重。

    一開始就全開時，純 RL 還沒學會走，每動一下都在扣分，最後會學成趴著不動（先導訓練 P2）。
    刻意只看步數、不看表現，這樣每一組在同一步數的獎勵才完全相同。
    注意：用 --checkpoint 接續訓練時步數會從 0 算起，懲罰也會重新從小開始。
    """

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.full = {name: env.reward_manager.get_term_cfg(name).weight for name in MOTION_PENALTIES}

    def __call__(self, env, env_ids, start_scale: float, ramp_steps: tuple[int, int]) -> float:
        begin, end = ramp_steps
        progress = min(max((env.common_step_counter - begin) / (end - begin), 0.0), 1.0)
        scale = start_scale + (1.0 - start_scale) * progress
        for name, weight in self.full.items():
            env.reward_manager.get_term_cfg(name).weight = weight * scale
        return scale


# ════════════════════════════════════════════════════════════════════
# 場景：平地 / 粗糙 / 上樓梯 / 下樓梯，難度隨課程提高
# ════════════════════════════════════════════════════════════════════
def graded_rough_terrain(difficulty: float, cfg):
    """粗糙地形，起伏隨難度變大。

    內建的 random_uniform_terrain 會忽略 difficulty，最簡單的等級也是滿地 1–6 cm 起伏。
    """
    low, high = cfg.noise_range
    cfg = cfg.copy()
    cfg.noise_range = (low, low + difficulty * (high - low))
    return terrain_gen.height_field.hf_terrains.random_uniform_terrain(difficulty, cfg)


@configclass
class SceneCfg(HybridSceneCfg):
    ground_plane = None  # 下樓梯地形低於 z=0，原本的安全網平面會擋住

    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="generator",
        terrain_generator=terrain_gen.TerrainGeneratorCfg(
            seed=0,  # 各組、各 seed 都用同一張地圖
            curriculum=True,  # 第 0 列最簡單，第 9 列最難
            size=(6.0, 6.0),
            border_width=10.0,
            num_rows=10,
            num_cols=40,  # 格數多一點，課程初期機器人才不會全擠在同幾格
            horizontal_scale=0.1,  # 只影響 rough（階梯是 mesh）。5 cm 網格會變成滿地尖刺，物理也慢約兩成
            vertical_scale=0.005,
            slope_threshold=0.75,
            use_cache=False,
            sub_terrains={
                "flat": terrain_gen.MeshPlaneTerrainCfg(proportion=0.1),
                "rough": terrain_gen.HfRandomUniformTerrainCfg(
                    function=graded_rough_terrain,
                    proportion=0.3, noise_range=(0.01, 0.06), noise_step=0.01, border_width=0.25
                ),
                # 機器人從中央平台往外走：pyramid 是下樓梯，inverted 是上樓梯
                "stairs_down": terrain_gen.MeshPyramidStairsTerrainCfg(
                    proportion=0.3, step_height_range=(0.02, 0.10), step_width=0.20, platform_width=1.5
                ),
                "stairs_up": terrain_gen.MeshInvertedPyramidStairsTerrainCfg(
                    proportion=0.3, step_height_range=(0.02, 0.10), step_width=0.20, platform_width=1.5
                ),
            },
        ),
        max_init_terrain_level=4,
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
        ),
        debug_vis=False,
    )

    height_scanner = RayCasterCfg(
        prim_path="{ENV_REGEX_NS}/robot/base_link",
        # 射線從高處往下打。原設定只高出機身 0.1 m，前方樓梯比射線起點高時會打不到
        offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 20.0)),
        ray_alignment="yaw",
        pattern_cfg=patterns.GridPatternCfg(resolution=0.1, size=[1.0, 1.0]),
        debug_vis=False,
        mesh_prim_paths=["/World/ground"],
    )


# ════════════════════════════════════════════════════════════════════
# 指令 / 觀測
# ════════════════════════════════════════════════════════════════════
@configclass
class CommandsCfg:
    base_velocity = UniformVelocityCommandCfg(
        asset_name="robot",
        resampling_time_range=(10.0, 10.0),
        rel_standing_envs=0.0,
        rel_heading_envs=1.0,
        heading_command=True,  # 由航向誤差產生 yaw 角速度指令，讓機器人維持朝 +x
        heading_control_stiffness=0.5,
        debug_vis=False,
        # CPG 固定走約 0.22 m/s，範圍不能剛好以它為中心，否則對有 CPG 的組別有利。
        # 下限也不能再低：指令越慢，趴著不動的得分越高（0.05 起算時會從 0.17 變成 0.48）
        ranges=UniformVelocityCommandCfg.Ranges(
            lin_vel_x=(0.15, 0.40), lin_vel_y=(0.0, 0.0), ang_vel_z=(-0.5, 0.5), heading=(0.0, 0.0)
        ),
    )


@configclass
class ObservationsCfg(HybridObservationsCfg):
    """維度與順序都跟 Hybrid 相同（171 維），蒸餾腳本的切片索引可以沿用。"""

    @configclass
    class PolicyCfg(HybridObservationsCfg.PolicyCfg):
        # 指令本來就在機身座標系，直接給；原本的 projected_velocity_commands 會再轉一次，
        # 機身一偏航，觀測到的指令就跟獎勵用的指令對不上
        velocity_commands = ObsTerm(func=mdp.generated_commands, params={"command_name": "base_velocity"})

    policy: PolicyCfg = PolicyCfg()


# ════════════════════════════════════════════════════════════════════
# 隨機化（計畫書承諾的 Domain Randomization）
# ════════════════════════════════════════════════════════════════════
@configclass
class EventCfg:
    # ── 啟動時：每隻機器人抽一次 ──
    friction = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "static_friction_range": (0.5, 1.25),
            "dynamic_friction_range": (0.5, 1.25),
            "restitution_range": (0.0, 0.0),
            "num_buckets": 64,
            "make_consistent": True,  # 保證動摩擦 ≤ 靜摩擦
        },
    )
    base_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="base_link"),
            "mass_distribution_params": (0.8, 1.2),
            "operation": "scale",
        },
    )
    motor_gains = EventTerm(
        func=mdp.randomize_actuator_gains,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=".*"),
            "stiffness_distribution_params": (0.8, 1.2),
            "damping_distribution_params": (0.8, 1.2),
            "operation": "scale",
        },
    )
    # ── 每次重置：隨機起始狀態，回合之間才算獨立樣本 ──
    reset_base = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5), "yaw": (-0.5, 0.5)},
            "velocity_range": {},
        },
    )
    reset_joints = EventTerm(
        func=mdp.reset_joints_by_offset,
        mode="reset",
        params={"position_range": (-0.1, 0.1), "velocity_range": (0.0, 0.0)},
    )
    # ── 行走中：每 8 秒推一下 ──
    push = EventTerm(
        func=mdp.push_by_setting_velocity,
        mode="interval",
        interval_range_s=(8.0, 8.0),
        params={"velocity_range": {"x": (-0.2, 0.2), "y": (-0.2, 0.2)}},
    )


# ════════════════════════════════════════════════════════════════════
# 中性獎勵：只描述「任務、能耗、安全」，不提示任何步態
# ════════════════════════════════════════════════════════════════════
@configclass
class RewardsCfg:
    """刻意不放的項目：feet_air_time、最少著地腳數、關節偏離預設姿勢、機身高度目標。

    前三項等於告訴純 RL 該怎麼走，就不是「無先驗」了。
    機身高度目標用的是世界座標，爬上樓梯反而會被罰。
    shin_tilt、leg_underload 是保護硬體：只要求用足端著地、每隻腳都要分擔重量，不規定步態。
    """

    # ── 任務 ──
    # std 要小：若用 0.5，站著不動也能拿到約 78% 的分數
    track_lin_vel_xy = RewTerm(
        func=velocity_mdp.track_lin_vel_xy_exp, weight=2.0, params={"command_name": "base_velocity", "std": 0.15}
    )
    track_ang_vel_z = RewTerm(
        func=velocity_mdp.track_ang_vel_z_exp, weight=0.5, params={"command_name": "base_velocity", "std": 0.25}
    )
    # ── 能耗與平滑 ──
    power = RewTerm(func=mechanical_power, weight=-0.02)
    joint_target_rate = RewTerm(func=joint_target_rate_l2, weight=-0.1)
    # ── 機身穩定 ──
    flat_orientation = RewTerm(func=velocity_mdp.flat_orientation_l2, weight=-1.0)
    ang_vel_xy = RewTerm(func=ang_vel_xy_bounded, weight=-0.05)
    lin_vel_z = RewTerm(func=lin_vel_z_bounded, weight=-0.5)
    # ── 安全（對應計畫書 Table 1 的打滑、關節極限、地面衝擊） ──
    undesired_contacts = RewTerm(
        func=velocity_mdp.undesired_contacts,
        weight=-0.5,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=["base_link", "leg_.*_[12]"]),
            "threshold": 1.0,
        },
    )
    feet_slide = RewTerm(
        func=feet_slide_bounded,
        weight=-0.1,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=FEET),
            "asset_cfg": SceneEntityCfg("robot", body_names=FEET),
        },
    )
    joint_limits = RewTerm(func=velocity_mdp.joint_pos_limits, weight=-1.0)
    foot_impact = RewTerm(
        func=foot_impact_bounded,
        weight=-0.005,
        # 25 N 約等於整隻機器人的重量（2.5 kg），正常踏步不會被罰
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=FEET), "threshold": 25.0},
    )
    shin_tilt = RewTerm(
        func=shin_tilt,
        weight=-1.0,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=FEET),
            "asset_cfg": SceneEntityCfg("robot", body_names=FEET),
            "limit_deg": 50.0,
        },
    )
    leg_underload = RewTerm(
        func=LegUnderload,
        weight=-0.5,
        # 平均每隻腳 17%；8% 約為一半。純 CPG 最低的一隻腳是 14%，跛腳的純 RL 是 1–3%
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=FEET), "min_share": 0.08, "window_s": 2.0,
        },
    )


@configclass
class TerminationsCfg:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    # 用傾角判斷翻倒。原本的「世界座標高度 < 0.05」在下樓梯時會誤判
    flipped = DoneTerm(func=mdp.bad_orientation, params={"limit_angle": math.radians(70)})


@configclass
class CurriculumCfg:
    terrain_levels = CurrTerm(func=velocity_mdp.terrain_levels_vel)
    # 前期 0–5k 步 10%，中期 5k–15k 步線性增加，後期 15k 步起 100%
    penalty_scale = CurrTerm(func=PenaltyRamp, params={"start_scale": 0.1, "ramp_steps": (5000, 15000)})


# ════════════════════════════════════════════════════════════════════
# 環境與各組設定
# ════════════════════════════════════════════════════════════════════
@configclass
class CompareEnvCfg(HybridEnvCfg):
    """共用設定，預設等於 Hybrid（權重 0.1）。"""

    scene: SceneCfg = SceneCfg(num_envs=2048, env_spacing=2.5)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    events: EventCfg = EventCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    curriculum: CurriculumCfg = CurriculumCfg()

    def __post_init__(self) -> None:
        super().__post_init__()
        # 25 Hz 控制，跟計畫書與實機一致；物理步長 8 ms，比原本的 1/120 s 略小
        self.sim.dt = 1 / 125
        self.decimation = 5
        self.sim.render_interval = self.decimation
        # 預設緩衝不夠時 PhysX 只會印錯誤並「丟掉接觸點」，訓練照跑但物理是錯的，所以要留寬一點。
        # 10 * 2**15 不夠：純 RL 初期腳會亂揮、接觸點特別多，R1b 就因此作廢
        self.sim.physx.gpu_max_rigid_patch_count = 20 * 2**15
        self.sim.physx.gpu_collision_stack_size = 2**27
        self.scene.contact_forces.update_period = self.sim.dt
        self.scene.height_scanner.update_period = self.sim.dt * self.decimation


@configclass
class HybridLowCfg(CompareEnvCfg):
    """有 CPG、權重 0.1（現行 Hybrid）。"""


@configclass
class HybridHighCfg(CompareEnvCfg):
    """有 CPG、權重 0.5。"""

    def __post_init__(self) -> None:
        super().__post_init__()
        self.actions.joint_action.rl_weight = 0.5


@configclass
class PureRLLowCfg(CompareEnvCfg):
    """無 CPG、權重 0.1。"""

    def __post_init__(self) -> None:
        super().__post_init__()
        self.actions.joint_action.use_cpg = False


@configclass
class PureRLHighCfg(CompareEnvCfg):
    """無 CPG、權重 0.5（純 RL 主要組別）。"""

    def __post_init__(self) -> None:
        super().__post_init__()
        self.actions.joint_action.use_cpg = False
        self.actions.joint_action.rl_weight = 0.5


@configclass
class PureCPGCfg(CompareEnvCfg):
    """只有 CPG，不需訓練，當作基準。"""

    def __post_init__(self) -> None:
        super().__post_init__()
        self.actions.joint_action.rl_weight = 0.0
