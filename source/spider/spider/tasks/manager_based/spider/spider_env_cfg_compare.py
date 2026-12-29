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
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.sensors import RayCasterCfg, patterns
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass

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
def mechanical_power(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """機械功率 Σ|τ·q̇| (W)，Fu21 的能耗項。"""
    data = env.scene[asset_cfg.name].data
    return torch.sum(torch.abs(data.applied_torque * data.joint_vel), dim=1)


def joint_target_rate_l2(env) -> torch.Tensor:
    """相鄰兩步「關節目標」變化量平方和 (rad²)。

    不用內建的 action_rate_l2：它算的是網路原始輸出，同樣的關節動作在 rl_weight=0.1 的組別
    會被罰得比 0.5 的組別重 25 倍。改算送進馬達的目標，各組單位才一致（CPG 的動作也一樣要付代價）。
    """
    return env.action_manager.get_term("joint_action").target_rate


# ════════════════════════════════════════════════════════════════════
# 場景：平地 / 粗糙 / 上樓梯 / 下樓梯，難度隨課程提高
# ════════════════════════════════════════════════════════════════════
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
        ranges=UniformVelocityCommandCfg.Ranges(
            lin_vel_x=(0.15, 0.35), lin_vel_y=(0.0, 0.0), ang_vel_z=(-0.5, 0.5), heading=(0.0, 0.0)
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
    """刻意不放的項目：feet_air_time、最少著地腳數、死腿懲罰、關節偏離預設姿勢、機身高度目標。

    前四項等於告訴純 RL 該怎麼走，就不是「無先驗」了。
    機身高度目標用的是世界座標，爬上樓梯反而會被罰。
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
    ang_vel_xy = RewTerm(func=velocity_mdp.ang_vel_xy_l2, weight=-0.05)
    lin_vel_z = RewTerm(func=velocity_mdp.lin_vel_z_l2, weight=-0.5)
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
        func=velocity_mdp.feet_slide,
        weight=-0.1,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=FEET),
            "asset_cfg": SceneEntityCfg("robot", body_names=FEET),
        },
    )
    joint_limits = RewTerm(func=velocity_mdp.joint_pos_limits, weight=-1.0)
    foot_impact = RewTerm(
        func=velocity_mdp.contact_forces,
        weight=-0.005,
        # 25 N 約等於整隻機器人的重量（2.5 kg），正常踏步不會被罰
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=FEET), "threshold": 25.0},
    )


@configclass
class TerminationsCfg:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    # 用傾角判斷翻倒。原本的「世界座標高度 < 0.05」在下樓梯時會誤判
    flipped = DoneTerm(func=mdp.bad_orientation, params={"limit_angle": math.radians(70)})


@configclass
class CurriculumCfg:
    terrain_levels = CurrTerm(func=velocity_mdp.terrain_levels_vel)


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
        # 預設緩衝不夠時 PhysX 只會印錯誤並「丟掉接觸點」，訓練照跑但物理是錯的，所以預留兩倍
        self.sim.physx.gpu_max_rigid_patch_count = 10 * 2**15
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
