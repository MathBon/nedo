"""Run inference on a scene specified by a YAML file."""
# 模块职责：推理入口。整体流程为：
#   解析命令行 -> 读取 plan/base_config 并构建场景 -> 加载 checkpoint 权重 -> 构建模型/求解器
#   -> 逐帧 rollout -> 写出 rollout.npz、plan.yaml、result.json 与 metrics.jsonl。
# 该脚本的输出目录随后可由 render.py 读取并编码为 MP4，因此它位于渲染流程的上游。
import argparse
from dataclasses import replace
import json
from pathlib import Path
import time

import numpy as np
import torch
import yaml

from examples.scenes import generated_scene
from nedo.collision.joint import JointBodyConfig
from nedo.collision.topology import morton_mesh_permutation
from nedo.config import TetMaterial, inference_weights, load_checkpoint, load_config, resolve_device
from nedo.energy import StitchEnergy
from nedo.model import ModelBuilder, TetModelBuilder
from nedo.nn.network import LearnedOptimizer
from nedo.scene import Scene
from nedo.solver.joint_body import JointBody
from nedo.solver.solver import Solver
from nedo.solver.deformable_body import DeformableBody, DeformableBodyConfig
from nedo.state import Control, State


# 按 Morton（Z-order）曲线重排顶点与单元，使空间上相邻的顶点在显存中也相邻，改善 GPU 缓存局部性。
# 参数 scene：就地修改的场景。返回值 (perm, inv_perm)：
#   perm 是排序置换（新顺序 -> 旧索引），inv_perm 是其逆（旧索引 -> 新顺序）。
# 若场景存在固定点（pin_mask 非空），为保持 pin_mask/pin_targets 的顶点顺序与 model.pinned 一致，跳过重排并返回 (None, None)。
def reorder_scene(scene: Scene):
    """Morton-order vertices and elements for better GPU cache locality."""
    # Preserve original vertex ordering for pinned scenes so pins_at() indices stay aligned.
    if scene.pin_mask is not None and bool(scene.pin_mask.any()):
        return None, None
    # 四面体场景用 tets 计算关联，纯布料场景用 faces；同时得到单元的排序 elem_order。
    elements = scene.tets if scene.tets is not None else scene.faces
    perm, inv_perm, elem_order = morton_mesh_permutation(scene.rest, elements)
    # 顶点属性按 perm（新顺序 -> 旧索引）重排；components 是 numpy 数组，用同样的 perm 索引。
    scene.rest = scene.rest[perm].contiguous()
    scene.positions = scene.positions[perm].contiguous()
    scene.velocity = scene.velocity[perm].contiguous()
    scene.components = scene.components[perm.cpu().numpy()]
    # 四面体索引需先把旧顶点编号经 inv_perm 转为新编号，再按 elem_order 重排单元。
    if scene.tets is not None:
        scene.tets = inv_perm[scene.tets][elem_order].contiguous()
        if scene.tet_density is not None:
            scene.tet_density = scene.tet_density[elem_order].contiguous()
        if scene.tet_stiffness_scale is not None:
            scene.tet_stiffness_scale = scene.tet_stiffness_scale[elem_order].contiguous()
        if scene.tet_components is not None:
            scene.tet_components = scene.tet_components[elem_order.cpu().numpy()]
        if scene.skin_tets is not None:
            scene.skin_tets = inv_perm[scene.skin_tets].contiguous()
    else:
        # 纯布料：面索引做同样的顶点重映射与单元排序。
        scene.faces = inv_perm[scene.faces][elem_order].contiguous()
    # 缝合索引与附着点的布料侧顶点编号（stitch_indices、attachment_ids）需要按 inv_perm 重映射；attachment_body_ids 属于刚体，保持不变。
    if scene.stitch_indices.numel():
        scene.stitch_indices = inv_perm[scene.stitch_indices].contiguous()
    if scene.attachment_ids.numel():
        scene.attachment_ids = inv_perm[scene.attachment_ids].contiguous()
    # 返回重排信息，供录制时把顶点还原到原始保存顺序。
    return perm, inv_perm


# 根据 plan 中的约束字段为求解器能量包裹 StitchEnergy：
#   attachment_stiffness 非零时启用躯体三角面附着约束（代码为真值判断，未校验正负）；这里只注册 ids/刚度，目标点由 rollout 阶段通过 scene.targets(body) 传入；
#   stitch_stiffness 仅在场景含 stitch_indices 时生效。
# 若既无缝合也无附着，则直接返回原始能量对象。
# 注意：存在缝合索引时必须提供 plan["stitch_stiffness"]，否则会触发 KeyError。
def with_scene_constraints(energy, scene: Scene, plan: dict):
    # attachment_stiffness 缺省为 0；为 0 时用空切片禁用附着项，避免无谓的约束计算。
    attachment_stiffness = plan.get("attachment_stiffness", 0.0)
    ids = scene.attachment_ids if attachment_stiffness else scene.attachment_ids[:0]
    # 没有任何约束时无需包装。
    if not (scene.stitch_indices.numel() or ids.numel()):
        return energy
    # 有缝合才使用 stitch_stiffness；否则该参数不参与计算。
    stiffness = plan["stitch_stiffness"] if scene.stitch_indices.numel() else 0.0
    return StitchEnergy(
        energy, scene.stitch_indices, scene.stitch_ratios, stiffness, ids, attachment_stiffness,
    )


# 在记录式躯体轨迹末尾追加最后一帧的副本，并把最后时间戳延长 seconds，
# 从而让最终姿态保持静止若干秒（对应 plan 的 hold_seconds）。
# 副作用：直接修改 scene.bodies 与 scene.times。
# 仅适用于 bodies 轨迹；程序化 body_fn 场景没有 bodies，会抛出 ValueError。
def hold_final_pose(scene: Scene, seconds: float):
    if scene.bodies is None:
        raise ValueError("hold_seconds is only supported for recorded body trajectories")
    # 重复最后一帧，使 body_at 在 [t_last, t_last + seconds] 区间内插值到同一姿态。
    scene.bodies = torch.cat((scene.bodies, scene.bodies[-1:]))
    scene.times = np.append(scene.times, scene.times[-1] + seconds)


# 读取 plan YAML 并构建场景：
#   base_config 与 sequence 路径都相对于 plan 文件所在目录解析；
#   plan 的 physics/solver 字段覆盖 base_config 中同名 dataclass 的字段；
#   若 plan 含 "scene" 键，则调用 generated_scene 程序化生成场景，否则从 sequence 目录加载录制数据；
#   纯布料场景（无 tets）时用 plan 的 material 覆盖布料材质；
#   hold_seconds 非零时延长最后一段躯体轨迹。
# 返回 (plan, config, scene)。
def load_plan_and_scene(path: Path, device: torch.device):
    # 空 YAML 解析结果按空字典处理。
    plan = yaml.safe_load(path.read_text()) or {}
    # plan["base_config"] 是相对路径，必须以 plan 所在目录为基准解析。
    config = load_config(path.parent / plan["base_config"])
    config = replace(
        config,
        physics=replace(config.physics, **(plan.get("physics") or {})),
        solver=replace(config.solver, **(plan.get("solver") or {})),
    )
    # 程序化场景由 plan["scene"] 描述并立即生成；否则 sequence 指向包含 garment.npz/body.npz 的目录。
    if "scene" in plan:
        scene = generated_scene(plan, path.parent, config.physics.dt, device)
    else:
        scene = Scene.from_dir((path.parent / plan["sequence"]).resolve(), device)
    # 仅纯布料场景在此覆盖 config.material；四面体场景稍后单独构造 TetMaterial。
    if scene.tets is None:
        config = replace(config, material=replace(config.material, **(plan.get("material") or {})))
    # 可选：在轨迹末尾静置，用于需要观察最终稳定姿态的示例。
    if plan.get("hold_seconds", 0.0):
        hold_final_pose(scene, plan["hold_seconds"])
    return plan, config, scene


# 计算当前帧的评估指标并返回可 JSON 序列化的字典：
#   edge_p99 / edge_max / bad_edge_fraction：边拉伸比的统计量与异常边占比；
#   energy：本次求解返回的能量分项；
#   body_max_depth_mm：布料顶点相对躯体碰撞平面的最大穿透深度（毫米）；
#   joint_body 存在时附加其耦合求解指标；
#   vt/ee_max_candidates 与 *_dropped_last_query：最近一次碰撞检测的候选数及超出缓冲容量的数量。
# 参数 dt 用于把帧号换算成时间，elapsed 为从 rollout 开始到现在的墙钟秒数。
# 副作用：查询碰撞检测器内部缓冲区并读取 state/model/solver，不修改仿真状态。
@torch.no_grad()
def compute_metrics(state, model, solver, joint_body, body, terms, dt, elapsed):
    # edge_ratios 返回每条边当前长度与静止长度之比，用于衡量拉伸程度。
    ratio = model.edge_ratios(state.positions)
    # 基础字段：帧号、物理时间、墙钟耗时以及拉伸统计；超过 4 倍视为坏边。
    row = {
        "step": state.frame,
        "time": state.frame * dt,
        "seconds": elapsed,
        "edge_p99": float(torch.quantile(ratio, 0.99)),
        "edge_max": float(ratio.max()),
        "bad_edge_fraction": float((ratio > 4).float().mean()),
        "energy": terms,
    }
    # 躯体接触查询：gap 为顶点到碰撞平面的有符号距离，负值表示穿透。
    if solver.body_query is not None:
        bq = solver.body_query
        planes = getattr(bq, "_metric_planes", None)
        if planes is None or len(planes.collision_points) != len(state.positions):
            planes = bq.allocate_planes(len(state.positions), state.positions.device)
            bq._metric_planes = planes
        bq.query_into(
            state.positions, body, body, planes,
            max_dist=1.0e8, cull_radius=1.0e-3 if bq.all_closed else 0.0, prev_faces=None, refit=True,
        )
        gap = ((state.positions[:, None] - planes.collision_points) * planes.collision_normals).sum(-1)
        row["body_max_depth_mm"] = float((-gap).clamp_min(0).max() * 1000)
    # JointBody 会在 step 中写入与耦合求解相关的指标。
    if joint_body is not None:
        row.update(joint_body.metrics)
    # 统计碰撞检测器的候选数与被容量上限丢弃的数量（capacity 为 None 表示不设上限）。
    detector = joint_body.joint.detector if joint_body is not None else solver.detector
    for kind, capacity in [("vt", detector.config.vt_buffer_size), ("ee", detector.config.ee_buffer_size)]:
        if kind in detector.buffers:
            counts = detector.buffers[kind][1]
            row[f"{kind}_max_candidates"] = int(counts.max())
            if capacity is None:
                dropped = 0
            else:
                dropped = int((counts - capacity).clamp_min(0).sum())
            row[f"{kind}_dropped_last_query"] = dropped
    return row


# 以异步方式记录 rollout 帧：先在页锁定（pinned）主机内存中预分配定长张量，
# 每次 record 用 non_blocking 拷贝，避免每帧同步 GPU 导致停顿。
# 两种输出布局：蒙皮场景用 (skin_tets, skin_weights) 把四面体顶点混合为表面顶点；
# 其余场景用 inv_perm 把已重排的顶点恢复成原始保存顺序。
class RolloutRecorder:
    """Record rollout frames into pinned host memory asynchronously without GPU-CPU stalls."""

    # 参数：max_frames 最多记录帧数；cloth_shape/body_shape 单帧布料与躯体顶点形状（(顶点数, 3)）；
    # inv_perm 为 Morton 重排的逆置换；skin 为可选 (skin_tets, skin_weights)。
    # 蒙皮模式下保存的布料形状由表面顶点数 len(skin[0]) 决定。
    def __init__(self, max_frames, cloth_shape, body_shape, inv_perm=None, skin=None):
        self.inv_perm = inv_perm
        self.skin = skin
        save_shape = (len(skin[0]), 3) if skin is not None else cloth_shape
        self.positions = torch.empty((max_frames, *save_shape), dtype=torch.float32, pin_memory=True)
        self.bodies = torch.empty((max_frames, *body_shape), dtype=torch.float32, pin_memory=True)
        self.saved_steps: list[int] = []

    # 把当前帧写入第 len(saved_steps) 个槽位；frame 仅记录对应的仿真步号。
    # 蒙皮模式下按权重对每个表面顶点所关联的四面体顶点加权求和；否则按 inv_perm 还原顺序。
    def record(self, frame: int, cloth: torch.Tensor, body: torch.Tensor):
        idx = len(self.saved_steps)
        if self.skin is not None:
            skin_tets, skin_weights = self.skin
            ordered = (cloth[skin_tets] * skin_weights[..., None]).sum(1)
        elif self.inv_perm is not None:
            ordered = cloth[self.inv_perm]
        else:
            ordered = cloth
        self.positions[idx].copy_(ordered, non_blocking=True)
        self.bodies[idx].copy_(body, non_blocking=True)
        self.saved_steps.append(frame)

    # 等待 GPU 工作完成后，把已记录的帧与拓扑写出为 out/rollout.npz，并写出 out/result.json。
    # 保存的 times 为 saved_steps * dt；dt 字段乘 save_stride，表示相邻保存帧的名义时间间隔。
    # face_components 可选：非蒙皮四面体场景（有 tet_components 时）用它描述每个面所属部件，供渲染着色。
    # 副作用：会执行一次 torch.cuda.synchronize()，要求运行在 CUDA 设备上。
    def save(self, out: Path, *, faces, body_faces, components, face_components=None, dt, save_stride, result):
        torch.cuda.synchronize()
        count = len(self.saved_steps)
        payload = {
            "positions": self.positions[:count].numpy(),
            "body_positions": self.bodies[:count].numpy(),
            "faces": faces.cpu().numpy(),
            "body_faces": body_faces.cpu().numpy(),
            "component_id": components,
            "saved_steps": np.array(self.saved_steps),
            "times": np.array(self.saved_steps) * dt,
            "dt": dt * save_stride,
            "metadata_json": json.dumps(result),
        }
        if face_components is not None:
            payload["face_component_id"] = face_components
        np.savez(out / "rollout.npz", **payload)
        (out / "result.json").write_text(json.dumps(result, indent=2))


# 执行一次完整推理：
#   1) 解析 plan 与场景，加载 checkpoint 并实例化 LearnedOptimizer（eval 模式）；
#   2) 可选 Morton 重排，构建布料或四面体模型，并创建 Solver；
#   3) 用 plan 的 stitch/attachment 字段为求解器能量添加约束；
#   4) 若启用 deformable_body（命令行参数或 plan 字段），创建 DeformableBody 进行耦合求解；
#      否则若 plan 含 body_motion，则创建 JointBody 进行布料-躯体耦合求解；
#   5) 按 save_stride/check_stride 分块推进仿真，记录帧并写入 metrics.jsonl；
#   6) try 前已复制 plan.yaml；finally 中补齐末帧，写 rollout.npz、result.json。
# 输出目录必须不存在（exist_ok=False）；try 块内（输出目录已创建后）的失败会写 status=failed，更早的异常不会生成结果文件。
def run_rollout(config_path: Path, checkpoint_path: Path, output_dir: Path, *,
                collision_backend=None, deformable_body: DeformableBodyConfig | bool | None = None):
    # 统一解析为绝对路径，保证后续相对路径（base_config、sequence 等）以 plan 所在目录为基准。
    path = config_path.resolve()
    checkpoint_path = checkpoint_path.resolve()
    device = resolve_device()
    plan, config, scene = load_plan_and_scene(path, device)

    # 命令行指定 collision_backend 时覆盖配置中的 solver.collision_backend。
    if collision_backend is not None:
        config = replace(config, solver=replace(config.solver, collision_backend=collision_backend))

    # checkpoint 在 CPU 上加载；network 权重转为 eval 并搬到当前 CUDA 设备。
    weights = inference_weights(load_checkpoint(checkpoint_path))
    network = LearnedOptimizer(**weights["config"]["network"]).to(device).eval()
    network.load_state_dict(weights["network"])

    # 保存重排前的面与部件信息，最终输出仍希望尽量保持原始顶点顺序。
    orig_faces = scene.faces
    orig_components = scene.components
    # 有固定点时 reorder_scene 返回 (None, None)，此时不重排。
    perm, inv_perm = reorder_scene(scene)
    # exclude_hand_contact 时改用 body_faces_without_hands 作为碰撞三角形，此时该字段必须存在。
    if plan.get("exclude_hand_contact"):
        if scene.body_faces_without_hands is None:
            raise ValueError("exclude_hand_contact requires body_triangles_without_hands in body.npz")
        collision_faces = scene.body_faces_without_hands
    else:
        collision_faces = scene.body_faces

    # 四面体场景：构造 TetModelBuilder；存在蒙皮时，输出转为表面蒙皮网格。
    skin = None
    face_components = None
    if scene.tets is not None:
        tet_material = TetMaterial(**(plan.get("material") or {}))
        model = TetModelBuilder(
            scene.rest,
            scene.tets,
            pinned=scene.pin_mask,
            tet_density=scene.tet_density,
            tet_stiffness_scale=scene.tet_stiffness_scale,
        ).build(tet_material, config.physics, filter_rings=config.solver.filter_rings)
        # 蒙皮输出：录制时由 skin 把内部四面体顶点混合成表面顶点，面使用 skin_faces。
        if scene.skin_tets is not None:
            skin = (scene.skin_tets, scene.skin_weights)
            orig_faces = scene.skin_faces
            orig_components = np.zeros(len(scene.skin_tets), dtype=np.int64)
        else:
            # 非蒙皮四面体：模型面使用重排后的顶点索引，需经 perm 映射回原始编号。
            orig_faces = perm[model.faces] if perm is not None else model.faces
            if scene.tet_components is not None:
                # 把边界三角面的单元编号映射为所属条带，供渲染按条带着色。
                face_components = scene.tet_components[model.face_tet_ids.cpu().numpy()]
    # 纯布料场景：用 ModelBuilder 构建三角形网格；缝合索引传入 builder 以生成缝合感知的碰撞过滤键，能量约束稍后单独包装。
    else:
        model = ModelBuilder(
            scene.rest,
            scene.faces,
            pinned=scene.pin_mask,
            stitches=(scene.stitch_indices, scene.stitch_ratios),
        ).build(config.material, config.physics, filter_rings=config.solver.filter_rings)
    # prescribe_pins=True 时在预处理阶段先把固定点位置写为控制目标；候选更新时的 constrain 始终生效，固定点不是能量约束项。
    solver = Solver(
        model,
        network,
        collision_faces,
        config=config.solver,
        prescribe_pins=scene.prescribe_before_step,
    )
    # 存在缝合或附着索引时，用 StitchEnergy 包裹基础能量；刚度为 0 时约束项无效果。
    solver.energy = with_scene_constraints(solver.energy, scene, plan)

    # 当前只有录制场景会加载 attachment_ids；has_attachments 仅在 StitchEnergy 含附件索引时为真。
    has_attachments = isinstance(solver.energy, StitchEnergy) and solver.energy.attachment_ids.numel() > 0
    previous_body = scene.body_at(0)
    joint_body = None
    # 启用 deformable_body（命令行显式指定或 plan 字段开启）时使用 DeformableBody 进行躯体-布料耦合；
    # 否则 body_motion 表示碰撞体也在运动，需要 JointBody 做布-体联合投影。
    plan_db = plan.get("deformable_body")
    use_db = (
        deformable_body is not False
        and (deformable_body is not None or (plan_db is not None and plan_db is not False))
    )
    if use_db:
        db_cfg = (
            deformable_body
            if isinstance(deformable_body, DeformableBodyConfig)
            else DeformableBodyConfig(**(plan_db if isinstance(plan_db, dict) else {}))
        )
        attachments = (
            (scene.attachment_body_ids, scene.attachment_barycentric, scene.attachment_offsets)
            if has_attachments
            else None
        )
        joint_body = DeformableBody(
            solver,
            previous_body,
            collision_faces,
            db_cfg,
            scene.targets if has_attachments else None,
            attachments=attachments,
        )
    elif "body_motion" in plan:
        joint_body = JointBody(
            solver,
            previous_body,
            collision_faces,
            JointBodyConfig(**plan["body_motion"]),
            scene.targets if has_attachments else None,
        )

    # 输出目录必须尚不存在（exist_ok=False）；同时把原始 plan 复制一份到输出目录。
    out = output_dir.resolve()
    out.mkdir(parents=True, exist_ok=False)
    (out / "plan.yaml").write_text(path.read_text())

    # 记录墙钟起点；State 从场景的初始位置/速度出发，frame 从 0 开始。
    started = time.monotonic()
    state = State(scene.positions.clone(), scene.velocity.clone())
    dt = config.physics.dt
    save_stride = plan["save_stride"]
    check_stride = plan["check_stride"]
    # steps 缺省由场景时间跨度与 dt 推算；+1e-7 用于容忍浮点误差，避免少算一帧。
    steps = plan.get("steps", int(np.floor(float(scene.times[-1] - scene.times[0]) / dt + 1e-7)))
    # 最多记录 1 + ceil(steps / save_stride) 帧（包含第 0 帧）。
    max_frames = 1 + (steps + save_stride - 1) // save_stride
    recorder = RolloutRecorder(
        max_frames, state.positions.shape, previous_body.shape, inv_perm=inv_perm, skin=skin,
    )
    # 先记录初始帧，保证输出至少包含 t=0 的状态。
    recorder.record(state.frame, state.positions, previous_body)

    # failure 记录异常摘要；无论成功失败，finally 都会写出结果文件。
    failure = None
    # 无 JointBody（或使用支持批量的 DeformableBody）且启用 CUDA graph 时，可以按 save/check 步长的对齐点批量推进多帧。
    # 否则每次只推进一步（strides=(1,)）。
    can_batch = (joint_body is None or isinstance(joint_body, DeformableBody)) and solver.config.cuda_graph
    strides = (save_stride, check_stride) if can_batch else (1,)
    try:
        # 每次循环推进到 min(下一个 save 对齐点, 下一个 check 对齐点, 总步数)。
        while state.frame < steps:
            start = state.frame
            # 取下一个 save 对齐点与下一个 check 对齐点中较近者（再与总步数取小），以批处理推进。
            step = min(min((start // stride + 1) * stride for stride in strides), steps)
            # 为区间内每一帧构造控制量：躯体位置、固定点目标与附着目标（若适用）。
            controls = []
            for frame in range(start + 1, step + 1):
                t = frame * dt
                body = scene.body_at(t)
                pins = scene.pins_at(t).to(device) if solver.has_pins else None
                att = scene.targets(body) if has_attachments and joint_body is None else None
                controls.append(Control(previous_body, body, pins, att))
                previous_body = body

            # 仅在检查点或最后一步计算能量与指标，减少开销。
            measure_step = step % check_stride == 0 or step == steps
            with torch.no_grad():
                # JointBody 每次只处理一个控制量；普通求解器可批量处理多帧。
                if joint_body is None:
                    terms = solver.step_many(state, controls, compute_last_energy=measure_step)
                elif isinstance(joint_body, DeformableBody):
                    terms = joint_body.step_many(state, controls, compute_last_energy=measure_step)
                    body = joint_body.positions
                else:
                    terms = joint_body.step(state, controls[0], compute_energy=measure_step)
                    body = joint_body.positions

            # 到达保存步或最后一步时录制当前状态。
            if step % save_stride == 0 or step == steps:
                recorder.record(state.frame, state.positions, body)
            # 写出 metrics.jsonl（每行一个 JSON）并同步打印到终端。
            if measure_step:
                row = compute_metrics(state, model, solver, joint_body, body, terms, dt, time.monotonic() - started)
                line = json.dumps(row)
                with (out / "metrics.jsonl").open("a") as handle:
                    handle.write(line + "\n")
                print(line, flush=True)
    # 捕获异常以记录失败状态，随后原样抛出，避免掩盖错误。
    except (Exception, KeyboardInterrupt) as error:
        failure = f"{type(error).__name__}: {error}"
        raise
    finally:
        # 若最后一次录制不是当前帧（例如失败中断或步数不对齐），补录当前帧。
        if recorder.saved_steps[-1] != state.frame:
            if joint_body is not None:
                actual_body = joint_body.positions
            else:
                actual_body = scene.body_at(state.frame * dt)
            recorder.record(state.frame, state.positions, actual_body)
        # result.json 汇总用例名、权重路径、完成步数与总步数、状态和耗时。
        result = {
            "case": path.stem,
            "weights": str(checkpoint_path),
            "collision_backend": config.solver.collision_backend,
            "steps": state.frame,
            "total_steps": steps,
            "status": "failed" if failure else "complete",
            "failure": failure,
            "seconds": round(time.monotonic() - started, 3),
        }
        # 保存时使用重排前的面/部件信息（orig_faces/orig_components）。
        recorder.save(
            out,
            faces=orig_faces,
            body_faces=scene.body_faces,
            components=orig_components,
            face_components=face_components,
            dt=dt,
            save_stride=save_stride,
            result=result,
        )


# 命令行入口。
# --config: plan YAML 路径（相对路径以当前工作目录解析）；
# --weights: 训练得到的 checkpoint；
# --output: rollout 输出目录（必须不存在）。
def main():
    # description 直接使用模块 docstring。
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True, help="Model weights checkpoint")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--collision-backend", choices=("grid", "counting"), help="Override solver.collision_backend")
    parser.add_argument("--deformable-body", action=argparse.BooleanOptionalAction, default=None,
                        help="Enable or disable DeformableBody co-simulation (defaults to scene YAML)")
    parser.add_argument("--body-target-stiffness", type=float, default=100.0)
    parser.add_argument("--body-membrane-stiffness", type=float, default=800.0)
    parser.add_argument("--body-regularization", choices=("membrane", "laplacian", "none"), default="membrane")
    parser.add_argument("--body-query-radius-scale", type=float, default=1.2)
    args = parser.parse_args()
    # 解析完成后交给 run_rollout 执行实际流程：
    # --deformable-body 为 True 时由命令行刚度等参数构造 DeformableBodyConfig，
    # 为 False 时显式禁用，缺省则交由 plan 中的 deformable_body 字段决定。
    if args.deformable_body is True:
        db_cfg = DeformableBodyConfig(
            target_stiffness=args.body_target_stiffness,
            membrane_stiffness=args.body_membrane_stiffness,
            regularization=args.body_regularization,
            query_radius_scale=args.body_query_radius_scale,
        )
    elif args.deformable_body is False:
        db_cfg = False
    else:
        db_cfg = None
    run_rollout(
        args.config, args.weights, args.output,
        collision_backend=args.collision_backend, deformable_body=db_cfg,
    )


if __name__ == "__main__":
    main()
