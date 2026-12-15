# 布料-刚体联合步进器。
# 在整体流程中的位置：属于推理侧的可选路径（见 infer.py），当场景包含刚体运动
# （plan 中有 body_motion）时，用本类替代 Solver.step 来同时推进布料顶点与刚体顶点。
# 核心思想：把布料与刚体拼成一个联合网格，用 BodyDAT 的 Divide-and-Truncate 对
# 两者的位移做统一截断，从而保证快速移动的刚体也不会穿透布料。
from dataclasses import replace
from weakref import proxy

import torch
import triton
import warp as wp

from ..collision.hash import GridQuery
from ..collision.joint import BodyDAT
from ..energy import StitchEnergy, cross_contact, scalar_terms
from ..energy.contact import _pack_and_drift, _reset_cross_stats
from ..state import ContactPairs, ContactSnapshot, History, State
from ..warp_utils import from_torch, stream_from_torch

wp.set_module_options({"enable_backward": False})

# JointIterationGraph status buffer layout.
# 状态缓冲索引：当前迭代数、迭代上限、容量溢出标志、累计更新次数、接触检测次数。
_J_ITER = wp.constant(0)
_J_LIMIT = wp.constant(1)
_J_OVERFLOW = wp.constant(2)
_J_UPDATES = wp.constant(3)
_J_STEP_DETS = wp.constant(4)
_J_STATUS_SIZE = 5


# 把布料数组 a 与刚体数组 b 拼接成一个长度为 2*... 的联合数组（前 nv 个为布料，之后为刚体）。
@wp.kernel
def _jpack_two(a: wp.array[wp.vec3], b: wp.array[wp.vec3], out: wp.array[wp.vec3], nv: int):
    i = wp.tid()
    if i < nv:
        out[i] = a[i]
    else:
        out[i] = b[i - nv]


# 构造联合 proposal：布料取 candidate+upd，刚体直接取目标位置 body_target（刚体由控制目标驱动）。
@wp.kernel
def _jpack_proposal(cand: wp.array[wp.vec3], upd: wp.array[wp.vec3],
                    body_target: wp.array[wp.vec3], out: wp.array[wp.vec3], nv: int):
    i = wp.tid()
    if i < nv:
        out[i] = cand[i] + upd[i]
    else:
        out[i] = body_target[i - nv]


# 判断累计更新次数是否达到 refresh_interval，以决定是否刷新联合接触检测。
@wp.kernel
def _jcheck_interval(status: wp.array[int], refresh_flag: wp.array[int], interval: int):
    refresh_flag[0] = wp.int32(interval > 0 and status[_J_UPDATES] >= interval)


# 步首联合投影后的收尾：写回布料 candidate 与刚体位置（未参与接触的刚体表面顶点保持 frame_body），
# 重置迭代计数、更新 refresh/body_dirty 标志，并决定是否进入迭代循环。
@wp.kernel
def _jinit_post_dat(
    dat_out: wp.array[wp.vec3], frame_body: wp.array[wp.vec3],
    candidate: wp.array[wp.vec3], body_pos: wp.array[wp.vec3],
    body_surface: wp.array[int], dat_flags: wp.array[int],
    status: wp.array[int], condition: wp.array[int],
    refresh_flag: wp.array[int], body_dirty_flag: wp.array[int],
    has_unused: int, nv: int,
):
    i = wp.tid()
    if i < nv:
        candidate[i] = dat_out[i]
    else:
        j = i - nv
        if has_unused != 0 and body_surface[j] == 0:
            body_pos[j] = frame_body[j]
        else:
            body_pos[j] = dat_out[i]
    if i == 0:
        status[_J_ITER] = 0
        status[_J_UPDATES] += 1
        refresh_flag[0] = wp.int32(dat_flags[0] != 0 and status[_J_OVERFLOW] == 0)
        body_dirty_flag[0] = 1
        condition[0] = wp.int32(status[_J_LIMIT] > 0 and status[_J_OVERFLOW] == 0)


# 接受一次迭代结果：布料写回 candidate 并记录本步更新量/梯度/log_scale（截断到最大值）；
# 刚体写回位置，若未使用顶点在目标位置与投影结果间发生变化则标记 body_dirty。
@wp.kernel
def _jaccept_iter(
    dat_out: wp.array[wp.vec3],
    candidate: wp.array[wp.vec3], body_pos: wp.array[wp.vec3], body_target: wp.array[wp.vec3],
    body_surface: wp.array[int],
    grad_src: wp.array[wp.vec3], scale_src: wp.array[wp.vec3],
    last_grad: wp.array[wp.vec3], last_upd: wp.array[wp.vec3], log_scale: wp.array[wp.vec3],
    dat_flags: wp.array[int],
    has_unused: int, max_log_scale: float, nv: int,
):
    i = wp.tid()
    if i < nv:
        p = dat_out[i]
        last_upd[i] = p - candidate[i]
        last_grad[i] = grad_src[i]
        candidate[i] = p
        if i < log_scale.shape[0]:
            s = scale_src[i]
            log_scale[i] = wp.vec3(
                wp.min(s[0], max_log_scale),
                wp.min(s[1], max_log_scale),
                wp.min(s[2], max_log_scale),
            )
    else:
        j = i - nv
        old_b = body_pos[j]
        if has_unused != 0:
            new_b = body_target[j] if body_surface[j] == 0 else dat_out[i]
            if new_b[0] != old_b[0] or new_b[1] != old_b[1] or new_b[2] != old_b[2]:
                dat_flags[1] = 1
            body_pos[j] = new_b
        else:
            body_pos[j] = dat_out[i]


# 推进迭代状态：迭代/更新计数递增，根据接触刷新需求与迭代上限更新各标志。
@wp.kernel
def _jadvance_flags(
    dat_flags: wp.array[int], status: wp.array[int], condition: wp.array[int],
    refresh_flag: wp.array[int], body_dirty_flag: wp.array[int], interval: int,
):
    status[_J_ITER] += 1
    status[_J_UPDATES] += 1
    need_ref = dat_flags[0] != 0 or (interval > 0 and status[_J_UPDATES] >= interval)
    refresh_flag[0] = wp.int32(need_ref)
    body_dirty_flag[0] = wp.int32(dat_flags[1] != 0)
    condition[0] = wp.int32(status[_J_ITER] < status[_J_LIMIT] and status[_J_OVERFLOW] == 0)


# 检查联合检测是否成功（safe）：成功则重置更新计数并清零刷新标志；
# 否则标记溢出并终止迭代，交由 Python 侧扩容后恢复。
@wp.kernel
def _jcheck_refresh(safe: wp.array[int], status: wp.array[int],
                    condition: wp.array[int], refresh_flag: wp.array[int]):
    if safe[0] != 0:
        status[_J_UPDATES] = 0
        status[_J_STEP_DETS] += 1
        refresh_flag[0] = 0
    else:
        status[_J_OVERFLOW] = 1
        condition[0] = 0


# 步末收尾（GPU 常驻路径）：由最终位置差分回写速度并滚动 positions/velocity；
# 仅在 finish_flag 非零（不评估能量时）且未溢出时执行。
@wp.kernel
def _jfinish_step(
    candidate: wp.array[wp.vec3], positions: wp.array[wp.vec3],
    velocity: wp.array[wp.vec3], previous_velocity: wp.array[wp.vec3],
    status: wp.array[int], finish_flag: wp.array[int], dt: float,
):
    if finish_flag[0] == 0 or status[_J_OVERFLOW] != 0:
        return
    i = wp.tid()
    previous_velocity[i] = velocity[i]
    velocity[i] = (candidate[i] - positions[i]) / dt
    positions[i] = candidate[i]


# 分配联合接触对缓冲（顶点-三角形与边-边各 2 行）并复用给定 bucket 边界。
def _alloc_pair_buf(vt_cap: int, ee_cap: int, device, bucket_ends: torch.Tensor, radius: float) -> ContactPairs:
    v_buf = torch.empty((2, vt_cap), dtype=torch.int32, device=device)
    e_buf = torch.empty((2, ee_cap), dtype=torch.int32, device=device)
    return ContactPairs(v_buf[0], v_buf[1], e_buf[0], e_buf[1],
                        bucket_ends=bucket_ends, bucket_radius=radius)


# 捕获式 CUDA Graph 执行器：把完整的布料-刚体联合步进（含迭代求解、联合投影、
# 按需接触刷新与可选的最终能量评估）录制为一次 graph replay，避免逐 kernel launch 开销。
# 采用“迭代循环捕获 + 溢出恢复”结构，多数步进在 GPU 上常驻完成。
class JointIterationGraph:
    """Captured CUDA Graph executing a full coupled cloth+body JointBody.step() on GPU."""

    def __init__(self, jb: "JointBody", state: State, control):
        self.jb = proxy(jb)
        self.solver = proxy(jb.solver)
        self.joint = jb.joint
        self.network = jb.solver.inference_network()
        device = state.positions.device
        self.device = device
        self.nv = jb.joint.nv
        self.nb = len(jb.positions)
        self.total_verts = self.nv + self.nb
        self.has_unused = int(jb.joint.has_unused_vertices)
        self.interval = int(jb.config.refresh_interval) if jb.config.refresh_interval is not None else 0
        self.pair_stiffness = float(jb.config.pair_contact_stiffness)
        self.pair_radius = (jb.solver.model.config.body_contact_radius
                            if jb.config.pair_contact_radius is None
                            else float(jb.config.pair_contact_radius))
        self.track_from = -1 if jb.joint.has_unused_vertices else self.nv
        self.body_surface_i32 = jb.joint.body_surface.to(torch.int32).contiguous()

        prev_vel = state.velocity if state.previous_velocity is None else state.previous_velocity
        self.state = State(
            state.positions.clone(),
            state.velocity.clone(),
            previous_velocity=prev_vel.clone(),
            history=state.history.clone(),
            candidate=state.candidate.clone(),
            inertial=state.inertial.clone(),
        )
        self.init_target = torch.empty_like(state.positions)
        self.control = replace(
            control,
            body_current=control.body_current.clone(),
            body_next=control.body_next.clone(),
            pin_targets=None if control.pin_targets is None else control.pin_targets.clone(),
        )
        self.frame_body = jb.positions.clone()
        self.body_pos = jb.positions.clone()
        self.body_target = control.body_next.clone()
        self.previous = torch.empty((self.total_verts, 3), dtype=torch.float32, device=device)
        self.combined = torch.empty((self.total_verts, 3), dtype=torch.float32, device=device)
        self.proposal = torch.empty((self.total_verts, 3), dtype=torch.float32, device=device)
        self.dat_out = torch.empty((self.total_verts, 3), dtype=torch.float32, device=device)
        self.dat_flags = torch.zeros(2, dtype=torch.int32, device=device)
        self.reference = torch.empty((self.total_verts, 3), dtype=torch.float32, device=device)
        self.cloth_reference = self.reference[:self.nv]

        self.body_contact = jb.body_contact
        self.prev_faces = jb.prev_faces
        self.solver.body_query.invalidate_cache(self.prev_faces)

        if isinstance(jb.solver.energy, StitchEnergy):
            base_stitch = jb.solver.energy
            self.energy = StitchEnergy(
                base_stitch.base, base_stitch.indices, base_stitch.ratios,
                base_stitch.stiffness, base_stitch.attachment_ids, base_stitch.attachment_stiffness,
            )
            if jb.targets is not None:
                self.energy.targets = jb.targets(self.body_pos).clone()
            else:
                self.energy.targets = None if base_stitch.targets is None else base_stitch.targets.clone()
        else:
            self.energy = jb.solver.energy

        # Fixed-capacity 16-bucketed pair buffers sized with 2x headroom over current counts.
        rad = float(jb.joint.dat.query_radius)
        snap_all = jb.joint.snapshot.contacts
        snap_cloth = jb.joint.cloth_snapshot.contacts
        snap_cross = jb.joint.cross_pairs
        all_vt_cap = max(2 * triton.next_power_of_2(max(len(snap_all.vertex_ids), 1)), 262144)
        all_ee_cap = max(2 * triton.next_power_of_2(max(len(snap_all.edge_a), 1)), 524288)
        cloth_vt_cap = max(2 * triton.next_power_of_2(max(len(snap_cloth.vertex_ids), 1)), 262144)
        cloth_ee_cap = max(2 * triton.next_power_of_2(max(len(snap_cloth.edge_a), 1)), 524288)
        cross_vt_cap = max(2 * triton.next_power_of_2(max(len(snap_cross.vertex_ids), 1)), 65536)
        cross_ee_cap = max(2 * triton.next_power_of_2(max(len(snap_cross.edge_a), 1)), 131072)

        self.all_bends = torch.zeros(32, dtype=torch.int32, device=device)
        self.cloth_bends = torch.zeros(32, dtype=torch.int32, device=device)
        self.cross_bends = torch.zeros(32, dtype=torch.int32, device=device)
        self.all_pairs = _alloc_pair_buf(all_vt_cap, all_ee_cap, device, self.all_bends, rad)
        self.cloth_pairs = _alloc_pair_buf(cloth_vt_cap, cloth_ee_cap, device, self.cloth_bends, rad)
        self.cross_pairs = _alloc_pair_buf(cross_vt_cap, cross_ee_cap, device, self.cross_bends, rad)
        self.all_snapshot = ContactSnapshot(self.reference, self.all_pairs)

        self.jcounts = torch.zeros(6, dtype=torch.int32, device=device)
        self.all_pair_counts = self.jcounts[0:2]
        self.cloth_pair_counts = self.jcounts[2:4]
        self.safe_flag = torch.ones(1, dtype=torch.int32, device=device)
        self.status = torch.zeros(_J_STATUS_SIZE, dtype=torch.int32, device=device)
        self.condition = torch.ones(1, dtype=torch.int32, device=device)
        self.refresh_flag = torch.zeros(1, dtype=torch.int32, device=device)
        self.body_dirty_flag = torch.ones(1, dtype=torch.int32, device=device)
        self.init_flag = torch.ones(1, dtype=torch.int32, device=device)
        self.finish_flag = torch.ones(1, dtype=torch.int32, device=device)

        self.status_wp = wp.from_torch(self.status)
        self.condition_wp = wp.from_torch(self.condition)
        self.refresh_flag_wp = wp.from_torch(self.refresh_flag)
        self.body_dirty_flag_wp = wp.from_torch(self.body_dirty_flag)
        self.init_flag_wp = wp.from_torch(self.init_flag)
        self.finish_flag_wp = wp.from_torch(self.finish_flag)
        self.safe_flag_wp = wp.from_torch(self.safe_flag)
        self.dat_flags_wp = wp.from_torch(self.dat_flags)
        self.body_surface_wp = wp.from_torch(self.body_surface_i32)

        # Ensure cross_contact drift buffers exist before capture.
        if not hasattr(jb.joint, "_cross_drift_stats"):
            jb.joint._cross_drift_stats = torch.zeros(8, dtype=torch.int32, device=device)
            jb.joint._cross_empty_i32 = torch.empty(0, dtype=torch.int32, device=device)
        sm_count = torch.cuda.get_device_properties(device).multi_processor_count
        self.cross_fixed_grid = sm_count * 4 * 256

        source_query = jb.joint.detector.captured_query
        eng_vt = max(source_query.capacities[0], all_vt_cap)
        eng_ee = max(source_query.capacities[1], all_ee_cap)
        self.query = GridQuery(
            jb.joint.detector, source_query.positions, source_query.radius, source_query.epsilon,
            (eng_vt, eng_ee), capture=False,
        )
        self.resident = False
        self._capture(state, control)

    # 从 JointBody 的跨步快照复制接触对、bucket 边界与更新计数到 graph 预分配缓冲。
    def load_snapshots_from_joint(self):
        joint = self.joint
        self.reference.copy_(joint.snapshot.reference)
        for dst, src in zip(self.all_pairs.tensors(), joint.snapshot.contacts.tensors()):
            dst[:len(src)].copy_(src)
        for dst, src in zip(self.cloth_pairs.tensors(), joint.cloth_snapshot.contacts.tensors()):
            dst[:len(src)].copy_(src)
        for dst, src in zip(self.cross_pairs.tensors(), joint.cross_pairs.tensors()):
            dst[:len(src)].copy_(src)
        self.all_bends.copy_(joint.snapshot.contacts.bucket_ends)
        self.cloth_bends.copy_(joint.cloth_snapshot.contacts.bucket_ends)
        self.cross_bends.copy_(joint.cross_pairs.bucket_ends)
        self.jcounts[0].fill_(len(joint.snapshot.contacts.vertex_ids))
        self.jcounts[1].fill_(len(joint.snapshot.contacts.edge_a))
        self.jcounts[2].fill_(len(joint.cloth_snapshot.contacts.vertex_ids))
        self.jcounts[3].fill_(len(joint.cloth_snapshot.contacts.edge_a))
        self.jcounts[4].fill_(len(joint.cross_pairs.vertex_ids))
        self.jcounts[5].fill_(len(joint.cross_pairs.edge_a))
        self.status[_J_UPDATES].fill_(joint.updates)

    # 把外部 State/control/刚体位置复制进 graph 常驻缓冲（外部步进与续跑恢复共用）。
    def load_state(self, state: State, control, body_pos: torch.Tensor):
        prev_vel = state.velocity if state.previous_velocity is None else state.previous_velocity
        targets = [
            self.state.positions, self.state.velocity, self.state.previous_velocity,
            self.state.history.last_gradient, self.state.history.last_update, self.state.history.log_scale,
            self.state.candidate, self.state.inertial,
            self.body_pos, self.body_target, self.control.body_current, self.control.body_next,
        ]
        sources = [
            state.positions, state.velocity, prev_vel,
            state.history.last_gradient, state.history.last_update, state.history.log_scale,
            state.candidate, state.inertial,
            body_pos, control.body_next, control.body_current, control.body_next,
        ]
        if control.pin_targets is not None and self.control.pin_targets is not None:
            targets.append(self.control.pin_targets)
            sources.append(control.pin_targets)
        torch._foreach_copy_(targets, sources)

    # 仅在刚体发生移动时重建刚体 BVH，并刷新 StitchEnergy 的 attachment 目标。
    def _refit_and_targets(self):
        bq = self.solver.body_query
        bq.refit(self.body_pos, merged=len(bq.components) == 1)
        if self.jb.targets is not None and self.energy.targets is not None:
            self.energy.targets.copy_(self.jb.targets(self.body_pos))

    # 刷新联合接触检测：拼接布料 candidate 与刚体位置作为 reference，
# 重新计算网格接触并分区到 all/cloth/cross 三类接触对缓冲，更新刷新/溢出标志。
    def _refresh_joint(self):
        wp.launch(_jpack_two, self.total_verts, inputs=[
            from_torch(self.state.candidate, dtype=wp.vec3),
            from_torch(self.body_pos, dtype=wp.vec3),
            from_torch(self.reference, dtype=wp.vec3),
            self.nv,
        ])
        self.query.positions.copy_(self.reference)
        self.query.calculate()
        self.query.counting.partition_joint_into(
            self.all_pairs, self.cloth_pairs, self.cross_pairs,
            self.all_bends, self.cloth_bends, self.cross_bends,
            self.jcounts, self.safe_flag,
            self.nv, self.joint.nf, self.joint.ne, self.joint.surface_mask_i32,
        )
        wp.launch(_jcheck_refresh, 1, inputs=[
            self.safe_flag_wp, self.status_wp, self.condition_wp, self.refresh_flag_wp,
        ])

    # 步首（graph 捕获版）：记录本帧起始刚体位置、保存对接触摩擦参考（布料位置+frame_body）、
    # 预测惯性/target 初值，并把 first projection（布料向 init_target 运动、刚体不动）一次投影。
    # 首次投影后 body_dirty=True 保证第一次接触查询会 refit 刚体 BVH。
    def _step_init(self):
        self.frame_body.copy_(self.body_pos)
        if self.pair_stiffness:
            wp.launch(_jpack_two, self.total_verts, inputs=[
                from_torch(self.state.positions, dtype=wp.vec3),
                from_torch(self.frame_body, dtype=wp.vec3),
                from_torch(self.previous, dtype=wp.vec3),
                self.nv,
            ])
        self.solver.predict(self.state, self.control,
                            inertial_out=self.state.inertial, target_out=self.init_target)
        if self.interval > 0:
            wp.launch(_jcheck_interval, 1, inputs=[self.status_wp, self.refresh_flag_wp, self.interval])
            wp.capture_if(self.refresh_flag_wp, self._refresh_joint_from_positions, stream=self._cap_stream)
        wp.launch(_jpack_two, self.total_verts, inputs=[
            from_torch(self.state.positions, dtype=wp.vec3),
            from_torch(self.frame_body, dtype=wp.vec3),
            from_torch(self.combined, dtype=wp.vec3),
            self.nv,
        ])
        wp.launch(_jpack_two, self.total_verts, inputs=[
            from_torch(self.init_target, dtype=wp.vec3),
            from_torch(self.frame_body, dtype=wp.vec3),
            from_torch(self.proposal, dtype=wp.vec3),
            self.nv,
        ])
        self.joint.dat.project(
            self.all_snapshot, self.proposal, self.combined,
            pair_counts=self.all_pair_counts,
            positions_out=self.dat_out, refresh_out=self.dat_flags,
            track_moved_from=self.track_from,
        )
        wp.launch(_jinit_post_dat, self.total_verts, inputs=[
            from_torch(self.dat_out, dtype=wp.vec3),
            from_torch(self.frame_body, dtype=wp.vec3),
            from_torch(self.state.candidate, dtype=wp.vec3),
            from_torch(self.body_pos, dtype=wp.vec3),
            self.body_surface_wp, self.dat_flags_wp,
            self.status_wp, self.condition_wp, self.refresh_flag_wp, self.body_dirty_flag_wp,
            self.has_unused, self.nv,
        ])
        wp.capture_if(self.refresh_flag_wp, self._refresh_joint, stream=self._cap_stream)

    # 在刷新间隔触发时基于当前 positions（而非 candidate）执行联合接触检测。
    def _refresh_joint_from_positions(self):
        wp.launch(_jpack_two, self.total_verts, inputs=[
            from_torch(self.state.positions, dtype=wp.vec3),
            from_torch(self.frame_body, dtype=wp.vec3),
            from_torch(self.reference, dtype=wp.vec3),
            self.nv,
        ])
        self.query.positions.copy_(self.reference)
        self.query.calculate()
        self.query.counting.partition_joint_into(
            self.all_pairs, self.cloth_pairs, self.cross_pairs,
            self.all_bends, self.cloth_bends, self.cross_bends,
            self.jcounts, self.safe_flag,
            self.nv, self.joint.nf, self.joint.ne, self.joint.surface_mask_i32,
        )
        wp.launch(_jcheck_refresh, 1, inputs=[
            self.safe_flag_wp, self.status_wp, self.condition_wp, self.refresh_flag_wp,
        ])

    # 迭代体（graph 捕获版）：相当于 eager 路径单轮迭代：
# 1) 刚体移动时按需 refit 并刷新 attachment 目标；
# 2) 查询布料-刚体最近点接触；
# 3) 组装网络输入（能量梯度含 body_contact 与布料自接触）；
# 4) 若启用对接触，把跨布料-刚体对接触梯度原地累加到 grad；
# 5) 网络产生布料位移，刚体直接向 body_target 移动；
# 6) 联合 DAT 投影后接受结果、推进标志，并在需要时刷新联合检测。
    def _iteration(self):
        solver = self.solver
        wp.capture_if(self.body_dirty_flag_wp, self._refit_and_targets, stream=self._cap_stream)
        solver.body_query.query_into(
            self.state.candidate, self.body_pos, self.frame_body, self.body_contact,
            max_dist=self.jb.body_max_dist, cull_radius=self.jb.body_max_dist,
            prev_faces=self.prev_faces, refit=False,
        )
        grad = self.energy.gradient(
            self.state.candidate, self.state.inertial, self.state.positions, self.body_contact,
            cloth_pairs=self.cloth_pairs, pair_counts=self.cloth_pair_counts,
            reference=self.cloth_reference,
        )
        if self.pair_stiffness:
            wp.launch(_reset_cross_stats, 1, inputs=[from_torch(self.joint._cross_drift_stats)])
            wp.launch(_pack_and_drift, ((self.total_verts + 255) // 256) * 256, inputs=[
                from_torch(self.state.candidate, dtype=wp.vec3),
                from_torch(self.body_pos, dtype=wp.vec3),
                from_torch(self.reference, dtype=wp.vec3),
                from_torch(self.combined, dtype=wp.vec3),
                from_torch(self.joint._cross_drift_stats),
                self.nv, self.total_verts,
            ])
            cross_contact(
                self.joint, self.state.candidate, self.body_pos, self.pair_stiffness,
                gradient=True, previous=self.previous, radius=self.pair_radius,
                friction=solver.model.material.friction, current=self.combined, out=grad,
                pairs=self.cross_pairs, reference=self.reference,
                fixed_grid=self.cross_fixed_grid, precomputed_drift=True,
            )
        else:
            wp.launch(_jpack_two, self.total_verts, inputs=[
                from_torch(self.state.candidate, dtype=wp.vec3),
                from_torch(self.body_pos, dtype=wp.vec3),
                from_torch(self.combined, dtype=wp.vec3),
                self.nv,
            ])

        update, history = self.network(
            gradient=grad[None], history=self.state.history,
            pinned=solver.model.pinned, graph=solver.graph,
        )
        wp.launch(_jpack_proposal, self.total_verts, inputs=[
            from_torch(self.state.candidate, dtype=wp.vec3),
            from_torch(update[0], dtype=wp.vec3),
            from_torch(self.body_target, dtype=wp.vec3),
            from_torch(self.proposal, dtype=wp.vec3),
            self.nv,
        ])
        self.joint.dat.project(
            self.all_snapshot, self.proposal, self.combined,
            pair_counts=self.all_pair_counts,
            positions_out=self.dat_out, refresh_out=self.dat_flags,
            track_moved_from=self.track_from,
        )
        wp.launch(_jaccept_iter, self.total_verts, inputs=[
            from_torch(self.dat_out, dtype=wp.vec3),
            from_torch(self.state.candidate, dtype=wp.vec3),
            from_torch(self.body_pos, dtype=wp.vec3),
            from_torch(self.body_target, dtype=wp.vec3),
            self.body_surface_wp,
            from_torch(history.last_gradient[0], dtype=wp.vec3),
            from_torch(history.log_scale[0], dtype=wp.vec3),
            from_torch(self.state.history.last_gradient[0], dtype=wp.vec3),
            from_torch(self.state.history.last_update[0], dtype=wp.vec3),
            from_torch(self.state.history.log_scale[0], dtype=wp.vec3),
            self.dat_flags_wp,
            self.has_unused, 1.0e30 if solver.max_log_scale is None else float(solver.max_log_scale), self.nv,
        ])
        wp.launch(_jadvance_flags, 1, inputs=[
            self.dat_flags_wp, self.status_wp, self.condition_wp,
            self.refresh_flag_wp, self.body_dirty_flag_wp, self.interval,
        ])
        wp.capture_if(self.refresh_flag_wp, self._refresh_joint, stream=self._cap_stream)

    # 启动步末收尾 kernel（由最终位置差分回写速度）。
    def _launch_finish(self):
        wp.launch(_jfinish_step, self.nv, inputs=[
            from_torch(self.state.candidate, dtype=wp.vec3),
            from_torch(self.state.positions, dtype=wp.vec3),
            from_torch(self.state.velocity, dtype=wp.vec3),
            from_torch(self.state.previous_velocity, dtype=wp.vec3),
            self.status_wp, self.finish_flag_wp, float(self.solver.model.config.dt),
        ])

    # 捕获前预热：在独立 stream 上执行一次完整的 eager 初始化/迭代/刷新/收尾，
# 分配并初始化所有延迟缓冲，然后恢复初始状态与快照，避免 graph 录制时触发分配。
    def _warmup(self, state, control):
        self.load_state(state, control, self.jb.positions)
        self.load_snapshots_from_joint()
        self.status[_J_LIMIT].fill_(self.solver.config.iterations)
        self._refit_and_targets()
        self.solver.body_query.query_into(
            self.state.candidate, self.body_pos, self.frame_body, self.body_contact,
            max_dist=self.jb.body_max_dist, cull_radius=self.jb.body_max_dist,
            prev_faces=self.prev_faces, refit=False,
        )
        self._step_init_eager()
        self._iteration_eager()
        self._refresh_joint()
        self.finish_flag.zero_()
        self._launch_finish()
        self.load_state(state, control, self.jb.positions)
        self.load_snapshots_from_joint()
        self.solver.body_query.invalidate_cache(self.prev_faces)
        self._refit_and_targets()

    # 步首（非捕获/eager 版，供预热使用）：逻辑与 _step_init 相同，但不含刷新条件捕获。
    def _step_init_eager(self):
        self.frame_body.copy_(self.body_pos)
        if self.pair_stiffness:
            wp.launch(_jpack_two, self.total_verts, inputs=[
                from_torch(self.state.positions, dtype=wp.vec3),
                from_torch(self.frame_body, dtype=wp.vec3),
                from_torch(self.previous, dtype=wp.vec3),
                self.nv,
            ])
        self.solver.predict(self.state, self.control,
                            inertial_out=self.state.inertial, target_out=self.init_target)
        wp.launch(_jpack_two, self.total_verts, inputs=[
            from_torch(self.state.positions, dtype=wp.vec3),
            from_torch(self.frame_body, dtype=wp.vec3),
            from_torch(self.combined, dtype=wp.vec3),
            self.nv,
        ])
        wp.launch(_jpack_two, self.total_verts, inputs=[
            from_torch(self.init_target, dtype=wp.vec3),
            from_torch(self.frame_body, dtype=wp.vec3),
            from_torch(self.proposal, dtype=wp.vec3),
            self.nv,
        ])
        self.joint.dat.project(
            self.all_snapshot, self.proposal, self.combined,
            pair_counts=self.all_pair_counts,
            positions_out=self.dat_out, refresh_out=self.dat_flags,
            track_moved_from=self.track_from,
        )
        wp.launch(_jinit_post_dat, self.total_verts, inputs=[
            from_torch(self.dat_out, dtype=wp.vec3),
            from_torch(self.frame_body, dtype=wp.vec3),
            from_torch(self.state.candidate, dtype=wp.vec3),
            from_torch(self.body_pos, dtype=wp.vec3),
            self.body_surface_wp, self.dat_flags_wp,
            self.status_wp, self.condition_wp, self.refresh_flag_wp, self.body_dirty_flag_wp,
            self.has_unused, self.nv,
        ])

    # 迭代体（eager 预热版）：逻辑与 _iteration 相同，但不含 body_dirty 条件 refit 与刷新捕获。
    def _iteration_eager(self):
        solver = self.solver
        grad = self.energy.gradient(
            self.state.candidate, self.state.inertial, self.state.positions, self.body_contact,
            cloth_pairs=self.cloth_pairs, pair_counts=self.cloth_pair_counts,
            reference=self.cloth_reference,
        )
        if self.pair_stiffness:
            wp.launch(_reset_cross_stats, 1, inputs=[from_torch(self.joint._cross_drift_stats)])
            wp.launch(_pack_and_drift, ((self.total_verts + 255) // 256) * 256, inputs=[
                from_torch(self.state.candidate, dtype=wp.vec3),
                from_torch(self.body_pos, dtype=wp.vec3),
                from_torch(self.reference, dtype=wp.vec3),
                from_torch(self.combined, dtype=wp.vec3),
                from_torch(self.joint._cross_drift_stats),
                self.nv, self.total_verts,
            ])
            cross_contact(
                self.joint, self.state.candidate, self.body_pos, self.pair_stiffness,
                gradient=True, previous=self.previous, radius=self.pair_radius,
                friction=solver.model.material.friction, current=self.combined, out=grad,
                pairs=self.cross_pairs, reference=self.reference,
                fixed_grid=self.cross_fixed_grid, precomputed_drift=True,
            )
        else:
            wp.launch(_jpack_two, self.total_verts, inputs=[
                from_torch(self.state.candidate, dtype=wp.vec3),
                from_torch(self.body_pos, dtype=wp.vec3),
                from_torch(self.combined, dtype=wp.vec3),
                self.nv,
            ])
        update, history = self.network(
            gradient=grad[None], history=self.state.history,
            pinned=solver.model.pinned, graph=solver.graph,
        )
        wp.launch(_jpack_proposal, self.total_verts, inputs=[
            from_torch(self.state.candidate, dtype=wp.vec3),
            from_torch(update[0], dtype=wp.vec3),
            from_torch(self.body_target, dtype=wp.vec3),
            from_torch(self.proposal, dtype=wp.vec3),
            self.nv,
        ])
        self.joint.dat.project(
            self.all_snapshot, self.proposal, self.combined,
            pair_counts=self.all_pair_counts,
            positions_out=self.dat_out, refresh_out=self.dat_flags,
            track_moved_from=self.track_from,
        )
        wp.launch(_jaccept_iter, self.total_verts, inputs=[
            from_torch(self.dat_out, dtype=wp.vec3),
            from_torch(self.state.candidate, dtype=wp.vec3),
            from_torch(self.body_pos, dtype=wp.vec3),
            from_torch(self.body_target, dtype=wp.vec3),
            self.body_surface_wp,
            from_torch(history.last_gradient[0], dtype=wp.vec3),
            from_torch(history.log_scale[0], dtype=wp.vec3),
            from_torch(self.state.history.last_gradient[0], dtype=wp.vec3),
            from_torch(self.state.history.last_update[0], dtype=wp.vec3),
            from_torch(self.state.history.log_scale[0], dtype=wp.vec3),
            self.dat_flags_wp,
            self.has_unused, 1.0e30 if solver.max_log_scale is None else float(solver.max_log_scale), self.nv,
        ])
        wp.launch(_jadvance_flags, 1, inputs=[
            self.dat_flags_wp, self.status_wp, self.condition_wp,
            self.refresh_flag_wp, self.body_dirty_flag_wp, self.interval,
        ])

    # 录制 CUDA Graph：捕获 init 条件块、while 迭代循环与步末 kernel，保存 Warp graph 句柄。
    def _capture(self, state, control):
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        warp_stream = stream_from_torch(stream)
        self._cap_stream = warp_stream
        with torch.cuda.stream(stream), wp.ScopedStream(warp_stream, sync_enter=False, sync_exit=False):
            self._warmup(state, control)
        torch.cuda.current_stream(self.device).wait_stream(stream)
        self.pool = torch.cuda.MemPool()
        self.graph = torch.cuda.CUDAGraph()
        with (torch.cuda.graph(self.graph, stream=stream), torch.cuda.use_mem_pool(self.pool),
              wp.ScopedStream(warp_stream, sync_enter=False, sync_exit=False)):
            wp.capture_begin(stream=warp_stream, external=True)
            try:
                wp.capture_if(self.init_flag_wp, self._step_init, stream=warp_stream)
                wp.capture_while(self.condition_wp, self._iteration, stream=warp_stream)
                self._launch_finish()
            finally:
                self.wp_graph = wp.capture_end(stream=warp_stream)
        self._cap_stream = None

    # 把 graph 常驻缓冲中的接触计数与快照写回 JointBody，供外部查询/能量评估使用。
    def sync_snapshots_to_joint(self):
        av, ae, cv, ce, xv, xe = self.jcounts.tolist()
        rad = float(self.joint.dat.query_radius)
        ref = self.reference.clone()
        all_p = ContactPairs(
            self.all_pairs.vertex_ids[:av], self.all_pairs.face_ids[:av],
            self.all_pairs.edge_a[:ae], self.all_pairs.edge_b[:ae],
            bucket_ends=self.all_bends.clone(), bucket_radius=rad,
        )
        cloth_p = ContactPairs(
            self.cloth_pairs.vertex_ids[:cv], self.cloth_pairs.face_ids[:cv],
            self.cloth_pairs.edge_a[:ce], self.cloth_pairs.edge_b[:ce],
            bucket_ends=self.cloth_bends.clone(), bucket_radius=rad,
        )
        cross_p = ContactPairs(
            self.cross_pairs.vertex_ids[:xv], self.cross_pairs.face_ids[:xv],
            self.cross_pairs.edge_a[:xe], self.cross_pairs.edge_b[:xe],
            bucket_ends=self.cross_bends.clone(), bucket_radius=rad,
        )
        self.joint.snapshot = ContactSnapshot(ref, all_p)
        self.joint.cloth_snapshot = ContactSnapshot(ref[:self.nv], cloth_p)
        self.joint.cross_pairs = cross_p

    # 执行一次 graph replay；返回 (迭代数, 溢出标志, 更新次数, 本步检测次数)。
    def run_step(self, state: State, control, *, compute_energy: bool) -> tuple[int, int, int, int]:
        if not self.resident:
            self.load_state(state, control, self.jb.positions)
            self.load_snapshots_from_joint()
            self.resident = True
        else:
            targets = [self.body_target, self.control.body_current, self.control.body_next]
            sources = [control.body_next, control.body_current, control.body_next]
            if control.pin_targets is not None and self.control.pin_targets is not None:
                targets.append(self.control.pin_targets)
                sources.append(control.pin_targets)
            torch._foreach_copy_(targets, sources)

        self.status[_J_LIMIT].fill_(self.solver.config.iterations)
        self.status[_J_OVERFLOW].zero_()
        self.status[_J_STEP_DETS].zero_()
        self.init_flag.fill_(1)
        self.finish_flag.fill_(0 if compute_energy else 1)
        self.graph.replay()
        iters, _, overflow, updates, step_dets = self.status.tolist()
        return iters, overflow, updates, step_dets

    # 溢出扩容后从被中断的迭代继续执行 graph，并保留 body_dirty 状态。
    def resume_from(self, start_iter: int, body_dirty: bool, *, compute_energy: bool) -> tuple[int, int, int, int]:
        self.load_snapshots_from_joint()
        self.status[_J_ITER].fill_(start_iter)
        self.status[_J_LIMIT].fill_(self.solver.config.iterations)
        self.status[_J_OVERFLOW].zero_()
        self.status[_J_STEP_DETS].zero_()
        self.body_dirty_flag.fill_(1 if body_dirty else 0)
        self.condition.fill_(1 if start_iter < self.solver.config.iterations else 0)
        self.init_flag.zero_()
        self.finish_flag.fill_(0 if compute_energy else 1)
        self.graph.replay()
        iters, _, overflow, updates, step_dets = self.status.tolist()
        return iters, overflow, updates, step_dets


class JointBody:
    """Coupled cloth-and-body stepper using joint DAT to keep fast-moving colliders intersection-free."""

    # 构造联合步进器。
    # 参数：
    #   solver：已构造的 Solver，提供网络、能量、接触查询与配置；
    #   body：刚体初始顶点位置；
    #   body_faces：刚体三角面片；
    #   config：JointBodyConfig（刷新间隔、自接触开关、布料-刚体对接触刚度/半径等）；
    #   targets：可选的可调用对象，输入刚体位置、输出 StitchEnergy 的 attachment 目标。
    # 副作用：构造联合 DAT、预分配刚体接触平面与上一帧最近面片缓冲。
    def __init__(self, solver, body, body_faces, config, targets=None):
        self.solver = solver
        self.config = config
        # 刚体顶点的当前世界位置，每个时间步会被投影结果更新。
        self.positions = body.clone()
        self.targets = targets
        # 联合 DAT：内部维护布料+刚体拼接后的接触快照与截断投影。
        self.joint = BodyDAT(solver.model, body, body_faces, solver.config, config)
        num_verts = len(solver.model.rest)
        # 布料-刚体接触平面预分配缓冲（每个布料顶点 × 刚体分量 × 3）。
        self.body_contact = solver.body_query.allocate_planes(num_verts, body.device)
        num_components = len(solver.body_query.components)
        # 时间一致性剔除所需的“上一帧最近刚体面片”形状：单分量 (n,)，多分量 (n, c)。
        if num_components == 1:
            prev_face_shape = (num_verts,)
        else:
            prev_face_shape = (num_verts, num_components)
        self.prev_faces = torch.full(prev_face_shape, -1, dtype=torch.int32, device=body.device)
        # 接触查询的最大距离：至少 1cm，或 4 倍刚体接触半径（推测：给快速运动留余量）。
        self.body_max_dist = max(0.01, 4.0 * solver.model.config.body_contact_radius)
        # 最近一次 step 的诊断指标（仅在 compute_energy=True 时填写）。
        self.metrics = {}
        # 惰性创建并常驻的 CUDA Graph 执行器（仅满足条件时使用）。
        self._graph: JointIterationGraph | None = None

    # 查询布料-刚体接触并写入预分配平面缓冲。
    # 参数：
    #   state：布料状态，使用 state.candidate 作为布料位置；
    #   frame_body：本帧起始时的刚体位置（作为 body_current，用于计算相对位移）；
    #   refit：是否重建/更新刚体 BVH；仅当刚体上一轮发生移动时才需要。
    # 副作用：设置 state.body_contact；必要时更新 StitchEnergy 的 attachment 目标。
    def _contact(self, state, frame_body, *, refit=True):
        self.solver.body_query.query_into(
            state.candidate,
            self.positions,
            frame_body,
            self.body_contact,
            max_dist=self.body_max_dist,
            cull_radius=self.body_max_dist,
            prev_faces=self.prev_faces,
            refit=refit,
        )
        state.body_contact = self.body_contact
        # attachment 目标依赖刚体位置；refit 为真或尚未设置时重新计算。
        if self.targets is not None and (refit or self.solver.energy.targets is None):
            self.solver.energy.targets = self.targets(self.positions)

    # 计算布料-刚体“对接触”的能量或梯度：使用 BodyDAT 维护的跨布料-刚体原始接触对
    # （body-vertex/cloth-face 与 cross edge-edge），而非最近点查询。
    # 参数：
    #   cloth：布料顶点位置；
    #   previous：摩擦计算用的上一帧拼接位置（可为 None）；
    #   gradient：True 时计算并返回（或写入 out）布料梯度，False 时返回标量能量；
    #   current：当前拼接位置（可选，缺省由函数内部拼接）；
    #   out：可选的梯度输出缓冲区。
    # cross_pairs 由 BodyDAT.detect 维护，记录跨布料-刚体的 VT/EE 接触对。
    def _pressure(self, cloth, previous, *, gradient, current=None, out=None):
        config = self.config
        return cross_contact(
            self.joint,
            cloth,
            self.positions,
            config.pair_contact_stiffness,
            gradient=gradient,
            previous=previous,
            radius=config.pair_contact_radius,
            friction=self.solver.model.material.friction,
            current=current,
            out=out,
        )

    # 是否满足 CUDA Graph 路径条件：配置开启 graph、状态在 CUDA、联合接触可 GPU 分区且有刚体查询。
    def _can_use_graph(self, state) -> bool:
        return (self.solver.config.cuda_graph
                and state.positions.is_cuda
                and self.joint.can_gpu_partition
                and self.solver.body_query is not None)

    # CUDA Graph 路径的统一入口：惰性构建 graph 并 replay；
    # 若遇到接触对容量溢出，则回到 host 扩容并检测后从被中断的迭代继续。
    def _step_graph(self, state, control, *, compute_energy: bool):
        solver = self.solver
        if state.previous_velocity is None:
            state.previous_velocity = state.velocity.clone()
        if state.history is None:
            state.history = solver.network.initial_history(state.positions[None])
        if state.candidate is None:
            state.candidate = state.positions.clone()
        if state.inertial is None:
            state.inertial = state.positions.clone()
        if self.joint.snapshot is None:
            self.joint.detect(self.joint.pack(state.positions, self.positions))

        if self._graph is None:
            self._graph = JointIterationGraph(self, state, control)

        g = self._graph
        iters, overflow, updates, step_dets = g.run_step(state, control, compute_energy=compute_energy)
        total_dets = step_dets

        # Rare overflow recovery: grow capacities on host and resume from the exact interrupted iteration.
        # 罕见溢出恢复：把 graph 常驻状态同步回外部状态，重新检测以扩容容量，
        # 然后重建 graph 并从被中断的迭代号继续执行。
        while overflow:
            state.candidate.copy_(g.state.candidate)
            state.positions.copy_(g.state.positions)
            state.velocity.copy_(g.state.velocity)
            state.previous_velocity.copy_(g.state.previous_velocity)
            state.inertial.copy_(g.state.inertial)
            state.history.last_gradient.copy_(g.state.history.last_gradient)
            state.history.last_update.copy_(g.state.history.last_update)
            state.history.log_scale.copy_(g.state.history.log_scale)
            self.positions.copy_(g.body_pos)
            frame_body_saved = g.frame_body.clone()
            prev_saved = g.previous.clone()
            body_dirty = bool(g.body_dirty_flag.item())
            self.joint.detect(self.joint.pack(state.candidate, self.positions))
            total_dets += 1
            self._graph = JointIterationGraph(self, state, control)
            g = self._graph
            g.load_state(state, control, self.positions)
            g.frame_body.copy_(frame_body_saved)
            g.previous.copy_(prev_saved)
            g.resident = True
            iters, overflow, updates, dets2 = g.resume_from(iters, body_dirty, compute_energy=compute_energy)
            total_dets += dets2

        self.joint.updates = updates
        self.joint.detections += total_dets
        state.iteration = iters
        self.metrics = {}
        terms = {}

        if compute_energy:
            state.positions.copy_(g.state.positions)
            state.velocity.copy_(g.state.velocity)
            state.previous_velocity.copy_(g.state.previous_velocity)
            state.candidate.copy_(g.state.candidate)
            state.inertial.copy_(g.state.inertial)
            self.positions.copy_(g.body_pos)
            # 把 graph 内更新后的接触快照同步回 JointBody，供能量评估/调用方读取。
            g.sync_snapshots_to_joint()
            state.collision_snapshot = self.joint.cloth_snapshot
            frame_body = g.frame_body
            target = control.body_next
            body_dirty = bool(g.body_dirty_flag.item())
            self._contact(state, frame_body, refit=body_dirty)
            # 刚体未移动时 attachment 目标可能已过期，按需重新计算。
            if self.targets is not None and not body_dirty:
                self.solver.energy.targets = self.targets(self.positions)
            # 刚体跟踪误差（米 → 毫米）与接触检测次数统计。
            error = (self.positions - target).norm(dim=-1)
            self.metrics = {
                "iterations": state.iteration,
                "body_motion_max_mm": float((target - frame_body).norm(dim=-1).max()) * 1000,
                "body_target_rms_mm": float(error.square().mean().sqrt() * 1000),
                "body_target_p99_mm": float(torch.quantile(error, 0.99) * 1000),
                "body_target_max_mm": float(error.max() * 1000),
                "joint_detections": total_dets,
            }
            # 布料物理能量（惯性/弹性/重力/最近点接触等；对接触在下一行单独补充）。
            _, terms = solver.energy.evaluate(
                state.candidate, state.inertial, state.positions,
                state.body_contact, cloth_pairs=state.collision_snapshot.contacts,
            )
            if self.config.pair_contact_stiffness:
                # 追加跨布料-刚体对接触的能量标量项。
                terms["pair_contact"] = self._pressure(state.candidate, g.previous, gradient=False)
            # 由最终位置差分回写速度并滚动状态（与 Solver.finish 语义一致）。
            solver.finish(state)
            # Keep graph resident state synchronized with finished state.
            torch._foreach_copy_(
                [g.state.positions, g.state.velocity, g.state.previous_velocity],
                [state.positions, state.velocity, state.previous_velocity],
            )
            return scalar_terms(terms)

        # Fast path: graph already executed _jfinish_step on GPU; mirror positions for callers.
        # 快速路径：速度与位置已在 GPU 上由 _jfinish_step 写回，这里只需把新位置同步给调用方。
        state.positions.copy_(g.state.positions)
        state.candidate.copy_(g.state.candidate)
        self.positions.copy_(g.body_pos)
        state.frame += 1
        return {}

    # 推进一个布料-刚体联合时间步。
    # 参数：
    #   state：布料状态（会被原地更新）；
    #   control：控制输入，control.body_next 给出本帧刚体目标位置；
    #   compute_energy：是否在最终状态上评估能量并填写诊断指标。
    # 返回各能量分项的标量字典（compute_energy=False 时为空字典）。
    # 与 Solver.step 的主要差异：每次网络更新后，布料与刚体位移一起经过 joint DAT
    # 截断，且网络梯度中可额外加入布料-刚体对接触的梯度。
    @torch.no_grad()
    def step(self, state, control, *, compute_energy=True):
        if self._can_use_graph(state):
            return self._step_graph(state, control, compute_energy=compute_energy)

        solver = self.solver
        # frame_body 是本帧起始的刚体位置，用于计算刚体位移与摩擦参考；
        # target 是本帧末刚体应到达的位置。
        frame_body = self.positions.clone()
        target = control.body_next
        # 记录步首的接触检测计数，用于统计本步联合检测次数。
        detections = self.joint.detections
        # 对接触的摩擦参考为“布料上一帧位置 + 刚体本帧起始位置”的拼接。
        if self.config.pair_contact_stiffness:
            previous = torch.cat((state.positions, frame_body))
        else:
            previous = None

        if state.previous_velocity is None:
            state.previous_velocity = state.velocity.clone()
        # 布料预测初值：刚体运动不参与惯性预测，刚体由控制目标直接驱动。
        state.inertial, init_target = solver.predict(state, control)
        # 第一次联合投影：布料从当前位置向 init_target 运动，刚体位置保持不变。
        state.candidate, self.positions = self.joint.project(state.positions, frame_body, init_target, frame_body)
        state.collision_snapshot = self.joint.cloth_snapshot
        state.iteration = 0
        if state.history is None:
            state.history = solver.network.initial_history(state.positions[None])

        network = solver.inference_network()
        # body_dirty=True 保证第一次接触查询会 refit 刚体 BVH。
        body_dirty = True
        for _ in range(solver.config.iterations):
            # 1) 布料-刚体最近点接触（刚体移动后才需要 refit BVH）。
            self._contact(state, frame_body, refit=body_dirty)
            # 2) 组装网络输入：能量梯度中包含当前 body_contact 与布料自接触。
            inputs = solver.network_inputs(state, state.candidate)
            candidate = state.candidate
            combined = None
            if self.config.pair_contact_stiffness:
                # 3) 把跨布料-刚体的对接触梯度直接加到网络输入梯度上。
                #    out 指向 inputs["gradient"][0]（去掉 batch 维），因此原地累加。
                combined = self.joint.pack(candidate, self.positions)
                self._pressure(candidate, previous, gradient=True, current=combined, out=inputs["gradient"][0])
            # 4) 网络产生布料位移；刚体则直接向 target 移动（body proposal = target）。
            update, history = network(**inputs)
            state.candidate, self.positions = self.joint.project(
                candidate, self.positions, candidate + update[0], target, current=combined,
            )
            # 5) 只有刚体位置实际变化时才需要下一轮重建 BVH。
            body_dirty = self.joint.last_body_moved
            state.collision_snapshot = self.joint.cloth_snapshot
            # 6) 历史位移使用联合投影后实际生效的布料位移。
            state.history = History(
                history.last_gradient,
                (state.candidate - candidate)[None],
                solver.clamp_log_scale(history.log_scale),
            )
            state.iteration += 1

        self.metrics = {}
        terms = {}
        if compute_energy:
            # 最终接触刷新后评估能量；若刚体停止移动，可复用上一轮 BVH。
            self._contact(state, frame_body, refit=body_dirty)
            # 刚体跟踪误差（米 → 毫米）与接触检测次数统计。
            error = (self.positions - target).norm(dim=-1)
            self.metrics = {
                "iterations": state.iteration,
                "body_motion_max_mm": float((target - frame_body).norm(dim=-1).max()) * 1000,
                "body_target_rms_mm": float(error.square().mean().sqrt() * 1000),
                "body_target_p99_mm": float(torch.quantile(error, 0.99) * 1000),
                "body_target_max_mm": float(error.max() * 1000),
                "joint_detections": self.joint.detections - detections,
            }
            # 布料物理能量（惯性/弹性/重力/最近点接触等；对接触在下一行单独补充）。
            _, terms = solver.energy.evaluate(
                state.candidate, state.inertial, state.positions,
                state.body_contact, cloth_pairs=state.collision_snapshot.contacts,
            )
            if self.config.pair_contact_stiffness:
                # 追加跨布料-刚体对接触的能量标量项。
                terms["pair_contact"] = self._pressure(state.candidate, previous, gradient=False)
        # 由最终位置差分回写速度并滚动状态（与 Solver.finish 语义一致）。
        solver.finish(state)
        return scalar_terms(terms) if compute_energy else {}
