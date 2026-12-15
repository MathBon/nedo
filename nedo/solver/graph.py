# CUDA Graph 捕获与常驻重放实现，服务于推理阶段的 Solver。
# 在整体流程中的位置：Solver.step()/step_many() 在“启用 cuda_graph 且非训练”时
# 把整个时间步生命周期交给本模块的 IterationGraph：
#   刚体 BVH refit → 条件式 prepare（预测 + 可选的图内 DAT 投影）→
#   while 循环执行学习式优化器迭代（含图内接触刷新与 DAT 截断）→ 条件式 finish。
# IterationGraph 持有 State/Control/刚体接触平面/固定容量接触对缓冲的私有 GPU 拷贝，
# 批量重放期间避免逐迭代同步；每批结束读回很小的状态向量判断溢出，并由调用方拷贝回主机状态。
"""CUDA Graph capture for resident multi-step solver inference.

IterationGraph owns private GPU copies of State, Control, body contact planes, and fixed-capacity
contact pair buffers, and captures the full per-step lifecycle (body refit -> conditional prepare ->
while-loop of learned optimizer iterations with in-graph DAT refresh -> conditional finish).

When `reuse_contacts=True`, consecutive calls to `Solver.step` / `Solver.step_many` stay GPU-resident
without host synchronization until an energy query or contact buffer capacity overflow occurs.
"""
from dataclasses import replace
from weakref import proxy

import torch
import triton
import warp as wp

from ..collision import GridQuery, pack
from ..energy import StitchEnergy
from ..state import BodyContact, ContactPairs, ContactPlanes, ContactSnapshot, State
from ..warp_utils import from_torch, stream_from_torch

# Status buffer layout shared between Python and captured Warp kernels.
# 一块长度为 _STATUS_SIZE 的 int32 GPU 缓冲，Python 侧用普通整数下标访问，
# Warp 内核里用下面的 wp.constant 作为编译期下标；两边必须保持同一布局。
#   ITER_INDEX：图中已完成的优化迭代数；
#   _REFRESH：1 表示接触集合已失效、需要主机侧重新检测；
#   _LIMIT：本次重放允许执行的最大迭代数；
#   _UPDATED：1 表示本次图内刷新成功写入了新的接触对；
#   _VT_COUNT：当前 VT（顶点-面）接触对数量；
#   _EE_COUNT：当前 EE（边-边）接触对数量；
#   _OVERFLOW：1 表示接触缓冲容量不足，常驻重放需要退回主机。
ITER_INDEX = wp.constant(0)
_REFRESH = wp.constant(1)
_LIMIT = wp.constant(2)
_UPDATED = wp.constant(3)
_VT_COUNT = wp.constant(4)
_EE_COUNT = wp.constant(5)
_OVERFLOW = wp.constant(6)
_STATUS_SIZE = 7


# 常驻批量重放中每个时间步开始前的状态复位（单线程内核）。
# 参数：
#   status：状态缓冲（布局见上方常量）；
#   prepare_pending：1 表示下一次 capture_if 需要执行图内 prepare；
#   finish_flag：1 表示本次图重放允许执行 finish；
#   condition：while 循环条件缓冲；
#   limit：本步最大迭代数；do_finish：本步是否执行 finish；
#   first_step：批内第一步标记（1 表示第一步）。
# 逻辑：批内第一步清除 overflow；后续步若上一步留下了 REFRESH，说明接触变化无法在
# 常驻重放之间处理，标记为 overflow，迫使主机侧重建。未溢出则完整复位迭代状态并
# 打开 prepare；已溢出则关闭 prepare/finish，把迭代计数直接推到上限并停止 while。
@wp.kernel(enable_backward=False)
def _reset_step_status(status: wp.array[int], prepare_pending: wp.array[int], finish_flag: wp.array[int],
                       condition: wp.array[int], limit: int, do_finish: int, first_step: int):
    if first_step != 0:
        status[_OVERFLOW] = 0
    elif status[_REFRESH] != 0:
        # 上一步请求刷新接触：常驻图无法在步间回到主机重检测，按溢出处理。
        status[_OVERFLOW] = 1
    if status[_OVERFLOW] == 0:
        status[ITER_INDEX] = 0
        status[_REFRESH] = 0
        status[_LIMIT] = limit
        status[_UPDATED] = 0
        prepare_pending[0] = 1
        finish_flag[0] = do_finish
    else:
        # 溢出：本步不做任何实质工作，iteration 直接置为上限让 while 立即结束。
        prepare_pending[0] = 0
        status[ITER_INDEX] = limit
        condition[0] = 0
        finish_flag[0] = 0


# 图内 finish：按位置差分写回速度并前移位置（逐顶点内核）。
# 仅当三个条件同时满足时才执行：
#   1) finish_flag 要求收尾；2) 已完成全部迭代（否则位置尚未定型）；
#   3) 没有待处理的接触刷新（否则结果不可信）。
# 等价于 Solver.finish 中速度/位置的滚动部分，但不清理其它字段。
@wp.kernel(enable_backward=False)
def _maybe_finish(candidate: wp.array[wp.vec3], positions: wp.array[wp.vec3],
                  velocity: wp.array[wp.vec3], previous_velocity: wp.array[wp.vec3],
                  status: wp.array[int], finish_flag: wp.array[int], dt: float, total_iters: int):
    if finish_flag[0] == 0 or status[ITER_INDEX] != total_iters or status[_REFRESH] != 0:
        return
    i = wp.tid()
    previous_velocity[i] = velocity[i]
    velocity[i] = (candidate[i] - positions[i]) / dt
    positions[i] = candidate[i]


# 图内“接受一次迭代结果”内核。
# 对每个顶点：
#   - last_update 记录实际生效位移（proposal - previous），供网络下一步使用；
#   - 保存最新梯度与候选位置；
#   - 将 log_scale 逐分量截断到 max_log_scale（若其形状小于顶点数则只更新前几个）；
# 线程 0 额外推进 ITER_INDEX，写入刷新标志，并更新 while 条件：
# 仅在“未达迭代上限且无需刷新”时继续下一轮。
# 注意 refresh 参数在启用图内接触查询时传入全零缓冲，真正的 REFRESH 由 refresh()
# 中的 _check_capacity 设置；否则来自 DAT 投影结果（无 DAT 时即为全零的 no_refresh）。
@wp.kernel
def _accept(previous: wp.array[wp.vec3], proposed: wp.array[wp.vec3], gradient: wp.array[wp.vec3],
            scale: wp.array[wp.vec3], positions: wp.array[wp.vec3], last_gradient: wp.array[wp.vec3],
            last_update: wp.array[wp.vec3], log_scale: wp.array[wp.vec3],
            status: wp.array[int], condition: wp.array[int], refresh: wp.array[int],
            max_log_scale: float):
    i = wp.tid()
    last_update[i] = proposed[i] - previous[i]
    last_gradient[i] = gradient[i]
    positions[i] = proposed[i]
    if i < log_scale.shape[0]:
        s = scale[i]
        log_scale[i] = wp.vec3(
            wp.min(s[0], max_log_scale),
            wp.min(s[1], max_log_scale),
            wp.min(s[2], max_log_scale),
        )
    if i == 0:
        status[ITER_INDEX] += 1
        status[_REFRESH] = refresh[0]
        condition[0] = wp.int32(status[ITER_INDEX] < status[_LIMIT] and status[_REFRESH] == 0)


# 检查图内接触查询结果能否装入固定容量缓冲（单线程内核）。
# summary 由 GridQuery.calculate 产生，布局为
#   [vt_total, vt_max_row, ee_total, ee_max_row]：
# 分别是 VT/EE 接触对总数与单行（每个顶点/边）的最大数量。
# 判定同时要求：
#   - 总数不超过一维缓冲容量 vertex_capacity/edge_capacity；
#   - 当未设置按行上限（unbounded=True）时，单行最大值不超过每行容量 vertex_rows/edge_rows；
#     若设置了按行上限，查询阶段已把 kept（用于总数/打包）钳制到上限；summary 的 max_row 为原始计数，故此处只检查总数。
# 能装下：置 safe=1、UPDATED=1 并记录当前数量；
# 装不下：置 safe=0、REFRESH=1 并停止 while，让主机侧退回重检测/重建图。
@wp.kernel
def _check_capacity(summary: wp.array[wp.int64], vertex_capacity: int, edge_capacity: int,
                    vertex_rows: int, edge_rows: int, vertex_unbounded: bool, edge_unbounded: bool,
                    safe: wp.array[int], status: wp.array[int], condition: wp.array[int]):
    vt_total = summary[0]
    vt_max_row = summary[1]
    ee_total = summary[2]
    ee_max_row = summary[3]
    fits = vt_total <= wp.int64(vertex_capacity) and ee_total <= wp.int64(edge_capacity)
    fits = fits and (not vertex_unbounded or vt_max_row <= wp.int64(vertex_rows))
    fits = fits and (not edge_unbounded or ee_max_row <= wp.int64(edge_rows))
    safe[0] = wp.int32(fits)
    status[_REFRESH] = wp.int32(not fits)
    if not fits:
        # 容量不足：终止本次图内迭代，交给主机重建/退回。
        condition[0] = 0
        return
    status[_UPDATED] = 1
    status[_VT_COUNT] = wp.int32(vt_total)
    status[_EE_COUNT] = wp.int32(ee_total)


# 将 VT 接触对中的“表面局部顶点索引”映射回全局顶点索引（单线程粒度按 tid）。
# SurfaceDetector 在仅含表面顶点的约简模型上检测，得到的顶点 id 是局部下标；
# 这里用 surface_ids 做一次查表替换，保证后续能量/接触计算使用全局 id。
# 只处理前 VT_COUNT 个有效接触对。
@wp.kernel(enable_backward=False)
def _remap_surface_ids(ids: wp.array[wp.int32], surface_ids: wp.array[wp.int32], status: wp.array[int]):
    i = wp.tid()
    if i < status[_VT_COUNT]:
        ids[i] = surface_ids[ids[i]]


# 图内“预测器迭代”的计数器初始化：最多再执行 7 轮 DAT 投影重试。
# 只有当本次投影请求刷新（refresh != 0）且尚未因容量问题置 REFRESH 时才启动循环。
@wp.kernel(enable_backward=False)
def _predictor_init(refresh: wp.array[int], remaining: wp.array[int],
                    status: wp.array[int], cond: wp.array[int]):
    remaining[0] = 7
    cond[0] = wp.int32(refresh[0] != 0 and status[_REFRESH] == 0)


# 预测器循环推进：剩余次数减一，并决定是否继续
# （仍需刷新、未用尽次数、且没有容量刷新）。
@wp.kernel(enable_backward=False)
def _predictor_advance(refresh: wp.array[int], remaining: wp.array[int],
                       status: wp.array[int], cond: wp.array[int]):
    remaining[0] -= 1
    cond[0] = wp.int32(refresh[0] != 0 and remaining[0] > 0 and status[_REFRESH] == 0)


class IterationGraph:
    """Captured CUDA Graph executing solver iterations (and optional resident steps) on GPU."""

    # 构造并捕获迭代图。
    # 参数：
    #   solver：所属 Solver，提供网络、能量、检测器与配置；
    #   state/control：初始化图内私有 GPU 状态与控制输入；
    #   body_stiffness/cloth_stiffness：接触刚度，参与常驻匹配键 key。
    # 流程：克隆状态与控制 → 建立固定容量接触缓冲/状态缓冲 → 捕获图。
    def __init__(self, solver, state, control, *, body_stiffness, cloth_stiffness):
        # Release graph pools with the owning solver, not during a later capture's GC.
        # 用弱引用指向 solver：避免 solver ↔ graph 的循环引用，并让图的内存池随
        # solver 生命周期释放，而不是等到下一次捕获触发 GC 时才释放。
        self.solver = proxy(solver)
        self.body_stiffness = body_stiffness
        self.cloth_stiffness = cloth_stiffness
        self.key = (body_stiffness, cloth_stiffness)
        # 捕获时使用推理网络（训练模式下不会走本路径）。
        self.network = solver.inference_network()
        # resident 记录 (state 对象, frame)，用于判断能否直接重放。
        self.resident = None
        # 最近一次 run()/run_resident_batch() 读回主机的状态缓冲副本。
        self.last_status = [0] * _STATUS_SIZE

        self._init_state(solver, state, control)
        self._init_contact_buffers(solver, state)
        self._capture_graph(state, control)

    # 建立图内私有的 State/Control/能量/刚体接触拷贝。
    # State/Control/刚体接触及 StitchEnergy 的 targets 使用 clone；其它能量对象可安全共享。
    def _init_state(self, solver, state, control):
        # 首帧没有 previous_velocity 时用当前速度补齐，保证图内字段始终有效。
        prev_vel = state.velocity if state.previous_velocity is None else state.previous_velocity
        # 注意：candidate/inertial 必须在调用前已由 Solver.prepare 初始化（非 None）。
        self.state = State(
            state.positions.clone(),
            state.velocity.clone(),
            previous_velocity=prev_vel.clone(),
            history=state.history.clone(),
            candidate=state.candidate.clone(),
            inertial=state.inertial.clone(),
        )
        # 克隆控制输入中会被图内原地更新的张量；attachment_targets 不在此克隆，
        # 而是通过下方 StitchEnergy.targets 单独管理。
        self.control = replace(
            control,
            body_current=control.body_current.clone(),
            body_next=control.body_next.clone(),
            pin_targets=None if control.pin_targets is None else control.pin_targets.clone(),
        )
        # 刚体接触平面：BodyContact 可含多分量，统一转成 ContactPlanes 再克隆。
        self.body: ContactPlanes | None = None
        if state.body_contact is not None:
            contact = state.body_contact
            self.body = contact.planes().clone() if isinstance(contact, BodyContact) else contact.clone()

        if isinstance(solver.energy, StitchEnergy):
            # StitchEnergy 带可变的 targets，必须为每张图复制一份，避免与 solver 共享。
            base_stitch = solver.energy
            self.energy = StitchEnergy(
                base_stitch.base,
                base_stitch.indices,
                base_stitch.ratios,
                base_stitch.stiffness,
                base_stitch.attachment_ids,
                base_stitch.attachment_stiffness,
            )
            targets = control.attachment_targets
            if targets is None:
                targets = base_stitch.targets
            self.energy.targets = None if targets is None else targets.clone()
        else:
            # 其它能量对象不含可变的逐图缓冲区，可安全共享。
            self.energy = solver.energy

    # 建立固定容量的接触对缓冲、状态/条件缓冲、图内接触查询与预测器辅助缓冲。
    # 图一旦捕获，所有参与计算的张量形状和地址都不能再变，因此这里按“当前接触量
    # 翻倍取 2 的幂，且不低于用户预留量”预分配，容量不足时由溢出路径回退主机。
    def _init_contact_buffers(self, solver, state):
        device = state.positions.device
        raw = state.collision_snapshot.contacts
        # graph_pair_reserve 允许用户直接指定最小容量 (vt, ee)（推测：用于减少容量不足导致的重建）。
        vt_reserve, ee_reserve = solver.config.graph_pair_reserve or (0, 0)
        # 当前接触数量向上取 2 的幂后乘以余量（带表面检测时 8 倍，否则 4 倍），
        # 并保留不低于 131072（VT）/ 262144（EE）的下限与用户预留量。
        headroom = 8 if getattr(solver.detector, "surface_ids", None) is not None else 4
        vt_cap = max(headroom * triton.next_power_of_2(max(len(raw.vertex_ids), 1)), 131072, vt_reserve)
        ee_cap = max(headroom * triton.next_power_of_2(max(len(raw.edge_a), 1)), 262144, ee_reserve)
        self.bucket_ends = torch.zeros(32, dtype=torch.int32, device=device)
        self.bucket_ends_wp = wp.from_torch(self.bucket_ends)
        # 固定地址的接触对缓冲：图内刷新会原地写入；有效长度由 status 中的计数决定。
        self.pairs = ContactPairs(
            torch.empty(vt_cap, dtype=torch.int32, device=device),
            torch.empty(vt_cap, dtype=torch.int32, device=device),
            torch.empty(ee_cap, dtype=torch.int32, device=device),
            torch.empty(ee_cap, dtype=torch.int32, device=device),
            bucket_ends=self.bucket_ends,
            bucket_radius=float(solver.config.query_radius),
        )
        # 图内接触快照：reference 是检测所依据的顶点位置，contacts 指向上述固定缓冲。
        self.snapshot = ContactSnapshot(state.collision_snapshot.reference.clone(), self.pairs)
        # 记录当前缓冲内容来自哪个主机快照，避免重复拷贝。
        self.snapshot_source = None

        # 状态缓冲与控制标志（int32，长度 1 的标志便于直接作为 Warp 条件）。
        self.status = torch.zeros(_STATUS_SIZE, dtype=torch.int32, device=device)
        # 指向 status[_VT_COUNT:_EE_COUNT+1]，即 [vt_count, ee_count] 的两元素切片视图；
        # 传给 DAT.project 的 pair_counts 参数，使截断内核直接读取图内刷新后的数量。
        self.pair_counts = self.status[_VT_COUNT:_EE_COUNT + 1]
        # while 循环条件，初值 1（进入循环）。
        self.condition = torch.ones(1, dtype=torch.int32, device=device)
        # 全零“无需刷新”标志；图内查询自行处理刷新时传给 _accept。
        self.no_refresh = torch.zeros_like(self.condition)
        # 容量检查结果（1=可装下）。
        self.safe = torch.ones_like(self.condition)
        # capture_if 的条件：1 表示本次重放需要执行 prepare。
        self.prepare_pending = torch.zeros_like(self.condition)
        # 传给 _maybe_finish 的内核条件：1 表示本步允许执行 finish。
        self.finish_flag = torch.zeros_like(self.condition)

        # 预创建 Warp 视图，避免在捕获区内产生新的托管对象。
        self.status_wp = wp.from_torch(self.status)
        self.condition_wp = wp.from_torch(self.condition)
        self.safe_wp = wp.from_torch(self.safe)
        self.prepare_pending_wp = wp.from_torch(self.prepare_pending)
        self.finish_flag_wp = wp.from_torch(self.finish_flag)

        # 仅当初始化非 inertial、重力非零且启用 DAT 时，prediction 目标可能与惯性位置不同，需要额外的
        # “重复投影直到接触稳定”的图内循环（最多 7 次，见 _predictor_init）。
        if solver.config.initialization != "inertial" and solver.model.config.gravity != 0.0 and solver.dat is not None:
            self.pred_remaining = torch.zeros_like(self.condition)
            self.pred_cond = torch.zeros_like(self.condition)
            self.pred_target = torch.empty_like(state.positions)
            self.pred_remaining_wp = wp.from_torch(self.pred_remaining)
            self.pred_cond_wp = wp.from_torch(self.pred_cond)
        else:
            self.pred_target = None

        # SurfaceDetector 的局部顶点 → 全局顶点映射；非表面检测器没有该属性。
        self.surface_ids = getattr(solver.detector, "surface_ids", None)
        self.surface_ids_wp = None if self.surface_ids is None else wp.from_torch(self.surface_ids)

        # 记录每个顶点上一帧最近刚体面片，供接触查询做时间一致性剔除。
        # 单分量刚体形状为 (n,)，多分量形状为 (n, components)；-1 表示尚无历史。
        num_components = len(solver.body_query.components) if solver.body_query is not None else 1
        if num_components == 1:
            prev_face_shape = (len(state.positions),)
        else:
            prev_face_shape = (len(state.positions), num_components)
        self.body_prev_faces = torch.full(prev_face_shape, -1, dtype=torch.int32, device=device)

        # 如果检测器已有捕获好的查询缓冲且 solver.dat 不为 None，按相同配置新建独立的 GridQuery（positions 为克隆），
        # 但自身不再独立捕获（capture=False），让 Triton 启动被外层 CUDA Graph 捕获。
        source_query = solver.detector.captured_query if solver.dat is not None else None
        self.query_source = source_query
        if source_query is not None:
            self.query = GridQuery(
                solver.detector,
                source_query.positions,
                source_query.radius,
                source_query.epsilon,
                source_query.capacities,
                capture=False,
            )
        else:
            self.query = None
        # 无 DAT 且布料接触刚度为 0：无需任何接触处理，prepare 可整体放入图中。
        self.no_cloth_contact = solver.dat is None and solver.model.config.cloth_contact_stiffness == 0.0
        # prepare 能否在图内执行：要么有可复用的接触查询，要么根本不需要布料接触。
        # （按代码推断）未启用 reuse_contacts 时每步需回主机重新检测接触，故不能常驻。
        self.prepare_in_graph = (self.query is not None and solver.config.reuse_contacts) or self.no_cloth_contact

    # 在专用 stream 上预热并捕获完整时间步生命周期。
    # 流程：装载初始状态 → 专用流等待当前流 → 预热 → 当前流等待专用流 →
    # 用私有内存池 + torch.cuda.CUDAGraph 捕获外层图，同时在内部用 Warp external
    # 捕获记录 Warp/Triton 内核调用。
    def _capture_graph(self, state, control):
        device = state.positions.device
        self.load(state, control)
        # 专用流隔离捕获过程，避免与调用方当前流的其它工作交织。
        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream(device))
        warp_stream = stream_from_torch(stream)
        with torch.cuda.stream(stream), wp.ScopedStream(warp_stream, sync_enter=False, sync_exit=False):
            self._warmup(state, control)
        torch.cuda.current_stream(device).wait_stream(stream)
        # Private pool keeps temporary allocations valid across conditional captures.
        # 私有内存池保证条件分支（capture_if/while）中产生的临时分配在重放时仍然有效，
        # 不会被 PyTorch 分配器回收。
        self.pool = torch.cuda.MemPool()
        self.graph = torch.cuda.CUDAGraph()
        with (torch.cuda.graph(self.graph, stream=stream), torch.cuda.use_mem_pool(self.pool),
              wp.ScopedStream(warp_stream, sync_enter=False, sync_exit=False)):
            # external=True：Warp 不自行开启 CUDA 捕获，而是挂到 PyTorch 已开启的捕获上。
            wp.capture_begin(stream=warp_stream, external=True)
            try:
                self._capture_body(warp_stream)
            finally:
                # 无论捕获体是否抛异常都必须关闭捕获；返回的 Warp 图对象保存在
                # self.wp_graph 中，防止其被提前回收导致外层图失效。
                self.wp_graph = wp.capture_end(stream=warp_stream)
        # 捕获会写脏内部缓冲，重置来源标记以便下次正确装载。
        self.snapshot_source = None

    # 在当前流上启动图内 finish 内核（是否真正执行由 finish_flag 决定）。
    def _launch_finish(self):
        state = self.state
        wp.launch(
            _maybe_finish,
            len(state.positions),
            inputs=[
                from_torch(state.candidate, dtype=wp.vec3),
                from_torch(state.positions, dtype=wp.vec3),
                from_torch(state.velocity, dtype=wp.vec3),
                from_torch(state.previous_velocity, dtype=wp.vec3),
                self.status_wp,
                self.finish_flag_wp,
                float(self.solver.model.config.dt),
                int(self.solver.config.iterations),
            ],
        )

    # 捕获前预热：把每个条件分支（prepare、预测器循环、迭代、图内刷新、finish）
    # 至少执行一次，触发内核编译、BVH 构建与临时内存分配，避免这些一次性工作
    # 被记录进图或阻塞捕获。预热会写脏状态，结束时重新装载原始主机状态。
    def _warmup(self, state, control):
        if self.prepare_in_graph:
            self.refit_body()
            self.prepare()
            if self.pred_target is not None:
                self._predictor_step()
        self.snapshot_source = None
        self.load(state, control)
        self.iteration()
        if self.query is not None:
            self.refresh()
        self.finish_flag.zero_()
        self._launch_finish()
        self.snapshot_source = None
        self.load(state, control)

    # 捕获体：在 prepare_in_graph 分支内按“无条件 refit → 条件 prepare → 条件 while 迭代 → 无条件 finish”组织。
    def _capture_body(self, warp_stream):
        if self.prepare_in_graph:
            # Warp's BVH refit needs scratch storage outside CUDA conditional nodes;
            # the contact query itself runs inside `prepare` only when `prepare_pending == 1`.
            # BVH refit 需要临时 scratch 存储，不能放在条件节点内，因此每步无条件执行；
            # 真正的接触查询在 prepare 内部，仅当 prepare_pending == 1 时执行。
            self.refit_body()
            wp.capture_if(self.prepare_pending_wp, self.prepare, stream=warp_stream)
        # 学习式优化器迭代：condition 在 _accept 中被更新，直到达到上限或需刷新接触。
        wp.capture_while(self.condition_wp, self.iteration, stream=warp_stream)
        # finish 内核自身检查 finish_flag，因此可无条件录制。
        self._launch_finish()

    # 标记“该图与给定 state 的当前帧同步”，之后可直接重放。
    # 记录 (state 对象, frame)：若主机侧状态被其它路径推进导致 frame 变化，则常驻失效。
    def mark_resident(self, state):
        self.resident = (state, state.frame)

    # 判断能否对给定 state 直接重放本图。
    # 条件：prepare 可图内执行、刚度键匹配、曾有常驻标记、state 是同一对象且 frame 未变、
    # 且检测器仍暴露同一个 captured_query（若被重建，对象身份改变，说明该图需重建）。
    def is_resident(self, state, key):
        return (
            self.prepare_in_graph
            and self.key == key
            and self.resident is not None
            and self.resident[0] is state
            and self.resident[1] == state.frame
            and self.query_source is self.solver.detector.captured_query
        )

    # 判断主机侧接触快照能否装入图的固定缓冲。
    # 若图内查询存在但来源已过期，直接判为不适配；否则逐项比较源/目标张量的
    # 元素个数（顺序为 vertex_ids、face_ids、edge_a、edge_b）。
    def fits(self, snapshot):
        if self.query is not None and self.query_source is not self.solver.detector.captured_query:
            return False
        return all(src.numel() <= dst.numel() for src, dst in zip(snapshot.contacts.tensors(), self.pairs.tensors()))

    # 把主机接触快照装载进固定缓冲。
    # 若同一快照对象已装载过则跳过；否则复制 reference、把每个接触张量写入目标缓冲的
    # 前 len(src) 个位置，并在 status 中记录有效数量。
    def load_snapshot(self, snapshot):
        if snapshot is self.snapshot_source:
            return
        contacts = snapshot.contacts
        self.snapshot.reference.copy_(snapshot.reference)
        for dst, src in zip(self.pairs.tensors(), contacts.tensors()):
            dst[:len(src)].copy_(src)
        self.status[_VT_COUNT].fill_(len(contacts.vertex_ids))
        self.status[_EE_COUNT].fill_(len(contacts.edge_a))
        if contacts.bucket_ends is not None and contacts.bucket_radius == self.pairs.bucket_radius:
            self.bucket_ends.copy_(contacts.bucket_ends)
        else:
            self.bucket_ends[:16].fill_(len(contacts.vertex_ids))
            self.bucket_ends[16:].fill_(len(contacts.edge_a))
        self.snapshot_source = snapshot

    # 把一帧控制输入复制进图内私有缓冲。
    # 依次处理刚体上/下帧位置、可选的钉扎目标、以及 StitchEnergy 的 attachment 目标。
    # attachment 目标优先取 control.attachment_targets，缺省时回退到 solver 当前目标。
    # _foreach_copy_ 在 GPU 上批量执行拷贝，随后才重放图，保证数据依赖顺序。
    def load_controls(self, control):
        targets = [self.control.body_current, self.control.body_next]
        sources = [control.body_current, control.body_next]
        if control.pin_targets is not None:
            targets.append(self.control.pin_targets)
            sources.append(control.pin_targets)
        if isinstance(self.energy, StitchEnergy) and self.energy.targets is not None:
            targets.append(self.energy.targets)
            attachment_targets = control.attachment_targets
            if attachment_targets is None:
                attachment_targets = self.solver.energy.targets
            sources.append(attachment_targets)
        torch._foreach_copy_(targets, sources)

    # 把完整的主机状态装入图内私有缓冲，准备一次（重新）捕获或重放。
    # 包括：位置/速度/上一速度、优化历史的三个张量、候选与惯性位置、刚体接触平面；
    # 随后装载控制输入、复位迭代计数与各条件标志、装载接触快照。
    # 首帧 previous_velocity 为 None 时用当前速度代替。
    def load(self, state, control):
        targets = [
            self.state.positions,
            self.state.velocity,
            self.state.previous_velocity,
            self.state.history.last_gradient,
            self.state.history.last_update,
            self.state.history.log_scale,
            self.state.candidate,
            self.state.inertial,
        ]
        prev_vel = state.velocity if state.previous_velocity is None else state.previous_velocity
        sources = [
            state.positions,
            state.velocity,
            prev_vel,
            state.history.last_gradient,
            state.history.last_update,
            state.history.log_scale,
            state.candidate,
            state.inertial,
        ]
        if self.body is not None:
            contact = state.body_contact
            targets.extend((self.body.collision_points, self.body.collision_displacement, self.body.collision_normals))
            sources.extend((contact.collision_points, contact.collision_displacement, contact.collision_normals))
            if self.solver.body_query is not None:
                self.solver.body_query.invalidate_cache(self.body_prev_faces)
            else:
                self.body_prev_faces.fill_(-1)
        torch._foreach_copy_(targets, sources)
        self.load_controls(control)
        # 恢复迭代进度并清除控制标志；具体某一步是否 prepare/finish 由重放时的
        # _reset_step_status / prepare_pending 决定。
        self.status[ITER_INDEX].fill_(state.iteration)
        self.status[_UPDATED].zero_()
        self.prepare_pending.zero_()
        self.finish_flag.zero_()
        self.load_snapshot(state.collision_snapshot)

    # 将刚体 BVH 重建/更新到下一帧位置。merged=True 表示单分量刚体使用合并网格。
    # query_into 中传 refit=False，就是复用这里已完成的 refit 结果。
    def refit_body(self):
        body_query = self.solver.body_query
        if body_query is not None:
            body_query.refit(self.control.body_next, merged=len(body_query.components) == 1)

    # 图内 prepare：钉扎 → 刚体接触查询 → 预测 → 可选 DAT 投影/图内接触刷新。
    # 该方法既会在预热时普通调用，也会作为 capture_if 的回调被录制进图。
    def prepare(self):
        state = self.state
        solver = self.solver
        control = self.control
        if solver.prescribe_pins and solver.has_pins:
            state.positions[solver.pin_indices] = control.pin_targets
        if solver.body_query is not None:
            # cull_radius 至少 0.05，且覆盖刚体接触半径与布料查询半径之和；
            # prev_faces 提供上一帧最近面片以做时间一致性剔除。
            cull_radius = max(0.05, solver.model.config.body_contact_radius + solver.config.query_radius)
            solver.body_query.query_into(
                state.positions,
                control.body_next,
                control.body_current,
                self.body,
                max_dist=1.0e8,
                cull_radius=cull_radius,
                prev_faces=self.body_prev_faces,
                refit=False,
            )
        if solver.dat is None:
            # 无 DAT：直接预测，候选位置就是预测目标；接触刷新清零并允许迭代循环运行。
            # target_out 传入 state.candidate，使原地写入候选缓冲。
            solver.predict(state, control, inertial_out=state.inertial, target_out=state.candidate)
            self.status[_REFRESH:_REFRESH + 1].zero_()
            self.condition.fill_(1)
            self.prepare_pending.zero_()
            return
        self.status[_REFRESH:_REFRESH + 1].zero_()
        # 有独立预测目标时（非 inertial 初始化且重力非零）投影该目标；否则目标即惯性位置。
        target = state.inertial if self.pred_target is None else self.pred_target
        solver.predict(state, control, inertial_out=state.inertial, target_out=target)
        # 以固定接触缓冲为基准，把预测目标截断到无穿透位置；pair_counts 让内核读取
        # status 中的当前 VT/EE 有效数量。
        projection = solver.dat.project(
            self.snapshot, target, state.positions, pair_counts=self.pair_counts,
        )
        state.candidate.copy_(projection.positions)
        # 若截断移动了顶点、接触集合可能失效，则在图内执行一次接触刷新。
        wp.capture_if(wp.from_torch(projection.needs_refresh), self.refresh)
        if self.pred_target is not None:
            # 非 inertial 初始化且重力非零时，目标可能需要多轮“投影→刷新”才能收敛；用有界 while 循环（最多 7 轮）。
            wp.launch(
                _predictor_init,
                1,
                inputs=[
                    wp.from_torch(projection.needs_refresh),
                    self.pred_remaining_wp,
                    self.status_wp,
                    self.pred_cond_wp,
                ],
            )
            wp.capture_while(self.pred_cond_wp, self._predictor_step)
        # 若刷新仍失败（容量不足），REFRESH=1，则 condition=0 阻止本次迭代循环；
        # run() 会把 refresh 报告给主机，由其重新检测/重建图。
        self.condition.copy_(1 - self.status[_REFRESH:_REFRESH + 1])
        self.prepare_pending.zero_()

    # 预测器循环体：用同一预测目标再做一次 DAT 投影，必要时刷新接触，并推进剩余次数。
    def _predictor_step(self):
        projection = self.solver.dat.project(
            self.snapshot, self.pred_target, self.state.candidate, pair_counts=self.pair_counts,
        )
        self.state.candidate.copy_(projection.positions)
        wp.capture_if(wp.from_torch(projection.needs_refresh), self.refresh)
        wp.launch(
            _predictor_advance,
            1,
            inputs=[
                wp.from_torch(projection.needs_refresh),
                self.pred_remaining_wp,
                self.status_wp,
                self.pred_cond_wp,
            ],
        )

    # 图内一次学习式优化迭代（作为 capture_while 的循环体）。
    # 步骤：能量梯度 → 网络前向 → 钉扎约束 → 可选 DAT 截断 → _accept 原子提交/更新循环条件。
    # 迭代目标 current 使用图内 candidate；接触对使用固定 pairs 缓冲及 pair_counts 视图。
    def iteration(self):
        state = self.state
        control = self.control
        solver = self.solver
        current = state.candidate
        gradient = self.energy.gradient(
            current,
            state.inertial,
            state.positions,
            self.body,
            cloth_pairs=self.pairs,
            pair_counts=self.pair_counts,
            body_stiffness=self.body_stiffness,
            cloth_stiffness=self.cloth_stiffness,
            reference=self.snapshot.reference,
        )
        update, history = self.network(
            gradient=gradient[None],
            history=state.history,
            pinned=solver.model.pinned,
            graph=solver.graph,
        )
        # 网络位移先加钉扎约束；DAT 存在时再做无穿透截断。
        proposal = solver.constrain(current + update[0], control)
        refresh = self.no_refresh
        if solver.dat is not None:
            projection = solver.dat.project(
                self.snapshot, proposal, current, pair_counts=self.pair_counts,
            )
            proposal = projection.positions
            refresh = projection.needs_refresh
        # _accept 的输入顺序：previous、proposed、新梯度、尺度、输出位置，
        # 以及历史中的 last_gradient/last_update/log_scale。reshape(-1,3) 统一为
        # Warp vec3 视角（历史可能带有 batch 维）。
        arrays = [
            from_torch(tensor.reshape(-1, 3), dtype=wp.vec3)
            for tensor in (
                current,
                proposal,
                history.last_gradient,
                history.log_scale,
                state.candidate,
                state.history.last_gradient,
                state.history.last_update,
                state.history.log_scale,
            )
        ]
        # 如果图内具备接触查询能力，刷新由随后的 capture_if(refresh, self.refresh) 负责，
        # 这里给 _accept 传全零，避免它在刷新完成前就设置 REFRESH/停止 while。
        host_refresh = self.no_refresh if self.query is not None else refresh
        max_log_scale = 1.0e30 if solver.max_log_scale is None else solver.max_log_scale
        wp.launch(
            _accept,
            len(current),
            inputs=[*arrays, self.status_wp, self.condition_wp, wp.from_torch(host_refresh), float(max_log_scale)],
        )
        if self.query is not None:
            # 条件式图内接触刷新：仅当 DAT 报告 needs_refresh 为真时执行。
            wp.capture_if(wp.from_torch(refresh), self.refresh)

    # 图内接触刷新：以当前候选位置为参考重新做空间哈希查询，检查容量并打包接触对。
    # SurfaceDetector 时 query.positions 只覆盖表面顶点，因此用 index_select 抽取；
    # 其它检测器直接整体复制。
    def refresh(self):
        if self.surface_ids is not None:
            torch.index_select(self.state.candidate, 0, self.surface_ids, out=self.query.positions)
        else:
            self.query.positions.copy_(self.state.candidate)
        # calculate() 仅启动 GPU 内核，summary 保留在 GPU 上，不做主机同步。
        self.query.calculate()
        # 容量检查参数：VT/EE 总数容量；每行容量；以及是否未设按行上限（limit is None）。
        wp.launch(
            _check_capacity,
            1,
            inputs=[
                wp.from_torch(self.query.summary),
                len(self.pairs.vertex_ids),
                len(self.pairs.edge_a),
                self.query.vt.capacity,
                self.query.ee.capacity,
                self.query.vt.limit is None,
                self.query.ee.limit is None,
                self.safe_wp,
                self.status_wp,
                self.condition_wp,
            ],
        )
        # 只有容量足够时才把新接触对打包进固定缓冲；否则 REFRESH 已置位，
        # 主机侧会退回重建图。
        wp.capture_if(self.safe_wp, self.pack_snapshot)

    # 把一个查询槽（VT 或 EE）的结果压缩成扁平接触对数组。
    # Triton pack 内核按行处理：R=4 表示每个 program 处理 4 行，B=32 表示每轮打包
    # 32 个槽位；grid 大小因此为 cdiv(行数, 4)。CANONICALIZE=not is_vt 对边-边对
    # 做 (min, max) 规范化，使无向边对唯一。
    def _pack_slot(self, slot, sources, targets):
        pack[(triton.cdiv(slot.counts.numel(), 4),)](
            slot.kept, slot.targets, slot.offsets, sources, targets,
            slot.counts.numel(), slot.capacity, 4, 32, not slot.is_vt, num_warps=4,
        )

    # 把图内查询得到的接触对打包进固定缓冲，并同步 reference。
    # VT 先打包，再用 surface_ids 把局部顶点 id 映射为全局 id；随后打包 EE。
    def pack_snapshot(self):
        self.snapshot.reference.copy_(self.state.candidate)
        if self.query.counting is not None:
            self.query.counting.copy_pairs_into(
                self.pairs, self.status_wp, self.surface_ids_wp, self.bucket_ends_wp,
            )
            return
        self._pack_slot(self.query.vt, self.pairs.vertex_ids, self.pairs.face_ids)
        if self.surface_ids_wp is not None:
            wp.launch(
                _remap_surface_ids,
                len(self.pairs.vertex_ids),
                inputs=[from_torch(self.pairs.vertex_ids), self.surface_ids_wp, self.status_wp],
            )
        self._pack_slot(self.query.ee, self.pairs.edge_a, self.pairs.edge_b)
        self.bucket_ends[:16].copy_(self.status[_VT_COUNT:_VT_COUNT + 1].expand(16))
        self.bucket_ends[16:].copy_(self.status[_EE_COUNT:_EE_COUNT + 1].expand(16))

    # 把图内查询缓冲回填给检测器，供上层诊断读取（例如 infer.py 统计候选数与丢弃数）。
    # 仅在本次图内刷新成功写入（UPDATED=1）时执行。
    def _sync_detector_buffers(self):
        if self.query is not None and self.last_status[_UPDATED] and self.query.counting is None:
            self.solver.detector.buffers["vt"] = (self.query.vt.targets, self.query.vt.counts)
            self.solver.detector.buffers["ee"] = (self.query.ee.targets, self.query.ee.counts)

    # 重放一次图（单个时间步），并把状态缓冲读回主机。
    # 返回 (已完成迭代数, 是否需要刷新接触)。读回 status.tolist() 会产生主机同步。
    def run(self):
        self.status[_LIMIT].fill_(self.solver.config.iterations)
        self.condition.fill_(1)
        self.graph.replay()
        self.last_status = self.status.tolist()
        self._sync_detector_buffers()
        return self.last_status[ITER_INDEX], self.last_status[_REFRESH]

    # 连续重放多个时间步，步间不读回状态（仅每步前在 GPU 上复位状态/装载控制）。
    # 参数：
    #   controls：逐帧控制输入；
    #   do_finish_last：最后一帧是否执行 finish（不需要能量时为 True，让图内完成）。
    # 返回是否发生溢出：OVERFLOW 或 REFRESH 任一为真都表示常驻路径不可继续，需回主机。
    def run_resident_batch(self, controls, *, do_finish_last):
        stream = stream_from_torch(torch.cuda.current_stream(self.state.positions.device))
        last_idx = len(controls) - 1
        for idx, control in enumerate(controls):
            self.load_controls(control)
            # 批内非最后一帧始终 finish；最后一帧按调用方要求决定。
            do_finish = int(do_finish_last) if idx == last_idx else 1
            with wp.ScopedStream(stream, sync_enter=False, sync_exit=False):
                wp.launch(
                    _reset_step_status,
                    1,
                    inputs=[
                        self.status_wp,
                        self.prepare_pending_wp,
                        self.finish_flag_wp,
                        self.condition_wp,
                        self.solver.config.iterations,
                        do_finish,
                        int(idx == 0),
                    ],
                )
            self.graph.replay()
        self.last_status = self.status.tolist()
        self._sync_detector_buffers()
        return bool(self.last_status[_OVERFLOW] or self.last_status[_REFRESH])

    # 返回最近一次重放中有效的接触对（按 last_status 计数切片，不复制）。
    def active_pairs(self) -> ContactPairs:
        vt_count = self.last_status[_VT_COUNT]
        ee_count = self.last_status[_EE_COUNT]
        return ContactPairs(
            self.pairs.vertex_ids[:vt_count],
            self.pairs.face_ids[:vt_count],
            self.pairs.edge_a[:ee_count],
            self.pairs.edge_b[:ee_count],
        )

    # 把图内最新接触对物化为主机 ContactSnapshot。
    # 仅当存在图内查询、刷新成功且没有待处理刷新时执行；克隆切片以脱离固定缓冲。
    # 物化后把 snapshot_source 指向新快照，后续 load_snapshot 可跳过重复拷贝。
    def store_snapshot(self, state):
        if self.query is not None and self.last_status[_UPDATED] and not self.last_status[_REFRESH]:
            vt_count = self.last_status[_VT_COUNT]
            ee_count = self.last_status[_EE_COUNT]
            pairs = ContactPairs(
                self.pairs.vertex_ids[:vt_count].clone(),
                self.pairs.face_ids[:vt_count].clone(),
                self.pairs.edge_a[:ee_count].clone(),
                self.pairs.edge_b[:ee_count].clone(),
                bucket_ends=self.bucket_ends.clone(),
                bucket_radius=self.pairs.bucket_radius,
            )
            state.collision_snapshot = ContactSnapshot(self.snapshot.reference.clone(), pairs)
            self.snapshot_source = state.collision_snapshot

    # 把图内状态写回主机 State。
    # 参数 materialize_snapshot：是否同时物化接触快照。常驻且不需要能量时可设为
    # False，让快照继续留在图内，避免无谓的主机拷贝。
    # 注意 body_contact 直接引用图内的 ContactPlanes，而非克隆。
    def store(self, state, *, materialize_snapshot=True):
        state.candidate = self.state.candidate.clone()
        state.inertial = self.state.inertial.clone()
        state.body_contact = self.body
        state.history = self.state.history.clone()
        if materialize_snapshot:
            self.store_snapshot(state)
