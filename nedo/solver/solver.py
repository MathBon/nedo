# 每个时间步的求解器实现。
# 本模块把一个时间步拆成如下阶段：
#   1) 预测（predict）：由当前位置、速度、阻尼和重力得到惯性位置 inertial 与优化目标 target；
#   2) 接触：用 Detector/SurfaceDetector 查询布料自碰撞，用 BodyContactQuery 查询布料-刚体接触；
#   3) 迭代（iterate / IterationGraph）：用学习到的图优化器根据能量梯度产生位移，
#      途中可选地用 DAT（Divide and Truncate）做无穿透截断投影；
#   4) 接受与收尾（accept / finish）：提交候选位置、由位置差反推速度并滚动历史状态。
# 在整体流程中的位置：
#   - 上游脚本传入 model/network（可选注入缓存的 detector/body_query/graph）；能量与检测器默认由 Solver 内部构造；
#   - 训练批处理使用自有批量 iterate 并调用 accept()/finish()；Solver.iterate() 服务于单步/推理路径；
#     推理脚本调用 step()/step_many()，启用 CUDA Graph 时迭代会交给 graph.py 中的
#     IterationGraph 在 GPU 上捕获并常驻重放。
from dataclasses import dataclass
import math

import torch
import warp as wp

from ..collision import BodyContactQuery, DAT, Detector, SurfaceDetector
from ..config import SolverConfig
from ..energy import Energy, StitchEnergy, TetEnergy, scalar_terms
from ..nn.fused import FusedOptimizer
from ..nn.network import MeshGraph
from ..state import ContactPairs, ContactSnapshot, Control, History, State
from ..warp_utils import KernelLauncher, warp_stream

# 将 SolverConfig.initialization 的字符串模式映射为 Warp 内核使用的整数：
#   0 = inertial：只做惯性外推，不加重力；
#   1 = adaptive：按竖直速度的变化量施加有上限的重力位移（见 _predict_step）；
#   2 = gravity：每个时间步完整施加重力位移。
# 字符串集合必须与 SolverConfig.__post_init__ 的合法性校验保持一致。
_INIT_MODES = {"inertial": 0, "adaptive": 1, "gravity": 2}


# 预测内核：逐顶点计算本步的惯性位置与优化目标位置。
# 参数：
#   positions/velocity/previous_velocity：当前顶点位置、速度与上一帧速度；
#   vel_scale：传给惯性外推的系数，调用方传入 dt * 阻尼因子；
#   dt：时间步长，仅在 adaptive 模式计算速度变化引起的竖直位移时使用；
#   gravity_step：本步重力位移，等于 gravity * dt^2；
#   mode：_INIT_MODES 中的整数模式；
#   inertial/target：输出数组（原地写入），分别保存惯性位置和优化目标位置。
# 注意：mode==0 或重力为 0 时 target 与 inertial 完全相同，调用方可复用同一块显存。
@wp.kernel(enable_backward=False)
def _predict_step(
    positions: wp.array[wp.vec3],
    velocity: wp.array[wp.vec3],
    previous_velocity: wp.array[wp.vec3],
    vel_scale: float,
    dt: float,
    gravity_step: float,
    mode: int,
    inertial: wp.array[wp.vec3],
    target: wp.array[wp.vec3],
):
    i = wp.tid()
    # 惯性外推：x_inert = x + dt * damping * v。
    v = velocity[i]
    inert = positions[i] + vel_scale * v
    inertial[i] = inert
    if mode == 0 or gravity_step == 0.0:
        # 纯惯性模式（或重力被关闭）：目标就是惯性位置。
        target[i] = inert
    elif mode == 2:
        # 完整重力模式：每个时间步都施加完整重力位移。
        target[i] = wp.vec3(inert[0], inert[1] - gravity_step, inert[2])
    else:
        # 自适应模式：只有当竖直速度比上一帧更向下时，才补上这部分新增位移，
        # 且补的幅度不超过一步完整重力位移。
        # （推测）这样可避免在接触/约束已吸收重力时重复施加重力。
        dy = wp.clamp((previous_velocity[i][1] - v[1]) * dt, 0.0, gravity_step)
        target[i] = wp.vec3(inert[0], inert[1] - dy, inert[2])


@dataclass(frozen=True)
class StepResult:
    # 一次优化迭代（或一次网络前向）的结果容器。
    # positions：经约束和 DAT 截断后的候选顶点位置；
    # history：更新后的优化器历史（上一梯度、实际位移、受限后的 log_scale）；
    # energy：可选的标量总能量（compute_energy=False 时为 None）；
    # terms：可选的各能量分项字典，键名见 energy.TERM_NAMES。
    positions: torch.Tensor
    history: History
    energy: torch.Tensor | None
    terms: dict[str, torch.Tensor] | None = None


class Solver:
    """Time-stepper optimizing the incremental potential with a learned graph optimizer."""

    # 构造求解器。
    # 参数：
    #   model：网格模型（rest 位置、面片、边、钉扎标记、材质与物理配置等）；
    #   network：学习式图优化器，输入能量梯度/历史并输出顶点位移；
    #   body_faces：刚体碰撞体的三角面片，用于布料-刚体接触查询；
    #   config：SolverConfig，控制迭代次数、DAT、CUDA Graph、初始化模式等；
    #   prescribe_pins：是否在每步预处理开始时直接把钉扎写入 state.positions（候选位置的钉扎始终应用）；
    #   body_query/detector/graph：可选注入的已构造对象（按调用方式推断，用于复用外部对象）；
    #   pin_indices：可选的钉扎顶点索引；默认取 model.pinned 的非零项。
    # 副作用：构造能量、碰撞检测器、刚体查询和消息传递图；推理模式下预构造
    # FusedOptimizer（若网络结构受支持）；DAT 在 config.dat 启用时构造（与训练/推理无关）。
    def __init__(self, model, network, body_faces, *, config=None, prescribe_pins=False,
                 body_query=None, detector=None, graph=None, pin_indices=None):
        self.model = model
        self.network = network
        # 钉扎顶点集合：这些顶点的位置由控制目标直接给定，不参与网络更新。
        self.pin_indices = model.pinned.nonzero().flatten() if pin_indices is None else pin_indices
        self.has_pins = self.pin_indices.numel() > 0
        self.prescribe_pins = prescribe_pins
        self.config = config or SolverConfig()
        # 融合推理内核的缓存项形如 (网络版本号, FusedOptimizer)，参数变化时失效。
        self._fused_cache = None
        # 最近一次捕获的迭代图；CUDA Graph 常驻重放复用该对象。
        self.iteration_graph = None
        # 预测内核的启动器，避免每步重复构造 Warp Launch 描述符。
        self._launcher = KernelLauncher()
        # 有四面体网格时视为体网格布料，需要 TetEnergy 与只在表面顶点上检测的 SurfaceDetector。
        volumetric = model.tets is not None
        base_energy = Energy(model, self.config)
        self.energy = TetEnergy(base_energy) if volumetric else base_energy
        if detector is not None:
            # 注入检测器时同步其模型与配置，保证查询参数一致。
            detector.model = model
            detector.config = self.config
            self.detector = detector
        else:
            self.detector = SurfaceDetector(model, self.config) if volumetric else Detector(model, self.config)
        if body_query is not None:
            self.body_query = body_query
        else:
            # 没有刚体面片时不创建查询，后续步骤会跳过布料-刚体接触。
            self.body_query = BodyContactQuery(body_faces) if len(body_faces) else None
        # 表示“无自碰撞”的空 ContactPairs（四个空 int32 张量，顺序与 ContactPairs 字段一致）。
        self._empty_pairs = ContactPairs(
            *(torch.empty(0, dtype=torch.int32, device=model.rest.device) for _ in range(4))
        )

        if graph is not None:
            self.graph = graph
        else:
            # 构造消息传递图的边集：
            #   graph_edges.T            —— 原始有向边（源→目标）；
            #   graph_edges.T.flip(0)    —— 反向边（目标→源），保证邻域消息双向传播；
            #   loops                    —— 每个顶点的自环，使顶点自身信息也参与聚合。
            # 若模型提供 graph_edges（例如四面体模型用 tets 的唯一边作为消息传递边）则优先使用，否则用 model.edges。
            loops = torch.arange(len(model.rest), device=model.rest.device).expand(2, -1)
            graph_edges = model.edges if model.graph_edges is None else model.graph_edges
            edges = torch.cat((graph_edges.T, graph_edges.T.flip(0), loops), dim=1)
            self.graph = MeshGraph.build(edges, len(model.rest))

        # 推理模式：尝试把网络替换成融合 Triton 实现（仅支持 width=96、depth=1）。
        if not network.training:
            self.inference_network()
        if self.config.dat:
            # DAT 负责把每个顶点的单步位移截断到不发生穿透的范围内。
            self.dat = DAT(model, query_radius=self.config.query_radius, gamma=self.config.dat_gamma)
            # Cap learned log_scale to DAT's single-step displacement radius to prevent runaway scale feedback.
            # 该上限即 DAT 单步允许的最大位移（DAT.radius = 0.5 * gamma * query_radius），
            # 防止网络通过不断放大尺度形成正反馈。
            self.max_log_scale = math.log(0.5 * self.dat.gamma * self.dat.query_radius)
        else:
            self.dat = None
            self.max_log_scale = None

    # 把网络输出的对数缩放限制在 DAT 允许的单步位移半径内。
    # max_log_scale 为 None 表示未启用 DAT，此时原样返回。
    def clamp_log_scale(self, log_scale: torch.Tensor) -> torch.Tensor:
        return log_scale if self.max_log_scale is None else log_scale.clamp_max(self.max_log_scale)

    # 在给定参考位置上检测布料自碰撞，返回一致的 ContactSnapshot。
    # 先 detach/contiguous/clone，保证快照拥有独立且布局稳定的存储：
    # 后续 DAT 投影与捕获的查询都以该参考张量为基准。
    # capture 仅在“启用 CUDA Graph 且处于推理模式”时为 True，让检测器复用已捕获的查询图。
    @torch.no_grad()
    def detect(self, reference) -> ContactSnapshot:
        reference = reference.detach().contiguous().clone()
        contacts = self.detector.detect(
            reference,
            self.config.query_radius,
            capture=self.config.cuda_graph and not self.network.training,
        )
        return ContactSnapshot(reference, contacts)

    # 应用钉扎约束：把 pin_indices 对应顶点的位置替换为 control.pin_targets。
    # 无钉扎时直接返回原张量（不复制）；有钉扎时返回副本，避免原地修改上游状态。
    def constrain(self, positions, control):
        if not self.has_pins:
            return positions
        result = positions.clone()
        result[self.pin_indices] = control.pin_targets
        return result

    # 对候选位置做 DAT（Divide and Truncate）无穿透截断投影。
    # 参数：
    #   state：当前求解状态，使用其 collision_snapshot 作为接触对；
    #   proposed：待投影的候选位置。
    # 选择 current（投影原点）：已有候选时用 candidate，否则用 positions。
    # 返回值：投影后的位置。若投影报告 needs_refresh，说明接触集合可能已失效，
    # 则基于投影结果重新检测并更新 state.collision_snapshot（有副作用）。
    def _truncate(self, state, proposed):
        if self.dat is None:
            return proposed
        current = state.positions if state.candidate is None else state.candidate
        projection = self.dat.project(state.collision_snapshot, proposed, current)
        projected = projection.positions
        if projection.needs_refresh[0]:
            state.collision_snapshot = self.detect(projected)
        return projected

    # 返回供推理使用的网络：若网络结构受 FusedOptimizer 支持（width=96、depth=1），
    # 返回融合 Triton 实现；否则退回原始 network。
    # 缓存以 (网络对象 id, 各参数的 _version) 为版本号，权重被原地更新后自动重建；
    # 重建同时清空 iteration_graph（按代码推断：已捕获的图引用了旧融合内核的缓冲区）。
    def inference_network(self):
        if not FusedOptimizer.supports(self.network):
            return self.network
        version = (id(self.network), tuple(p._version for p in self.network.parameters()))
        if self._fused_cache is None or self._fused_cache[0] != version:
            self._fused_cache = (version, FusedOptimizer(self.network, self.graph, len(self.model.rest)))
            self.iteration_graph = None
        return self._fused_cache[1]

    # 计算本步的预测初值（惯性位置）与优化目标位置。
    # 参数：
    #   state：当前状态，读取 positions/velocity/previous_velocity；
    #   control：控制输入，仅用其 pin_targets 覆盖钉扎顶点；
    #   inertial_out/target_out：可选的输出缓冲区；为 None 时按需分配。
    # 返回 (inertial_out, target_out)。未显式提供 target_out 时，若模式为 inertial 或重力为 0，两者指向同一张量。
    # 副作用：在状态所在设备的 Warp 流上异步启动内核，不主动同步；
    # 并会原地覆盖钉扎顶点在输出缓冲区中的值。
    def predict(self, state: State, control: Control, *, inertial_out=None, target_out=None):
        dt = self.model.config.dt
        # 速度阻尼：damping_rate 为 0 时无阻尼，否则按 exp(-rate*dt) 衰减。
        damping = math.exp(-self.model.config.damping_rate * dt) if self.model.config.damping_rate else 1.0
        mode = _INIT_MODES[self.config.initialization]
        # 一步重力位移量（加速度 * dt^2）。
        gravity_step = self.model.config.gravity * (dt * dt)
        if inertial_out is None:
            inertial_out = torch.empty_like(state.positions)
        # inertial 模式或重力为 0 时 target 与 inertial 相同，可复用同一缓冲区以省显存；
        # 复用只发生在调用方未显式提供 target_out 的情况。
        if target_out is None:
            target_out = inertial_out if (mode == 0 or gravity_step == 0.0) else torch.empty_like(state.positions)
        # 尚无上一帧速度时（首帧）退回使用当前速度。
        prev_vel = state.velocity if state.previous_velocity is None else state.previous_velocity
        # 在 state.positions 所在设备的 Warp 流上启动，禁用进入/退出同步以保持与 PyTorch 流的异步协作。
        with wp.ScopedStream(warp_stream(state.positions.device), sync_enter=False, sync_exit=False):
            self._launcher.launch(
                _predict_step,
                len(state.positions),
                [
                    (state.positions, wp.vec3),
                    (state.velocity, wp.vec3),
                    (prev_vel, wp.vec3),
                    float(dt * damping),
                    float(dt),
                    float(gravity_step),
                    int(mode),
                    (inertial_out, wp.vec3),
                    (target_out, wp.vec3),
                ],
            )
        # 钉扎顶点直接采用控制目标位置，惯性预测与优化目标都需一致地覆盖。
        if self.has_pins:
            inertial_out[self.pin_indices] = control.pin_targets
            if target_out is not inertial_out:
                target_out[self.pin_indices] = control.pin_targets
        return inertial_out, target_out

    # 为一个新时间步做预处理：准备约束目标、刚体接触、预测初值、初始接触快照与优化历史。
    # 参数 state/control 会被原地更新；本方法不修改顶点速度，速度在 finish() 中回写。
    # 调用约定：之后应对 state.candidate 反复执行 iterate()/accept()（或在图中运行迭代）。
    @torch.no_grad()
    def prepare(self, state: State, control: Control):
        # StitchEnergy 的 attachment 项需要当前帧的世界坐标目标。
        if control.attachment_targets is not None and isinstance(self.energy, StitchEnergy):
            self.energy.targets = control.attachment_targets
        # 若要求“先钉扎后检测”，则在刚体接触查询前把钉扎顶点移动到控制目标。
        if self.prescribe_pins and self.has_pins:
            state.positions = self.constrain(state.positions, control)
        # 布料-刚体接触：按当前布料位置、本帧与上帧刚体位置查询最近接触平面。
        if self.body_query is not None:
            state.body_contact = self.body_query.query(state.positions, control.body_next, control.body_current)
        else:
            state.body_contact = None
        # 自适应预测需要上一帧速度；首帧用当前速度初始化。
        if state.previous_velocity is None:
            state.previous_velocity = state.velocity.clone()
        state.inertial, target = self.predict(state, control)
        if self.dat is None:
            # 无 DAT 路径：初始候选直接取预测目标。
            # cloth_contact_stiffness 为 0 表示不处理布料自碰撞，装一个空接触集；
            # 否则在目标位置上做一次接触检测。
            if self.model.config.cloth_contact_stiffness == 0.0:
                state.collision_snapshot = ContactSnapshot(target.detach(), self._empty_pairs)
            else:
                state.collision_snapshot = self.detect(target)
            state.candidate = target.detach()
        else:
            # 有 DAT 路径：接触对以当前（投影原点）位置为参考进行检测。
            # reuse_contacts 且已有快照时沿用旧快照，减少检测开销。
            if not self.config.reuse_contacts or state.collision_snapshot is None:
                state.collision_snapshot = self.detect(state.positions)
            if target is not state.inertial:
                # 非 inertial 初始化且重力非零（adaptive/gravity）时 target 与 inertial 不同：从当前位置出发，把 target 投影到
                # 无穿透位置。由于投影可能移动顶点并令旧接触失效，最多重试 8 次；
                # 每次 needs_refresh 时按新候选重新检测接触。
                state.candidate = state.positions.detach()
                for _ in range(8):
                    projection = self.dat.project(state.collision_snapshot, target, state.candidate)
                    state.candidate = projection.positions.detach()
                    if not projection.needs_refresh[0]:
                        break
                    state.collision_snapshot = self.detect(state.candidate)
            else:
                # inertial 模式或重力为 0 时：target 即 inertial，直接对惯性位置做一次截断投影。
                state.candidate = self._truncate(state, state.inertial).detach()
        state.iteration = 0
        # 初始化优化器历史（上一梯度、上一位移为 0，初始 log_scale 由网络给定）。
        # positions[None] 增加 batch 维，符合网络对单批次输入的约定。
        if state.history is None:
            state.history = self.network.initial_history(state.positions[None])

    # 组装学习式优化器的输入字典。
    # 能量梯度相对于 candidate 计算，自变量还包括 inertial（惯性项）、positions
    # （上一帧位置，用于摩擦/惯性参考）、body_contact（刚体接触平面）与布料接触对。
    # body_stiffness/cloth_stiffness 为 None 时由能量配置中的默认刚度代替。
    # 返回值可直接作为 network(**inputs)：gradient 增加 batch 维，另含 history、
    # 钉扎掩码 pinned 与消息传递图 graph。
    def network_inputs(self, state: State, candidate, *, body_stiffness=None, cloth_stiffness=None):
        gradient = self.energy.gradient(
            candidate,
            state.inertial,
            state.positions,
            state.body_contact,
            cloth_pairs=state.collision_snapshot.contacts,
            cloth_stiffness=cloth_stiffness,
            body_stiffness=body_stiffness,
            reference=state.collision_snapshot.reference,
        )
        return {
            "gradient": gradient[None],
            "history": state.history,
            "pinned": self.model.pinned,
            "graph": self.graph,
        }

    # 将网络输出的一次位移应用到当前候选位置，并生成 StepResult。
    # 顺序：current + update -> 钉扎约束 constrain -> DAT 截断 _truncate。
    # 若 compute_energy 为真，则在新位置上评估能量与各分项。
    # 返回的 history.last_update 使用实际生效的位移 (proposal - current)，
    # 而不是网络原始输出，这样下一轮网络能看到约束/截断后的真实运动。
    # 注意：_truncate 可能更新 state.collision_snapshot（副作用）。
    def evaluate_update(self, state, control, update, history, *, body_stiffness=None,
                        cloth_stiffness=None, compute_energy=True) -> StepResult:
        current = state.candidate.detach()
        proposal = self._truncate(state, self.constrain(current + update[0], control))
        energy = None
        terms = {}
        if compute_energy:
            energy, terms = self.energy.evaluate(
                proposal,
                state.inertial,
                state.positions,
                state.body_contact,
                cloth_pairs=state.collision_snapshot.contacts,
                cloth_stiffness=cloth_stiffness,
                body_stiffness=body_stiffness,
            )
        next_history = History(
            history.last_gradient,
            (proposal - current)[None],
            self.clamp_log_scale(history.log_scale),
        )
        return StepResult(proposal, next_history, energy, terms)

    # 调用优化器网络：训练时用原始网络（保留 autograd），推理时用（可能融合的）推理网络。
    def network_update(self, inputs):
        network = self.network if self.network.training else self.inference_network()
        return network(**inputs)

    # 执行一次完整的优化迭代：计算梯度 -> 网络前向 -> 约束/截断 -> 可选能量评估。
    # 返回 StepResult，但不提交到 state；调用方需再调用 accept()（训练）或直接使用其位置。
    def iterate(self, state: State, control: Control, *, body_stiffness=None,
                cloth_stiffness=None, compute_energy=True) -> StepResult:
        inputs = self.network_inputs(
            state,
            state.candidate.detach(),
            body_stiffness=body_stiffness,
            cloth_stiffness=cloth_stiffness,
        )
        update, history = self.network_update(inputs)
        return self.evaluate_update(
            state,
            control,
            update,
            history,
            body_stiffness=body_stiffness,
            cloth_stiffness=cloth_stiffness,
            compute_energy=compute_energy,
        )

    # 接受一次迭代结果：提交候选位置与历史，并递增迭代计数。
    @torch.no_grad()
    def accept(self, state: State, result: StepResult):
        state.candidate = result.positions.detach()
        state.history = result.history.detach()
        state.iteration += 1

    # 收尾一个时间步：由最终位置差分反推速度，滚动位置/速度历史并清理临时字段。
    # 参数 velocity：可显式指定本步速度；为 None 时使用 (candidate - positions) / dt。
    # 副作用：frame 自增；iteration 归零；candidate/inertial/body_contact 置空；
    # 若未开启 reuse_contacts，则同时清除碰撞快照，避免下一帧误用旧接触。
    @torch.no_grad()
    def finish(self, state: State, *, velocity: torch.Tensor | None = None):
        if velocity is None:
            velocity = (state.candidate - state.positions) / self.model.config.dt
        state.previous_velocity = state.velocity.detach()
        state.velocity = velocity.detach()
        state.positions = state.candidate.detach()
        state.candidate = None
        state.inertial = None
        if not self.config.reuse_contacts:
            state.collision_snapshot = None
        state.body_contact = None
        state.iteration = 0
        state.frame += 1

    # 推进一个完整时间步，返回各能量分项的标量汇总（compute_energy=False 时返回空字典）。
    # 参数：
    #   state/control：本步状态与控制输入；
    #   body_stiffness/cloth_stiffness：可覆盖默认接触刚度；也是 CUDA Graph 常驻键的一部分；
    #   compute_energy：是否在最终位置上评估能量（训练/记录时通常需要）。
    # 三条执行路径：
    #   A. 推理 + CUDA Graph + 已有匹配的常驻图：直接重放已捕获的图；
    #   B. 推理 + CUDA Graph 但非常驻：先在主机侧 prepare，再由 _step_graph 捕获/重放；
    #   C. 普通路径：主机侧逐次 iterate/accept，最后一次迭代才计算能量。
    # 本方法为 no_grad：推理不构建计算图。
    @torch.no_grad()
    def step(self, state: State, control: Control, *, body_stiffness=None, cloth_stiffness=None,
             compute_energy=True):
        if self.config.cuda_graph and not self.network.training:
            from .graph import ITER_INDEX

            # 确保融合网络已就绪；该调用可能使旧 iteration_graph 失效。
            self.inference_network()
            graph = self.iteration_graph
            # 刚度不同的图捕获的是不同的能量梯度内核参数，必须作为常驻键的一部分。
            key = (body_stiffness, cloth_stiffness)
            if graph is not None and graph.is_resident(state, key):
                # 常驻路径：接触缓冲已在 GPU 上；仅在一批结束后读回很小的状态向量判断溢出。
                # do_finish_last=not compute_energy：不需要能量时在图中顺带完成 finish；
                # 需要能量时保留候选位置，由 _finalize_resident 在主机侧评估后再 finish。
                overflowed = graph.run_resident_batch([control], do_finish_last=not compute_energy)
                if not overflowed:
                    return self._finalize_resident(
                        graph, state, 1,
                        body_stiffness=body_stiffness,
                        cloth_stiffness=cloth_stiffness,
                        compute_energy=compute_energy,
                    )
                # Capacity overflowed inside the resident graph: rebuild and finish on host.
                # 图内接触缓冲容量溢出时，把图中已完成的状态取回主机：
                #   - ITER_INDEX 记录溢出处已完成的迭代数，用于继续剩余迭代；
                #   - store(..., materialize_snapshot=False) 取回 candidate/inertial 等，但不生成接触快照；
                #   - 因溢出通常伴随接触集合变化，重新在 candidate 上检测接触。
                state.iteration = graph.last_status[ITER_INDEX]
                state.positions = graph.state.positions.clone()
                state.velocity = graph.state.velocity.clone()
                state.previous_velocity = graph.state.previous_velocity.clone()
                graph.store(state, materialize_snapshot=False)
                if control.attachment_targets is not None and isinstance(self.energy, StitchEnergy):
                    self.energy.targets = control.attachment_targets
                state.collision_snapshot = self.detect(state.candidate)
                return self._step_graph(
                    state, control,
                    body_stiffness=body_stiffness,
                    cloth_stiffness=cloth_stiffness,
                    compute_energy=compute_energy,
                )
            # 非常驻图路径：先在主机侧完成预测与初始接触，再交给 _step_graph。
            self.prepare(state, control)
            return self._step_graph(
                state, control,
                body_stiffness=body_stiffness,
                cloth_stiffness=cloth_stiffness,
                compute_energy=compute_energy,
            )

        # 普通（非图）路径：逐次迭代并在主机侧接受结果。
        self.prepare(state, control)
        for iteration in range(self.config.iterations):
            is_last = iteration == self.config.iterations - 1
            # 仅最后一次迭代计算能量，避免每轮重复做昂贵的全局能量求和。
            result = self.iterate(
                state, control,
                body_stiffness=body_stiffness,
                cloth_stiffness=cloth_stiffness,
                compute_energy=is_last and compute_energy,
            )
            self.accept(state, result)
        self.finish(state)
        return scalar_terms(result.terms) if compute_energy else {}

    # 常驻图批量重放结束后的主机侧收尾。
    # 参数：
    #   graph：刚完成重放的 IterationGraph；
    #   state：调用方持有的主机状态；
    #   steps：本次批量推进的时间步数，用于累加 state.frame；
    #   body_stiffness/cloth_stiffness：与捕获时一致的接触刚度；
    #   compute_energy：是否在图中最终候选位置上评估能量。
    # 若需要能量，图的 finish 尚未执行（重放时 do_finish_last=False），因此先在
    # graph.state 的 GPU 缓冲上评估能量，再手工完成速度/位置的滚动；
    # 否则 finish 已在图中完成，此时只需清理可能过期的主机接触快照。
    def _finalize_resident(self, graph, state, steps, *, body_stiffness, cloth_stiffness, compute_energy):
        terms = {}
        if compute_energy:
            _, raw_terms = graph.energy.evaluate(
                graph.state.candidate,
                graph.state.inertial,
                graph.state.positions,
                graph.body,
                cloth_pairs=graph.active_pairs(),
                body_stiffness=body_stiffness,
                cloth_stiffness=cloth_stiffness,
            )
            terms = scalar_terms(raw_terms)
            # 在图的私有缓冲上等价执行 finish()：velocity = (candidate - positions) / dt。
            dt = self.model.config.dt
            graph.state.previous_velocity.copy_(graph.state.velocity)
            graph.state.velocity.copy_((graph.state.candidate - graph.state.positions) / dt)
            graph.state.positions.copy_(graph.state.candidate)
            # 把图内最新接触对物化回主机，供上层记录或复用。
            graph.store_snapshot(state)
        else:
            # Latest contact snapshot remains resident inside `graph`; clear host snapshot so it cannot go stale.
            state.collision_snapshot = None
        # 将图内状态复制回主机可见的 state 字段。
        state.positions = graph.state.positions.clone()
        state.velocity = graph.state.velocity.clone()
        state.previous_velocity = graph.state.previous_velocity.clone()
        state.history = graph.state.history.clone()
        state.candidate = None
        state.inertial = None
        state.body_contact = None
        state.iteration = 0
        state.frame += steps
        # 重新绑定常驻关系：记录 state 对象及其当前帧号，供下一次 is_resident 校验。
        graph.mark_resident(state)
        return terms

    # 连续推进多个时间步。controls 是逐帧 Control 序列。
    # 当有多帧且处于“推理 + CUDA Graph”模式时，尽量让整批步骤在 GPU 上常驻重放：
    #   - 若当前没有匹配的常驻图，先正常执行第一步（会触发捕获并可能常驻），
    #     再对剩余帧做纯图重放；
    #   - 步间不读回完整状态，每批结束后只读回很小的状态向量以判断溢出。
    # 参数 compute_last_energy：只在最后一帧计算能量。
    # 返回最后一帧（若计算）的能量分项字典。
    @torch.no_grad()
    def step_many(self, state: State, controls, *, body_stiffness=None, cloth_stiffness=None,
                  compute_last_energy=False):
        if not controls:
            return {}
        if len(controls) > 1 and self.config.cuda_graph and not self.network.training:
            self.inference_network()
            key = (body_stiffness, cloth_stiffness)
            graph = self.iteration_graph
            if graph is None or not graph.is_resident(state, key):
                # 先用第一步建立（或恢复）与当前 state 匹配的常驻图，这一步走完整路径。
                first, *controls = controls
                self.step(
                    state, first,
                    body_stiffness=body_stiffness,
                    cloth_stiffness=cloth_stiffness,
                    compute_energy=False,
                )
                graph = self.iteration_graph
            if graph is not None and graph.is_resident(state, key):
                # 剩余帧在 GPU 上连续重放；不需要最后能量时让图中顺带 finish。
                overflowed = graph.run_resident_batch(controls, do_finish_last=not compute_last_energy)
                if not overflowed:
                    return self._finalize_resident(
                        graph, state, len(controls),
                        body_stiffness=body_stiffness,
                        cloth_stiffness=cloth_stiffness,
                        compute_energy=compute_last_energy,
                    )
                # Overflowed: drop resident state and clear any outdated host snapshot before replaying.
                # 接触容量溢出：放弃常驻状态并清除可能过期的主机快照，随后退回主机逐帧执行。
                graph.resident = None
                graph.snapshot_source = None
                state.collision_snapshot = None

        # 主机逐帧路径（也用于“只有一帧”或非图模式）。
        terms = {}
        for index, control in enumerate(controls, 1):
            terms = self.step(
                state, control,
                body_stiffness=body_stiffness,
                cloth_stiffness=cloth_stiffness,
                compute_energy=compute_last_energy and index == len(controls),
            )
        return terms

    # 用 IterationGraph 在 GPU 上执行剩余优化迭代（非常驻的首次执行也走这里）。
    # 循环条件 state.iteration < iterations：捕获的图每次最多推进到迭代上限，
    # 但若图中接触查询发现需要刷新，会提前退出并置 refresh，届时主机侧重新检测接触、
    # 载入新快照后再重放图，直到迭代次数用满。
    # 参数 body_stiffness/cloth_stiffness 决定图的常驻键；compute_energy 决定是否
    # 把最终接触快照物化回主机并在 finish 前评估能量。
    def _step_graph(self, state, control, *, body_stiffness, cloth_stiffness, compute_energy):
        from .graph import IterationGraph

        key = (body_stiffness, cloth_stiffness)
        graph = self.iteration_graph
        loaded = False
        while state.iteration < self.config.iterations:
            # 常驻键不匹配或接触对数量超出图的固定缓冲容量时，需要新建图。
            # 若旧图仍持有更新的 GPU 状态（loaded=True），先写回主机避免丢失。
            if graph is None or graph.key != key or not graph.fits(state.collision_snapshot):
                if loaded:
                    graph.store(state)
                graph = IterationGraph(
                    self, state, control,
                    body_stiffness=body_stiffness,
                    cloth_stiffness=cloth_stiffness,
                )
                self.iteration_graph = graph
                loaded = False
            if not loaded:
                # 首次装载完整状态（位置/速度/历史/刚体接触/接触快照）。
                graph.load(state, control)
                loaded = True
            else:
                # 同一调用内因接触刷新而二次重放时，只需更新接触快照。
                graph.load_snapshot(state.collision_snapshot)
            # run() 返回图中已完成的迭代数与是否需要刷新接触。
            state.iteration, refresh = graph.run()
            state.candidate = graph.state.candidate
            if refresh:
                # 接触集合可能失效：在最新候选位置重新检测，供下一轮载入。
                state.collision_snapshot = self.detect(state.candidate)

        # 需要能量或该图无法常驻时，必须把接触对物化回主机快照。
        materialize = compute_energy or not graph.prepare_in_graph
        graph.store(state, materialize_snapshot=materialize)
        # 该图能否在下一步继续常驻：取决于 prepare 是否在图中完成且容量仍适配。
        can_reside = graph.prepare_in_graph and graph.fits(state.collision_snapshot)
        terms = {}
        if compute_energy:
            # 在 finish 之前于最终候选位置评估能量（finish 会清空 candidate/inertial）。
            _, terms = self.energy.evaluate(
                state.candidate,
                state.inertial,
                state.positions,
                state.body_contact,
                cloth_pairs=state.collision_snapshot.contacts,
                body_stiffness=body_stiffness,
                cloth_stiffness=cloth_stiffness,
            )
        self.finish(state)
        if can_reside:
            # 未物化快照时，最新接触对仍常驻在图内；清空主机快照以免陈旧。
            if not materialize:
                state.collision_snapshot = None
            # 用 finish 后的位置/速度回填图内状态，供下一步纯重放无缝衔接。
            graph.state.positions.copy_(state.positions)
            graph.state.velocity.copy_(state.velocity)
            graph.state.previous_velocity.copy_(state.previous_velocity)
            graph.mark_resident(state)
        return scalar_terms(terms) if compute_energy else {}
