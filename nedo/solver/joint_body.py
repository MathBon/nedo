# 布料-刚体联合步进器。
# 在整体流程中的位置：属于推理侧的可选路径（见 infer.py），当场景包含刚体运动
# （plan 中有 body_motion）时，用本类替代 Solver.step 来同时推进布料顶点与刚体顶点。
# 核心思想：把布料与刚体拼成一个联合网格，用 BodyDAT 的 Divide-and-Truncate 对
# 两者的位移做统一截断，从而保证快速移动的刚体也不会穿透布料。
import torch

from ..collision.joint import BodyDAT
from ..energy import cross_contact, scalar_terms
from ..state import History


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
