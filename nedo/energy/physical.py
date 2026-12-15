# 布料增量势能的 Python 侧装配与自动微分桥接。
# 负责把 model/config 的静止几何、材料参数、当前候选位置、惯性位置和接触对
# 打包成 EnergyTrajectory，调用 kernels.py 中的 Warp kernel 计算 8 个能量项及解析梯度。
# EnergyTerms 让逐项能量值可参与 torch 自动微分（反向使用解析梯度表）。
# solver 在推理时直接调用 gradient/evaluate；批量训练主路径使用 trajectory_total_energy/_TotalEnergy。
# set_trajectory_state 与 EnergyTerms 由批量 raw/terms 逐项接口使用（主训练循环不走这条路径）。
import torch
from torch.autograd.function import once_differentiable
import warp as wp

from ..config import SolverConfig
from ..warp_utils import KernelLauncher, from_torch, warp_stream
from .kernels import (
    EnergyTrajectory,
    build_primitive_boxes,
    cloth_ee_gradient,
    cloth_vt_gradient,
    elasticity_gradient,
    physical_energy,
    physical_values,
    vertex_gradient,
    weighted_gradients,
)


# 8 个能量项名称，顺序必须与 kernels.py 中 _INERTIA.._CLOTH_FRICTION 常量一致。
TERM_NAMES = (
    "inertia",
    "stretching",
    "bending",
    "gravity",
    "body_contact",
    "body_friction",
    "cloth_contact",
    "cloth_friction",
)


# 把 {名称: 张量} 字典转换为 {名称: Python float}，便于日志/指标输出。
# torch.stack 要求所有项形状一致（通常是标量）；.tolist() 会同步 GPU 并转为主机列表。
def scalar_terms(terms):
    return dict(zip(terms, torch.stack(tuple(terms.values())).tolist()))


# 计算拉伸模型的体积刚度和退化区间斜率。
# bulk = tri_ka + tri_ke 作为体积项刚度；slope 是能量密度对 det 的导数在
# det=1e-20（J=1e-10）处的取值，与 kernels.stretching 的线性延拓保持一致。
def _stretching_coefficients(material):
    # Derivative d(density)/d(det) evaluated at det = 1e-20 (J = 1e-10) for C^1 extension.
    bulk = material.tri_ka + material.tri_ke
    slope = (bulk * (1e-10 - 1) - material.tri_ke) / 2e-10
    return bulk, slope


# 把 torch 张量包装为 Warp 视图并写入轨迹结构体。
# candidate/inertial/current 为 (N,3) 位置；values 为 (8, bins)；gradients 为 (8,N,3)；
# summed_gradient 可选；当前调用方未传入（批量路径直接在 _patch_io 中改写结构体字段）。
# from_torch 默认不复制数据，底层张量的生命周期由调用方保证。
def set_trajectory_state(trajectory, candidate, inertial, current, values, gradients, summed_gradient=None):
    trajectory.x = from_torch(candidate, dtype=wp.vec3)
    trajectory.inertial = from_torch(inertial, dtype=wp.vec3)
    trajectory.current = from_torch(current, dtype=wp.vec3)
    trajectory.values = from_torch(values)
    trajectory.gradients = from_torch(gradients, dtype=wp.vec3)
    if summed_gradient is not None:
        trajectory.summed_gradient = from_torch(summed_gradient, dtype=wp.vec3)


# torch.autograd.Function：forward 原样返回预先算好的逐项能量表，
# backward 用解析梯度把上游对能量项的权重组合成对 candidate 的梯度。
# 这样 evaluate 的返回值可参与 autograd，而无需对 Warp kernel 本身做自动微分。
class EnergyTerms(torch.autograd.Function):
    @staticmethod
    def forward(ctx, candidate, values, gradients, node_ids):
        # 保存梯度表与 node_ids；values 的数值已在 kernel 中算好，前向不重复计算。
        ctx.save_for_backward(gradients, node_ids)
        return values

    @staticmethod
    @once_differentiable
    def backward(ctx, weights):
        gradients, node_ids = ctx.saved_tensors
        result = gradients.new_empty(gradients.shape[1:])
        if node_ids is None:
            # 空 node_ids 表示所有顶点共用第 0 行权重。
            node_ids = result.new_empty(0, dtype=torch.int64)
        # weights 是损失对逐项能量的梯度（单轨迹 (8,)，批量 (行数,8)）；reshape(-1,8) 后由 node_ids 选行。
        weights = weights.reshape(-1, gradients.shape[0])
        # 结果形状 (N,3)：out[i] = sum_term weights[node_ids[i] 或 0, term] * gradients[term, i]。
        with wp.ScopedStream(warp_stream(result.device), sync_enter=False, sync_exit=False):
            wp.launch(
                weighted_gradients,
                len(result),
                inputs=[
                    from_torch(gradients, dtype=wp.vec3),
                    from_torch(weights),
                    from_torch(node_ids),
                    from_torch(result, dtype=wp.vec3),
                ],
            )
        # 仅 candidate 有梯度；values、gradients、node_ids 是前向输入/常量。
        return result, None, None, None


# 布料物理能量的装配器与求值/求梯度入口。
# 该类只处理膜拉伸、弯曲、惯性、重力、刚体接触、布料自接触与摩擦；
# 四面体体积弹性由 TetEnergy 包装追加，缝合/附着由 StitchEnergy 包装追加。
class Energy:
    """Physical incremental potential and analytical gradients."""

    def __init__(self, model, solver_config: SolverConfig | None = None):
        # 初始化 Warp，缓存 model 与 SolverConfig，并预先建立可复用的空数组/静态数组视图。
        wp.init()
        self.model = model
        self.solver_config = solver_config or SolverConfig()
        self.launcher = KernelLauncher()
        sm_count = wp.get_device(str(model.rest.device)).sm_count
        # bins 是逐项能量表的值列宽，需覆盖顶点、面、hinge 三类基元的最大数量。
        self.bins = max(len(model.rest), len(model.faces), len(model.bending_indices))
        # contact_launch_size 限制布料接触梯度 kernel 的网格规模。
        self.contact_launch_size = sm_count * 12 * 256
        if sm_count == 0:  # the CPU reports 0 SMs, which made the contact gradient launch empty
            # CPU 设备上报 sm_count==0；若据此计算会得到 0 个线程，故退化为足够大的上限，
            # 实际 stride 仍由 min(对数, 该值) 决定。
            self.contact_launch_size = 1 << 30
        # 有四面体的模型由 TetEnergy 负责体积弹性，基础类的拉伸/弯曲梯度在此关闭
        # （四面体模型的边界三角形 face_area 为 0，能量贡献也为 0）。
        self.has_cloth_elasticity = model.tets is None

        # 预先建立各类“缺失输入”的空数组，避免每次调用重新分配。
        # _empty_grad_table 形状 (0,0,3)；包装为 vec3 后 _empty_planes 形状 (0,0)，使 points.shape[0]==0，kernel 中跳过刚体接触。
        dev = model.rest.device
        self._empty_grad_table = model.rest.new_empty((0, 0, 3))
        self._empty_grad_1d = from_torch(model.rest.new_empty((0, 3)), dtype=wp.vec3)
        self._empty_planes = from_torch(self._empty_grad_table, dtype=wp.vec3)
        self._empty_indices = from_torch(model.faces.new_empty(0, dtype=torch.int32))
        self._empty_counts = from_torch(model.faces.new_empty(0, dtype=torch.int32))
        # 接触下界/hash 复用的空辅助数组（vector 与 face/edge 共用 hx / hyz 布局）。
        self._empty_hx = from_torch(torch.empty(0, dtype=torch.int32, device=dev))
        self._empty_hyz = from_torch(torch.empty((0, 2), dtype=torch.int32, device=dev), dtype=wp.vec2i)
        # 漂移统计缓冲：首两项计数，中间 6 项为 float 位模式表示的 min/max 统计，末 4 项保留。
        self._drift_stats = torch.tensor(
            [0, 0, 0x7F800000, 0x7F800000, 0x7F800000, -0x7F800001, -0x7F800001, -0x7F800001, 0, 0, 0, 0],
            dtype=torch.int32, device=dev,
        )
        self._drift_stats_wp = from_torch(self._drift_stats)
        # 顶点/面/边各自的 hash 单元与包围盒的复用缓冲（hx 为单值，hyz 为二维）。
        self._vert_hx = torch.empty(len(model.rest), dtype=torch.int32, device=dev)
        self._vert_hyz = torch.empty((len(model.rest), 2), dtype=torch.int32, device=dev)
        self._face_hx = torch.empty(len(model.faces), dtype=torch.int32, device=dev)
        self._face_hyz = torch.empty((len(model.faces), 2), dtype=torch.int32, device=dev)
        self._edge_hx = torch.empty(len(model.edges), dtype=torch.int32, device=dev)
        self._edge_hyz = torch.empty((len(model.edges), 2), dtype=torch.int32, device=dev)
        self._vert_hx_wp = from_torch(self._vert_hx)
        self._vert_hyz_wp = from_torch(self._vert_hyz, dtype=wp.vec2i)
        self._face_hx_wp = from_torch(self._face_hx)
        self._face_hyz_wp = from_torch(self._face_hyz, dtype=wp.vec2i)
        self._edge_hx_wp = from_torch(self._edge_hx)
        self._edge_hyz_wp = from_torch(self._edge_hyz, dtype=wp.vec2i)

        # Keep backing int32 tensors alive for static Warp array views.
        # 保持这些底层 contiguous 张量（其中索引为 int32）的 Python 引用：Warp 数组视图与 KernelLauncher
        # 缓存的 launch 描述符按指针/形状/步长复用；若底层张量被释放，指针可能被复用
        # 而导致缓存误判。.int() 同时把模型的 int64 索引转为 kernel 需要的 int32。
        self._static_tensors = (
            model.vertex_mass,
            model.faces.int().contiguous(),
            model.dm_inverse,
            model.face_area,
            model.bending_indices.int().contiguous(),
            model.bending_weight,
            model.edges.int().contiguous(),
        )
        # static 的顺序与 build_trajectory 中的解包顺序一一对应：
        # mass, faces, dm, area, hinges, bending_weight, edges。
        self.static = [from_torch(tensor) for tensor in self._static_tensors]

    # 返回刚体接触的 (points, displacement, normals) Warp 视图；
    # contact 为 None 时用由 (0,0,3) 张量包装的 (0,0) 空 vec3 数组，使 kernel 中 points.shape[0]==0 直接跳过。
    def _body_arrays(self, contact):
        if contact is None:
            return [self._empty_planes, self._empty_planes, self._empty_planes]
        return [
            from_torch(contact.collision_points, dtype=wp.vec3),
            from_torch(contact.collision_displacement, dtype=wp.vec3),
            from_torch(contact.collision_normals, dtype=wp.vec3),
        ]

    # 返回布料接触对的 (vertex_ids, face_ids, edge_a, edge_b) Warp 视图；
    # pairs 为 None 时返回 4 个空 int32 数组。
    def _pair_arrays(self, pairs):
        if pairs is None:
            return [self._empty_indices] * 4
        return [
            from_torch(pairs.vertex_ids),
            from_torch(pairs.face_ids),
            from_torch(pairs.edge_a),
            from_torch(pairs.edge_b),
        ]

    # 根据当前接触/配对与刚度设置构造一条 EnergyTrajectory。
    # 静态几何来自 self.static；body/cloth 配对按是否传入选择实际或空数组。
    # 标量参数来自 PhysicsConfig 与 Material：
    # - dt、gravity、epsilon=friction_eps*dt；
    # - mu=tri_ke，bulk/slope 由 _stretching_coefficients 得到；
    # - body/cloth 刚度可被调用参数覆盖；布料摩擦缺省回退到 material.friction；
    # - cloth_k==0 时 pair_count 置 0，从而在 kernel 中跳过布料接触。
    # count 取 bins 与配对数（顶点对+边对）的较大值，保证一次启动覆盖所有基元。
    def build_trajectory(self, contact, pairs, body_stiffness, cloth_stiffness) -> EnergyTrajectory:
        config = self.model.config
        material = self.model.material
        traj = EnergyTrajectory()
        traj.mass, traj.faces, traj.dm, traj.area, traj.hinges, traj.bending_weight, traj.edges = self.static
        traj.points, traj.body_displacement, traj.normals = self._body_arrays(contact)
        traj.vertices, traj.face_ids, traj.first_edges, traj.second_edges = self._pair_arrays(pairs)
        traj.summed_gradient = self._empty_grad_1d
        traj.dt = config.dt
        traj.epsilon = config.friction_eps * config.dt
        traj.gravity = config.gravity
        traj.mu = material.tri_ke
        traj.bulk, traj.slope = _stretching_coefficients(material)
        traj.body_radius = config.body_contact_radius
        traj.cloth_radius = config.cloth_contact_radius
        traj.body_k = config.body_contact_stiffness if body_stiffness is None else body_stiffness
        traj.cloth_k = config.cloth_contact_stiffness if cloth_stiffness is None else cloth_stiffness
        traj.body_friction = material.friction
        traj.cloth_friction = material.friction if material.cloth_friction is None else material.cloth_friction
        traj.edge_epsilon = self.solver_config.edge_eps
        pair_count = len(traj.vertices) + len(traj.first_edges) if traj.cloth_k else 0
        traj.count = max(self.bins, pair_count)
        return traj

    # 在 no_grad 下执行一次纯 Warp 求值：分配 values(8,bins) 与可选 gradients(8,N,3)，
    # 绑定到轨迹，然后按 compute_gradients 选择 physical_energy 或 physical_values kernel。
    # 返回 (逐项能量和 shape (8,), 梯度表或空梯度表)。
    # ScopedStream 使用调用方当前 CUDA stream；sync_enter/exit=False 表示不额外同步，
    # 依赖 PyTorch/Warp 同一 stream 的先后顺序。
    @torch.no_grad()
    def _evaluate(self, candidate, inertial, current, body_contact=None,
                  *, cloth_pairs, cloth_stiffness=None, body_stiffness=None,
                  compute_gradients=True):
        traj = self.build_trajectory(body_contact, cloth_pairs, body_stiffness, cloth_stiffness)
        # values: 8 个能量项 x bins 个基元/分桶；梯度表只在需要时分配。
        values = candidate.new_zeros((8, self.bins))
        if compute_gradients:
            gradients = candidate.new_zeros((8, len(candidate), 3))
        else:
            gradients = self._empty_grad_table
        set_trajectory_state(traj, candidate, inertial, current, values, gradients)
        kernel = physical_energy if compute_gradients else physical_values
        with wp.ScopedStream(warp_stream(candidate.device), sync_enter=False, sync_exit=False):
            self.launcher.launch(kernel, traj.count, [traj], device=str(candidate.device))
        # 每项在所有 bins 上求和，得到 shape (8,) 的逐项能量。
        return values.sum(1), gradients

    # 对外求值入口：仅在需要 autograd（梯度开启且 candidate.requires_grad）时启用解析反向，
    # 否则跳过梯度计算以节省开销。
    # 返回 (总能量标量, {项名: 项能量})。
    def evaluate(self, candidate, *args, **kwargs):
        differentiate = torch.is_grad_enabled() and candidate.requires_grad
        values, gradients = self._evaluate(candidate, *args, compute_gradients=differentiate, **kwargs)
        if differentiate:
            values = EnergyTerms.apply(candidate, values, gradients, None)
        return values.sum(), dict(zip(TERM_NAMES, values.unbind()))

    # 对外梯度入口（no_grad）：依次启动顶点（惯性/重力/刚体接触）、
    # 布料弹性（拉伸+弯曲）和布料接触（VT/EE）kernel，综合写入 gradient（顶点项覆写，其余原子累加）。
    # body_stiffness/cloth_stiffness 可覆盖配置中的刚度；pair_counts 为可选的动态有效计数；
    # reference 为可选参考位置，提供时接触对按 bucket 分区加速遍历。
    @torch.no_grad()
    def gradient(self, candidate, inertial, current, body_contact=None,
                 *, cloth_pairs, cloth_stiffness=None, body_stiffness=None,
                 pair_counts=None, reference=None):
        model = self.model
        config = model.config
        material = model.material
        body_k = config.body_contact_stiffness if body_stiffness is None else body_stiffness
        cloth_k = config.cloth_contact_stiffness if cloth_stiffness is None else cloth_stiffness
        if material.cloth_friction is None:
            cloth_friction = material.friction
        else:
            cloth_friction = material.cloth_friction

        # 输出梯度；每个顶点先由 vertex_gradient 覆写，弹性/接触项再用原子加累积。
        gradient = torch.empty_like(candidate)
        mass, faces, dm, area, hinges, bending_weight, edges = self.static
        # 位置/梯度以 (tensor, wp_dtype) 元组传入，KernelLauncher 会缓存转换结果。
        x = (candidate, wp.vec3)
        inertia = (inertial, wp.vec3)
        previous = (current, wp.vec3)
        grad_arg = (gradient, wp.vec3)
        if body_contact is None:
            body = [self._empty_planes, self._empty_planes, self._empty_planes]
        else:
            body = [
                (body_contact.collision_points, wp.vec3),
                (body_contact.collision_displacement, wp.vec3),
                (body_contact.collision_normals, wp.vec3),
            ]
        epsilon = config.friction_eps * config.dt
        bulk, slope = _stretching_coefficients(material)

        with wp.ScopedStream(warp_stream(candidate.device), sync_enter=False, sync_exit=False):
            # 顶点级梯度：惯性 + 重力 + 刚体接触/摩擦；每个顶点写一次，无需清零 gradient。
            self.launcher.launch(
                vertex_gradient,
                len(candidate),
                inputs=[
                    x, inertia, previous, mass, config.dt, config.gravity,
                    *body, config.body_contact_radius, body_k, material.friction, epsilon,
                    grad_arg, self._drift_stats_wp,
                ],
            )
            # 布料弹性梯度：一个 kernel 同时处理面（拉伸）与 hinge（弯曲），
            # 线程数为两者最大长度；四面体模型由 TetEnergy 追加，此处跳过。
            elastic_count = max(len(model.faces), len(model.bending_indices)) if self.has_cloth_elasticity else 0
            if elastic_count:
                self.launcher.launch(
                    elasticity_gradient,
                    elastic_count,
                    inputs=[x, faces, dm, area, hinges, bending_weight, material.tri_ke, bulk, slope, grad_arg],
                )
            # 布料自接触梯度：先构建顶点/面/边包围盒，再用“线程数=min(配对容量, contact_launch_size)”的手动 stride 循环处理 VT 与 EE 对。
            if cloth_pairs is not None and cloth_k != 0.0:
                # pair_counts 是可选动态计数缓冲（按调用方式推断来自 graph 路径）：
                # [0] 为有效 VT 对数，[1] 为有效 EE 对数；为空时使用缓冲区全长。
                counts = self._empty_counts if pair_counts is None else pair_counts
                vt_cap = len(cloth_pairs.vertex_ids)
                ee_cap = len(cloth_pairs.edge_a)
                # 若接触对带有 bucket 元数据且 reference 长度匹配，则启用按 bucket 分区的加速路径。
                use_buckets = (
                    cloth_pairs.bucket_ends is not None
                    and cloth_pairs.bucket_radius > 0.0
                    and reference is not None
                    and len(reference) == len(candidate)
                )
                ref_arg = (reference, wp.vec3) if use_buckets else self._empty_grad_1d
                b_ends = cloth_pairs.bucket_ends if use_buckets else self._empty_counts
                b_rad = float(cloth_pairs.bucket_radius) if use_buckets else 0.0
                if vt_cap or ee_cap:
                    # 只为实际存在的配对数选择对应缓冲；不需要的一侧传空数组。
                    vhx_wp = self._vert_hx_wp if vt_cap else self._empty_hx
                    vhyz_wp = self._vert_hyz_wp if vt_cap else self._empty_hyz
                    fhx_wp = self._face_hx_wp if vt_cap else self._empty_hx
                    fhyz_wp = self._face_hyz_wp if vt_cap else self._empty_hyz
                    ehx_wp = self._edge_hx_wp if ee_cap else self._empty_hx
                    ehyz_wp = self._edge_hyz_wp if ee_cap else self._empty_hyz
                    # prim_dim 向上取整到 256 的倍数，覆盖顶点、面、边三类基元的构建。
                    prim_raw = max(
                        len(candidate) if (use_buckets or vt_cap) else 0,
                        len(model.faces) if vt_cap else 0,
                        len(model.edges) if ee_cap else 0,
                    )
                    prim_dim = ((prim_raw + 255) // 256) * 256
                    # 构建局部包围盒与 hash 单元（先于接触梯度 kernel）。
                    self.launcher.launch(
                        build_primitive_boxes,
                        prim_dim,
                        inputs=[
                            x, ref_arg, faces, edges,
                            vhx_wp, vhyz_wp, fhx_wp, fhyz_wp, ehx_wp, ehyz_wp,
                            config.cloth_contact_radius, self._drift_stats_wp,
                        ],
                    )
                if vt_cap:
                    # stride 限制单个线程处理的对数跨度，从而限制网格规模。
                    stride = min(vt_cap, self.contact_launch_size)
                    self.launcher.launch(
                        cloth_vt_gradient,
                        stride,
                        inputs=[
                            x, previous, faces, vhx_wp, vhyz_wp, fhx_wp, fhyz_wp,
                            cloth_pairs.vertex_ids, cloth_pairs.face_ids,
                            config.cloth_contact_radius, cloth_k, cloth_friction, epsilon,
                            counts, self._drift_stats_wp, b_ends, b_rad, stride, grad_arg,
                        ],
                    )
                if ee_cap:
                    # 边-边对同样用上述手动 stride 循环，stride 按 EE 对数单独计算。
                    stride = min(ee_cap, self.contact_launch_size)
                    self.launcher.launch(
                        cloth_ee_gradient,
                        stride,
                        inputs=[
                            x, previous, edges, ehx_wp, ehyz_wp,
                            cloth_pairs.edge_a, cloth_pairs.edge_b,
                            config.cloth_contact_radius, cloth_k, cloth_friction, epsilon,
                            self.solver_config.edge_eps, counts, self._drift_stats_wp, b_ends, b_rad,
                            stride, grad_arg,
                        ],
                    )
        return gradient
