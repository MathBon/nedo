# 布料与刚体之间的交叉接触（cross contact）能量与解析梯度。
# 与 kernels.py 中的“布料自接触”不同，这里的接触对来自 joint body 的跨集合接触检测（BodyDAT.detect）：
# 包含刚体顶点-布料三角形、布料边-刚体边两类配对面。
# contact_potential/friction_work 是共用的接触/摩擦本构；
# _cross_contact_pair 计算单个配对面的能量与广义力；
# cross_contact 是 Python 入口，按 gradient 标志选择梯度或标量能量 kernel。
import torch
import warp as wp

from ..collision.body import triangle_closest_point
from ..warp_utils import warp_stream

# Warp 自动微分关闭：梯度由下面的解析公式给出。
wp.set_module_options({"enable_backward": False})


# 法向接触势能与载荷。penetration = max(radius - distance, 0)；
# load = stiffness * (penetration/radius) * penetration（关于 penetration 的二次形式）；
# 能量 = load*penetration/3 = stiffness*penetration^3/(3*radius)，是立方屏障。
# 返回 (能量, 载荷)；distance >= radius 时 penetration 为 0，二者均为 0。
@wp.func
def contact_potential(distance: float, radius: float, stiffness: float):
    penetration = wp.max(radius - distance, 0.0)
    load = stiffness * (penetration / radius) * penetration
    return load * penetration / 3.0, load


# 正则化库仑摩擦功与对相对滑移的梯度。
# tangent = relative 去掉法向分量后的切向滑移；distance = |tangent|。
# ratio = min(distance/epsilon, 1)：distance >= epsilon 时为线性区，
#   value = load*(distance - epsilon/3)，导数 derivative = load；
# distance < epsilon 时为二次平滑区，
#   value = load*distance*ratio*(1 - ratio/3)，导数 load*ratio*(2-ratio)，
#   两段在 distance = epsilon 处的值和一阶导数连续。
# 返回 (value, 梯度)；梯度为 derivative * tangent/distance，并再次投影到切平面。
@wp.func
def friction_work(relative: wp.vec3, normal: wp.vec3, load: float, epsilon: float):
    tangent = relative - wp.dot(relative, normal) * normal
    distance = wp.length(tangent)
    ratio = wp.min(distance / epsilon, 1.0)
    value = load * (distance - epsilon / 3.0)
    derivative = load
    if distance < epsilon:
        value = load * distance * ratio * (1.0 - ratio / 3.0)
        derivative = load * ratio * (2.0 - ratio)
    gradient = wp.vec3(0.0)
    if distance > 0.0:
        gradient = derivative * (tangent / distance)
        gradient -= wp.dot(gradient, normal) * normal
    return value, gradient


# 计算第 pair 个交叉接触对。
# pair < len(vertices) 时是刚体顶点-布料三角形：
#   ids = (顶点, 三角形三个顶点)，先用 AABB 间隙平方与 radius^2 比较做宽相剔除，
#   再取最近点和重心坐标，separation = p - closest，权重 (1, -b0, -b1, -b2)。
# 否则是边-边对：row = pair - len(vertices)，ids 为两条边端点；
#   同样先做 AABB 剔除，再用 closest_point_edge_edge 得参数 (s,t)，
#   权重 (1-s, s, t-1, -t)，separation 为两最近点之差。
# 距离 <= 1e-9（退化/重合）或 >= radius 时视为未接触。
# 返回 (active, ids, weights, 总能量=接触+摩擦, 广义力=slip_gradient - load*normal)。
@wp.func
def _cross_contact_pair(
    pair: int,
    current: wp.array[wp.vec3],
    previous: wp.array[wp.vec3],
    faces: wp.array2d[wp.int32],
    edges: wp.array2d[wp.int32],
    vertices: wp.array[wp.int32],
    face_ids: wp.array[wp.int32],
    first_edges: wp.array[wp.int32],
    second_edges: wp.array[wp.int32],
    radius: float,
    stiffness: float,
    friction: float,
    smoothing: float,
    edge_epsilon: float,
):
    zero3 = wp.vec3(0.0)
    ids = wp.vec4i(0)
    weights = wp.vec4(0.0)
    separation = zero3
    if pair < vertices.shape[0]:
        face = int(face_ids[pair])
        ids = wp.vec4i(int(vertices[pair]), faces[face, 0], faces[face, 1], faces[face, 2])
        p = current[ids[0]]
        a = current[ids[1]]
        b = current[ids[2]]
        c = current[ids[3]]
        lo = wp.min(a, wp.min(b, c))
        hi = wp.max(a, wp.max(b, c))
        gap_v = wp.max(wp.max(lo - p, p - hi), zero3)
        if wp.dot(gap_v, gap_v) >= radius * radius:
            return False, ids, weights, float(0.0), zero3
        closest, bary = triangle_closest_point(a, b, c, p)
        separation = p - closest
        weights = wp.vec4(1.0, -bary[0], -bary[1], -bary[2])
    else:
        row = pair - vertices.shape[0]
        first = int(first_edges[row])
        second = int(second_edges[row])
        ids = wp.vec4i(edges[first, 0], edges[first, 1], edges[second, 0], edges[second, 1])
        a = current[ids[0]]
        b = current[ids[1]]
        c = current[ids[2]]
        d = current[ids[3]]
        lo0 = wp.min(a, b)
        hi0 = wp.max(a, b)
        lo1 = wp.min(c, d)
        hi1 = wp.max(c, d)
        gap_v = wp.max(wp.max(lo0 - hi1, lo1 - hi0), zero3)
        if wp.dot(gap_v, gap_v) >= radius * radius:
            return False, ids, weights, float(0.0), zero3
        parameters = wp.closest_point_edge_edge(a, b, c, d, edge_epsilon)
        s = parameters[0]
        t = parameters[1]
        weights = wp.vec4(1.0 - s, s, t - 1.0, -t)
        separation = (a + s * (b - a)) - (c + t * (d - c))

    distance = wp.length(separation)
    if distance <= 1.0e-9 or distance >= radius:
        return False, ids, weights, float(0.0), zero3
    normal = separation / distance
    value, load = contact_potential(distance, radius, stiffness)
    slip = zero3
    for corner in range(4):
        slip += weights[corner] * (current[ids[corner]] - previous[ids[corner]])
    work, slip_gradient = friction_work(slip, normal, friction * load, smoothing)
    return True, ids, weights, value + work, slip_gradient - load * normal


# 每个线程处理一个接触对，把广义力按权重散射到梯度；
# 仅对 ids < cloth_vertices 的布料顶点累加，刚体顶点被跳过
# （按调用方式推断：刚体位置由 joint body 单独维护，不在这里求梯度）。
@wp.kernel(module="unique", module_options={"enable_backward": False})
def _cross_contact_gradient(
    current: wp.array[wp.vec3],
    previous: wp.array[wp.vec3],
    faces: wp.array2d[wp.int32],
    edges: wp.array2d[wp.int32],
    vertices: wp.array[wp.int32],
    face_ids: wp.array[wp.int32],
    first_edges: wp.array[wp.int32],
    second_edges: wp.array[wp.int32],
    cloth_vertices: int,
    radius: float,
    stiffness: float,
    friction: float,
    smoothing: float,
    edge_epsilon: float,
    output: wp.array[wp.vec3],
):
    active, ids, weights, _, force = _cross_contact_pair(
        wp.tid(), current, previous, faces, edges, vertices, face_ids,
        first_edges, second_edges, radius, stiffness, friction, smoothing, edge_epsilon)
    if active:
        for corner in range(4):
            if ids[corner] < cloth_vertices:
                wp.atomic_add(output, ids[corner], weights[corner] * force)


# 每个线程处理一个接触对；若该对激活，则把“接触能量+摩擦功”写入 output[pair]。
# 未激活的对保持 output 初始值 0（由 Python 侧分配为零）。
@wp.kernel(module="unique", module_options={"enable_backward": False})
def _cross_contact_value(
    current: wp.array[wp.vec3],
    previous: wp.array[wp.vec3],
    faces: wp.array2d[wp.int32],
    edges: wp.array2d[wp.int32],
    vertices: wp.array[wp.int32],
    face_ids: wp.array[wp.int32],
    first_edges: wp.array[wp.int32],
    second_edges: wp.array[wp.int32],
    cloth_vertices: int,
    radius: float,
    stiffness: float,
    friction: float,
    smoothing: float,
    edge_epsilon: float,
    output: wp.array[wp.float32],
):
    pair = wp.tid()
    active, _ids, _weights, total, _force = _cross_contact_pair(
        pair, current, previous, faces, edges, vertices, face_ids,
        first_edges, second_edges, radius, stiffness, friction, smoothing, edge_epsilon)
    if active:
        output[pair] = total


# Python 入口：joint 为 BodyDAT（提供 model/faces_wp/edges_wp/cross_pairs/pressure_launcher/solver_config），
# cloth、body 为布料与刚体位置；current 缺省时拼接为 [cloth; body]。
# previous 缺省等于 current（即视为无滑移）。
# radius 缺省为 model.config.body_contact_radius。
# gradient=True 时返回形状同 cloth 的梯度张量（可直接累加进候选梯度）；
# gradient=False 时返回所有接触对能量之和的标量。
# smoothing 取 friction_eps*dt，edge_epsilon 取 solver_config.edge_eps。
# out 可传入以复用梯度缓冲；调用方需保证其中已有值符合累加语义（例如预置物理梯度，或自行清零）。
# 无接触对时不写入贡献：gradient=True 时 out 为 None 返回零张量、否则原样返回 out；gradient=False 返回零标量。
@torch.no_grad()
def cross_contact(joint, cloth, body, stiffness, *, gradient: bool,
                  previous=None, radius=None, friction=0.0, current=None, out=None):
    model = joint.model
    pairs = joint.cross_pairs
    count = len(pairs.vertex_ids) + len(pairs.edge_a)
    if not count:
        if gradient:
            return torch.zeros_like(cloth) if out is None else out
        return cloth.new_zeros(())
    if current is None:
        current = torch.cat((cloth, body))
    if previous is None:
        previous = current
    if radius is None:
        radius = model.config.body_contact_radius
    if gradient:
        # 梯度输出与布料顶点同形状；每对贡献按权重原子累加。
        output = torch.zeros_like(cloth) if out is None else out
        kernel = _cross_contact_gradient
        output_arg = (output, wp.vec3)
    else:
        # 每个接触对一个能量值，最终在 torch/Python 侧求和（后续 scalar_terms 再同步到主机）。
        output = cloth.new_zeros(count)
        kernel = _cross_contact_value
        output_arg = (output, wp.float32)

    # Warp 参数：当前位置、上一步位置、联合网格拓扑、接触对索引、标量参数与输出。
    # 位置张量以 (tensor, wp_dtype) 形式交给 KernelLauncher，避免每次重复转换。
    inputs = [
        (current, wp.vec3),
        (previous, wp.vec3),
        joint.faces_wp,
        joint.edges_wp,
        pairs.vertex_ids,
        pairs.face_ids,
        pairs.edge_a,
        pairs.edge_b,
        len(cloth),
        radius,
        stiffness,
        friction,
        model.config.friction_eps * model.config.dt,
        joint.solver_config.edge_eps,
        output_arg,
    ]
    # 在调用方当前 CUDA stream 上启动；sync_enter/exit=False 表示不额外同步，
    # 依赖 PyTorch/Warp 同一 stream 的先后顺序。
    with wp.ScopedStream(warp_stream(cloth.device), sync_enter=False, sync_exit=False):
        joint.pressure_launcher.launch(kernel, count, inputs)
    return output if gradient else output.sum()
