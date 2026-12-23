# 本模块实现 NeDO 增量势能的 Warp 设备端计算：
# - 布料膜拉伸（基于 2x2 逆静止形状矩阵的 Stable Neo-Hookean 形式）与弯曲；
# - 顶点惯性、重力，以及顶点与刚体表面（接触点/法线）的接触和摩擦；
# - 布料自接触（顶点-三角形、边-边）的接触和摩擦；
# - 单条轨迹（EnergyTrajectory）与批量轨迹的逐索引能量/梯度调度。
# Python 侧由 physical.py 负责单轨迹张量分配、kernel launch 与 torch 自动微分桥接；批量 launch 在 train/batch.py。
import warp as wp

from ..collision.body import triangle_closest_point
from ..collision.separators import separation_eps
from .contact import contact_potential, friction_work

# Warp 自动微分关闭：这里的梯度全部由解析公式直接给出。
wp.set_module_options({"enable_backward": False})

# Term indices matching physical.TERM_NAMES.
# 能量项在 values/gradients 表中的行索引；必须与 physical.TERM_NAMES 的顺序一致，
# 否则 evaluate 返回的字典名称会与数值错位。
_INERTIA = wp.constant(0)
_STRETCHING = wp.constant(1)
_BENDING = wp.constant(2)
_GRAVITY = wp.constant(3)
_BODY_CONTACT = wp.constant(4)
_BODY_FRICTION = wp.constant(5)
_CLOTH_CONTACT = wp.constant(6)
_CLOTH_FRICTION = wp.constant(7)


# 计算单个三角形（顶点 i、j、k）的膜能量及其对三个顶点的梯度。
# a、b 为当前边向量 x_j-x_i、x_k-x_i；dm00..dm11 为 2x2 逆静止形状矩阵 D^{-1} 的元素，
# 因此 [f0 f1] = [a b] D^{-1} 是三角形的 3x2 形变梯度 F。
# determinant = |f0 x f1|^2 = J^2，ratio = sqrt(max(determinant, 1e-20)) ≈ J。
# area 为静止面积；mu、bulk 为剪切/体积刚度；slope 是 det < 1e-20 时的线性延拓斜率。
# 返回 (能量, 对 x_j 的梯度 g1, 对 x_k 的梯度 g2)；对 x_i 的梯度为 -(g1+g2)。
@wp.func
def stretching(a: wp.vec3, b: wp.vec3, dm00: float, dm10: float, dm01: float, dm11: float,
               area: float, mu: float, bulk: float, slope: float,
               compute_values: bool, compute_gradients: bool):
    f0, f1 = a * dm00 + b * dm10, a * dm01 + b * dm11
    cross = wp.cross(f0, f1)
    determinant = wp.dot(cross, cross)
    # Clamp J = sqrt(det) at 1e-10 and extend linearly in det below 1e-20 for C^1 continuity.
    ratio = wp.sqrt(wp.max(determinant, 1e-20))
    value = 0.0
    g1, g2 = wp.vec3(0.0), wp.vec3(0.0)
    if compute_values:
        # 能量密度：0.5*mu*(|F|^2 - 2J) + 0.5*bulk*(J-1)^2；
        # 在 det < 1e-20 处附加 slope*(det-1e-20)，保证退化三角形附近 C^1 连续。
        invariant = wp.dot(f0, f0) + wp.dot(f1, f1)
        density = 0.5 * mu * (invariant - 2.0 * ratio) + 0.5 * bulk * (ratio - 1.0) * (ratio - 1.0)
        if determinant < 1e-20:
            density += slope * (determinant - 1e-20)
        value = area * density
    if compute_gradients:
        # 对 det 的导数 d(density)/d(det) = (bulk*(J-1) - mu) / (2J)；
        # 退化区间改用 slope，与上面的线性延拓一致。
        derivative = (bulk * (ratio - 1.0) - mu) / (2.0 * ratio)
        if determinant < 1e-20:
            derivative = slope
        # p0、p1 是面积加权后能量对 f0、f1 的导数；
        # 再经链式法则乘以 D^{-1} 得到对边向量 a、b（即 x_j-x_i、x_k-x_i）的梯度 g1、g2。
        p0 = area * (mu * f0 + 2.0 * derivative * wp.cross(f1, cross))
        p1 = area * (mu * f1 + 2.0 * derivative * wp.cross(cross, f0))
        g1, g2 = p0 * dm00 + p1 * dm01, p0 * dm10 + p1 * dm11
    return value, g1, g2


# 用于弯曲能量链式法则：已知 g = dE/dv，返回对单位化向量 v/|v| 的梯度，
# 即把 g 投影到与 normal 垂直的切平面并除以模长 length。
@wp.func
def normal_derivative(normal: wp.vec3, length: float, gradient: wp.vec3):
    return (gradient - normal * wp.dot(normal, gradient)) / length


# 计算由两个共享边 (x2,x3) 的三角形组成的 hinge 的弯曲能量与四个顶点梯度。
# a=x2-x0、b=x3-x0 张成第一片三角形；c=x3-x1、d=x2-x1 张成第二片。
# first=a x b、second=c x d 为两片法向；tangent 为共享边方向；angle 为带符号二面角。
# 能量 = 0.5 * weight * angle^2，weight 通常为 edge_ke * 静止边长。
# 两个法向叉积长度或共享边长度小于 1e-6 时跳过计算，返回零能量和零梯度。
@wp.func
def bending(x0: wp.vec3, x1: wp.vec3, x2: wp.vec3, x3: wp.vec3, weight: float,
            compute_values: bool, compute_gradients: bool):
    a, b, c, d = x2 - x0, x3 - x0, x3 - x1, x2 - x1
    first, second, edge = wp.cross(a, b), wp.cross(c, d), x3 - x2
    # al, bl命名不好，易和a，b 含义混淆
    al, bl, el = wp.length(first), wp.length(second), wp.length(edge)
    value = 0.0
    zero = wp.vec3(0.0)
    gi, gj, gk, gl = zero, zero, zero, zero
    if al >= 1e-6 and bl >= 1e-6 and el >= 1e-6:
        n1, n2, tangent = first / al, second / bl, edge / el
        cross = wp.cross(n1, n2)
        cosine, sine = wp.dot(n1, n2), wp.dot(tangent, cross)
        angle = wp.atan2(sine, cosine)
        if compute_values:
            value = 0.5 * weight * angle * angle
        if compute_gradients:
            # scale = weight*angle/(cos^2+sin^2) 是 d(0.5*w*angle^2)/d(cos)、d/d(sin) 的公共系数；
            # dc、ds 分别是对 cosine、sine 的偏导，再经法向/切向的链式法则得到 g1、g2、ge。
            scale = weight * angle / (cosine * cosine + sine * sine)
            dc, ds = -sine * scale, cosine * scale
            g1 = normal_derivative(n1, al, dc * n2 + ds * wp.cross(n2, tangent))
            g2 = normal_derivative(n2, bl, dc * n1 + ds * wp.cross(tangent, n1))
            ge = normal_derivative(tangent, el, ds * cross)
            # first、second、edge 由 a、b、c、d 叉乘/相减得到，按 a,b,c,d 的依赖关系回代，
            # 最终分配到 x0、x1、x2、x3 四个顶点（x2、x3 为共享边端点）。
            ga, gb, gc, gd = wp.cross(b, g1), wp.cross(g1, a), wp.cross(d, g2), wp.cross(g2, c)
            gi, gj, gk, gl = -ga - gb, -gc - gd, ga + gd - ge, gb + gc + ge
    return value, gi, gj, gk, gl


# 自动微分桥接 kernel：EnergyTerms.backward 中按上游传入的权重，
# 把 8 个能量项各自的解析梯度线性组合成对候选顶点的总梯度。
# gradients: (8, N, 3)，weights: (行数, 8)，node_ids 为每个输出顶点对应的权重行。
# node_ids 为空时所有顶点共用第 0 行；批量训练用它区分不同 episode/样本。
@wp.kernel
def weighted_gradients(gradients: wp.array2d[wp.vec3], weights: wp.array2d[float],
                       node_ids: wp.array[wp.int64], out: wp.array[wp.vec3]):
    i = wp.tid()
    row = int(0)
    if node_ids.shape[0] > 0:
        row = int(node_ids[i])
    value = wp.vec3(0.0)
    for term in range(gradients.shape[0]):
        value += weights[row, term] * gradients[term, i]
    out[i] = value


# 累计顶点 i 与刚体表面的接触/摩擦能量及梯度。
# points、body_displacement、normals 的第 0 维是布料顶点，第 1 维是刚体形状（接触点/平面）。
# gap = (x_i - point) . normal；只有产生 penetration（load > 0）时才计能量。
# contact_potential 返回能量 value 和法向载荷 load；gap 对 x_i 的导数是 normal，
# 因此能量对 x_i 的梯度为 -load*normal。
# relative 是顶点相对刚体表面的滑移（布料位移减去刚体位移），用于摩擦功；
# friction 为摩擦系数，实际传入的摩擦负载为 friction*load。
@wp.func
def _body_contact_terms(
    i: int, x_i: wp.vec3, current_i: wp.vec3,
    points: wp.array2d[wp.vec3], body_displacement: wp.array2d[wp.vec3], normals: wp.array2d[wp.vec3],
    body_radius: float, body_stiffness: float, friction: float, epsilon: float,
):
    energy = float(0.0)
    work = float(0.0)
    contact_gradient = wp.vec3(0.0)
    slip_gradient = wp.vec3(0.0)
    for shape in range(points.shape[1]):
        normal = normals[i, shape]
        gap = wp.dot(x_i - points[i, shape], normal)
        value, load = contact_potential(gap, body_radius, body_stiffness)
        if load > 0.0:
            energy += value
            contact_gradient -= load * normal
            relative = x_i - current_i - body_displacement[i, shape]
            f_val, f_grad = friction_work(relative, normal, friction * load, epsilon)
            work += f_val
            slip_gradient += f_grad
    return energy, work, contact_gradient, slip_gradient


# 计算单个布料顶点的惯性、重力、刚体接触与摩擦能量，写入 values 的对应行；
# 若 compute_gradients 为真，同时写入 gradients。
# displacement = x - inertial 是相对惯性预测的位移；
# 惯性势能 = m*|displacement|^2/(2*dt^2)，重力势能 = m*gravity*y（y 为竖直分量）。
# points.shape[0] 为刚体接触查询覆盖的顶点数，为 0 时表示没有刚体接触。
@wp.func
def vertex_energy(
    i: int,
    x: wp.array[wp.vec3], inertial: wp.array[wp.vec3], current: wp.array[wp.vec3],
    mass: wp.array[float], dt: float, gravity: float,
    points: wp.array2d[wp.vec3], body_displacement: wp.array2d[wp.vec3], normals: wp.array2d[wp.vec3],
    body_radius: float, body_stiffness: float, friction: float, epsilon: float,
    values: wp.array2d[float], gradients: wp.array2d[wp.vec3],
    compute_gradients: bool,
):
    displacement = x[i] - inertial[i]
    values[_INERTIA, i] = mass[i] * wp.dot(displacement, displacement) / (2.0 * dt * dt)
    values[_GRAVITY, i] = gravity * mass[i] * x[i][1]
    if compute_gradients:
        # 惯性梯度 m*(x-inertial)/dt^2；重力梯度 (0, m*gravity, 0)。
        gradients[_INERTIA, i] = mass[i] * displacement / (dt * dt)
        gradients[_GRAVITY, i] = wp.vec3(0.0, gravity * mass[i], 0.0)
    if points.shape[0] > 0:
        energy, work, contact_grad, slip_grad = _body_contact_terms(
            i, x[i], current[i], points, body_displacement, normals,
            body_radius, body_stiffness, friction, epsilon)
        values[_BODY_CONTACT, i] = energy
        values[_BODY_FRICTION, i] = work
        if compute_gradients:
            gradients[_BODY_CONTACT, i] = contact_grad
            gradients[_BODY_FRICTION, i] = slip_grad


# 按面索引 f 取出三角形顶点与静止量，调用 stretching 计算膜能量；
# 能量写入拉伸项第 f 列，梯度用原子加散射到共享顶点（一个顶点会被多个面累加）。
@wp.func
def stretching_energy(
    f: int,
    x: wp.array[wp.vec3], faces: wp.array2d[wp.int32], dm: wp.array3d[float], area: wp.array[float],
    mu: float, bulk: float, slope: float,
    values: wp.array2d[float], gradients: wp.array2d[wp.vec3],
    compute_gradients: bool,
):
    i, j, k = faces[f, 0], faces[f, 1], faces[f, 2]
    value, g1, g2 = stretching(x[j] - x[i], x[k] - x[i],
        dm[f, 0, 0], dm[f, 1, 0], dm[f, 0, 1], dm[f, 1, 1], area[f], mu, bulk, slope,
        True, compute_gradients)
    values[_STRETCHING, f] = value
    if compute_gradients:
        wp.atomic_add(gradients, _STRETCHING, i, -g1 - g2)
        wp.atomic_add(gradients, _STRETCHING, j, g1)
        wp.atomic_add(gradients, _STRETCHING, k, g2)


# 按 hinge 索引 h 取出四个顶点与权重，调用 bending 计算弯曲能量；
# 能量写入弯曲项第 h 列，四个顶点梯度用原子加累加。
@wp.func
def bending_energy(
    h: int,
    x: wp.array[wp.vec3], hinges: wp.array2d[wp.int32], weight: wp.array[float],
    values: wp.array2d[float], gradients: wp.array2d[wp.vec3],
    compute_gradients: bool,
):
    i, j, k, l = hinges[h, 0], hinges[h, 1], hinges[h, 2], hinges[h, 3]
    value, gi, gj, gk, gl = bending(x[i], x[j], x[k], x[l], weight[h], True, compute_gradients)
    values[_BENDING, h] = value
    if compute_gradients:
        wp.atomic_add(gradients, _BENDING, i, gi)
        wp.atomic_add(gradients, _BENDING, j, gj)
        wp.atomic_add(gradients, _BENDING, k, gk)
        wp.atomic_add(gradients, _BENDING, l, gl)


# 顶点-三角形对的保守剔除与最近点计算：
# 1) 轴对齐包围盒（AABB）距离超过 cutoff 时直接剔除；
# 2) 再用三角形法向方向上的投影区间做一次剔除（退化三角形跳过该测试）；
# 3) 通过后调用 triangle_closest_point 返回 (分离向量, 重心坐标)。
# cutoff = radius + 40*separation_eps(magnitude)，magnitude 随坐标量级放大浮点容差。
# 返回 (是否命中, point-closest, barycentric)。
@wp.func
def _vt_cull_and_closest(point: wp.vec3, a: wp.vec3, b: wp.vec3, c: wp.vec3, radius: float):
    lower, upper = wp.min(a, wp.min(b, c)), wp.max(a, wp.max(b, c))
    magnitude = wp.max(1.0, wp.max(wp.max(wp.abs(point)), wp.max(wp.max(wp.abs(lower)), wp.max(wp.abs(upper)))))
    cutoff = radius + 40.0 * separation_eps(magnitude)
    gap = wp.max(wp.max(lower - point, point - upper), wp.vec3(0.0))
    if wp.dot(gap, gap) > cutoff * cutoff:
        return False, wp.vec3(0.0), wp.vec3(0.0)
    ab, ac = b - a, c - a
    axis = wp.cross(ab, ac)
    axis_squared = wp.length_sq(axis)
    edge_squared = wp.max(wp.length_sq(ab), wp.max(wp.length_sq(ac), wp.length_sq(c - b)))
    point_axis = wp.dot(point - a, axis)
    b_axis, c_axis = wp.dot(ab, axis), wp.dot(ac, axis)
    lower_axis = wp.min(0.0, wp.min(b_axis, c_axis))
    upper_axis = wp.max(0.0, wp.max(b_axis, c_axis))
    separation_axis = wp.max(0.0, wp.max(lower_axis - point_axis, point_axis - upper_axis))
    if axis_squared > 1.e-6 * edge_squared * edge_squared and separation_axis * separation_axis > cutoff * cutoff * axis_squared:
        return False, wp.vec3(0.0), wp.vec3(0.0)
    closest, bary = triangle_closest_point(a, b, c, point)
    return True, point - closest, bary


# 边-边对的保守剔除与最近点计算：
# 1) 两条边的 AABB 距离超过 cutoff 时剔除；
# 2) 用 (b-a) x (d-c) 轴向的投影区间间隔做第二次剔除（近平行时跳过该测试）；
# 3) 通过后调用 closest_point_edge_edge 得到参数 (s,t)，分离向量为两最近点之差。
# 返回 (是否命中, separation, vec2(s,t))；edge_epsilon 用于 closest_point_edge_edge 的数值保护。
@wp.func
def _ee_cull_and_closest(a: wp.vec3, b: wp.vec3, c: wp.vec3, d: wp.vec3, radius: float, edge_epsilon: float):
    lower1, upper1 = wp.min(a, b), wp.max(a, b)
    lower2, upper2 = wp.min(c, d), wp.max(c, d)
    magnitude = wp.max(1.0, wp.max(wp.max(wp.abs(lower1)), wp.max(wp.abs(upper1))))
    magnitude = wp.max(magnitude, wp.max(wp.max(wp.abs(lower2)), wp.max(wp.abs(upper2))))
    cutoff = radius + 40.0 * separation_eps(magnitude)
    gap = wp.max(wp.max(lower1 - upper2, lower2 - upper1), wp.vec3(0.0))
    if wp.dot(gap, gap) > cutoff * cutoff:
        return False, wp.vec3(0.0), wp.vec2(0.0)
    ab, cd = b - a, d - c
    axis = wp.cross(ab, cd)
    axis_squared = wp.length_sq(axis)
    b_axis = wp.dot(ab, axis)
    c_axis, d_axis = wp.dot(c - a, axis), wp.dot(d - a, axis)
    separation_axis = wp.max(0.0, wp.max(wp.min(0.0, b_axis) - wp.max(c_axis, d_axis),
                                        wp.min(c_axis, d_axis) - wp.max(0.0, b_axis)))
    if axis_squared > 1.e-8 * wp.length_sq(ab) * wp.length_sq(cd) and separation_axis * separation_axis > cutoff * cutoff * axis_squared:
        return False, wp.vec3(0.0), wp.vec2(0.0)
    parameters = wp.closest_point_edge_edge(a, b, c, d, edge_epsilon)
    s, t = parameters[0], parameters[1]
    separation = (a + s * ab) - (c + t * cd)
    return True, separation, wp.vec2(s, t)


# 给定一对布料基元（顶点-三角形或边-边）的分离向量、4 个受影响顶点及插值权重，
# 计算接触势能、摩擦功和对应的广义力。
# distance = |separation|；非有限值原样返回，以便上层传播 NaN/Inf；
# distance >= radius 时未接触，返回 inactive 与零值。
# normal 由 separation 归一化；distance 为 0 时置 load=0 以避免除零。
# relative 是 4 个顶点相对上一步位移的加权滑移；摩擦负载为 friction*load。
# 返回 (是否激活, 接触能量, 摩擦功, 接触力 -load*normal, 滑移梯度)。
@wp.func
def _cloth_contact_terms(
    separation: wp.vec3, ids: wp.vec4i, weights: wp.vec4,
    x: wp.array[wp.vec3], current: wp.array[wp.vec3],
    radius: float, stiffness: float, friction: float, epsilon: float,
):
    distance = wp.length(separation)
    if not wp.isfinite(distance):
        return False, distance, float(0.0), wp.vec3(0.0), wp.vec3(0.0)
    if distance >= radius:
        return False, float(0.0), float(0.0), wp.vec3(0.0), wp.vec3(0.0)
    value, load = contact_potential(distance, radius, stiffness)
    normal = wp.vec3(0.0)
    if distance > 0.0:
        normal = separation / distance
    else:
        load = 0.0
    relative = wp.vec3(0.0)
    for corner in range(4):
        relative += weights[corner] * (x[ids[corner]] - current[ids[corner]])
    work, slip_gradient = friction_work(relative, normal, friction * load, epsilon)
    return True, value, work, -load * normal, slip_gradient


# 解析第 pair 个布料接触对。前 vertex_count 个是顶点-三角形对，
# 之后是边-边对（行号 pair - vertex_count）。
# 顶点-三角形：ids=(顶点, 三角形三个顶点)，权重 (1, -b0, -b1, -b2)；
# 边-边：ids=(边1起点, 边1终点, 边2起点, 边2终点)，权重 (1-s, s, t-1, -t)。
# 权重满足“按权重加权后的顶点位置之和 = 两基元之间的分离向量”。
# 返回 (是否命中, separation, ids, weights)。
@wp.func
def _resolve_cloth_pair(
    pair: int, vertex_count: int,
    x: wp.array[wp.vec3], faces: wp.array2d[wp.int32], edges: wp.array2d[wp.int32],
    vertices: wp.array[wp.int32], face_ids: wp.array[wp.int32],
    first_edges: wp.array[wp.int32], second_edges: wp.array[wp.int32],
    radius: float, edge_epsilon: float,
):
    if pair < vertex_count:
        face = face_ids[pair]
        ids = wp.vec4i(int(vertices[pair]), int(faces[face, 0]), int(faces[face, 1]), int(faces[face, 2]))
        hit, separation, bary = _vt_cull_and_closest(x[ids[0]], x[ids[1]], x[ids[2]], x[ids[3]], radius)
        return hit, separation, ids, wp.vec4(1.0, -bary[0], -bary[1], -bary[2])
    row = pair - vertex_count
    first, second = first_edges[row], second_edges[row]
    ids = wp.vec4i(int(edges[first, 0]), int(edges[first, 1]), int(edges[second, 0]), int(edges[second, 1]))
    hit, separation, st = _ee_cull_and_closest(x[ids[0]], x[ids[1]], x[ids[2]], x[ids[3]], radius, edge_epsilon)
    return hit, separation, ids, wp.vec4(1.0 - st[0], st[0], st[1] - 1.0, -st[1])


# 处理第 pair 个布料自接触对：先做宽相剔除/最近点，再计算接触与摩擦，
# 并把能量/梯度累加到 values/gradients 的布料接触行。
# values 的列宽 bins 可能小于 pair 数，故用 pair % values.shape[1] 将多对映射到同一列；
# 非有限的接触能量即使在 not active 分支也写入，用于让上层检测数值爆炸。
# 梯度按 4 个角点的插值权重散射；多个对可能共享顶点，因此使用原子加。
@wp.func
def cloth_energy(
    pair: int, vertex_count: int,
    x: wp.array[wp.vec3], current: wp.array[wp.vec3], faces: wp.array2d[wp.int32], edges: wp.array2d[wp.int32],
    vertices: wp.array[wp.int32], face_ids: wp.array[wp.int32],
    first_edges: wp.array[wp.int32], second_edges: wp.array[wp.int32],
    radius: float, stiffness: float, friction: float, epsilon: float, edge_epsilon: float,
    values: wp.array2d[float], gradients: wp.array2d[wp.vec3],
    compute_gradients: bool,
):
    hit, separation, ids, weights = _resolve_cloth_pair(
        pair, vertex_count, x, faces, edges, vertices, face_ids, first_edges, second_edges, radius, edge_epsilon)
    if not hit:
        return
    active, value, work, contact_force, slip_gradient = _cloth_contact_terms(
        separation, ids, weights, x, current, radius, stiffness, friction, epsilon)
    if not active:
        if not wp.isfinite(value):
            wp.atomic_add(values, _CLOTH_CONTACT, pair % values.shape[1], value)
        return
    wp.atomic_add(values, _CLOTH_CONTACT, pair % values.shape[1], value)
    wp.atomic_add(values, _CLOTH_FRICTION, pair % values.shape[1], work)
    if compute_gradients:
        # 每个角点的广义力按插值权重分配：接触力与滑移梯度分别累加到两个能量项。
        for corner in range(4):
            wp.atomic_add(gradients, _CLOTH_CONTACT, ids[corner], weights[corner] * contact_force)
            wp.atomic_add(gradients, _CLOTH_FRICTION, ids[corner], weights[corner] * slip_gradient)


_ORD_POS_INF = wp.constant(0x7F800000)
_ORD_NEG_INF = wp.constant(-0x7F800001)


# 推理/求解用快速路径：每个线程处理一个顶点，一次性写出惯性、重力与刚体接触/摩擦梯度。
# 公式与 vertex_energy 一致，但不写 values 表；body 查询为空时跳过接触项。
# 每个顶点只写一次 gradient[i]，因此调用前无需清零；线程 0 另外初始化 drift_stats 的统计量。
@wp.kernel(module="unique", module_options={"enable_backward": False})
def vertex_gradient(
    x: wp.array[wp.vec3], inertial: wp.array[wp.vec3], current: wp.array[wp.vec3],
    mass: wp.array[float], dt: float, gravity: float,
    points: wp.array2d[wp.vec3], body_displacement: wp.array2d[wp.vec3], normals: wp.array2d[wp.vec3],
    body_radius: float, body_stiffness: float, friction: float, epsilon: float,
    gradient: wp.array[wp.vec3], drift_stats: wp.array[wp.int32],
):
    i = wp.tid()
    if i == 0 and drift_stats.shape[0] >= 11:
        drift_stats[0] = 0
        drift_stats[1] = 0
        drift_stats[2] = _ORD_POS_INF
        drift_stats[3] = _ORD_POS_INF
        drift_stats[4] = _ORD_POS_INF
        drift_stats[5] = _ORD_NEG_INF
        drift_stats[6] = _ORD_NEG_INF
        drift_stats[7] = _ORD_NEG_INF
        drift_stats[8] = 0
        drift_stats[9] = 0
        drift_stats[10] = 0
    total = mass[i] * (x[i] - inertial[i]) / (dt * dt)
    total[1] += gravity * mass[i]
    if points.shape[0] > 0:
        _, _, contact_grad, slip_grad = _body_contact_terms(
            i, x[i], current[i], points, body_displacement, normals,
            body_radius, body_stiffness, friction, epsilon)
        total += contact_grad + slip_grad
    gradient[i] = total


# 推理/求解用快速路径：一个线程索引 idx 同时覆盖面（拉伸）和 hinge（弯曲）两类基元，
# 通过各自长度上界判断是否处理；梯度用原子加散射到顶点。
# 启动线程数为 max(面数, hinge 数)。
@wp.kernel(module="unique", module_options={"enable_backward": False})
def elasticity_gradient(
    x: wp.array[wp.vec3], faces: wp.array2d[wp.int32], dm: wp.array3d[float], area: wp.array[float],
    hinges: wp.array2d[wp.int32], bending_weight: wp.array[float],
    mu: float, bulk: float, slope: float,
    gradient: wp.array[wp.vec3],
):
    idx = wp.tid()
    if idx < faces.shape[0]:
        i, j, k = faces[idx, 0], faces[idx, 1], faces[idx, 2]
        _, g1, g2 = stretching(x[j] - x[i], x[k] - x[i],
            dm[idx, 0, 0], dm[idx, 1, 0], dm[idx, 0, 1], dm[idx, 1, 1],
            area[idx], mu, bulk, slope, False, True)
        wp.atomic_add(gradient, i, -g1 - g2)
        wp.atomic_add(gradient, j, g1)
        wp.atomic_add(gradient, k, g2)
    if idx < hinges.shape[0]:
        h0, h1, h2, h3 = hinges[idx, 0], hinges[idx, 1], hinges[idx, 2], hinges[idx, 3]
        _, gi, gj, gk, gl = bending(x[h0], x[h1], x[h2], x[h3], bending_weight[idx], False, True)
        wp.atomic_add(gradient, h0, gi)
        wp.atomic_add(gradient, h1, gj)
        wp.atomic_add(gradient, h2, gk)
        wp.atomic_add(gradient, h3, gl)


# 把保守包围盒的 x 方向下界 lo[0] 与上界 hi[0] 打包为两个按序编码的 fp16
# （下界向 -inf 取整、上界向 +inf 取整），共占一个 int32；非 CUDA 编译返回 0。
@wp.func_native(r"""
#if defined(__CUDA_ARCH__)
    uint16_t lx, hx;
    asm("cvt.rm.f16.f32 %0, %1;" : "=h"(lx) : "f"(lo[0]));
    asm("cvt.rm.f16.f32 %0, %1;" : "=h"(hx) : "f"(-hi[0]));
    return (int32_t)((uint32_t)lx | ((uint32_t)hx << 16u));
#else
    return 0;
#endif
""")
def _pack_contact_hx(lo: wp.vec3, hi: wp.vec3) -> wp.int32: ...


# 与 _pack_contact_hx 相同，但打包 y、z 两个方向的下界/上界到 vec2i。
@wp.func_native(r"""
#if defined(__CUDA_ARCH__)
    uint16_t ly, hy, lz, hz;
    asm("cvt.rm.f16.f32 %0, %1;" : "=h"(ly) : "f"(lo[1]));
    asm("cvt.rm.f16.f32 %0, %1;" : "=h"(hy) : "f"(-hi[1]));
    asm("cvt.rm.f16.f32 %0, %1;" : "=h"(lz) : "f"(lo[2]));
    asm("cvt.rm.f16.f32 %0, %1;" : "=h"(hz) : "f"(-hi[2]));
    uint32_t py = (uint32_t)ly | ((uint32_t)hy << 16u);
    uint32_t pz = (uint32_t)lz | ((uint32_t)hz << 16u);
    return wp::vec2i((int32_t)py, (int32_t)pz);
#else
    return wp::vec2i(0, 0);
#endif
""")
def _pack_contact_hyz(lo: wp.vec3, hi: wp.vec3) -> wp.vec2i: ...


# 用 fp16x2 比较指令判断两个 x 方向区间是否分离（不重叠）；返回 1 表示分离、0 表示可能重叠。
@wp.func_native(r"""
#if defined(__CUDA_ARCH__)
    uint32_t a0 = (uint32_t)hx0;
    uint32_t c0 = __byte_perm((uint32_t)hx1, 0u, 0x1032u) ^ 0x80008000u;
    uint32_t r0;
    asm("set.gt.f16x2.f16x2 %0, %1, %2;" : "=r"(r0) : "r"(a0), "r"(c0));
    return (r0 != 0u) ? 1 : 0;
#else
    return 0;
#endif
""")
def _hx_separated(hx0: wp.int32, hx1: wp.int32) -> wp.int32: ...


# 用 fp16x2 比较判断两组 y、z 方向区间是否分离；任一方向分离即返回 1。
@wp.func_native(r"""
#if defined(__CUDA_ARCH__)
    uint32_t a1 = (uint32_t)hyz0[0];
    uint32_t c1 = __byte_perm((uint32_t)hyz1[0], 0u, 0x1032u) ^ 0x80008000u;
    uint32_t a2 = (uint32_t)hyz0[1];
    uint32_t c2 = __byte_perm((uint32_t)hyz1[1], 0u, 0x1032u) ^ 0x80008000u;
    uint32_t r1, r2;
    asm("set.gt.f16x2.f16x2 %0, %1, %2;" : "=r"(r1) : "r"(a1), "r"(c1));
    asm("set.gt.f16x2.f16x2 %0, %1, %2;" : "=r"(r2) : "r"(a2), "r"(c2));
    return ((r1 | r2) != 0u) ? 1 : 0;
#else
    return 0;
#endif
""")
def _hyz_separated(hyz0: wp.vec2i, hyz1: wp.vec2i) -> wp.int32: ...


# 打包每个顶点的 fp16 保守包围盒（vert_hx/vert_hyz），并用 warp shuffle 归约
# 相对 reference 的漂移统计（最大 d^2、坐标尺度、位移 AABB），原子写入 drift_stats。
@wp.func_native(r"""
#if defined(__CUDA_ARCH__)
    if (idx < vert_hx.shape[0]) {
        wp::vec3 p = x.data[idx];
        uint16_t lx, hx, ly, hy, lz, hz;
        asm("cvt.rm.f16.f32 %0, %1;" : "=h"(lx) : "f"(p[0]));
        asm("cvt.rm.f16.f32 %0, %1;" : "=h"(hx) : "f"(-p[0]));
        asm("cvt.rm.f16.f32 %0, %1;" : "=h"(ly) : "f"(p[1]));
        asm("cvt.rm.f16.f32 %0, %1;" : "=h"(hy) : "f"(-p[1]));
        asm("cvt.rm.f16.f32 %0, %1;" : "=h"(lz) : "f"(p[2]));
        asm("cvt.rm.f16.f32 %0, %1;" : "=h"(hz) : "f"(-p[2]));
        vert_hx.data[idx] = (int32_t)((uint32_t)lx | ((uint32_t)hx << 16u));
        vert_hyz.data[idx] = wp::vec2i(
            (int32_t)((uint32_t)ly | ((uint32_t)hy << 16u)),
            (int32_t)((uint32_t)lz | ((uint32_t)hz << 16u)));
    }
    if (reference.shape[0] == 0) return;
    auto f_to_ord = [](float f) {
        int bits = __float_as_int(f);
        return (bits >= 0) ? bits : (bits ^ 0x7FFFFFFF);
    };
    float d2 = 0.0f, sc = 1.0f;
    float lx = INFINITY, ly = INFINITY, lz = INFINITY;
    float hx = -INFINITY, hy = -INFINITY, hz = -INFINITY;
    if (idx < reference.shape[0]) {
        wp::vec3 p = x.data[idx];
        wp::vec3 ref = reference.data[idx];
        float rx = p[0] - ref[0], ry = p[1] - ref[1], rz = p[2] - ref[2];
        d2 = rx * rx + ry * ry + rz * rz;
        lx = hx = rx; ly = hy = ry; lz = hz = rz;
        sc = fmaxf(1.0f, fmaxf(fabsf(p[0]), fmaxf(fabsf(p[1]), fabsf(p[2]))));
        if (!isfinite(d2)) { d2 = INFINITY; lx = ly = lz = -INFINITY; hx = hy = hz = INFINITY; }
        if (!isfinite(sc)) sc = INFINITY;
    }
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        d2 = fmaxf(d2, __shfl_xor_sync(0xFFFFFFFFu, d2, offset));
        sc = fmaxf(sc, __shfl_xor_sync(0xFFFFFFFFu, sc, offset));
        lx = fminf(lx, __shfl_xor_sync(0xFFFFFFFFu, lx, offset));
        ly = fminf(ly, __shfl_xor_sync(0xFFFFFFFFu, ly, offset));
        lz = fminf(lz, __shfl_xor_sync(0xFFFFFFFFu, lz, offset));
        hx = fmaxf(hx, __shfl_xor_sync(0xFFFFFFFFu, hx, offset));
        hy = fmaxf(hy, __shfl_xor_sync(0xFFFFFFFFu, hy, offset));
        hz = fmaxf(hz, __shfl_xor_sync(0xFFFFFFFFu, hz, offset));
    }
    if ((threadIdx.x & 31) == 0) {
        if (d2 > 0.0f) atomicMax(drift_stats.data + 0, __float_as_int(d2));
        atomicMax(drift_stats.data + 1, __float_as_int(sc));
        if (isfinite(lx)) {
            atomicMin(drift_stats.data + 2, f_to_ord(lx));
            atomicMin(drift_stats.data + 3, f_to_ord(ly));
            atomicMin(drift_stats.data + 4, f_to_ord(lz));
            atomicMax(drift_stats.data + 5, f_to_ord(hx));
            atomicMax(drift_stats.data + 6, f_to_ord(hy));
            atomicMax(drift_stats.data + 7, f_to_ord(hz));
        }
    }
#endif
""")
def _update_drift_and_vert_boxes(idx: wp.int32, x: wp.array[wp.vec3], reference: wp.array[wp.vec3],
                                 vert_hx: wp.array[wp.int32], vert_hyz: wp.array[wp.vec2i],
                                 drift_stats: wp.array[wp.int32]): ...


# 根据 drift_stats 估计本步顶点漂移上界，结合接触半径与浮点容差得到 cutoff，
# 在 16 个预先排序的 bucket 边界中二分查找（实际为手写 4 级分支）合适的截断上限，
# 使后续只处理可能发生接触的候选对（VT 用前 16 个边界，EE 用后 16 个）。
@wp.func_native(r"""
#if defined(__CUDA_ARCH__)
    if (bucket_ends.shape[0] < 32 || bucket_radius <= 0.0f) return total;
    float d2 = __int_as_float(drift_stats.data[0]);
    float sc = __int_as_float(drift_stats.data[1]);
    if (!isfinite(d2) || !isfinite(sc)) return total;
    auto ord_to_f = [](int o) { return __int_as_float((o >= 0) ? o : (o ^ 0x7FFFFFFF)); };
    float wx = ord_to_f(drift_stats.data[5]) - ord_to_f(drift_stats.data[2]);
    float wy = ord_to_f(drift_stats.data[6]) - ord_to_f(drift_stats.data[3]);
    float wz = ord_to_f(drift_stats.data[7]) - ord_to_f(drift_stats.data[4]);
    float w_rel = sqrtf(fmaxf(0.0f, wx * wx + wy * wy + wz * wz));
    float d_bound = 2.0f * sqrtf(d2);
    if (isfinite(w_rel) && w_rel < d_bound) d_bound = w_rel;
    float eps = fmaxf(1.0e-6f, 4.0f * 1.1920929e-7f * sc);
    float cutoff = (contact_radius + d_bound) * 1.001f + 48.0f * eps + 1.0e-5f * sc;
    static const float fracs[16] = {
        0.0f, 0.10f, 0.15f, 0.20f, 0.25f, 0.30f, 0.36f, 0.42f,
        0.48f, 0.54f, 0.60f, 0.66f, 0.72f, 0.78f, 0.85f, 0.92f
    };
    int k = 0;
    if (fracs[k + 8] * bucket_radius <= cutoff) k += 8;
    if (fracs[k + 4] * bucket_radius <= cutoff) k += 4;
    if (fracs[k + 2] * bucket_radius <= cutoff) k += 2;
    if (fracs[k + 1] * bucket_radius <= cutoff) k += 1;
    int lim = bucket_ends.data[(is_ee ? 16 : 0) + k];
    return (lim < total) ? lim : total;
#else
    return total;
#endif
""")
def _contact_bucket_limit(drift_stats: wp.array[wp.int32], bucket_ends: wp.array[wp.int32],
                          bucket_radius: wp.float32, contact_radius: wp.float32,
                          is_ee: wp.int32, total: wp.int32) -> wp.int32: ...


# 为面与边构建 fp16 量化保守包围盒（broad phase）：先更新顶点盒与漂移统计，
# 再用各基元顶点 AABB 加余量（面：radius + 48*separation_eps + 1e-5*mag；
# 边：0.5*radius + 24*separation_eps + 1e-5*mag）打包成 hi/lo fp16 区间，
# 供布料接触梯度 kernel 先用区间比较快速排除远处基元。
@wp.kernel(grid_stride=False, module="unique", module_options={"enable_backward": False})
def build_primitive_boxes(
    x: wp.array[wp.vec3], reference: wp.array[wp.vec3],
    faces: wp.array2d[wp.int32], edges: wp.array2d[wp.int32],
    vert_hx: wp.array[wp.int32], vert_hyz: wp.array[wp.vec2i],
    face_hx: wp.array[wp.int32], face_hyz: wp.array[wp.vec2i],
    edge_hx: wp.array[wp.int32], edge_hyz: wp.array[wp.vec2i],
    radius: float, drift_stats: wp.array[wp.int32],
):
    idx = wp.tid()
    _update_drift_and_vert_boxes(idx, x, reference, vert_hx, vert_hyz, drift_stats)
    if idx < face_hx.shape[0]:
        a, b, c = x[faces[idx, 0]], x[faces[idx, 1]], x[faces[idx, 2]]
        lo = wp.min(a, wp.min(b, c))
        hi = wp.max(a, wp.max(b, c))
        mag = wp.max(1.0, wp.max(wp.max(wp.abs(lo)), wp.max(wp.abs(hi))))
        pad = radius + 48.0 * separation_eps(mag + radius) + 1.0e-5 * mag
        p = wp.vec3(pad, pad, pad)
        blo, bhi = lo - p, hi + p
        face_hx[idx] = _pack_contact_hx(blo, bhi)
        face_hyz[idx] = _pack_contact_hyz(blo, bhi)
    if idx < edge_hx.shape[0]:
        ea, eb = x[edges[idx, 0]], x[edges[idx, 1]]
        lo = wp.min(ea, eb)
        hi = wp.max(ea, eb)
        mag = wp.max(1.0, wp.max(wp.max(wp.abs(lo)), wp.max(wp.abs(hi))))
        pad = 0.5 * radius + 24.0 * separation_eps(mag + radius) + 1.0e-5 * mag
        p = wp.vec3(pad, pad, pad)
        blo, bhi = lo - p, hi + p
        edge_hx[idx] = _pack_contact_hx(blo, bhi)
        edge_hyz[idx] = _pack_contact_hyz(blo, bhi)


# 布料接触梯度散射的公共部分：重新计算接触项，激活时把 contact_force+slip_gradient
# 按 4 个角点权重原子加到 gradient 上。
@wp.func
def _scatter_contact_gradient(
    separation: wp.vec3, ids: wp.vec4i, weights: wp.vec4,
    x: wp.array[wp.vec3], current: wp.array[wp.vec3],
    radius: float, stiffness: float, friction: float, epsilon: float,
    gradient: wp.array[wp.vec3],
):
    active, _, _, contact_force, slip_gradient = _cloth_contact_terms(
        separation, ids, weights, x, current, radius, stiffness, friction, epsilon)
    if active:
        force = contact_force + slip_gradient
        for corner in range(4):
            wp.atomic_add(gradient, ids[corner], weights[corner] * force)


# 顶点-三角形接触梯度的手动 stride 循环 kernel：pair 从 wp.tid() 开始，以 stride 递增直到上限。
# 先用顶点与面的 fp16 包围盒区间做粗剔除，再调用 _contact_bucket_limit 按漂移上界截断对数，
# 最后调用 _vt_cull_and_closest 做精确剔除并散射梯度。
# vertex_count 默认是 vertices.shape[0]；若提供 pair_counts（按调用方式推断：
# graph 路径把动态有效计数写入该缓冲），其第 0 个元素是本次有效的顶点-三角形对数。
# stride 由 Python 侧限制为 min(对数, contact_launch_size)，从而限制网格规模。
@wp.kernel(grid_stride=False, module="unique", module_options={"enable_backward": False})
def cloth_vt_gradient(
    x: wp.array[wp.vec3], current: wp.array[wp.vec3], faces: wp.array2d[wp.int32],
    vert_hx: wp.array[wp.int32], vert_hyz: wp.array[wp.vec2i],
    face_hx: wp.array[wp.int32], face_hyz: wp.array[wp.vec2i],
    vertices: wp.array[wp.int32], face_ids: wp.array[wp.int32],
    radius: float, stiffness: float, friction: float, epsilon: float,
    pair_counts: wp.array[int], drift_stats: wp.array[wp.int32],
    bucket_ends: wp.array[wp.int32], bucket_radius: float,
    stride: int, gradient: wp.array[wp.vec3],
):
    vertex_count = vertices.shape[0]
    if pair_counts.shape[0] > 0:
        vertex_count = int(pair_counts[0])
    vertex_count = _contact_bucket_limit(drift_stats, bucket_ends, bucket_radius, radius, 0, vertex_count)
    pair = wp.tid()
    while pair < vertex_count:
        v_id = int(vertices[pair])
        face = int(face_ids[pair])
        if _hx_separated(vert_hx[v_id], face_hx[face]) == 0:
            if _hyz_separated(vert_hyz[v_id], face_hyz[face]) == 0:
                ids = wp.vec4i(v_id, faces[face, 0], faces[face, 1], faces[face, 2])
                hit, separation, bary = _vt_cull_and_closest(x[ids[0]], x[ids[1]], x[ids[2]], x[ids[3]], radius)
                if hit:
                    weights = wp.vec4(1.0, -bary[0], -bary[1], -bary[2])
                    _scatter_contact_gradient(
                        separation, ids, weights, x, current,
                        radius, stiffness, friction, epsilon, gradient)
        pair += stride


# 边-边接触梯度的手动 stride 循环 kernel：row 从 wp.tid() 开始，以 stride 递增直到上限。
# 先用两条边的 fp16 包围盒区间做粗剔除，再调用 _contact_bucket_limit 按漂移上界截断对数，
# 最后调用 _ee_cull_and_closest 做精确剔除并散射梯度。
# edge_count 默认是 first_edges.shape[0]；若提供 pair_counts，其第 1 个元素是有效边-边对数。
@wp.kernel(grid_stride=False, module="unique", module_options={"enable_backward": False})
def cloth_ee_gradient(
    x: wp.array[wp.vec3], current: wp.array[wp.vec3], edges: wp.array2d[wp.int32],
    edge_hx: wp.array[wp.int32], edge_hyz: wp.array[wp.vec2i],
    first_edges: wp.array[wp.int32], second_edges: wp.array[wp.int32],
    radius: float, stiffness: float, friction: float, epsilon: float, edge_epsilon: float,
    pair_counts: wp.array[int], drift_stats: wp.array[wp.int32],
    bucket_ends: wp.array[wp.int32], bucket_radius: float,
    stride: int, gradient: wp.array[wp.vec3],
):
    edge_count = first_edges.shape[0]
    if pair_counts.shape[0] > 0:
        edge_count = int(pair_counts[1])
    edge_count = _contact_bucket_limit(drift_stats, bucket_ends, bucket_radius, radius, 1, edge_count)
    row = wp.tid()
    while row < edge_count:
        first, second = int(first_edges[row]), int(second_edges[row])
        if _hx_separated(edge_hx[first], edge_hx[second]) == 0:
            if _hyz_separated(edge_hyz[first], edge_hyz[second]) == 0:
                ids = wp.vec4i(edges[first, 0], edges[first, 1], edges[second, 0], edges[second, 1])
                hit, separation, st = _ee_cull_and_closest(
                    x[ids[0]], x[ids[1]], x[ids[2]], x[ids[3]], radius, edge_epsilon)
                if hit:
                    weights = wp.vec4(1.0 - st[0], st[0], st[1] - 1.0, -st[1])
                    _scatter_contact_gradient(
                        separation, ids, weights, x, current,
                        radius, stiffness, friction, epsilon, gradient)
        row += stride


# 布料与刚体联合的顶点-三角形接触梯度 kernel：与 cloth_vt_gradient 结构相同，
# 通过 (v_id < nv) and (face < nf) 判断是否为布料-布料对，
# 据此选择布料或刚体的刚度/半径/摩擦系数（刚度为零则跳过），包围盒截断用两者半径的较大值。
@wp.kernel(grid_stride=False, module="unique", module_options={"enable_backward": False})
def combined_vt_gradient(
    x: wp.array[wp.vec3], current: wp.array[wp.vec3], faces: wp.array2d[wp.int32],
    vert_hx: wp.array[wp.int32], vert_hyz: wp.array[wp.vec2i],
    face_hx: wp.array[wp.int32], face_hyz: wp.array[wp.vec2i],
    vertices: wp.array[wp.int32], face_ids: wp.array[wp.int32],
    nv: int, nf: int,
    cloth_radius: float, cloth_stiffness: float, cloth_friction: float,
    body_radius: float, body_stiffness: float, body_friction: float,
    epsilon: float, pair_counts: wp.array[int], drift_stats: wp.array[wp.int32],
    bucket_ends: wp.array[wp.int32], bucket_radius: float,
    stride: int, gradient: wp.array[wp.vec3],
):
    vertex_count = vertices.shape[0]
    if pair_counts.shape[0] > 0:
        vertex_count = int(pair_counts[0])
    vertex_count = _contact_bucket_limit(
        drift_stats, bucket_ends, bucket_radius, wp.max(cloth_radius, body_radius), 0, vertex_count,
    )
    pair = wp.tid()
    while pair < vertex_count:
        v_id = int(vertices[pair])
        face = int(face_ids[pair])
        if _hx_separated(vert_hx[v_id], face_hx[face]) == 0:
            if _hyz_separated(vert_hyz[v_id], face_hyz[face]) == 0:
                is_cc = (v_id < nv) and (face < nf)
                stiffness = cloth_stiffness if is_cc else body_stiffness
                if stiffness != 0.0:
                    radius = cloth_radius if is_cc else body_radius
                    friction = cloth_friction if is_cc else body_friction
                    ids = wp.vec4i(v_id, faces[face, 0], faces[face, 1], faces[face, 2])
                    hit, separation, bary = _vt_cull_and_closest(x[ids[0]], x[ids[1]], x[ids[2]], x[ids[3]], radius)
                    if hit:
                        weights = wp.vec4(1.0, -bary[0], -bary[1], -bary[2])
                        _scatter_contact_gradient(
                            separation, ids, weights, x, current,
                            radius, stiffness, friction, epsilon, gradient)
        pair += stride


# 布料与刚体联合的边-边接触梯度 kernel：与 cloth_ee_gradient 结构相同，
# 通过 (first < ne) and (second < ne) 判断是否为布料-布料对，
# 据此选择布料或刚体的刚度/半径/摩擦系数（刚度为零则跳过），包围盒截断用两者半径的较大值。
@wp.kernel(grid_stride=False, module="unique", module_options={"enable_backward": False})
def combined_ee_gradient(
    x: wp.array[wp.vec3], current: wp.array[wp.vec3], edges: wp.array2d[wp.int32],
    edge_hx: wp.array[wp.int32], edge_hyz: wp.array[wp.vec2i],
    first_edges: wp.array[wp.int32], second_edges: wp.array[wp.int32],
    ne: int,
    cloth_radius: float, cloth_stiffness: float, cloth_friction: float,
    body_radius: float, body_stiffness: float, body_friction: float,
    epsilon: float, edge_epsilon: float, pair_counts: wp.array[int],
    drift_stats: wp.array[wp.int32], bucket_ends: wp.array[wp.int32], bucket_radius: float,
    stride: int, gradient: wp.array[wp.vec3],
):
    edge_count = first_edges.shape[0]
    if pair_counts.shape[0] > 0:
        edge_count = int(pair_counts[1])
    edge_count = _contact_bucket_limit(
        drift_stats, bucket_ends, bucket_radius, wp.max(cloth_radius, body_radius), 1, edge_count,
    )
    row = wp.tid()
    while row < edge_count:
        first, second = int(first_edges[row]), int(second_edges[row])
        if _hx_separated(edge_hx[first], edge_hx[second]) == 0:
            if _hyz_separated(edge_hyz[first], edge_hyz[second]) == 0:
                is_cc = (first < ne) and (second < ne)
                stiffness = cloth_stiffness if is_cc else body_stiffness
                if stiffness != 0.0:
                    radius = cloth_radius if is_cc else body_radius
                    friction = cloth_friction if is_cc else body_friction
                    ids = wp.vec4i(edges[first, 0], edges[first, 1], edges[second, 0], edges[second, 1])
                    hit, separation, st = _ee_cull_and_closest(
                        x[ids[0]], x[ids[1]], x[ids[2]], x[ids[3]], radius, edge_epsilon)
                    if hit:
                        weights = wp.vec4(1.0 - st[0], st[0], st[1] - 1.0, -st[1])
                        _scatter_contact_gradient(
                            separation, ids, weights, x, current,
                            radius, stiffness, friction, epsilon, gradient)
        row += stride


# 单条轨迹求值所需的全部状态打包成 Warp 结构体，既可单个传参，也可组成数组批量传参。
# 字段分组：
# - count: 本轨迹需要处理的索引上限（max(顶点/面/hinge 数, 接触对数)）；
# - 标量参数: gravity、body_radius、cloth_radius、edge_epsilon、dt、epsilon、
#   mu/bulk/slope、body_friction/cloth_friction、body_k/cloth_k；
# - 位置: x（当前候选）、inertial（惯性预测）、current（上一步位置）；
# - 顶点质量与布料拓扑: mass、faces、dm、area、hinges、bending_weight、edges；
# - 布料接触对: vertices/face_ids（顶点-三角形）与 first_edges/second_edges（边-边）；
# - 刚体接触: points/body_displacement/normals（第 0 维顶点，第 1 维形状）；
# - 输出: values（8 行能量表）、gradients（8 行逐顶点梯度表）、summed_gradient（总梯度）。
@wp.struct
class EnergyTrajectory:
    count: int
    gravity: float
    body_radius: float
    cloth_radius: float
    edge_epsilon: float
    dt: float
    epsilon: float
    x: wp.array[wp.vec3]
    inertial: wp.array[wp.vec3]
    current: wp.array[wp.vec3]
    mass: wp.array[float]
    faces: wp.array2d[wp.int32]
    dm: wp.array3d[float]
    area: wp.array[float]
    hinges: wp.array2d[wp.int32]
    bending_weight: wp.array[float]
    edges: wp.array2d[wp.int32]
    vertices: wp.array[wp.int32]
    face_ids: wp.array[wp.int32]
    first_edges: wp.array[wp.int32]
    second_edges: wp.array[wp.int32]
    points: wp.array2d[wp.vec3]
    body_displacement: wp.array2d[wp.vec3]
    normals: wp.array2d[wp.vec3]
    mu: float
    bulk: float
    slope: float
    body_friction: float
    cloth_friction: float
    body_k: float
    cloth_k: float
    values: wp.array2d[float]
    gradients: wp.array2d[wp.vec3]
    summed_gradient: wp.array[wp.vec3]


# 对一条轨迹按同一 index 分派到四类基元：
# index 小于对应基元数量时分别处理顶点、面（拉伸）、hinge（弯曲）和布料接触对。
# 布料接触仅当 cloth_k != 0 且 index < 顶点对数 + 边对数 时执行。
# gradients 参数控制是否写入梯度（values 始终写入）。
@wp.func
def trajectory_energy(index: int, t: EnergyTrajectory, gradients: bool):
    if index < t.x.shape[0]:
        vertex_energy(index, t.x, t.inertial, t.current, t.mass, t.dt, t.gravity,
                      t.points, t.body_displacement, t.normals, t.body_radius, t.body_k,
                      t.body_friction, t.epsilon, t.values, t.gradients, gradients)
    if index < t.faces.shape[0]:
        stretching_energy(index, t.x, t.faces, t.dm, t.area, t.mu, t.bulk,
                          t.slope, t.values, t.gradients, gradients)
    if index < t.hinges.shape[0]:
        bending_energy(index, t.x, t.hinges, t.bending_weight, t.values, t.gradients, gradients)
    if t.cloth_k != 0.0 and index < t.vertices.shape[0] + t.first_edges.shape[0]:
        cloth_energy(index, t.vertices.shape[0], t.x, t.current, t.faces, t.edges, t.vertices,
                     t.face_ids, t.first_edges, t.second_edges, t.cloth_radius, t.cloth_k,
                     t.cloth_friction, t.epsilon, t.edge_epsilon, t.values, t.gradients, gradients)


# 与 trajectory_energy 相同的索引分派，但只累加梯度到 summed_gradient，不写 values。
# 供批量训练路径中的 _physical_gradient_batch kernel 使用。
@wp.func
def trajectory_gradient(index: int, t: EnergyTrajectory):
    if index < t.x.shape[0]:
        total = t.mass[index] * (t.x[index] - t.inertial[index]) / (t.dt * t.dt)
        total[1] += t.gravity * t.mass[index]
        if t.points.shape[0] > 0:
            _, _, contact_grad, slip_grad = _body_contact_terms(
                index, t.x[index], t.current[index], t.points, t.body_displacement, t.normals,
                t.body_radius, t.body_k, t.body_friction, t.epsilon)
            total += contact_grad + slip_grad
        wp.atomic_add(t.summed_gradient, index, total)
    if index < t.faces.shape[0]:
        i, j, k = t.faces[index, 0], t.faces[index, 1], t.faces[index, 2]
        _, g1, g2 = stretching(t.x[j] - t.x[i], t.x[k] - t.x[i],
            t.dm[index, 0, 0], t.dm[index, 1, 0], t.dm[index, 0, 1], t.dm[index, 1, 1],
            t.area[index], t.mu, t.bulk, t.slope, False, True)
        wp.atomic_add(t.summed_gradient, i, -g1 - g2)
        wp.atomic_add(t.summed_gradient, j, g1)
        wp.atomic_add(t.summed_gradient, k, g2)
    if index < t.hinges.shape[0]:
        h0, h1, h2, h3 = t.hinges[index, 0], t.hinges[index, 1], t.hinges[index, 2], t.hinges[index, 3]
        _, gi, gj, gk, gl = bending(t.x[h0], t.x[h1], t.x[h2], t.x[h3], t.bending_weight[index], False, True)
        wp.atomic_add(t.summed_gradient, h0, gi)
        wp.atomic_add(t.summed_gradient, h1, gj)
        wp.atomic_add(t.summed_gradient, h2, gk)
        wp.atomic_add(t.summed_gradient, h3, gl)
    if t.cloth_k != 0.0 and index < t.vertices.shape[0] + t.first_edges.shape[0]:
        hit, separation, ids, weights = _resolve_cloth_pair(
            index, t.vertices.shape[0], t.x, t.faces, t.edges,
            t.vertices, t.face_ids, t.first_edges, t.second_edges, t.cloth_radius, t.edge_epsilon)
        if hit:
            _scatter_contact_gradient(
                separation, ids, weights, t.x, t.current,
                t.cloth_radius, t.cloth_k, t.cloth_friction, t.epsilon, t.summed_gradient)


# 同时计算能量与梯度（批量路径的 total_and_gradient 使用）：
# 所有基元的能量都累加到 values 的第 0 行、列 index % values.shape[1]。
# 惯性/重力/拉伸/弯曲/接触的梯度写入 summed_gradient；布料接触仅在激活时累加梯度，非有限能量仍会传播。
# 仅当 e_sum 非零或非有限时才做原子加，避免大量零贡献的原子操作。
@wp.func
def trajectory_total_energy(index: int, t: EnergyTrajectory):
    e_sum = float(0.0)
    if index < t.x.shape[0]:
        displacement = t.x[index] - t.inertial[index]
        inv_dt2 = 1.0 / (t.dt * t.dt)
        m = t.mass[index]
        e_sum += 0.5 * m * wp.dot(displacement, displacement) * inv_dt2
        e_sum += t.gravity * m * t.x[index][1]
        total = m * displacement * inv_dt2
        total[1] += t.gravity * m
        if t.points.shape[0] > 0:
            energy, work, contact_grad, slip_grad = _body_contact_terms(
                index, t.x[index], t.current[index], t.points, t.body_displacement, t.normals,
                t.body_radius, t.body_k, t.body_friction, t.epsilon)
            e_sum += energy + work
            total += contact_grad + slip_grad
        wp.atomic_add(t.summed_gradient, index, total)
    if index < t.faces.shape[0]:
        i, j, k = t.faces[index, 0], t.faces[index, 1], t.faces[index, 2]
        value, g1, g2 = stretching(t.x[j] - t.x[i], t.x[k] - t.x[i],
            t.dm[index, 0, 0], t.dm[index, 1, 0], t.dm[index, 0, 1], t.dm[index, 1, 1],
            t.area[index], t.mu, t.bulk, t.slope, True, True)
        e_sum += value
        wp.atomic_add(t.summed_gradient, i, -g1 - g2)
        wp.atomic_add(t.summed_gradient, j, g1)
        wp.atomic_add(t.summed_gradient, k, g2)
    if index < t.hinges.shape[0]:
        h0, h1, h2, h3 = t.hinges[index, 0], t.hinges[index, 1], t.hinges[index, 2], t.hinges[index, 3]
        value, gi, gj, gk, gl = bending(t.x[h0], t.x[h1], t.x[h2], t.x[h3], t.bending_weight[index], True, True)
        e_sum += value
        wp.atomic_add(t.summed_gradient, h0, gi)
        wp.atomic_add(t.summed_gradient, h1, gj)
        wp.atomic_add(t.summed_gradient, h2, gk)
        wp.atomic_add(t.summed_gradient, h3, gl)
    if t.cloth_k != 0.0 and index < t.vertices.shape[0] + t.first_edges.shape[0]:
        hit, separation, ids, weights = _resolve_cloth_pair(
            index, t.vertices.shape[0], t.x, t.faces, t.edges,
            t.vertices, t.face_ids, t.first_edges, t.second_edges, t.cloth_radius, t.edge_epsilon)
        if hit:
            active, value, work, contact_force, slip_gradient = _cloth_contact_terms(
                separation, ids, weights, t.x, t.current,
                t.cloth_radius, t.cloth_k, t.cloth_friction, t.epsilon)
            if active:
                e_sum += value + work
                force = contact_force + slip_gradient
                for corner in range(4):
                    wp.atomic_add(t.summed_gradient, ids[corner], weights[corner] * force)
            elif not wp.isfinite(value):
                e_sum += value
    if e_sum != 0.0 or not wp.isfinite(e_sum):
        wp.atomic_add(t.values, 0, index % t.values.shape[1], e_sum)


# 轨迹能量 kernel（不计算梯度）：grid_stride=True 允许调用方通过 max_blocks 限制块数；
# 当前 KernelLauncher 未设置上限（max_blocks=0），网格仍按 count 展开，每个索引交给 trajectory_energy。
@wp.kernel(grid_stride=True)
def physical_values(t: EnergyTrajectory):
    trajectory_energy(wp.tid(), t, False)


# 轨迹能量 kernel（同时写梯度）：每个索引调用 trajectory_energy(..., gradients=True)。
@wp.kernel(grid_stride=True)
def physical_energy(t: EnergyTrajectory):
    trajectory_energy(wp.tid(), t, True)
