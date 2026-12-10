# 示例场景构建器：由 plan["scene"]["type"] 选择具体构建函数，程序化生成 NeDO 的演示场景。
# infer.py 在 plan 含 "scene" 键时调用 generated_scene()；每个 _*_scene 返回 nedo.scene.Scene，
# 其中包含静止形状、初始位置/速度、碰撞体轨迹以及可选的固定点/四面体等约束数据。
import math

import numpy as np
import torch
import trimesh

from nedo.scene import Scene


# 把 numpy 数据转换为指定设备与 dtype 的连续张量；连续内存是后续内核访问的隐含前提。
def _to_tensor(values, device, dtype=torch.float32) -> torch.Tensor:
    return torch.as_tensor(np.ascontiguousarray(values), dtype=dtype, device=device)


# 生成"多层布料下落并包覆旋转球体"场景。
# 布料：n×n 网格叠成 layers 层，每层绕 Y 轴旋转 layer_rotation_step_degrees，并沿 Y 方向间隔 layer_gap。
# 碰撞体：icosphere 球 + 经细分的地面长方体；球在 settle_seconds 后开始旋转，
# 用 smootherstep 在 rotation_seconds 内完成 2π 旋转，最后静置 hold_seconds。
def _cloth_sphere_scene(scene: dict, device) -> Scene:
    # 读取场景参数：网格分辨率、布料边长与球体半径。
    n = scene["resolution"]
    side = scene["side"]
    radius = scene["sphere_radius"]
    # 在 XZ 平面上生成规则网格，初始高度位于球顶上方（球心在 y=radius，顶部在 y=2*radius）。
    u = np.linspace(-side / 2, side / 2, n)
    x, z = np.meshgrid(u, u, indexing="ij")
    base = np.stack((x, np.full_like(x, 2 * radius + scene["height"]), z), axis=-1).reshape(-1, 3)

    # 逐层复制基础网格：绕 Y 轴旋转并沿 Y 方向错开，形成多层布料。
    layers = []
    for i in range(scene["layers"]):
        angle = math.radians(i * scene.get("layer_rotation_step_degrees", 0.0))
        c, s = math.cos(angle), math.sin(angle)
        rotation = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
        layers.append(base @ rotation.T + [0, i * scene["layer_gap"], 0])
    rest = _to_tensor(np.concatenate(layers), device)

    # 每个网格四边形拆成两个三角形；a 为左上角顶点编号，b 为下一行同列顶点。
    a = np.arange(n * n).reshape(n, n)[:-1, :-1].ravel()
    b = a + n
    tri = np.stack((np.stack((a, b + 1, b), 1), np.stack((a, a + 1, b + 1), 1)), 1).reshape(-1, 3)
    # 面索引整体加上每层的顶点偏移。
    faces = _to_tensor(np.concatenate([tri + i * n * n for i in range(scene["layers"])]), device, torch.long)

    # 碰撞体几何：球体（icosphere）与地面盒；地面细分 3 次以获得更密的三角形网格。
    sphere = trimesh.creation.icosphere(subdivisions=scene["sphere_subdivisions"], radius=radius)
    ground = trimesh.creation.box(extents=[scene["ground_side"], scene["ground_thickness"], scene["ground_side"]])
    for _ in range(3):
        ground = ground.subdivide()
    # 盒体默认以原点为中心，下移半个厚度使顶面位于 y=0。
    ground.apply_translation([0, -scene["ground_thickness"] / 2, 0])
    sphere_vertices = _to_tensor(sphere.vertices, device)
    ground_vertices = _to_tensor(ground.vertices, device)
    # 合并球体与地面的三角面；地面顶点编号需要加上球体顶点数。
    body_faces = _to_tensor(np.concatenate((sphere.faces, ground.faces + len(sphere.vertices))), device, torch.long)
    # 球体初始位于原点中心，抬高 radius 使其最低点接触地面。
    sphere_offset = rest.new_tensor([0, radius, 0])

    # 碰撞体随时间的位姿：前 settle_seconds 静止，随后按 smootherstep 曲线缓入缓出地绕 Y 轴旋转。
    def body_at(t: float) -> torch.Tensor:
        # fraction 由线性裁剪得到；6f^5-15f^4+10f^3 是 smootherstep（标准 smoothstep 为 3f^2-2f^3）。
        fraction = np.clip((t - scene["settle_seconds"]) / scene["rotation_seconds"], 0.0, 1.0)
        angle = 2 * math.pi * (6 * fraction**5 - 15 * fraction**4 + 10 * fraction**3)
        c, s = math.cos(angle), math.sin(angle)
        rotation = _to_tensor([[c, 0, s], [0, 1, 0], [-s, 0, c]], device)
        # 仅旋转球体顶点，地面保持不动。
        return torch.cat((sphere_vertices @ rotation.T + sphere_offset, ground_vertices))

    # 总时长 = 下落静置 + 旋转 + 末尾保持；times 仅用于推导仿真步数。
    duration = scene["settle_seconds"] + scene["rotation_seconds"] + scene["hold_seconds"]
    return Scene.procedural(
        rest=rest,
        faces=faces,
        positions=rest.clone(),
        velocity=torch.zeros_like(rest),
        components=np.repeat(np.arange(scene["layers"]), n * n),
        body_faces=body_faces,
        times=np.array([0.0, duration]),
        body_at=body_at,
        device=device,
    )


# 生成"布料两端反向扭转"场景：从 sequence 目录加载布料，取 Y 最小与最大的两行顶点作为固定点，
# 让两端以相反方向绕 Y 轴旋转；twist_steps 由目标圈数与角速度、步长换算得到。
def _twist_scene(plan: dict, directory, dt: float, device) -> Scene:
    scene = plan["scene"]
    # sequence 路径相对于 plan 所在目录（directory）；读取录制布料作为初始几何。
    cloth = Scene.from_dir(directory / plan["sequence"], device)
    rest = cloth.rest
    # 选取 Y 坐标处于最小值或最大值的顶点，即布料的两条边界。
    mask = torch.isclose(rest[:, 1], rest[:, 1].min()) | torch.isclose(rest[:, 1], rest[:, 1].max())
    initial = rest[mask].clone()
    # 每个端点各旋转 turns_per_side 圈；round 后 +1 包含 t=0 这一帧。
    twist_steps = round(2 * math.pi * scene["turns_per_side"] / scene["angular_velocity"] / dt) + 1

    # 固定点轨迹：elapsed 限制在 [0, (twist_steps-1)*dt]，首帧不旋转；
    # angle 的符号取顶点 Y 符号，使上下两端反向旋转。
    def pins_at(t: float) -> torch.Tensor:
        elapsed = min(max(0.0, t - dt), (twist_steps - 1) * dt)
        angle = initial[:, 1].sign() * elapsed * scene["angular_velocity"]
        target = initial.clone()
        # 围绕 Y 轴旋转初始 XZ 坐标（标准 Y 轴旋转矩阵）。
        target[:, 0] = initial[:, 0] * angle.cos() + initial[:, 2] * angle.sin()
        target[:, 2] = -initial[:, 0] * angle.sin() + initial[:, 2] * angle.cos()
        return target

    # 覆盖录制场景的时长与固定点字段（times/pin_mask/pins_fn/prescribe_before_step）。
    cloth.times = np.array([0.0, twist_steps * dt])
    cloth.pin_mask = mask
    cloth.pins_fn = pins_at
    cloth.prescribe_before_step = True
    return cloth


# 生成"软球下落"的纯四面体场景：读取 npz 中的顶点与四面体，
# 以包围盒中心对齐并等比缩放至指定直径，按 tilt_degrees 依次绕 X/Y/Z 轴倾斜，
# 再整体抬高到 drop_height，最后在固定地面上自由下落。
def _squishy_ball_scene(plan: dict, directory, device) -> Scene:
    scene = plan["scene"]
    # sequence 指向包含 vertices/tets 的 npz 文件。
    with np.load((directory / plan["sequence"]).resolve()) as mesh:
        vertices = mesh["vertices"].astype(np.float64)
        tets = mesh["tets"].astype(np.int64)
    # 平移到包围盒中心，并按最长轴等比缩放到指定直径。
    center = (vertices.min(0) + vertices.max(0)) / 2
    vertices = (vertices - center) * (scene["diameter"] / np.ptp(vertices, axis=0).max())
    # 依次绕 X、Y、Z 轴施加 tilt_degrees 指定的倾角。
    for axis, degrees in enumerate(scene.get("tilt_degrees", [0.0, 0.0, 0.0])):
        rot = trimesh.transformations.rotation_matrix(math.radians(degrees), np.eye(3)[axis])[:3, :3]
        vertices = vertices @ rot.T
    # 抬升模型，使其最低点位于 drop_height 高度。
    vertices[:, 1] += scene["drop_height"] - vertices[:, 1].min()
    rest = _to_tensor(vertices, device)

    # 地面盒：不再细分，顶面位于 y=0，且在整个仿真中保持静止。
    ground = trimesh.creation.box(extents=[scene["ground_side"], scene["ground_thickness"], scene["ground_side"]])
    ground.apply_translation([0, -scene["ground_thickness"] / 2, 0])
    ground_vertices = _to_tensor(ground.vertices, device)
    ground_faces = _to_tensor(ground.faces, device, torch.long)

    # 纯四面体场景不提供 faces，模型将从 tets 推导边界表面。
    return Scene.procedural(
        rest=rest,
        positions=rest.clone(),
        velocity=torch.zeros_like(rest),
        components=np.zeros(len(rest), dtype=np.int64),
        body_faces=ground_faces,
        times=np.array([0.0, scene["duration"]]),
        body_at=lambda _t: ground_vertices,
        device=device,
        tets=_to_tensor(tets, device, torch.long),
    )


# 生成"茶壶"四面体场景：读取 npz 的静止形状与四面体；
# 若存在 skin_tets，则同时读取 skin_weights 与 faces（这两个键必须存在）用于表面蒙皮输出。
# initialization 决定初始位置：flat 将所有顶点 Y 置零，random 在静止包围盒内均匀采样。
def _teapot_scene(plan: dict, directory, device) -> Scene:
    # 读取 plan 中的场景参数（initialization、seed、duration 等）。
    scene = plan["scene"]
    with np.load((directory / plan["sequence"]).resolve()) as mesh:
        rest_np = mesh["rest"].astype(np.float64)
        tets = mesh["tets"].astype(np.int64)
        # 蒙皮字段可选：存在时用于把内部四面体顶点映射到表面顶点输出。
        has_skin = "skin_tets" in mesh
        skin_tets = _to_tensor(mesh["skin_tets"], device, torch.long) if has_skin else None
        skin_weights = _to_tensor(mesh["skin_weights"], device) if has_skin else None
        skin_faces = _to_tensor(mesh["faces"], device, torch.long) if has_skin else None
    # flat 把静止形状压平到 y=0；random 用固定 seed 在静止包围盒内随机初始化，便于可复现。
    init = scene["initialization"]
    if init == "flat":
        start_np = rest_np.copy()
        start_np[:, 1] = 0.0
    elif init == "random":
        rng = np.random.default_rng(scene["seed"])
        start_np = rng.uniform(rest_np.min(0), rest_np.max(0), rest_np.shape)
    else:
        raise ValueError(f"unknown teapot initialization: {init}")

    # 传入 rest 与 tets，模型会据此构建四面体能量与边界表面。
    rest = _to_tensor(rest_np, device)
    return Scene.procedural(
        rest=rest,
        positions=_to_tensor(start_np, device),
        velocity=torch.zeros_like(rest),
        components=np.zeros(len(rest), dtype=np.int64),
        times=np.array([0.0, scene["duration"]]),
        device=device,
        tets=_to_tensor(tets, device, torch.long),
        skin_tets=skin_tets,
        skin_weights=skin_weights,
        skin_faces=skin_faces,
    )


# 用 Kuhn 分解把规则六面体网格拆成每个单元 6 个四面体，并保证所有四面体体积为正。
# 返回 (rest, tets)：rest 为形状 ((nx+1)(ny+1)(nz+1), 3) 的格点坐标，
# tets 为形状 (6*nx*ny*nz, 4) 的四面体顶点索引。
def _cuboid_tets(nx: int, ny: int, nz: int, cell_size: float):
    """Build a Kuhn-split tetrahedral cuboid (6 tetrahedra per cell) with positive volumes."""
    # 为 (nx+1)×(ny+1)×(nz+1) 个格点分配索引。
    ids = np.arange((nx + 1) * (ny + 1) * (nz + 1)).reshape(nx + 1, ny + 1, nz + 1)
    gx, gy, gz = np.meshgrid(np.arange(nx + 1), np.arange(ny + 1), np.arange(nz + 1), indexing="ij")
    # 格点坐标按 cell_size 缩放。
    rest = np.stack((gx, gy, gz), axis=-1).reshape(-1, 3).astype(np.float64) * cell_size
    # 每个六面体单元的基准角点（最小坐标角）索引。
    cx, cy, cz = np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz), indexing="ij")
    cells = np.stack((cx, cy, cz), axis=-1).reshape(-1, 3)
    # 六个 Kuhn 分割方向：按轴排列的六种顺序依次递增坐标，得到 6 个四面体。
    tets = []
    for order in ((0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)):
        corner = cells.copy()
        corners = [cells]
        for axis in order:
            corner = corner.copy()
            corner[:, axis] += 1
            corners.append(corner)
        # corners 从基准角点开始，每步沿一个轴前进一格，共 4 个顶点。
        tets.append(np.stack([ids[c[:, 0], c[:, 1], c[:, 2]] for c in corners], axis=1))
    # 六组四面体相互独立，直接按单元顺序拼接。
    tets = np.concatenate(tets, axis=0)
    # 计算带符号体积（行列式）；为负说明顶点顺序反了，交换两个顶点使其为正。
    edges = rest[tets[:, 1:]] - rest[tets[:, :1]]
    flip = np.linalg.det(edges) < 0
    tets[flip] = tets[flip][:, [0, 2, 1, 3]]
    # 返回格点坐标与四面体索引。
    return rest, tets


# 生成"分层软梁"四面体场景：按 cells 与 cell_size 构建长方体并拆分为四面体；
# x 最小的一侧格点被固定。bands 仅决定条带长度；tet_band 对 2 取模，tet_components 记录交替条带的奇偶编号 0/1。
# 可选 band_densities 指定交替条带的密度；band_young 指定交替条带的杨氏模量，
# 其值会除以 plan 中的基础 young_modulus（缺省取 youngs[0]）转成相对刚度缩放。
# vertical=True 时交换 X/Y 轴并翻转 Y，使梁竖直悬挂、固定端在上方。
def _layered_beam_scene(plan: dict, device) -> Scene:
    # 读取网格尺寸、单元边长与条带数量。
    scene = plan["scene"]
    nx, ny, nz = scene["cells"]
    cell_size = scene["cell_size"]
    # 构建规则长方体四面体网格。
    rest_np, tets_np = _cuboid_tets(nx, ny, nz, cell_size)
    # 以 X 坐标作为沿梁长度方向的位置，用于划分条带；x=0 一侧的格点被固定。
    dist = rest_np[:, 0].copy()
    pin_np = dist < 1e-8
    # 每条带沿 X 方向的长度；tet_band 取四面体平均 X 坐标所在条带，并对 2 取模形成交替条带。
    band_len = nx * cell_size / scene["bands"]
    tet_band = np.floor(dist[tets_np].mean(1) / band_len).astype(np.int64) % 2

    # 竖直模式：交换 X/Y 并翻转 Y，使梁沿 -Y 下垂，固定端（原 x=0）位于 y=0 的顶部。
    if scene.get("vertical", False):
        rest_np = rest_np[:, [1, 0, 2]].copy()
        rest_np[:, 1] *= -1.0

    # 可选：按条带密度为每个四面体指定密度。
    tet_density = None
    if "band_densities" in scene:
        densities = np.asarray(scene["band_densities"], dtype=np.float32)
        tet_density = _to_tensor(densities[tet_band], device)

    # 可选：按条带杨氏模量相对基础值缩放四面体刚度。
    tet_stiffness_scale = None
    if "band_young" in scene:
        youngs = np.asarray(scene["band_young"], dtype=np.float64)
        base_young = float((plan.get("material") or {}).get("young_modulus", youngs[0]))
        tet_stiffness_scale = _to_tensor((youngs[tet_band] / base_young).astype(np.float32), device)

    rest = _to_tensor(rest_np, device)
    pin_mask = _to_tensor(pin_np, device, torch.bool)
    # 固定点目标即固定格点的静止位置，保持原地不动。
    pin_targets = rest[pin_mask].clone()

    return Scene.procedural(
        rest=rest,
        positions=rest.clone(),
        velocity=torch.zeros_like(rest),
        components=np.zeros(len(rest), dtype=np.int64),
        times=np.array([0.0, scene["duration"]]),
        device=device,
        pin_mask=pin_mask,
        pins_at=lambda _t: pin_targets,
        tets=_to_tensor(tets_np, device, torch.long),
        tet_density=tet_density,
        tet_stiffness_scale=tet_stiffness_scale,
        tet_components=tet_band,
    )


# 场景分发器：根据 plan["scene"]["type"] 调用对应构建函数。
# directory 用于解析 sequence 相对路径；dt 供 twist 场景把目标旋转圈数换算成步数。
# 未知类型抛出 ValueError。
def generated_scene(plan: dict, directory, dt: float, device) -> Scene:
    kind = plan["scene"]["type"]
    if kind == "cloth_sphere":
        return _cloth_sphere_scene(plan["scene"], device)
    if kind == "twist":
        return _twist_scene(plan, directory, dt, device)
    if kind == "squishy_ball":
        return _squishy_ball_scene(plan, directory, device)
    if kind == "teapot":
        return _teapot_scene(plan, directory, device)
    if kind == "layered_beam":
        return _layered_beam_scene(plan, device)
    raise ValueError(f"unknown scene type: {kind}")
