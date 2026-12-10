# 空间哈希与窄相距离计算的 Triton kernel 集合，供 hash.py 调用。
# 宽相：grid_centers_extent / grid_keys_histogram 生成网格中心、cell key 与直方图；
# pack_primitives 按 cell 顺序打包原语坐标；pack 把稀疏命中压缩成 CSR 数组。
# 窄相：点/线段/三角形距离与 query_contacts / query_cross_edges 候选遍历。
import triton
import triton.language as tl


# 计算每个原语（K 个顶点）的 AABB 中心（按轴连续写入 CENTERS，布局 axis*N+row）
# 与三轴最大边长 extent；再用 int32 bitcast 的 atomic_max 求全局最大 extent
# （非负 IEEE-754 浮点按位比较保序）。B 为每个 program 处理的行数。
@triton.jit
def grid_centers_extent(X, PRIMS, CENTERS, MAX_EXT_I32,
                        N: tl.constexpr, K: tl.constexpr, B: tl.constexpr):
    # row 为当前 program 负责的行；valid 是越界掩码。
    row = tl.program_id(0) * B + tl.arange(0, B)
    valid = row < N
    a = tl.load(PRIMS + K * row, valid, 0)
    # 先取第一个顶点初始化 low/high，再扫描其余顶点求各轴包围盒。
    extent = tl.full((B,), 0, tl.float32)
    for axis in tl.static_range(3):
        low = tl.load(X + a * 3 + axis, valid, 0.0)
        high = low
        for vertex in tl.static_range(1, K):
            v = tl.load(PRIMS + K * row + vertex, valid, 0)
            x = tl.load(X + v * 3 + axis, valid, 0.0)
            low, high = tl.minimum(low, x), tl.maximum(high, x)
        tl.store(CENTERS + axis * N + row, (low + high) * 0.5, valid)
        extent = tl.maximum(extent, high - low)
    # 非负浮点数的 int32 位模式与数值同序，因此可安全地用 atomic_max 求最大 extent。
    # Non-negative IEEE-754 floats preserve ordering under int32 atomic_max.
    tl.atomic_max(MAX_EXT_I32, tl.max(extent, 0).to(tl.int32, bitcast=True), sem="relaxed")


# 由全局最大 extent 决定 cell 尺寸并量化原语中心：
#   cell = (radius + bound) * 1.001 + 1e-6；
#   VT（PAIR_MARGIN=False）取 bound=extent/2，因为查询点本身是单个顶点；
#   EE（PAIR_MARGIN=True）取 bound=extent，因为两条边各可偏移半个 extent。
# 坐标 floor(coord/cell) 后用 &63 环绕到 64^3 网格，key = kx + 64*ky + 4096*kz。
@triton.jit
def grid_keys_histogram(CX, CY, CZ, MAX_EXT_I32, KEYS, COUNTS, CELL,
                        radius, N: tl.constexpr, PAIR_MARGIN: tl.constexpr, B: tl.constexpr):
    # 读回最大 extent；按是否为成对查询选择 margin。
    extent = tl.load(MAX_EXT_I32).to(tl.float32, bitcast=True)
    bound = extent if PAIR_MARGIN else extent * 0.5
    cell = (radius + bound) * 1.001 + 1.0e-6
    pid = tl.program_id(0)
    # 只让 pid 0 写入 cell 标量，避免重复写。
    if pid == 0:
        tl.store(CELL, cell)
    row = pid * B + tl.arange(0, B)
    m = row < N
    kx = tl.floor(tl.load(CX + row, m, 0.0) / cell).to(tl.int32) & 63
    ky = tl.floor(tl.load(CY + row, m, 0.0) / cell).to(tl.int32) & 63
    kz = tl.floor(tl.load(CZ + row, m, 0.0) / cell).to(tl.int32) & 63
    key = kx + 64 * ky + 4096 * kz
    tl.store(KEYS + row, key, m)
    tl.atomic_add(COUNTS + key, 1, m, sem="relaxed")


# 把 CACHED[(row, slot)] 中每行前 count 个目标压缩到以 OFFSETS 为行指针的连续数组。
# 每个 program 处理 R 行，每行按 B 个槽位分块。CANONICALIZE=True 时把
# (src, target) 规范化为 (min, max)，用于无向 EE 对。
@triton.jit
def pack(COUNTS, CACHED, OFFSETS, SOURCES, TARGETS, N: tl.constexpr, CAP: tl.constexpr,
         R: tl.constexpr, B: tl.constexpr, CANONICALIZE: tl.constexpr = False):
    rows = tl.program_id(0) * R + tl.arange(0, R)
    # 每行最多处理到该 program 内 R 行的最大 count。
    lane = tl.arange(0, B)
    count = tl.load(COUNTS + rows, rows < N, 0).to(tl.int32)
    offset = tl.load(OFFSETS + rows, rows < N, 0)
    maximum = tl.max(count, 0)
    for start in range(0, maximum, B):
        slots = start + lane
        valid = (rows[:, None] < N) & (slots[None, :] < count[:, None])
        src = rows[:, None].to(SOURCES.dtype.element_ty)
        target = tl.load(CACHED + rows[:, None].to(tl.int64) * CAP + slots[None, :], valid, 0).to(TARGETS.dtype.element_ty)
        output = offset[:, None] + slots[None, :]
        # EE 无向对输出规范化：较小的 id 放 SOURCES，较大的放 TARGETS。
        if CANONICALIZE:
            tl.store(SOURCES + output, tl.minimum(src, target), valid)
            tl.store(TARGETS + output, tl.maximum(src, target), valid)
        else:
            tl.store(SOURCES + output, src, valid)
            tl.store(TARGETS + output, target, valid)


# 按排序 order 把原语顶点 id 及坐标打包成列连续布局：
# VERTICES 形状 (K,N)，COORDINATES 形状 (3K,N)，使 kernel 能以固定偏移读取
# “第 vertex 个顶点、第 axis 轴”的数据，获得合并访存。
@triton.jit
def pack_primitives(X, PRIMS, ORDER, VERTICES, COORDINATES, N: tl.constexpr, K: tl.constexpr, B: tl.constexpr):
    row = tl.program_id(0) * B + tl.arange(0, B)
    valid = row < N
    primitive = tl.load(ORDER + row, valid, 0)
    for vertex in tl.static_range(K):
        v = tl.load(PRIMS + primitive * K + vertex, valid, 0)
        tl.store(VERTICES + vertex * N + row, v, valid)
        for axis in tl.static_range(3):
            x = tl.load(X + v * 3 + axis, valid, 0.0)
            tl.store(COORDINATES + (vertex * 3 + axis) * N + row, x, valid)


# 三分量点积，用 fma 融合乘加以减少指令与舍入。
@triton.jit
def dot(ax, ay, az, bx, by, bz):
    return tl.fma(ax, bx, tl.fma(ay, by, az * bz))


# 计算 a*b - c*d，并通过两个 fma 补偿 cd=c*d 的舍入误差。
@triton.jit
def diff_product(a, b, c, d):
    cd = c * d
    return tl.fma(a, b, -cd) + tl.fma(-c, d, cd)


# 两条线段 p-q 与 c-d 的最短距离（欧氏距离）。
# 采用 Ericson 的最近点闭式解：
#   a=|u|^2, e=|v|^2, b=u·v, c=u·r, f=v·r, denom=a*e-b^2；
# 先求内部最近参数 s,t，再根据 t 越界回退到端点，最后处理退化（a/e 接近 0）。
# 距离用等价的边局部向量 t*v - s*u - r 计算，避免大坐标下的抵消误差。
@triton.jit
def segment_distance(px, py, pz, qx, qy, qz, cx, cy, cz, dx, dy, dz, eps):
    ux = qx - px
    uy = qy - py
    uz = qz - pz
    vx = dx - cx
    vy = dy - cy
    vz = dz - cz
    rx = px - cx
    ry = py - cy
    rz = pz - cz
    # u/v 为两线段方向，r 为从 c 指向 p 的偏移（r = p - c）；a,b,c,e,f 为闭式解所需的点积。
    a = dot(ux, uy, uz, ux, uy, uz)
    e = dot(vx, vy, vz, vx, vy, vz)
    f = dot(vx, vy, vz, rx, ry, rz)
    c = dot(ux, uy, uz, rx, ry, rz)
    b = dot(ux, uy, uz, vx, vy, vz)
    denom = diff_product(a, e, b, b)
    # 在 denom > 0 时先按内部解求 s 并 clamp 到 [0,1]，否则取 0。
    s = tl.where(denom > 0, tl.minimum(1.0, tl.maximum(0.0, diff_product(b, f, c, e) / denom)), 0.0)
    t = (b * s + f) / e
    # 若 t 越界，则固定对应端点并反解 s；最后 clamp t 并处理退化情形。
    s = tl.where(t < 0, tl.minimum(1.0, tl.maximum(0.0, -c / a)), tl.where(t > 1, tl.minimum(1.0, tl.maximum(0.0, (b - c) / a)), s))
    t = tl.minimum(1.0, tl.maximum(0.0, t))
    s = tl.where(e <= eps, tl.minimum(1.0, tl.maximum(0.0, -c / a)), s)
    s = tl.where(a <= eps, 0.0, s)
    t = tl.where(a <= eps, tl.minimum(1.0, tl.maximum(0.0, f / e)), t)
    t = tl.where(e <= eps, 0.0, t)
    # Edge-local coordinates avoid cancellation far from the origin.
    # 边局部坐标：代码计算 t*v - s*u - r，即 closest_on_AB - closest_on_CD 的相反数。
    x = tl.fma(t, vx, tl.fma(-s, ux, -rx))
    y = tl.fma(t, vy, tl.fma(-s, uy, -ry))
    z = tl.fma(t, vz, tl.fma(-s, uz, -rz))
    return tl.sqrt(dot(x, y, z, x, y, z))


# 点到线段的平方距离；投影参数 clamp 到 [0,1]，
# 退化线段（denom<=0）退化为到端点 a 的距离。
@triton.jit
def point_segment_sq(px, py, pz, ax, ay, az, bx, by, bz):
    dx = bx - ax
    dy = by - ay
    dz = bz - az
    denom = dot(dx, dy, dz, dx, dy, dz)
    t = tl.where(denom > 0, tl.minimum(1.0, tl.maximum(0.0, dot(px - ax, py - ay, pz - az, dx, dy, dz) / denom)), 0.0)
    x = px - tl.fma(t, dx, ax)
    y = py - tl.fma(t, dy, ay)
    z = pz - tl.fma(t, dz, az)
    return dot(x, y, z, x, y, z)


# 点到三角形的距离。用 n=u×v、area=|n|^2 求重心坐标 v,w，判断垂直投影是否
# 在三角形内部；在内部取垂直距离，否则取到三条边平方距离的最小值。
# valid 掩码只用于“是否需要算边距离”的快速判断，无效 lane 的结果由调用方丢弃。
@triton.jit
def triangle_distance(px, py, pz, ax, ay, az, bx, by, bz, cx, cy, cz, valid):
    ux = bx - ax
    uy = by - ay
    uz = bz - az
    vx = cx - ax
    vy = cy - ay
    vz = cz - az
    # 三角形两条边向量、法线与面积平方。
    nx = uy * vz - uz * vy
    ny = uz * vx - ux * vz
    nz = ux * vy - uy * vx
    area = dot(nx, ny, nz, nx, ny, nz)
    rx = px - ax
    ry = py - ay
    rz = pz - az
    v = dot(ry * vz - rz * vy, rz * vx - rx * vz, rx * vy - ry * vx, nx, ny, nz) / area
    w = dot(uy * rz - uz * ry, uz * rx - ux * rz, ux * ry - uy * rx, nx, ny, nz) / area
    # 重心坐标 v,w 与内部判定。
    inside = (area > 0) & (v >= 0) & (w >= 0) & (1.0 - v - w >= 0)
    x = px - (ax + v * ux + w * vx)
    y = py - (ay + v * uy + w * vy)
    z = pz - (az + v * uz + w * vz)
    best = tl.where(inside, dot(x, y, z, x, y, z), float("inf"))
    # 只有存在 valid 但投影落在三角形外的 lane 时，才额外计算三条边的距离（节省分支）。
    if tl.sum((valid & ~inside).to(tl.int32), 0) > 0:
        best = tl.minimum(best, point_segment_sq(px, py, pz, ax, ay, az, bx, by, bz))
        best = tl.minimum(best, point_segment_sq(px, py, pz, ax, ay, az, cx, cy, cz))
        best = tl.minimum(best, point_segment_sq(px, py, pz, bx, by, bz, cx, cy, cz))
    return tl.sqrt(best)


# 枚举查询 cell 的 27 个邻居，并合并为 18 段连续 x 区间：
# 每个 (y,z) 组合对应 x ∈ [cx-1, cx+1]，若跨越 64 边界则拆成两段（环绕）。
# seg 编码：y = cy + (seg//2 % 3) - 1，z = cz + (seg//6) - 1。
# 返回 (first, cumulative, total)：各段 CSR 起始、区间长度前缀和、候选总数。
# min_row 用于 EE 无向查询，把候选下界抬到当前行之后以跳过一半重复对。
@triton.jit
def _nearby_ranges(cx, cy, cz, offsets, min_row=0):
    # 27 neighbor cells packed into 18 contiguous x-ranges (with wrap-around).
    # 计算 27 邻居对应的 9 个 (y,z) 行，并把 x 方向可能环绕的三格拆成两段。
    start_x = (cx - 1) & 63
    seg = tl.arange(0, 32)
    y = (cy + (seg // 2 % 3) - 1) & 63
    z = (cz + (seg // 6) - 1) & 63
    base = z * 4096 + y * 64
    even = (seg & 1) == 0
    start = tl.where(even, start_x, 0)
    end = tl.where(even, tl.minimum(64, start_x + 3), tl.maximum(0, start_x + 3 - 64))
    # first/last 为该段在排序原语数组中的 CSR 区间；可选地用 min_row 抬高下界。
    first = tl.load(offsets + base + start, seg < 18, 0)
    last = tl.load(offsets + base + end, seg < 18, 0)
    if min_row is not None:
        first = tl.maximum(first, min_row)
    sizes = tl.maximum(last - first, 0)
    return first, tl.cumsum(sizes, 0), tl.sum(sizes, 0)


# 把扁平候选下标 index 映射回排序后的原语行号：
# 在 cumulative（18 段前缀和）上做固定 5 步二分找到所属段，
# 再返回该段 first + 段内偏移。
@triton.jit
def _nearby_rows(first, cumulative, index, B: tl.constexpr):
    # Binary search cumulative cell counts to map a flat candidate index to its sorted primitive row.
    group = tl.full((B,), 0, tl.int32)
    for shift in tl.static_range(4, -1, -1):
        probe = group + (1 << shift)
        boundary = tl.gather(cumulative, tl.minimum(probe - 1, 31), 0)
        group = tl.where((probe < 32) & (boundary <= index), probe, group)
    previous = tl.gather(cumulative, tl.maximum(group - 1, 0), 0)
    return tl.gather(first, group, 0) + index - tl.where(group > 0, previous, 0)


# 按顶点 id 从 X（行优先 (n,3)）读取三维坐标；mask 控制越界安全。
@triton.jit
def _load_point(X, vertex, mask):
    return (tl.load(X + vertex * 3, mask, 0.), tl.load(X + vertex * 3 + 1, mask, 0.),
            tl.load(X + vertex * 3 + 2, mask, 0.))


# 在过滤键的 CSR 区间 [start,end) 内二分查找 key=source*E+other。
# 若命中，说明该对属于需要排除的拓扑近邻，返回 ~match（保留未命中项）。
# keys 必须已排序；E 为目标原语数（即键编码的列数）。
@triton.jit
def _keep_unfiltered(keys, offsets, source, other, valid, E: tl.constexpr):
    start = tl.load(offsets + source)
    # 该源行对应的键区间为 [start, end)。
    end = tl.load(offsets + source + 1)
    key = source.to(tl.int64) * E + other
    lo = tl.full(other.shape, 0, tl.int32) + start
    hi = tl.full(other.shape, 0, tl.int32) + end
    span = end - start
    while span > 0:
        mid = (lo + hi) // 2
        value = tl.load(keys + mid, valid & (lo < hi), 0)
        lo = tl.where((lo < hi) & (value < key), mid + 1, lo)
        hi = tl.where(value >= key, mid, hi)
        span //= 2
    match = (lo < end) & (tl.load(keys + lo, valid & (lo < end), 0) == key)
    return valid & ~match


# 从打包坐标数组读取第 slot 个顶点、第 row 行的三维坐标（列主序：轴间跨 N）。
@triton.jit
def _packed_point(COORDS, slot: tl.constexpr, row, valid, N: tl.constexpr):
    base = COORDS + slot * 3 * N + row
    return (tl.load(base, valid, 0.0), tl.load(base + N, valid, 0.0), tl.load(base + 2 * N, valid, 0.0))


# 两个一维区间 [lo,hi] 与 [other_lo,other_hi] 的间隔：相交为 0，分离为正。
@triton.jit
def _bound_gap(lo, hi, other_lo, other_hi):
    return tl.maximum(tl.maximum(lo - other_hi, other_lo - hi), 0.0)


# VT/EE 窄相主 kernel：每个 program 处理一个源行（VT 为顶点，EE 为边）。
# 宽相：确定源 cell，枚举 27 邻居得到候选目标行的 CSR 区间。
# 逐块（B lane）处理候选：
#   1) 用打包坐标做 AABB 间隔粗剔除（间隔平方 < (radius+1e-6)^2）；
#   2) 读取目标顶点 id，排除共享顶点（VT：源点是三角形顶点；EE：两对无公共端点）；
#   3) 计算精确距离（triangle_distance / segment_distance）并与 radius 比较；
#   4) 可选地按过滤键排除拓扑近邻；
#   5) 用 cumsum 计算 lane 内写入位置，把目标 id 追加到 TARGETS 行（容量 CAP）。
# VT 源行就是顶点 id；EE 源行通过 ORDER 映射到原语，坐标从打包数组读取。
@triton.jit
def query_contacts(X, ORDER, KEYS, OFFSETS, VERTICES, COORDS, FILTERS, FILTER_OFFSETS, TARGETS, COUNTS,
                   CELL, radius, epsilon, N: tl.constexpr, CAP: tl.constexpr,
                   B: tl.constexpr, VERTEX_TRIANGLE: tl.constexpr, USE_FILTER: tl.constexpr):
    row = tl.program_id(0)
    lane = tl.arange(0, B)
    if VERTEX_TRIANGLE:
        source = row
        p = _load_point(X, source, True)
        cell = tl.load(CELL)
        cx = tl.floor(p[0] / cell).to(tl.int32)
        cy = tl.floor(p[1] / cell).to(tl.int32)
        cz = tl.floor(p[2] / cell).to(tl.int32)
    else:
        source = tl.load(ORDER + row)
        key = tl.load(KEYS + source)
        cx, cy, cz = key & 63, (key >> 6) & 63, (key >> 12) & 63
        a = tl.load(VERTICES + row)
        b = tl.load(VERTICES + N + row)
        p = _packed_point(COORDS, 0, row, True, N)
        q = _packed_point(COORDS, 1, row, True, N)
    # EE 无向对：下界取 row+1，保证每对只在较大行号一侧被报告一次。
    # For undirected EE, clamp range lower bounds to row + 1 to skip half of all candidates up front.
    first, cumulative, total = _nearby_ranges(cx, cy, cz, OFFSETS, 0 if VERTEX_TRIANGLE else row + 1)
    # r_aabb_sq 为粗剔除阈值平方；count 累计该源行的命中数（可能超过 CAP）。
    count = tl.full((), 0, tl.int32)
    r_aabb_sq = (radius + 1e-6) * (radius + 1e-6)
    # 按 B 个候选一块遍历，每块通过 _nearby_rows 还原目标行号。
    for chunk in range(0, total, B):
        index = chunk + lane
        other_row = _nearby_rows(first, cumulative, index, B)
        valid = index < total
        u = _packed_point(COORDS, 0, other_row, valid, N)
        v = _packed_point(COORDS, 1, other_row, valid, N)
        if VERTEX_TRIANGLE:
            w = _packed_point(COORDS, 2, other_row, valid, N)
        gaps = ()
        # 逐轴计算两个 AABB 的间隔。
        for axis in tl.static_range(3):
            if VERTEX_TRIANGLE:
                low = tl.minimum(u[axis], tl.minimum(v[axis], w[axis]))
                high = tl.maximum(u[axis], tl.maximum(v[axis], w[axis]))
                gap = _bound_gap(p[axis], p[axis], low, high)
            else:
                gap = _bound_gap(tl.minimum(p[axis], q[axis]), tl.maximum(p[axis], q[axis]),
                                 tl.minimum(u[axis], v[axis]), tl.maximum(u[axis], v[axis]))
            gaps += (gap,)
        # 按 AABB 间隔平方做粗剔除。
        valid &= dot(*gaps, *gaps) < r_aabb_sq
        if tl.sum(valid.to(tl.int32), 0) > 0:
            # 读取目标原语顶点 id，排除共享顶点（拓扑邻接）。
            c = tl.load(VERTICES + other_row, valid, 0)
            d = tl.load(VERTICES + N + other_row, valid, 0)
            if VERTEX_TRIANGLE:
                e = tl.load(VERTICES + 2 * N + other_row, valid, 0)
                valid &= (source != c) & (source != d) & (source != e)
            else:
                valid &= (a != c) & (a != d) & (b != c) & (b != d)
            if tl.sum(valid.to(tl.int32), 0) > 0:
            # 精确窄相距离。
                if VERTEX_TRIANGLE:
                    distance = triangle_distance(*p, *u, *v, *w, valid)
                else:
                    distance = segment_distance(*p, *q, *u, *v, epsilon)
                valid &= distance < radius
                n_hits = tl.sum(valid.to(tl.int32), 0)
                if n_hits > 0:
                    other = tl.load(ORDER + other_row, valid, 0)
                    # 过滤键命中表示该对是环内拓扑近邻，需要排除。
                    if USE_FILTER:
                        valid = _keep_unfiltered(FILTERS, FILTER_OFFSETS, source, other, valid, N)
                        n_hits = tl.sum(valid.to(tl.int32), 0)
                    if not USE_FILTER or n_hits > 0:
                        # lane 内前缀和给出写位置；写满 CAP 的命中被丢弃但计数仍增加。
                        rank = tl.cumsum(valid.to(tl.int32), 0) - 1
                        tl.store(TARGETS + source.to(tl.int64) * CAP + count + rank,
                                 other.to(TARGETS.dtype.element_ty), valid & (count + rank < CAP))
                        count += n_hits
    tl.store(COUNTS + source, count)


# 跨集合 EE kernel：源边来自 SRC_EDGES（如布料边），目标边来自排序后的网格
# （如大型碰撞体）。用源边中点定位 cell，其余流程与 query_contacts 的 EE 分支相同。
@triton.jit
def query_cross_edges(X, SRC_EDGES, ORDER, OFFSETS, VERTICES, COORDS, TARGETS, COUNTS,
                      CELL, radius, epsilon, N: tl.constexpr, CAP: tl.constexpr, B: tl.constexpr):
    source = tl.program_id(0)
    lane = tl.arange(0, B)
    # 读取源边两个端点的坐标。
    a = tl.load(SRC_EDGES + 2 * source)
    b = tl.load(SRC_EDGES + 2 * source + 1)
    p = _load_point(X, a, True)
    q = _load_point(X, b, True)
    # 读取 cell 尺寸；随后用源边中点确定所在 cell。
    cell = tl.load(CELL)
    cx = tl.floor((p[0] + q[0]) * 0.5 / cell).to(tl.int32)
    cy = tl.floor((p[1] + q[1]) * 0.5 / cell).to(tl.int32)
    cz = tl.floor((p[2] + q[2]) * 0.5 / cell).to(tl.int32)
    first, cumulative, total = _nearby_ranges(cx, cy, cz, OFFSETS)
    count = tl.full((), 0, tl.int32)
    r_aabb_sq = (radius + 1e-6) * (radius + 1e-6)
    # 预先计算源边 AABB 的三轴上下界，避免在内层循环重复求 min/max。
    plx, phx = tl.minimum(p[0], q[0]), tl.maximum(p[0], q[0])
    ply, phy = tl.minimum(p[1], q[1]), tl.maximum(p[1], q[1])
    plz, phz = tl.minimum(p[2], q[2]), tl.maximum(p[2], q[2])
    # 分块遍历候选目标边：AABB 粗剔除、共享顶点排除、精确距离判定与写入。
    for chunk in range(0, total, B):
        index = chunk + lane
        other_row = _nearby_rows(first, cumulative, index, B)
        valid = index < total
        u = _packed_point(COORDS, 0, other_row, valid, N)
        v = _packed_point(COORDS, 1, other_row, valid, N)
        gx = _bound_gap(plx, phx, tl.minimum(u[0], v[0]), tl.maximum(u[0], v[0]))
        gy = _bound_gap(ply, phy, tl.minimum(u[1], v[1]), tl.maximum(u[1], v[1]))
        gz = _bound_gap(plz, phz, tl.minimum(u[2], v[2]), tl.maximum(u[2], v[2]))
        valid &= dot(gx, gy, gz, gx, gy, gz) < r_aabb_sq
        if tl.sum(valid.to(tl.int32), 0) > 0:
            c = tl.load(VERTICES + other_row, valid, 0)
            d = tl.load(VERTICES + N + other_row, valid, 0)
            valid &= (a != c) & (a != d) & (b != c) & (b != d)
            if tl.sum(valid.to(tl.int32), 0) > 0:
                distance = segment_distance(*p, *q, *u, *v, epsilon)
                valid &= distance < radius
                n_hits = tl.sum(valid.to(tl.int32), 0)
                if n_hits > 0:
                    other = tl.load(ORDER + other_row, valid, 0)
                    rank = tl.cumsum(valid.to(tl.int32), 0) - 1
                    tl.store(TARGETS + source.to(tl.int64) * CAP + count + rank,
                             other.to(TARGETS.dtype.element_ty), valid & (count + rank < CAP))
                    count += n_hits
    tl.store(COUNTS + source, count)
