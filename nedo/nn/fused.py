"""Fused 4-stage Triton inference pipeline for LearnedOptimizer(width=96, depth=1).

Pipeline per solver iteration (batch size 1):
1. fused_reduce: mask pinned gradients and compute partial peak/square statistics for free-vertex RMS.
2. fused_encode: build normalized 9-channel node features, run input_encoder (9->96->96) + norm1.
3. fused_update: gather neighbor mean, run graph block (projection + norm2 + 96->384->96 GELU MLP)
                 + output_norm, accumulate fixed-point mean pool, and compute direction head.
4. fused_finish: run scale_head on pooled features, update log_scale, and scale direction -> update.
"""
import torch
import triton
import triton.language as tl
import triton.language.extra.cuda.libdevice as libdevice

from ..state import History

# 本模块用 Triton 把 LearnedOptimizer(width=96, depth=1) 的单次前向拆成 4 个融合内核，
# 推理时按 fused_reduce -> fused_encode -> fused_update -> fused_finish 的顺序流水执行，
# 减少逐算子的启动/显存开销。仅在已编译权重打包好的固定结构上工作。
# 硬编码隐藏维度：必须与 LearnedOptimizer(width=96) 的 width 一致。
WIDTH = 96
# float32 最小正规数，用于 RMS/除法处兜底，避免 0。
TINY = tl.constexpr(1.1754943508222875e-38)
# 1/sqrt(2)，用于 erf 形式的 GELU。
INV_SQRT2 = tl.constexpr(0.7071067811865476)
# 定点缩放因子 2**32：池化特征先乘该因子转 int64 再做 atomic_add，保证累加确定性。
POOL_SCALE = tl.constexpr(4294967296.0)  # 2**32 fixed-point for deterministic atomic_add
# 对数步长下界，与 network.MIN_LOG_SCALE 一致。
MIN_LOG_SCALE = tl.constexpr(-20.0)


# 从打包权重 W 中取出 [K,N] 子块。
# W 按 _pack_weight 排成 [输入维, 输出维] 行主序（OUT 为每行长度，即输出维）；
# k0/n0 为子块起点，K/N 为子块尺寸；行主序下标 = k*OUT + n。
@triton.jit
def _weights(W, k0, n0, OUT: tl.constexpr, K: tl.constexpr, N: tl.constexpr):
    k = k0 + tl.arange(0, K)
    n = n0 + tl.arange(0, N)
    return tl.load(W + k[:, None] * OUT + n[None, :])


# 计算一个线性层（不含激活）：输入被拆成 64+32 两段分别做 tl.dot 再累加。
# xa [BM,64]、xb [BM,32] 是同一批特征的两段（96 维）；W/B 为该层打包后的权重/偏置。
# n0 为输出起始列，OUT 为权重行跨度，N 为本块输出列数；返回 [BM,N]。
@triton.jit
def _linear(xa, xb, W, B, n0, OUT: tl.constexpr, N: tl.constexpr):
    acc = tl.dot(xa, _weights(W, 0, n0, OUT, 64, N), out_dtype=tl.float32)
    acc = tl.dot(xb, _weights(W, 64, n0, OUT, 32, N), acc, out_dtype=tl.float32)
    return acc + tl.load(B + n0 + tl.arange(0, N))[None, :]


# 对拆成 64+32 两段的 96 维特征做 LayerNorm（此处不含仿射参数）。
# 均值/方差在 64+32 共 96 维上统计，EPS 为数值稳定项；
# 返回归一化后的两段 (a,b)，仿射由调用方另行应用。
@triton.jit
def _normalize(a, b, EPS: tl.constexpr):
    mean = (tl.sum(a, 1) + tl.sum(b, 1)) * (1.0 / 96.0)
    a = a - mean[:, None]
    b = b - mean[:, None]
    variance = (tl.sum(a * a, 1) + tl.sum(b * b, 1)) * (1.0 / 96.0)
    scale = 1.0 / tl.sqrt(variance + EPS)
    return a * scale[:, None], b * scale[:, None]


# SiLU 激活：x * sigmoid(x)。
@triton.jit
def _silu(x):
    return x * tl.sigmoid(x)


# GELU（erf 精确形式）：0.5*x*(1+erf(x/sqrt(2)))。
@triton.jit
def _gelu(x):
    return 0.5 * x * (1.0 + libdevice.erf(x * INV_SQRT2))


# 第 1 阶段：把固定顶点（pinned）的梯度清零得到自由梯度 RAW，并按分段统计每个 program
# 负责行的峰值/归一化平方和/自由顶点数，供 fused_encode 合并出全局 RMS。
# 每个 program 处理 ROWS 行（行=顶点，每行 3 个通道）。
# G: 梯度 [N,3]；PIN: 0/1 标记 [N]；RAW: 输出自由梯度 [N,3]；
# STAT: 长度 3*PARTS 的分段统计；POOL: int64[128] 池化累加器（由 pid 0 清零）。
@triton.jit
def fused_reduce(G, PIN, RAW, STAT, POOL, N, PARTS: tl.constexpr, ROWS: tl.constexpr):
    pid = tl.program_id(0)
    # 本 program 的行区间与通道下标；第 4 列只作掩码占位（实际数据只有 3 列）。
    rows = pid * ROWS + tl.arange(0, ROWS)
    col = tl.arange(0, 4)
    valid = rows < N
    mask = valid[:, None] & (col < 3)[None, :]
    at = rows[:, None] * 3 + col[None, :]
    # free 标记未被固定的行；固定顶点的梯度被置 0 后写入 RAW。
    free = valid & (tl.load(PIN + rows, valid, 1) == 0)
    raw = tl.where(free[:, None], tl.load(G + at, mask, 0.0), 0.0)
    tl.store(RAW + at, raw, mask)
    # 峰值按“本 program 负责的行”求，而不是全局；encode 阶段会按分段峰值比例合并。
    peak = tl.max(tl.max(tl.abs(raw), 1), 0)
    scaled = raw / tl.where(peak > 0, peak, 1.0)
    # STAT 布局：[0,PARTS) 峰值；[PARTS,2*PARTS) 归一化平方和；[2*PARTS,3*PARTS) 自由顶点数。
    tl.store(STAT + pid, peak)
    tl.store(STAT + PARTS + pid, tl.sum(tl.sum(scaled * scaled, 1), 0))
    tl.store(STAT + 2 * PARTS + pid, tl.sum(free.to(tl.float32), 0))
    # 仅 pid 0 负责把池化累加器清零（int64 定点）。
    if pid == 0:
        tl.store(POOL + tl.arange(0, 128), tl.zeros((128,), tl.int64))


# 第 2 阶段：合并分段统计得到全局 RMS，构造 9 通道节点特征，并执行 input_encoder + norm1。
# RAW 为第 1 阶段的自由梯度；LG/LU 为历史梯度/更新；LS 为对数步长；PIN 为固定掩码；
# STAT 为分段统计；W1/B1、W2/B2 为编码器两层；GAMMA/BETA 为 norm1 的仿射参数。
# H0 保存 norm1 之前的编码器输出（图块残差基），V 保存 norm1 后的特征（消息传递输入）。
@triton.jit
def fused_encode(RAW, LG, LU, LS, PIN, STAT, W1, B1, W2, B2, GAMMA, BETA, H0, V, N, NPARTS,
                 PARTS: tl.constexpr, BM: tl.constexpr, EPS: tl.constexpr):
    # 读取分段统计；PARTS 是向上取整到 2 的幂的段数，超出真实段数 NPARTS 的部分掩码为 0。
    part = tl.arange(0, PARTS)
    peaks = tl.load(STAT + part, part < NPARTS, 0.0)
    squares = tl.load(STAT + PARTS + part, part < NPARTS, 0.0)
    free = tl.load(STAT + 2 * PARTS + part, part < NPARTS, 0.0)
    # 全局峰值与各段相对比例。squares 原本用各段自身峰值归一化，
    # 乘以 ratio^2=(seg_peak/global_peak)^2 后即还原为按全局峰值归一化的平方和。
    peak = tl.max(peaks, 0)
    ratio = peaks / tl.where(peak > 0, peak, 1.0)
    # 除以自由条目数（3*free，空集兜底为 1）得到均方，再乘回全局峰值得到 RMS。
    mean_square = tl.sum(squares * ratio * ratio, 0) / tl.maximum(3.0 * tl.sum(free, 0), 1.0)
    rms = tl.maximum(peak * tl.sqrt(tl.maximum(mean_square, TINY)), TINY)

    # 每个 program 处理 BM 行；列 0..15 中：
    #   0..2 -> 当前自由梯度（RAW）
    #   3..5 -> 上一步梯度（LG，at-3 索引到相同的 [N,3] 布局）
    #   6..8 -> 上一步更新（LU，at-6）
    # 其余列仅作 padding。
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    col = tl.arange(0, 16)
    valid = (rows < N)[:, None]
    at = rows[:, None] * 3 + col[None, :]
    is_update = (col >= 6) & (col < 9)
    x = tl.load(RAW + at, valid & (col < 3)[None, :], 0.0)
    x += tl.load(LG + at - 3, valid & ((col >= 3) & (col < 6))[None, :], 0.0)
    x += tl.load(LU + at - 6, valid & is_update[None, :], 0.0)
    # 固定顶点：当前梯度已在上阶段清零，这里再清零历史通道（列>=3）。
    pinned = tl.load(PIN + rows, rows < N, 1) != 0
    x = tl.where(pinned[:, None] & (col >= 3)[None, :], 0.0, x)
    # 各列除以对应尺度：前 6 列（梯度类）除以 RMS，后 3 列（更新）除以步长 exp(log_scale)。
    step = tl.maximum(tl.exp(tl.load(LS + col - 6, is_update, 0.0)), TINY)
    x = x / tl.where(col < 6, rms, step)[None, :]
    # 与 PyTorch 的 soft_clip 一致：10*tanh(x/10)，再转成计算 dtype（fp16）。
    dtype = W1.dtype.element_ty
    f = (10.0 * libdevice.tanh(x * 0.1)).to(dtype)

    # input_encoder 第一层 9->96：输入维补到 16 行，输出拆成 64+32 两段分别计算；
    # 激活为 SiLU，结果存成计算 dtype（fp16）。
    w = _weights(W1, 0, 0, 96, 16, 64)
    xa = _silu(tl.dot(f, w, out_dtype=tl.float32) + tl.load(B1 + tl.arange(0, 64))[None, :]).to(dtype)
    w = _weights(W1, 0, 64, 96, 16, 32)
    xb = _silu(tl.dot(f, w, out_dtype=tl.float32) + tl.load(B1 + 64 + tl.arange(0, 32))[None, :]).to(dtype)
    # input_encoder 第二层 96->96：得到 ha/hb。此时还没过 norm1，
    # 先把它们写入 H0，作为后续图块的残差基。
    ha = _linear(xa, xb, W2, B2, 0, 96, 64)
    hb = _linear(xa, xb, W2, B2, 64, 96, 32)
    ca = tl.arange(0, 64)
    cb = 64 + tl.arange(0, 32)
    tl.store(H0 + rows[:, None] * 96 + ca[None, :], ha.to(H0.dtype.element_ty))
    tl.store(H0 + rows[:, None] * 96 + cb[None, :], hb.to(H0.dtype.element_ty))
    # 对两段做 LayerNorm（EPS），再应用 norm1 的 GAMMA/BETA；结果写入 V 供消息传递使用。
    ha, hb = _normalize(ha, hb, EPS)
    ha = ha * tl.load(GAMMA + ca)[None, :] + tl.load(BETA + ca)[None, :]
    hb = hb * tl.load(GAMMA + cb)[None, :] + tl.load(BETA + cb)[None, :]
    tl.store(V + rows[:, None] * 96 + ca[None, :], ha.to(V.dtype.element_ty))
    tl.store(V + rows[:, None] * 96 + cb[None, :], hb.to(V.dtype.element_ty))


# 第 3 阶段：执行图块的消息传递与残差 MLP，随后做 output_norm、池化累加和方向头。
# 对每个行块：mean = 邻居 V 的均值；x = H0 + projection(mean)；x = x + MLP(norm2(x))。
# V: norm1 输出；NEIGHBORS: SoA 邻居表（[degree, PADDED]）；BLOCK_DEGREE: 每块实际使用的最大槽数；
# INV_DEGREE: 每个顶点的 1/度；H0: 编码器输出（残差基）；P/BP、W3/B3、W4/B4、D1/BD1、D2/BD2 为各层参数。
@triton.jit
def fused_update(V, NEIGHBORS, BLOCK_DEGREE, INV_DEGREE, H0, P, BP, W3, B3, W4, B4, D1, BD1, D2, BD2, POOL, DIRECTION, N,
                 PADDED: tl.constexpr, BM: tl.constexpr, EPS: tl.constexpr):
    pid = tl.program_id(0)
    rows = pid * BM + tl.arange(0, BM)
    ca = tl.arange(0, 64)
    cb = 64 + tl.arange(0, 32)
    dtype = W3.dtype.element_ty

    # 在 BLOCK_DEGREE 指定的槽数内遍历邻居（超过该块最大度的填充槽直接跳过）。
    ma = tl.zeros((BM, 64), tl.float32)
    mb = tl.zeros((BM, 32), tl.float32)
    deg_limit = tl.load(BLOCK_DEGREE + pid)
    for slot in range(deg_limit):
        source = tl.load(NEIGHBORS + slot * PADDED + rows)
        ma += tl.load(V + source[:, None] * 96 + ca[None, :]).to(tl.float32)
        mb += tl.load(V + source[:, None] * 96 + cb[None, :]).to(tl.float32)
    # 除以顶点度得到邻居均值；padded 行的度在初始化时置 1，避免除零。
    inverse = tl.load(INV_DEGREE + rows)[:, None]
    ma *= inverse
    mb *= inverse
    # 残差基 ra/rb 取自 H0（编码器输出），加上邻居均值的线性投影（图卷积）。
    ra = tl.load(H0 + rows[:, None] * 96 + ca[None, :]).to(tl.float32)
    rb = tl.load(H0 + rows[:, None] * 96 + cb[None, :]).to(tl.float32)
    pa = ma.to(dtype)
    pb = mb.to(dtype)
    ra += _linear(pa, pb, P, BP, 0, 96, 64)
    rb += _linear(pa, pb, P, BP, 64, 96, 32)
    # 对投影后的特征做 norm2，得到 MLP 的输入。
    xa, xb = _normalize(ra, rb, EPS)
    xa = xa.to(dtype)
    xb = xb.to(dtype)

    # MLP：隐层宽 4*96=384，按 6 个 64 列块计算：每块先线性层 + GELU（W3/B3），
    # 再用该块的隐层结果右乘 W4 对应的 64 行累加到输出（W4 形状 [384,96]）。
    # 这样把一次大矩阵乘拆成 6 次，控制单次 tl.dot 的规模。
    ha = tl.zeros((BM, 64), tl.float32)
    hb = tl.zeros((BM, 32), tl.float32)
    for chunk in range(6):
        t = _gelu(_linear(xa, xb, W3, B3, chunk * 64, 384, 64)).to(dtype)
        ha = tl.dot(t, _weights(W4, chunk * 64, 0, 96, 64, 64), ha, out_dtype=tl.float32)
        hb = tl.dot(t, _weights(W4, chunk * 64, 64, 96, 64, 32), hb, out_dtype=tl.float32)
    # 加上输出偏置 B4，并加回残差 ra/rb（即 norm2 之前的 x）。
    ha += tl.load(B4 + ca)[None, :] + ra
    hb += tl.load(B4 + cb)[None, :] + rb

    # output_norm：对图块输出再做一次无仿射归一化；output_norm 的仿射已折叠进方向头/步长头。
    ha, hb = _normalize(ha, hb, EPS)
    # 只累加有效行（padded 行置 0）；先乘 POOL_SCALE 转 int64 再 atomic_add，
    # 保证多 program 并发累加的结果确定。
    keep = (rows < N)[:, None]
    tl.atomic_add(POOL + ca, (tl.sum(tl.where(keep, ha, 0.0), 0) * POOL_SCALE).to(tl.int64))
    tl.atomic_add(POOL + cb, (tl.sum(tl.where(keep, hb, 0.0), 0) * POOL_SCALE).to(tl.int64))
    # 方向头：D1/BD1（已折叠 output_norm 的仿射）+ SiLU，再由 D2 输出 3 维并 tanh 到 (-1,1)。
    # DIRECTION 缓冲区为 [padded,4]；写入所有行（含 padded）的前 4 列，仅 rows<N 的方向会在 fused_finish 中被使用（有效为前 3 列）。
    xa = ha.to(dtype)
    xb = hb.to(dtype)
    ua = _silu(_linear(xa, xb, D1, BD1, 0, 96, 64)).to(dtype)
    ub = _silu(_linear(xa, xb, D1, BD1, 64, 96, 32)).to(dtype)
    direction = libdevice.tanh(_linear(ua, ub, D2, BD2, 0, 16, 16))
    dcol = tl.arange(0, 16)
    tl.store(DIRECTION + rows[:, None] * 4 + dcol[None, :], direction, mask=(dcol < 4)[None, :])


# 第 4 阶段：对池化特征执行 scale_head，更新对数步长，并按新步长缩放方向得到最终更新。
# POOL 为第 3 阶段 int64 定点累加；DIRECTION 为每顶点方向；LS 为旧 log_scale；
# S1/BS1、S2/BS2 为步长头两层参数；UPDATE 与 LS_NEW 为输出。
@triton.jit
def fused_finish(POOL, DIRECTION, LS, S1, BS1, S2, BS2, UPDATE, LS_NEW, N, ROWS: tl.constexpr):
    # 反量化定点池化并除以顶点数 N，得到均值特征（128 维，有效部分为 96）。
    k = tl.arange(0, 128)
    pooled = tl.load(POOL + k).to(tl.float32) * (1.0 / POOL_SCALE) / N
    # scale_head 第一层 128->128（S1 已按 128x128 补齐）+ SiLU；
    # 第二层 128->4（有效 3 列）得到 log_scale 的原始增量。
    y = _silu(tl.sum(pooled[:, None] * tl.load(S1 + k[:, None] * 128 + k[None, :]), 0) + tl.load(BS1 + k))
    col = tl.arange(0, 4)
    z = tl.sum(y[:, None] * tl.load(S2 + k[:, None] * 4 + col[None, :]), 0) + tl.load(BS2 + col)
    # 与 PyTorch 的 2*tanh(z/2)-1 一致，累加到旧 log_scale 后钳制下界；只保留前 3 列。
    log_scale = tl.maximum(tl.load(LS + col, col < 3, 0.0) + (2.0 * libdevice.tanh(z * 0.5) - 1.0), MIN_LOG_SCALE)
    pid = tl.program_id(0)
    # 仅 pid 0 写出新的 log_scale（3 维）。
    if pid == 0:
        tl.store(LS_NEW + col, log_scale, col < 3)
    # 每个 program 处理 ROWS 行；读取方向并按 exp(log_scale) 逐通道缩放，写入 [N,3] 更新。
    rows = pid * ROWS + tl.arange(0, ROWS)
    mask = (rows < N)[:, None] & (col < 3)[None, :]
    direction = tl.load(DIRECTION + rows[:, None] * 4 + col[None, :], mask, 0.0)
    tl.store(UPDATE + rows[:, None] * 3 + col[None, :], tl.exp(log_scale)[None, :] * direction, mask)


# 把 nn.Linear 的权重打包成 _weights/_linear 期望的 [输入维, 输出维] 行主序布局。
# 先在 double 下转置（[in,out]），可选 scale 按输入维逐行缩放（用于把前置 LayerNorm 的
# gamma 折叠进权重：gamma[:,None]*W）；再用 rows/columns 向右下补零到指定尺寸。
# 结果转为 out_dtype（默认 fp16）并保证连续。
def _pack_weight(linear, device, *, columns=None, rows=None, scale=None, out_dtype=torch.float16):
    w = linear.weight.detach().double().T
    if scale is not None:
        w = scale.detach().double()[:, None] * w
    out = torch.zeros(rows or w.shape[0], columns or w.shape[1], dtype=torch.float64, device=device)
    out[:w.shape[0], :w.shape[1]] = w
    return out.to(out_dtype).contiguous()


# 把 nn.Linear 偏置打包成定长 float32 向量。
# norm 非空时把前置 LayerNorm 的 beta 折叠进偏置：b' = b + beta @ W^T
# （对应输入 x' = gamma*z + beta 时 W x' = W gamma z + W beta）。
# size 用于补零到指定长度。
def _pack_bias(linear, device, *, size=None, norm=None):
    b = linear.bias.detach().double()
    if norm is not None:
        b = b + norm.bias.detach().double() @ linear.weight.detach().double().T
    out = torch.zeros(size or len(b), dtype=torch.float64, device=device)
    out[:len(b)] = b
    return out.float()


# Triton 融合推理优化器：只支持 width=96、depth=1，且要求 batch size 为 1。
# 初始化时把 PyTorch 网络各层权重打包成扁平 fp16/fp32 张量（norm2 与 output_norm 的仿射折叠进权重/偏置，norm1 的仿射单独保留为 fp32），
# 并建立邻居表、统计缓冲等 GPU 常驻内存；__call__ 中按 4 个内核的顺序完成一次前向。
class FusedOptimizer:
    """Fused FP16 Triton inference kernel for LearnedOptimizer(width=96, depth=1)."""

    # 判断给定网络是否满足融合内核的硬编码约束（宽度 96、深度 1）。
    @staticmethod
    def supports(network) -> bool:
        return network.width == WIDTH and network.depth == 1

    # 根据已训练网络和网格图做一次性初始化：校验约束、打包权重、构建邻居表与工作缓冲。
    # graph 只需提供 row_ptr/neighbors（MeshGraph 的 CSR 数据），vertices 为顶点数。
    def __init__(self, network, graph, vertices):
        device = graph.row_ptr.device
        if not self.supports(network):
            raise ValueError("fused inference requires width=96 and depth=1")
        # 按顶点数选择每个 program 的行数与 warp 数（推测为占用率经验值）：
        # 小网格 32 行/2 warps，大网格 64 行/4 warps。
        block, warps = (32, 2) if vertices < 12000 else (64, 4)
        self.vertices = vertices
        self.block = block
        self.warps = warps
        # 把顶点数向上补齐到 block 的整数倍；padded 行仍会参与计算并写入按 padded 分配的 H0/V/DIRECTION，但其池化贡献由 fused_update 的 keep 掩码排除，缺失邻居槽位读取哨兵行 V[padded]（恒为 0）。
        padded = triton.cdiv(vertices, block) * block

        # 取出 PyTorch 网络各层引用，后续打包成内核参数。
        encoder = network.input_encoder
        block0 = network.blocks[0]
        mlp = block0.mlp
        direction = network.direction_head
        scale = network.scale_head
        norm1 = block0.norm1
        norm2 = block0.norm2
        out_norm = network.output_norm

        self.eps = norm1.eps
        # 输入编码器：第一层输入 9 维，补齐到 16 行；第二层 96->96。
        self.w1 = _pack_weight(encoder[0], device, rows=16)
        self.b1 = _pack_bias(encoder[0], device)
        self.w2 = _pack_weight(encoder[2], device)
        self.b2 = _pack_bias(encoder[2], device)
        # norm1 的仿射参数单独保留为 fp32（内核里显式乘加）。
        self.gamma = norm1.weight.detach().float().clone()
        self.beta = norm1.bias.detach().float().clone()
        # 图块的邻居均值投影层。
        self.p = _pack_weight(block0.projection, device)
        self.bp = _pack_bias(block0.projection, device)
        # MLP 第一层把 norm2 的 gamma/beta 折叠进 W3/B3；第二层为普通 384->96。
        self.w3 = _pack_weight(mlp[0], device, scale=norm2.weight)
        self.b3 = _pack_bias(mlp[0], device, norm=norm2)
        self.w4 = _pack_weight(mlp[2], device)
        self.b4 = _pack_bias(mlp[2], device)
        # 方向头第一层把 output_norm 的仿射折叠进来；第二层 96->3，按 16 列补齐以匹配内核 N=16。
        self.d1 = _pack_weight(direction[0], device, scale=out_norm.weight)
        self.bd1 = _pack_bias(direction[0], device, norm=out_norm)
        self.d2 = _pack_weight(direction[2], device, columns=16)
        self.bd2 = _pack_bias(direction[2], device, size=16)
        # 步长头同样折叠 output_norm，并把 S1 补到 128x128、S2 补到 128x4（fp32）。
        self.s1 = _pack_weight(scale[0], device, columns=128, rows=128, scale=out_norm.weight, out_dtype=torch.float32)
        self.bs1 = _pack_bias(scale[0], device, size=128, norm=out_norm)
        self.s2 = _pack_weight(scale[2], device, columns=4, rows=128, out_dtype=torch.float32)
        self.bs2 = _pack_bias(scale[2], device, size=4)

        self.padded = padded
        # counts[i] 为顶点 i 的入度（邻居数）。
        counts = graph.row_ptr[1:] - graph.row_ptr[:-1]
        degree = max(int(counts.max()), 1)
        # Coalesced SoA neighbor table (degree, padded) + per-block max degree to skip padded slots.
        # neighbors[slot, dest] = source：同一槽位对所有目标顶点连续寻址，便于 GPU 合并访问；
        # 不存在的槽位填哨兵值 padded（访问 V 的哨兵行，恒为 0）。
        self.neighbors = torch.full((degree, padded), padded, dtype=torch.int32, device=device)
        rows = torch.repeat_interleave(torch.arange(vertices, device=device), counts)
        slots = torch.arange(len(rows), device=device) - graph.row_ptr[rows]
        self.neighbors[slots, rows] = graph.neighbors.to(torch.int32)
        # 每个 block 的最大度，供内核决定邻居槽循环上限；至少为 1。
        padded_counts = torch.zeros(padded, dtype=torch.int32, device=device)
        padded_counts[:vertices] = counts.to(torch.int32)
        self.block_degree = padded_counts.view(-1, block).amax(dim=1).clamp_min(1).contiguous()
        # 每个顶点的 1/度；padded 行保持 1 以避免除零。
        self.inverse_degree = torch.ones(padded, device=device)
        self.inverse_degree[:vertices] = 1 / counts.clamp_min(1)

        # 第 1 阶段的分段规模：每段行数（至少 64、取 2 的幂），段数与补到 2 的幂的段数。
        self.stat_rows = max(64, triton.next_power_of_2(triton.cdiv(vertices, 256)))
        self.parts = triton.cdiv(vertices, self.stat_rows)
        self.parts_padded = triton.next_power_of_2(self.parts)
        # 分段统计缓冲（峰值/平方和/自由数）及常驻工作张量。
        self.stat = torch.zeros(3 * self.parts_padded, device=device)
        self.h0 = torch.zeros(padded, WIDTH, dtype=torch.float16, device=device)
        # Extra zero row at index `padded` acts as a sentinel for padded neighbor slots.
        # V 多留一行哨兵（索引 padded），用于吸收越界邻居读取，恒为 0。
        self.v = torch.zeros(padded + 1, WIDTH, dtype=torch.float16, device=device)
        self.pool = torch.zeros(128, dtype=torch.int64, device=device)
        self.direction = torch.zeros(padded, 4, device=device)

    # 执行一次融合前向，语义等价于 LearnedOptimizer.forward（batch=1）。
    # gradient [1,V,3]、pinned [V]、graph 为网格图；history.log_scale 形状 [1,1,3]。
    # 返回 (每顶点更新 [1,V,3], 新 History)；内核把 [1,V,3] 视为扁平的 [V,3] 处理。
    def __call__(self, *, gradient, history, pinned, graph):
        if gradient.shape[0] != 1:
            raise ValueError(f"fused inference requires batch size 1, got {gradient.shape[0]}")
        n = self.vertices
        # 输出缓冲：raw 为自由梯度（新 History 的 last_gradient），update/log_scale 为本步结果。
        raw = torch.empty_like(gradient)
        update = torch.empty_like(gradient)
        log_scale = torch.empty_like(history.log_scale)
        # 布尔掩码按 uint8 传入内核以便比较。
        pinned_u8 = pinned.view(torch.uint8)
        # 阶段 1：清零固定点梯度并写分段统计；每个 program 处理 stat_rows 行。
        fused_reduce[(self.parts,)](
            gradient, pinned_u8, raw, self.stat, self.pool, n, self.parts_padded,
            self.stat_rows, num_warps=4)
        # 阶段 2：合并统计、构造特征、input_encoder + norm1；每 program 处理 block 行。
        fused_encode[(triton.cdiv(n, self.block),)](
            raw, history.last_gradient, history.last_update, history.log_scale, pinned_u8, self.stat,
            self.w1, self.b1, self.w2, self.b2, self.gamma, self.beta, self.h0, self.v, n, self.parts,
            self.parts_padded, self.block, self.eps, num_warps=self.warps, num_stages=1)
        # 阶段 3：图块消息传递 + output_norm + 池化 + 方向头。
        fused_update[(triton.cdiv(n, self.block),)](
            self.v, self.neighbors, self.block_degree, self.inverse_degree, self.h0, self.p, self.bp,
            self.w3, self.b3, self.w4, self.b4, self.d1, self.bd1, self.d2, self.bd2, self.pool, self.direction, n,
            self.padded, self.block, self.eps, num_warps=self.warps, num_stages=1)
        # 阶段 4：scale_head 更新 log_scale，并按步长缩放方向写入 update；每 program 512 行。
        fused_finish[(triton.cdiv(n, 512),)](
            self.pool, self.direction, history.log_scale, self.s1, self.bs1, self.s2, self.bs2,
            update, log_scale, n, 512, num_warps=4)
        return update, History(raw, update, log_scale)
