from dataclasses import dataclass
import math

import torch
from torch import nn

from ..state import History

# 本模块实现学习优化器网络：输入每个顶点的 9 通道特征（当前梯度、上一步梯度、上一步更新），
# 经网格图消息传递块编码后，分别预测每顶点更新方向（3 通道）与全局自适应步长（3 通道）。
# 同时提供普通 [B,V,3] 前向（forward；当前调用均为 B=1）与按“节点分段”打包的路径（forward_packed）。
# nedo/nn/fused.py 是 width=96、depth=1 时对本网络前向的 Triton 融合等价实现。
# 对数步长下界，避免步长下溢为 0。
MIN_LOG_SCALE = -20.0


# 软裁剪：10*tanh(x/10)，把数值平滑压到 (-10, 10) 区间，抑制极端梯度。
def soft_clip(value: torch.Tensor) -> torch.Tensor:
    return 10.0 * torch.tanh(value / 10.0)


# 计算每个样本在“未被固定”的顶点上的梯度 RMS，形状 [B,1,1]。
# 做法：先按样本求全局绝对值峰值，用其归一化后再统计平方均值，最后乘回峰值。
# value [B,V,D]（需已在 pinned 处置零）；pinned [V] 为固定掩码；分母为自由顶点数 * D（通道数）。
def free_rms(value: torch.Tensor, pinned: torch.Tensor) -> torch.Tensor:
    peak = value.abs().amax(dim=(1, 2), keepdim=True)
    scaled = value / torch.where(peak > 0, peak, torch.ones_like(peak))
    count = ((~pinned).sum() * value.shape[-1]).clamp_min(1)
    mean_square = scaled.square().sum(dim=(1, 2), keepdim=True) / count
    tiny = torch.finfo(value.dtype).tiny
    return (peak * mean_square.clamp_min(tiny).sqrt()).clamp_min(tiny)


# 拼接 9 通道节点特征（各 3 通道）：当前梯度的归一化值、上一步梯度的归一化值、
# 上一步更新的归一化值；后两者在固定顶点处置 0。mask 为可广播到 [...,V or M,3] 的布尔掩码。
# 当前梯度与前一步梯度都用 gradient_rms 归一化，上一步更新用 update_scale（=exp(log_scale)）归一化。
def feature_channels(raw_gradient, history, mask, gradient_rms, update_scale):
    return torch.cat((
        soft_clip(raw_gradient / gradient_rms),
        soft_clip(history.last_gradient.masked_fill(mask, 0) / gradient_rms),
        soft_clip(history.last_update.masked_fill(mask, 0) / update_scale),
    ), dim=-1)


# 为普通批处理路径生成节点特征。
# gradient [B,V,3]，pinned [V]；返回 (特征 [B,V,9], 置零固定点后的原始梯度 [B,V,3])。
# 固定顶点的当前梯度被置 0，RMS 只在自由顶点上统计。
def node_features(
    *, gradient: torch.Tensor, history: History, pinned: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    mask = pinned[None, :, None]
    raw_gradient = gradient.detach().masked_fill(mask, 0)
    gradient_rms = free_rms(raw_gradient, pinned)
    tiny = torch.finfo(history.last_update.dtype).tiny
    update_scale = history.log_scale.exp().clamp_min(tiny)
    return feature_channels(raw_gradient, history, mask, gradient_rms, update_scale), raw_gradient


# 打包路径的节点特征生成，用于多个节点共享/分段存储的稀疏表示。
# gradient [M,3] 是 M 个条目（按节点分段排列）；pinned [M]；
# lengths [K] 为每个节点的条目数；node_ids [M] 为每个条目所属的节点编号。
# 通过 segment_reduce 按节点求峰值/自由数/平方和，再广播回 M 个条目；返回 ([M,9], [M,3])。
def packed_node_features(*, gradient, history, pinned, lengths, node_ids):
    # 固定点掩码扩一维为 [M,1]，便于广播清零/屏蔽 xyz 三个分量。
    mask = pinned[:, None]
    # 当前物理梯度脱离计算图（特征输入不需要反传），并把固定点处的梯度置 0。
    raw_gradient = gradient.detach().masked_fill(mask, 0)
    # 当前 dtype 的最小正正规数，用于后续除零/开方保护。
    tiny = torch.finfo(raw_gradient.dtype).tiny
    # 每个顶点三个分量取绝对值最大值 [M]，再按 episode 分段取最大，得到每段梯度峰值 [K]。
    peak = torch.segment_reduce(raw_gradient.abs().amax(-1), "max", lengths=lengths, unsafe=True)
    # 用每段峰值把梯度缩放到大致 [-1,1]（峰值为 0 时用 1 避免除零），并广播回各顶点 [M,3]。
    scaled = raw_gradient / torch.where(peak > 0, peak, 1.0)[node_ids, None]
    # 统计每段未被固定（自由）的顶点数 [K]。
    free_count = torch.segment_reduce((~pinned).to(raw_gradient.dtype), "sum", lengths=lengths, unsafe=True)
    # 每段自由顶点对应的总坐标分量数（×3），下限 1 防止全固定时除以 0。
    count = (free_count * 3).clamp_min(1)
    # 归一化梯度的平方和为每段均方值：固定点 raw_gradient=0 不贡献分子，分母只用自由分量数。
    mean_square = torch.segment_reduce(scaled.square().sum(-1), "sum", lengths=lengths, unsafe=True) / count
    # 乘回峰值还原为原始梯度在自由分量上的 RMS，再广播到每个顶点 [M,1]，供特征归一化使用。
    gradient_rms = (peak * mean_square.clamp_min(tiny).sqrt()).clamp_min(tiny)[node_ids, None]
    # 将每段对数步长取指数并限制下限，按 vertex/episode 归属广播为每顶点三个轴的步长 [M,3]。
    update_scale = history.log_scale.exp().clamp_min(tiny).squeeze(1)[node_ids]
    # 拼接 9 通道特征：[当前梯度/RMS, 上一步梯度/RMS, 上一步更新/步长]，并返回置零固定点后的原始梯度。
    return feature_channels(raw_gradient, history, mask, gradient_rms, update_scale), raw_gradient


# 网格图，采用 CSR 风格表示：neighbors 为按目标顶点分组的源顶点列表，
# row_ptr 为长度 V+1 的偏移（row_ptr[i]:row_ptr[i+1] 是顶点 i 的邻居）。
@dataclass(frozen=True)
class MeshGraph:
    # 邻居源顶点编号 [E]（按目标顶点连续分组）。
    neighbors: torch.Tensor
    # CSR 行偏移 [V+1]。
    row_ptr: torch.Tensor

    # 由边集合构建图。edges 为 (sources, destinations) 二元组；
    # 按 destination 稳定排序得到分组邻居，bincount 得到每个顶点的入度，再 cumsum 成 row_ptr。
    @classmethod
    def build(cls, edges: torch.Tensor, vertices: int) -> "MeshGraph":
        sources, destinations = edges
        neighbors = sources[destinations.argsort(stable=True)]
        counts = torch.bincount(destinations, minlength=vertices)
        row_ptr = torch.cat((counts.new_zeros(1), counts.cumsum(0)))
        return cls(neighbors, row_ptr)

    # 计算每个顶点的邻居均值。values 必须为二维 [V,D]；带前导维时 flatten(1) 会把批维当 embedding 表，通常会越界。
    # 借助 embedding_bag 的 "mean" 模式按 row_ptr 分段求平均（自动按度数归一化）；
    # 结果保持 values 的 dtype 与形状。
    def neighbor_mean(self, values):
        mean = torch.nn.functional.embedding_bag(
            self.neighbors, values.flatten(1).float(), self.row_ptr,
            mode="mean", include_last_offset=True)
        return mean.to(values.dtype).reshape_as(values)


# 只修改反传的自定义算子：前向恒等，反传时把梯度按样本（保留第 0 维）重新缩放。
# 具体做法：先除以该样本梯度的绝对峰值，再除以缩放后的 L2 范数，
# 使送给上游的方向梯度具有受控的尺度（用于稳定方向/步长头的训练）。
class NormalizeBackward(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value: torch.Tensor) -> torch.Tensor:
        return value

    @staticmethod
    def backward(ctx, gradient: torch.Tensor) -> tuple[torch.Tensor]:
        dims = tuple(range(1, gradient.ndim))
        peak = gradient.abs().amax(dim=dims, keepdim=True)
        scaled = gradient / torch.where(peak > 0, peak, torch.ones_like(peak))
        norm = scaled.square().sum(dim=dims, keepdim=True).sqrt()
        return (scaled / torch.where(norm > 0, norm, torch.ones_like(norm)),)


# NormalizeBackward 的打包版本：按 lengths/node_ids 指定的节点分段做同样的反传缩放。
# 前向恒等；反向先按分段绝对峰值归一化，再按分段 L2 范数归一化，并广播回每个条目。
class NormalizePackedBackward(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value, lengths, node_ids):
        ctx.save_for_backward(lengths, node_ids)
        return value

    @staticmethod
    def backward(ctx, gradient):
        lengths, node_ids = ctx.saved_tensors
        peak = torch.segment_reduce(gradient.abs().amax(-1), "max", lengths=lengths, unsafe=True)
        scaled = gradient / torch.where(peak > 0, peak, 1.0)[node_ids, None]
        norm = torch.segment_reduce(scaled.square().sum(-1), "sum", lengths=lengths, unsafe=True).sqrt()
        return scaled / torch.where(norm > 0, norm, 1.0)[node_ids, None], None, None


# 一个图消息传递块：用邻居均值做一次图卷积式更新，再过一个残差 MLP。
# 结构：x <- x + projection(mean_{neighbors}(norm1(x)))，随后 x <- x + mlp(norm2(x))。
class MeanGraphBlock(nn.Module):
    # width 为隐藏通道数；MLP 隐层为 4*width。
    def __init__(self, width: int):
        super().__init__()
        self.norm1 = nn.LayerNorm(width)
        self.projection = nn.Linear(width, width)
        self.norm2 = nn.LayerNorm(width)
        self.mlp = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width))

    # x [V,width]（graph 的顶点数须与 x 第 0 维一致），graph 提供邻居结构；返回同形状特征。
    def forward(self, x: torch.Tensor, graph: MeshGraph) -> torch.Tensor:
        mean = graph.neighbor_mean(self.norm1(x))
        x = x + self.projection(mean)
        return x + self.mlp(self.norm2(x))


class LearnedOptimizer(nn.Module):
    """Graph neural optimizer predicting per-vertex updates and adaptive log step scales."""

    # width：隐藏通道数；depth：图块层数；initial_scale：初始步长（History 内部存 log(initial_scale)）。
    # 输入编码器把 9 通道节点特征映射到 width；direction_head 输出每顶点 3 通道方向；
    # scale_head 输出每样本 3 通道步长控制量。
    def __init__(self, width: int = 96, depth: int = 1, initial_scale: float = 1e-4):
        super().__init__()
        self.width = width
        self.depth = depth
        self.initial_scale = initial_scale
        self.input_encoder = nn.Sequential(nn.Linear(9, width), nn.SiLU(), nn.Linear(width, width))
        self.blocks = nn.ModuleList(MeanGraphBlock(width) for _ in range(depth))
        self.output_norm = nn.LayerNorm(width)
        self.direction_head = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 3))
        self.scale_head = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 3))
        # 初始化：方向头最后一层置零，训练初期方向输出为 0；
        # 步长头最后一层权重置零、偏置设为 log(3.0)，训练初期步长控制量是常量。
        nn.init.zeros_(self.direction_head[-1].weight)
        nn.init.zeros_(self.direction_head[-1].bias)
        nn.init.zeros_(self.scale_head[-1].weight)
        nn.init.constant_(self.scale_head[-1].bias, math.log(3.0))

    # 普通批处理前向。输入 gradient [B,V,3]、history、pinned [V]、graph；
    # 返回 (每顶点更新 [B,V,3], 新 History)。新 History 的 last_gradient 存置零固定点后的梯度，
    # last_update 存本次更新，log_scale 存更新后的对数步长。
    def forward(
        self, *, gradient: torch.Tensor, history: History,
        pinned: torch.Tensor, graph: MeshGraph,
    ) -> tuple[torch.Tensor, History]:
        batch, vertices, _ = gradient.shape
        features, raw_gradient = node_features(gradient=gradient, history=history, pinned=pinned)
        # 展平成 [B*V,9] 送入图网络；仅当 graph 也覆盖 B*V 个顶点时才有效（当前 solver 用 B=1，graph 覆盖 V 个顶点）。
        hidden, direction = self.encode(features.flatten(0, 1), graph)
        hidden = hidden.reshape(batch, vertices, *hidden.shape[1:])
        direction = NormalizeBackward.apply(direction.reshape(batch, vertices, 3))
        # 对每个样本在顶点维求均值得到全局特征 [B,1,W]，经步长控制器产生 [B,1,3] 的增量。
        controller = self.scale_controller(hidden.mean(dim=1, keepdim=True))
        log_scale = (history.log_scale + NormalizeBackward.apply(controller).to(history.log_scale.dtype)).clamp_min(MIN_LOG_SCALE)
        update = log_scale.exp() * direction
        return update, History(raw_gradient, update, log_scale)

    # 打包路径前向：features [M,9] 是 M 个条目，按 node_ids 归并到 K 个节点，
    # lengths [K] 给出每个节点的条目数；previous_log_scale 形状 [K,1,3]。
    # 返回 (每个条目对应的更新 [M,3], 新的 log_scale [K,1,3])。
    # 步长按节点求均值后统一更新，再广播回该节点的所有条目。
    def forward_packed(self, features, graph, previous_log_scale, lengths, node_ids):
        hidden, direction = self.encode(features, graph)
        direction = NormalizePackedBackward.apply(direction, lengths, node_ids)
        # 按 node_ids 把条目特征累加到所属节点，再除以条目数得到节点均值 [K,W]。
        pooled = hidden.new_zeros(lengths.shape[0], hidden.shape[1]).index_add(0, node_ids, hidden)
        pooled = pooled / lengths.clamp_min(1)[:, None]
        controller = NormalizeBackward.apply(self.scale_controller(pooled[:, None]))
        log_scale = (previous_log_scale + controller.to(previous_log_scale.dtype)).clamp_min(MIN_LOG_SCALE)
        return log_scale.exp().squeeze(1)[node_ids] * direction, log_scale

    # 共享编码器：features [N,9] -> 输入编码器 -> depth 个图块 -> output_norm。
    # 返回 (归一化隐藏特征 [N,W], tanh 后的方向 [N,3])。
    # 输入会转换成网络权重的 dtype（例如 fp16），以匹配训练/推理精度。
    def encode(self, features: torch.Tensor, graph: MeshGraph) -> tuple[torch.Tensor, torch.Tensor]:
        dtype = self.input_encoder[0].weight.dtype
        hidden = self.input_encoder(features.to(dtype))
        for block in self.blocks:
            hidden = block(hidden, graph)
        normalized = self.output_norm(hidden)
        return normalized, torch.tanh(self.direction_head(normalized))

    # 按给定位置张量形状创建初始 History（last_gradient/last_update 全零，
    # log_scale 置为 log(initial_scale)）。
    def initial_history(self, positions):
        return History.zeros(positions, self.initial_scale)

    # 步长控制器：把 scale_head 的原始输出映射到 (-3,1) 的增量（2*tanh(x/2)-1），
    # 再在对数空间累加到 log_scale 上，等价于乘性缩放步长。
    def scale_controller(self, features):
        return 2.0 * torch.tanh(self.scale_head(features) / 2.0) - 1.0


# 模块级便捷函数：等价于调用 network.forward_packed(...)，便于在外部按函数式接口分发。
def forward_packed(network: LearnedOptimizer, features, graph, previous_log_scale, lengths, node_ids):
    return network.forward_packed(features, graph, previous_log_scale, lengths, node_ids)
