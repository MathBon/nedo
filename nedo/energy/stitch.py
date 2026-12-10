# 缝合（stitch）与刚体附着（attachment）约束能量。
# 缝合约束把顶点 i 拉向边 (j,k) 上的比例位置：
#   gap = (x_i - x_j) - r*(x_k - x_j)，能量 = 0.5*k*|gap|^2；
# 附着约束把指定顶点拉向目标位置 target：
#   gap = x_id - target，能量 = 0.5*k_attach*|gap|^2。
# StitchEnergy 包装基础能量，在 solver 中作为最外层能量使用。
import torch
import warp as wp

from ..warp_utils import KernelLauncher, from_torch, warp_stream

# Warp 自动微分关闭：梯度由解析公式给出。
wp.set_module_options({"enable_backward": False})


# 一个线程同时处理第 row 个缝合约束和第 row 个附着约束（两者长度可不同，各自判界）。
# 缝合：values 第 0 个槽位累加能量，梯度按 gap 对 i/j/k 的依赖散射：
#   d/dx_i = force，d/dx_j = -(1-r)*force，d/dx_k = -r*force，force = stiffness*gap。
# 附着：values 第 1 个槽位累加能量，梯度 = attachment_stiffness*gap。
# values/gradients 长度为 0 时跳过对应写入（用于只求能量或只求梯度的调用）。
@wp.kernel
def _stitch_constraints(
    x: wp.array[wp.vec3], indices: wp.array2d[wp.int64], ratios: wp.array[float], stiffness: float,
    ids: wp.array[wp.int64], targets: wp.array[wp.vec3], attachment_stiffness: float,
    values: wp.array[float], gradient: wp.array[wp.vec3],
):
    row = wp.tid()
    if row < indices.shape[0]:
        i, j, k = indices[row, 0], indices[row, 1], indices[row, 2]
        r = ratios[row]
        gap = (x[i] - x[j]) - r * (x[k] - x[j])
        if values.shape[0] > 0:
            wp.atomic_add(values, 0, 0.5 * stiffness * wp.dot(gap, gap))
        if gradient.shape[0] > 0:
            force = stiffness * gap
            wp.atomic_add(gradient, i, force)
            wp.atomic_add(gradient, j, -(1.0 - r) * force)
            wp.atomic_add(gradient, k, -r * force)
    if row < ids.shape[0]:
        gap = x[ids[row]] - targets[row]
        if values.shape[0] > 0:
            wp.atomic_add(values, 1, 0.5 * attachment_stiffness * wp.dot(gap, gap))
        if gradient.shape[0] > 0:
            wp.atomic_add(gradient, ids[row], attachment_stiffness * gap)


# 缝合/附着约束的能量包装器。
class StitchEnergy:
    # 保存基础能量、缝合索引/比例/刚度、附着顶点 id/刚度，并建立静态 Warp 视图。
    # targets 初始为 None，需由 solver 在评估前写入（见 _constraints 的检查）。
    def __init__(self, base, indices, ratios, stiffness, attachment_ids, attachment_stiffness):
        wp.init()
        self.base = base
        self.indices = indices.contiguous()
        self.ratios = ratios.contiguous()
        self.stiffness = stiffness
        self.attachment_ids = attachment_ids.contiguous()
        self.attachment_stiffness = attachment_stiffness
        self.targets = None
        self.launcher = KernelLauncher()
        self.empty_values = ratios.new_empty(0)
        self.empty_vectors = ratios.new_empty((0, 3))
        self._indices_wp = from_torch(self.indices)
        self._ratios_wp = from_torch(self.ratios)
        self._ids_wp = from_torch(self.attachment_ids)
        self._empty_targets_wp = from_torch(self.empty_vectors, dtype=wp.vec3)

    # 在给定候选位置上把约束能量/梯度写入 values/gradient。
    # 若存在附着顶点但 targets 尚未设置则报错；count 取缝合与附着数量的较大值。
    # targets 为 None 时传空数组，kernel 中 ids 为空会跳过附着分支。
    def _constraints(self, candidate, values, gradient):
        if len(self.attachment_ids) and self.targets is None:
            raise ValueError("body attachment targets must be set before evaluation")
        count = max(len(self.indices), len(self.attachment_ids))
        if count:
            if self.targets is None:
                targets = self._empty_targets_wp
            else:
                targets = (self.targets, wp.vec3)
            with wp.ScopedStream(warp_stream(candidate.device), sync_enter=False, sync_exit=False):
                self.launcher.launch(_stitch_constraints, count, inputs=[
                    (candidate, wp.vec3), self._indices_wp, self._ratios_wp,
                    self.stiffness, self._ids_wp, targets, self.attachment_stiffness,
                    values, (gradient, wp.vec3)])

    # 先求基础能量，再分配长度 2 的 values 求缝合/附着能量；
    # terms["stitch"] 与（有附着时的）terms["attachment"] 写入项字典，
    # 返回总能量（基础 + 约束）与项字典。
    @torch.no_grad()
    def evaluate(self, candidate, *args, **kwargs):
        value, terms = self.base.evaluate(candidate, *args, **kwargs)
        values = candidate.new_zeros(2)
        self._constraints(candidate, values, self.empty_vectors)
        terms["stitch"] = values[0]
        if len(self.attachment_ids):
            terms["attachment"] = values[1]
        return value + values.sum(), terms

    # 先求基础梯度，再用空 values 调用 constraints，只把约束梯度累加到 gradient。
    @torch.no_grad()
    def gradient(self, candidate, *args, **kwargs):
        gradient = self.base.gradient(candidate, *args, **kwargs)
        self._constraints(candidate, self.empty_values, gradient)
        return gradient
