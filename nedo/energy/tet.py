"""Stable Neo-Hookean tetrahedral elasticity wrapped around the base physical energy."""
# 本模块在基础物理能量之上追加四面体 Stable Neo-Hookean 弹性。
# 求解器对含 tets 的模型使用 TetEnergy(base)：evaluate/gradient 先调用 base 的对应方法，
# 再把逐四面体弹性能量/梯度累加进去；基础 Energy 的面片拉伸/弯曲在此期间不参与梯度。
import torch
import warp as wp

from ..warp_utils import KernelLauncher, from_torch, warp_stream

# Warp 自动微分关闭：梯度由下面的解析公式给出。
wp.set_module_options({"enable_backward": False})


# 计算四面体 t 的形变梯度与余子式。
# 顶点为 i,j,k,l；D_s = [x_j-x_i, x_k-x_i, x_l-x_i] 为 3x3 边矩阵，
# 乘 dm（静止边矩阵的逆）得到形变梯度 F = D_s * D_m^{-1}，f0/f1/f2 为其三列。
# c0=f1 x f2、c1=f2 x f0、c2=f0 x f1 是 F 的余子式矩阵的列（cofactor 列），
# 用于体积 J=det(F)=f0.c0 及第一 Piola-Kirchhoff 应力的计算。
# 返回 (i, j, k, l, f0, f1, f2, c0, c1, c2)。
@wp.func
def _tet_kinematics(x: wp.array[wp.vec3], tets: wp.array2d[wp.int32], dm: wp.mat33, t: int):
    i, j, k, l = tets[t, 0], tets[t, 1], tets[t, 2], tets[t, 3]
    f = wp.matrix_from_cols(x[j] - x[i], x[k] - x[i], x[l] - x[i]) * dm
    f0 = wp.vec3(f[0, 0], f[1, 0], f[2, 0])
    f1 = wp.vec3(f[0, 1], f[1, 1], f[2, 1])
    f2 = wp.vec3(f[0, 2], f[1, 2], f[2, 2])
    c0, c1, c2 = wp.cross(f1, f2), wp.cross(f2, f0), wp.cross(f0, f1)
    return i, j, k, l, f0, f1, f2, c0, c1, c2


# 每个线程处理一个四面体，计算 Stable Neo-Hookean 能量：
# J = f0.c0；I_C = |f0|^2+|f1|^2+|f2|^2；
# Ψ = 0.5*mu*(I_C-3) + 0.5*lam*(J - 1 - mu/lam)^2 - 0.5*mu^2/lam。
# 这里 lam 已是 TetMaterial.lame 返回的移位 Lamé 参数（lame_shift 时 λ+μ），
# 因此 J 的目标值被平移 mu/lam，常数项保证静止时能量为零、应力为零。
# values[t] = volume[t] * Ψ，volume 可含 tet_stiffness_scale 缩放。
@wp.kernel(module="unique", module_options={"enable_backward": False})
def _tet_energy(
    x: wp.array[wp.vec3],
    tets: wp.array2d[wp.int32],
    dm_inverse: wp.array[wp.mat33],
    volume: wp.array[float],
    mu: float,
    lam: float,
    values: wp.array[float],
):
    t = wp.tid()
    _i, _j, _k, _l, f0, f1, f2, c0, _c1, _c2 = _tet_kinematics(x, tets, dm_inverse[t], t)
    stretch = wp.dot(f0, c0) - 1.0 - mu / lam
    invariant = wp.dot(f0, f0) + wp.dot(f1, f1) + wp.dot(f2, f2)
    values[t] = volume[t] * (0.5 * mu * (invariant - 3.0) + 0.5 * lam * stretch * stretch - 0.5 * mu * mu / lam)


# 每个线程处理一个四面体，解析计算能量对四个顶点的梯度：
# pressure = lam*(J - 1 - mu/lam)；
# 第一 Piola-Kirchhoff 应力 P 的三列为 mu*fk + pressure*ck（k=0,1,2）；
# h = volume * P * dm^T，其列对应边矩阵 D_s 各列的梯度，
# 再散射到 j,k,l，i 取负和（因为 D_s 的列是 x_j-x_i 等）。
@wp.kernel(module="unique", module_options={"enable_backward": False})
def _tet_gradient(
    x: wp.array[wp.vec3],
    tets: wp.array2d[wp.int32],
    dm_inverse: wp.array[wp.mat33],
    volume: wp.array[float],
    mu: float,
    lam: float,
    gradient: wp.array[wp.vec3],
):
    t = wp.tid()
    dm = dm_inverse[t]
    i, j, k, l, f0, f1, f2, c0, c1, c2 = _tet_kinematics(x, tets, dm, t)
    pressure = lam * (wp.dot(f0, c0) - 1.0 - mu / lam)
    stress = wp.matrix_from_cols(mu * f0 + pressure * c0, mu * f1 + pressure * c1, mu * f2 + pressure * c2)
    h = volume[t] * stress * wp.transpose(dm)
    gj = wp.vec3(h[0, 0], h[1, 0], h[2, 0])
    gk = wp.vec3(h[0, 1], h[1, 1], h[2, 1])
    gl = wp.vec3(h[0, 2], h[1, 2], h[2, 2])
    wp.atomic_add(gradient, i, -gj - gk - gl)
    wp.atomic_add(gradient, j, gj)
    wp.atomic_add(gradient, k, gk)
    wp.atomic_add(gradient, l, gl)


# 包装基础 Energy 并追加四面体弹性项；缝合/附着场景下 StitchEnergy 再包在它外面。
class TetEnergy:
    """Add Stable Neo-Hookean tetrahedral elasticity to the base physical objective."""

    def __init__(self, base):
        # 读取四面体材料 Lamé 参数，缓存 int32/contiguous 的 tets 索引、
        # tet_dm_inverse 与（可缩放的）tet_volume 的 Warp 视图。
        # 与 Energy 相同，保留 contiguous 张量以保证缓存的 launch 描述符稳定。
        wp.init()
        model = base.model
        self.base = base
        self.model = model
        self.mu, self.lam = model.tet_material.lame
        self.launcher = KernelLauncher()
        self._tets_i32 = model.tets.to(torch.int32).contiguous()
        self._dm_inv = model.tet_dm_inverse.contiguous()
        if model.tet_stiffness_scale is not None:
            # 逐四面体刚度缩放直接并入体积，从而线性缩放弹性能量。
            self._volume = (model.tet_volume * model.tet_stiffness_scale).contiguous()
        else:
            self._volume = model.tet_volume.contiguous()
        self._tets_wp = from_torch(self._tets_i32)
        self._dm_inv_wp = from_torch(self._dm_inv, dtype=wp.mat33)
        self._volume_wp = from_torch(self._volume)

    # 先求基础能量，再逐四面体求弹性并求和；结果写入 terms["tet_elasticity"]，
    # 返回总能量（基础 + 弹性）与项字典。装饰 @torch.no_grad，用于推理/求解路径。
    @torch.no_grad()
    def evaluate(self, candidate, *args, **kwargs):
        value, terms = self.base.evaluate(candidate, *args, **kwargs)
        values = candidate.new_empty(len(self._tets_i32))
        with wp.ScopedStream(warp_stream(candidate.device), sync_enter=False, sync_exit=False):
            self.launcher.launch(
                _tet_energy,
                len(self._tets_i32),
                inputs=[
                    (candidate, wp.vec3), self._tets_wp, self._dm_inv_wp, self._volume_wp,
                    self.mu, self.lam, values,
                ],
            )
        elastic = values.sum()
        terms["tet_elasticity"] = elastic
        return value + elastic, terms

    # 先求基础能量梯度，再用 _tet_gradient 原子累加四面体弹性梯度。
    @torch.no_grad()
    def gradient(self, candidate, *args, **kwargs):
        gradient = self.base.gradient(candidate, *args, **kwargs)
        with wp.ScopedStream(warp_stream(candidate.device), sync_enter=False, sync_exit=False):
            self.launcher.launch(
                _tet_gradient,
                len(self._tets_i32),
                inputs=[
                    (candidate, wp.vec3), self._tets_wp, self._dm_inv_wp, self._volume_wp,
                    self.mu, self.lam, (gradient, wp.vec3),
                ],
            )
        return gradient
