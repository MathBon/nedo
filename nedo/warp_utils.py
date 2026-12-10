from functools import lru_cache

import torch
import warp as wp


# 本模块是 PyTorch 与 Warp 之间的薄封装：负责张量转换、流/设备映射，
# 以及由 KernelLauncher 实例按 (kernel, stream) 缓存 launch descriptor，减少重复启动开销。
# 缓存 Torch CUDA stream 到 Warp stream 的映射（同一 stream 复用同一包装对象）。
@lru_cache(maxsize=32)
def stream_from_torch(stream):
    return wp.stream_from_torch(stream)


# 缓存 Torch device 到 Warp device 的映射。
@lru_cache(maxsize=16)
def device_from_torch(device):
    return wp.device_from_torch(device)


# 返回当前 Torch 设备对应的 Warp stream；CPU 设备返回 None（Warp 使用默认流）。
def warp_stream(device):
    if device.type != "cuda":
        return None
    return stream_from_torch(torch.cuda.current_stream(device))


# 把 Torch 张量零拷贝包装为 wp.array。
# requires_grad=False：Warp 侧不参与自动微分，梯度由 Torch 侧管理。
# dtype 指定目标 Warp 类型（需与 Torch dtype 兼容；wp.vec3 等向量/矩阵类型会消耗末尾维度）。
def from_torch(tensor, *, dtype=None):
    return wp.from_torch(tensor, dtype=dtype, requires_grad=False)


# 为单个内核参数生成可用于缓存比较的键。
# 对 Torch 张量比较指针/形状/步幅/dtype；对 (tensor, wp_dtype) 还比较目标 dtype；
# 对已有 wp.array 比较底层指针/形状/步幅；其余标量（如 int/float）直接作为键。
# 说明：指针不变但内容变化（原地写）不会被识别，调用方需保证参数表语义不变。
def _param_key(value):
    if isinstance(value, torch.Tensor):
        return (torch.Tensor, value.data_ptr(), value.shape, value.stride(), value.dtype, None)
    if isinstance(value, tuple):
        tensor, dtype = value
        return (torch.Tensor, tensor.data_ptr(), tensor.shape, tensor.stride(), tensor.dtype, dtype)
    if isinstance(value, wp.array):
        return (wp.array, value.ptr, value.shape, value.strides)
    if isinstance(value, wp.uint64):
        return (wp.uint64, value.value)
    return value


# 把单个输入参数转换为 Warp 内核可接受的形式：
# Torch 张量包装为 wp.array；(tensor, dtype) 解包并按 dtype 包装；其余原样返回。
def _to_warp_arg(value):
    if isinstance(value, torch.Tensor):
        return from_torch(value)
    if isinstance(value, tuple):
        tensor, dtype = value
        return from_torch(tensor, dtype=dtype)
    return value


# 推断参数所在的 Warp 设备：Torch 张量/(张量,dtype) 取其设备，其余参数假定带 device 属性。
def _arg_device(value):
    if isinstance(value, torch.Tensor):
        return device_from_torch(value.device)
    if isinstance(value, tuple):
        return device_from_torch(value[0].device)
    return value.device


class KernelLauncher:
    """Cache Warp Launch descriptors per (kernel, stream) without pinning temporary GPU tensors.

    Inputs may be Warp arrays/scalars, raw PyTorch tensors, or (tensor, wp_dtype) pairs.
    PyTorch tensors are converted with ``wp.from_torch`` only when their pointer, shape,
    stride, or dtype changes relative to the cached launch descriptor.
    """

    # max_blocks：仅对 grid-stride 内核生效的最大 block 数；0 表示不限制。
    # commands：以 (kernel, stream) 为键缓存 launch descriptor、上次的 count 与参数键。
    def __init__(self, *, max_blocks=0):
        self.commands = {}
        self.max_blocks = max_blocks

    # 启动内核。首次调用记录命令（record_cmd=True），后续若 count 或参数键变化，
    # 则只更新变化的部分（set_dim/set_param_at_index），最后执行 command.launch()。
    # device 省略时由第一个输入推断；stream 取该设备上的当前 Warp 流。
    def launch(self, kernel, count, inputs, *, device=None):
        dev = _arg_device(inputs[0]) if device is None else device
        stream = wp.get_stream(dev)
        key = (kernel, stream)
        cached = self.commands.get(key)
        keys = [_param_key(value) for value in inputs]
        if cached is None:
            # 首次：完整记录一次 launch 供后续复用。
            wp_inputs = [_to_warp_arg(value) for value in inputs]
            command = wp.launch(kernel, count, inputs=wp_inputs, device=dev, stream=stream,
                                record_cmd=True, max_blocks=self.max_blocks if kernel.grid_stride else 0)
        else:
            # 已缓存：数量变化时更新维度，参数键变化时只替换对应位置的参数。
            command, old_count, old_keys = cached
            if count != old_count:
                command.set_dim(count)
            for index, (value, param_key, old_key) in enumerate(zip(inputs, keys, old_keys)):
                if param_key != old_key:
                    command.set_param_at_index(index, _to_warp_arg(value))
        self.commands[key] = (command, count, keys)
        command.launch()
