# 模块说明：
# 训练主循环与优化器封装。
# 训练目标：自监督地训练学习型优化器网络。每个训练 step：
#   1. 从回合池随机选 batch_size 个 episode；
#   2. 学习器给出一步顶点更新，物理引擎评估更新后状态的总增量势能；
#   3. 用该物理能量对网络参数的梯度更新网络（无真值监督）；
#   4. 接受/重置 episode，并周期性保存检查点。
# 本文件还实现学习率/接触刚度调度、Muon+AdamW 混合优化器及其 CUDA Graph 封装。
from dataclasses import asdict
import json
import math
from pathlib import Path
import time

import torch

# 复用推理侧的检查点保存/加载、设备选择与推理权重导出工具。
from ..config import inference_weights, load_checkpoint, resolve_device, save_checkpoint
# 学习型优化器网络。
from ..nn.network import LearnedOptimizer
# 批处理与回合池实现。
from .batch import TrainingBatch
# 回合池定义在同包的 pool.py。
from .pool import EpisodePool


# 分段线性/余弦学习率调度。
# config.lr_schedule 是节点列表，每个节点含 step、rate、interpolation；
# 在相邻节点之间按区间右端节点的 interpolation 插值，超过最后节点后保持最后速率。
def learning_rate(config, step: int) -> float:
    # 学习率调度节点列表（每个节点含 step/rate/interpolation）。
    nodes = config.lr_schedule
    # 顺序扫描相邻节点对，找到第一个右端点 step 覆盖当前 step 的区间。
    for left, right in zip(nodes, nodes[1:]):
        if step <= right["step"]:
            # span 为区间长度；fraction 为区间内归一化进度（下界裁剪到 0）。
            span = right["step"] - left["step"]
            fraction = 1.0 if span <= 0 else max(0.0, (step - left["step"]) / span)
            # cosine 插值时对 fraction 做平滑映射；非 cosine 时保持线性。
            if right["interpolation"] == "cosine":
                fraction = 0.5 * (1 - math.cos(math.pi * fraction))
            # 两端速率之间按 fraction 插值。
            return left["rate"] + fraction * (right["rate"] - left["rate"])
    # 超出最后节点：保持最后速率。
    return nodes[-1]["rate"]


# 接触刚度缩放系数：从 contact_scale_start 线性升到 1.0。
# 训练初期降低接触刚度（推测：为了减少刚体/布料接触造成的优化不稳定）。
def contact_scale(config, step: int) -> float:
    # 斜坡总步数；0 表示不启用斜坡。
    duration = config.train.contact_ramp_steps
    # step/duration 裁剪到 [0,1]；duration=0 时直接取 1。
    fraction = min(max(step, 0) / duration, 1.0) if duration else 1.0
    # 线性插值到 1.0。
    return config.train.contact_scale_start + fraction * (1 - config.train.contact_scale_start)


# 构造 AdamW + Muon 混合优化器。
# 规则（optimizer == muon 时）：
#   - 二维权重矩阵交给 Muon（矩阵正交化更新）；
#   - 方向头/尺度头的最后一层仍交给 AdamW（推测：避免输出层被 Muon 特殊处理）；
#   - 其余一维/标量参数（bias、LayerNorm 等）交给 AdamW。
# 返回 {adamw: ..., muon: ...}（矩阵为空时没有 muon）。
def build_optimizers(network, config):
    # 初始学习率取调度在 step 0 的值。
    rate = learning_rate(config, 0)
    # 二维矩阵参数与其余参数的分组列表。
    matrix = []
    other = []
    # 输出层参数 id 集合；这些参数排除在 Muon 之外。
    # 识别两个输出头的最后一层（direction_head[-1]、scale_head[-1]）。
    output_ids = {id(p) for head in (network.direction_head, network.scale_head)
                  for p in head[-1].parameters()}
    # 遍历网络参数并分组。
    for parameter in network.parameters():
        # Muon 只处理二维方阵/矩阵且不作为输出层。
        if config.optimizer == "muon" and parameter.ndim == 2 and id(parameter) not in output_ids:
            matrix.append(parameter)
        else:
            # 其他参数（bias、norm、输出层）走 AdamW。
            other.append(parameter)
    # AdamW 使用 fused + capturable，便于后续 CUDA Graph 捕获。
    optimizers = {"adamw": torch.optim.AdamW(other, lr=rate, weight_decay=config.weight_decay,
                                             fused=True, capturable=True)}
    # Muon 使用与 AdamW 匹配的 RMS 学习率缩放，保证两者学习率可比。
    if matrix:
        optimizers["muon"] = torch.optim.Muon(matrix, lr=rate, weight_decay=config.weight_decay,
                                              adjust_lr_fn="match_rms_adamw")
    return optimizers


# 把 AdamW 与 Muon 的 step 封装进单张 CUDA Graph。
# 由于优化器状态（如 Adam 的 moment）是惰性创建的，前两次 step 先正常执行以初始化状态并
# 编译 Muon.step；之后捕获真实 step，并在后续形状/梯度地址一致时直接回放图。
class GraphedOptimizers:
    """Wrap AdamW + compiled Muon with a single CUDA Graph once lazy optimizer states exist."""

    # 参数：optimizers 字典、网络、设备与该图对应的 batch size。
    def __init__(self, optimizers, network, device, batch_size: int):
        self.optimizers = optimizers
        self.network = network
        self.device = device
        self.batch_size = batch_size
        self._graph = None
        self._stream = None
        self._captured_grads = None
        self._warmup_calls = 0

        # 若使用 Muon，把 lr 改成设备上的标量张量，并把 step 编译成 fullgraph 以支持捕获。
        if "muon" in optimizers:
            optimizer = optimizers["muon"]
            for group in optimizer.param_groups:
                # lr 用张量保存，set_lr 可以原地 fill_，无需重建优化器参数组。
                group["lr"] = torch.tensor(float(group["lr"]), device=device)
            optimizer.step = torch.compile(optimizer.step, mode="default", fullgraph=True)
        # AdamW 在 CUDA 上启用 capturable，并同样使用张量 lr。
        if device.type == "cuda" and "adamw" in optimizers:
            for group in optimizers["adamw"].param_groups:
                # 确保参数组开启 capturable。
                group["capturable"] = True
                group["lr"] = torch.tensor(float(group["lr"]), device=device)

    # 原地更新所有优化器的学习率。
    def set_lr(self, rate: float):
        for optimizer in self.optimizers.values():
            for group in optimizer.param_groups:
                if isinstance(group["lr"], torch.Tensor):
                    # 若 lr 是张量则原地填充，否则直接赋值。
                    group["lr"].fill_(rate)
                else:
                    group["lr"] = rate

    # 执行一步优化器更新。
    # gradients: 网络参数的梯度列表；divisor: 用来平均梯度的分母（通常为本 step 选中的 episode 数）。
    def step(self, gradients, divisor: int):
        # 非 CUDA、divisor 与捕获时 batch_size 不一致、或没有梯度时，走普通路径。
        if self.device.type != "cuda" or divisor != self.batch_size or not gradients:
            if gradients:
                # 普通路径：先对梯度求平均，再逐个优化器 step。
                torch._foreach_div_(gradients, divisor)
            for optimizer in self.optimizers.values():
                optimizer.step()
            return

        # 图路径：仅当梯度张量地址与捕获时完全一致才能直接回放。
        if self._graph is not None and len(gradients) == len(self._captured_grads) and all(
            a is b for a, b in zip(gradients, self._captured_grads)
        ):
            # 回放图，完成除法 + 各优化器 step（默认 AdamW + Muon；无 Muon 时只有 AdamW）。
            self._graph.replay()
            return

        # 前两次调用用于初始化惰性状态并编译 Muon（见类注释）。
        if self._warmup_calls < 2:
            # First two steps initialize lazy optimizer states and compile Muon before capture.
            # 正常执行并累计 warmup 次数。
            torch._foreach_div_(gradients, divisor)
            for optimizer in self.optimizers.values():
                optimizer.step()
            self._warmup_calls += 1
            return

        # 捕获真实 step：捕获期间只记录、不执行。
        # Capture the real step (stream capture records without executing) then replay once.
        # 保存梯度张量引用，后续用地址/身份判断能否回放。
        self._captured_grads = list(gradients)
        # 专用流并等待当前流，确保捕获前状态就绪。
        self._stream = torch.cuda.Stream(device=self.device)
        self._stream.wait_stream(torch.cuda.current_stream(self.device))
        self._graph = torch.cuda.CUDAGraph()
        # 在捕获流上录制：梯度平均 + 所有优化器 step。
        with torch.cuda.graph(self._graph, stream=self._stream):
            torch._foreach_div_(self._captured_grads, self.batch_size)
            for optimizer in self.optimizers.values():
                optimizer.step()
        # 等待捕获完成，然后立即回放一次以真正执行本步更新。
        torch.cuda.current_stream(self.device).wait_stream(self._stream)
        self._graph.replay()


# 训练主函数。
# 参数：
#   config:  TrainingConfig；
#   output:  输出目录；
#   resume:  可选，checkpoint.pt 路径；
#   steps:   可选，覆盖总训练步数。
# 返回：最终 checkpoint.pt 路径。
# 流程：校验配置 -> 建网络/优化器 -> 恢复 -> 建回合池/批处理器 -> 训练循环 -> 保存。
def train(config, output, *, resume=None, steps=None):
    # 训练路径不支持 DAT（DAT 仅用于推理时的接触投影）。
    if config.solver.dat:
        raise ValueError("DAT is only supported for inference")
    # batch_size 不能超过池大小，否则无法无放回采样。
    if not 1 <= config.train.batch_size <= config.train.pool_size:
        raise ValueError(f"batch_size ({config.train.batch_size}) must lie in [1, pool_size={config.train.pool_size}]")

    # 选择 CUDA 设备；NeDO 训练要求 GPU。
    device = resolve_device()
    # steps 参数优先于配置。
    total_steps = config.train.steps if steps is None else steps
    # 校验为正整数。
    if type(total_steps) is not int or total_steps < 1:
        raise ValueError("training steps must be a positive integer")
    # 固定 torch 全局随机种子（网络初始化等）。
    torch.manual_seed(config.seed)
    # 独立的采样 Generator，检查点会保存其状态，保证续训采样可复现。
    generator = torch.Generator().manual_seed(config.seed)
    # 构造学习型优化器并切到训练模式。
    network = LearnedOptimizer(**asdict(config.network)).to(device).train()
    # 构造混合优化器。
    optimizers = build_optimizers(network, config.train)

    # start: 已完成的训练步数；saved: 恢复的回合池检查点。
    start = 0
    saved = None
    # 从检查点恢复网络、优化器、训练步、回合池与采样 RNG。
    if resume is not None:
        checkpoint = load_checkpoint(resume)
        # 网络参数。
        network.load_state_dict(checkpoint["network"])
        for name, optimizer in optimizers.items():
            optimizer.load_state_dict(checkpoint["optimizers"][name])
        # 恢复步数、池快照与采样器状态。
        start = checkpoint["step"]
        saved = checkpoint["pool"]
        generator.set_state(checkpoint["sampler_rng"])
    # 恢复后的步数必须小于目标总步数，否则没有可训练区间。
    if start >= total_steps:
        raise ValueError(f"requested total steps ({total_steps}) must exceed checkpoint step ({start})")

    # 用实际 batch size 构造 CUDA Graph 优化器封装。
    optim = GraphedOptimizers(optimizers, network, device, config.train.batch_size)

    # 回合池在恢复时会重建 episode；step 用于课程学习 horizon 解锁。
    pool = EpisodePool(config, network, device, generator, saved=saved, step=start)
    # 批处理器负责前向、物理评估与反向。
    batch = TrainingBatch(network)
    # 创建输出目录。
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    # 记录墙钟时间，用于日志中的 seconds。
    started = time.monotonic()
    # 启动事件：设备、动作序列数、参数量、起始步；JSON 一行便于日志解析。
    start_event = {
        "event": "start",
        "device": str(device),
        "sequences": len(pool.dataset),
        "parameters": sum(p.numel() for p in network.parameters()),
        "step": start,
    }
    # 打印启动信息并立即 flush。
    print(json.dumps(start_event), flush=True)

    # 主训练循环：每个 step 尝试更新一次网络参数。
    for step in range(start + 1, total_steps + 1):
        # 是否需要记录日志：第一步、每隔 log_every、最后一步。
        log_step = step == 1 or step % config.train.log_every == 0 or step == total_steps
        # 接触刚度缩放与学习率都随 step 调度。
        scale = contact_scale(config, step)
        rate = learning_rate(config.train, step)
        # 原地更新优化器学习率。
        optim.set_lr(rate)

        # 从池中无放回随机选择 batch_size 个 episode 索引。
        selected = torch.randperm(len(pool.episodes), generator=generator)[:config.train.batch_size].tolist()
        # 前向 + 物理目标 + 反向；接触刚度按当前缩放系数调整。
        completed, losses, finite = batch.iterate_and_backward(
            pool.episodes, selected,
            body_stiffness=config.physics.body_contact_stiffness * scale,
            cloth_stiffness=config.physics.cloth_contact_stiffness * scale)
        # 被成功处理（返回 StepResult）的 episode 索引。
        accepted = {index for index, _ in completed}
        # 未返回结果的 episode 视为本步失败，重置后重新采样。
        for index in selected:
            if index not in accepted:
                pool.reset(index, step)

        # 收集网络参数梯度；图路径下这是持久缓冲区。
        gradients = [p.grad for p in network.parameters() if p.grad is not None]
        # 只有存在完成项且梯度有限时才更新网络。
        if completed and finite:
            # Average after backward because NormalizeBackward cancels loss scaling.
            # Rejected samples contribute zero to this mean.
            # divisor 取本步选中的 episode 数（而非完成数），使被拒样本等价于零梯度贡献。
            optim.step(gradients, len(selected))
            pool.accept_many(completed, step)
        # 梯度出现非有限值时，丢弃本步所有完成项并重置，避免 NaN 污染网络。
        elif not finite:
            for index, _ in completed:
                pool.reset(index, step)
        # 为新建/重置的 episode 计算下一帧的初始状态。
        pool.prepare_pending()

        # 记录日志。
        if log_step:
            # losses 是每个完成 episode 的物理总能量（detach）。
            values = losses.detach().tolist() if losses is not None else []
            # 汇总日志记录：平均损失、接受数、学习率、接触缩放、重置次数、耗时。
            record = {
                "step": step,
                "loss": sum(values) / len(values) if values else None,
                "accepted": len(completed) if finite else 0,
                "learning_rate": rate,
                "contact_scale": scale,
                "resets": pool.resets,
                "seconds": time.monotonic() - started,
            }
            line = json.dumps(record)
            print(line, flush=True)
            # 追加写入 JSONL 日志，便于后处理。
            with (output / "train.jsonl").open("a") as handle:
                handle.write(line + "\n")

        # 周期性保存检查点与可直接用于推理的权重文件。
        if step % config.train.save_every == 0 or step == total_steps:
            # 检查点包含配置、网络/优化器状态、回合池与采样 RNG，支持精确续训。
            payload = {
                "config": config.to_dict(),
                "step": step,
                "network": network.state_dict(),
                "optimizers": {name: optimizer.state_dict() for name, optimizer in optimizers.items()},
                "pool": pool.checkpoint(),
                "sampler_rng": generator.get_state(),
            }
            save_checkpoint(output / "checkpoint.pt", payload)
            # 导出推理权重（只保留网络与网络配置）。
            save_checkpoint(output / f"weights_{step:06d}.pt", inference_weights(payload))
    # 返回最终检查点路径。
    return output / "checkpoint.pt"
