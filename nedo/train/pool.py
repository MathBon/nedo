# 模块说明：
# 定义训练回合池（EpisodePool）与单个回合（Episode）。
# 回合池维护 pool_size 个并行物理 episode；每个 episode 对应一段动作窗口、一种 garment、
# 一组随机材质与随机的内层优化迭代预算。训练每一步从池中抽取 batch_size 个 episode，
# 每个训练 step 对选中的 episode 各做一次内层迭代，并在 batch.iterate_and_backward 中立即用物理目标反传；
# 仅当迭代预算耗尽时，accept_many 才结算当前帧并推进/重置 episode。
# 同时负责课程学习（horizon 解锁）、失败样本重置、检查点序列化与恢复。
from dataclasses import asdict, dataclass, field, fields, is_dataclass, replace
import math

import torch

from ..model import Material, ModelBuilder
from ..solver.solver import Solver
from ..state import Control, History, State
from .batch import EpisodeCache, cache_episode_trajectory, prepare_batch
from .dataset import GarmentDataset, Sequence


# 根据训练步数返回当前激活的 horizon 列表。
# horizon_unlock_steps=0 表示一次性解锁全部；
# 否则每经过该步数解锁下一个更长的 horizon，只保留最后 horizon_max_active 个。
def horizons(config, step: int) -> list[int]:
    # 0 表示不启用课程学习。
    if config.horizon_unlock_steps == 0:
        return config.horizons
    # 已解锁的 horizon 数量随 step 增长，最多到 len(horizons)。
    count = min(1 + step // config.horizon_unlock_steps, len(config.horizons))
    # 取最后 horizon_max_active 个已解锁 horizon 作为激活窗口。
    return config.horizons[max(0, count - config.horizon_max_active):count]


# 为 episode 的当前帧构造控制输入。
# body_current/body_next 分别为第 frame 帧与 frame+1 帧的人体网格；
# pin_targets 为 frame+1 帧的固定点目标（若有）。
def control_at(sequence: Sequence, frame: int, device) -> Control:
    # 固定点目标取自下一帧；没有 pin 时为 None。
    pins = sequence.pins_at(frame + 1)
    # Control 的约定与 Solver 一致：当前/下一帧人体 + 可选 pin 目标。
    return Control(sequence.body_at(frame).to(device), sequence.body_at(frame + 1).to(device),
                   None if pins is None else pins.to(device))


# 递归地把 dataclass 实例转换为 CPU 上的普通 dict，用于检查点。
# 张量会 detach 并搬到 CPU；嵌套 dataclass 递归处理；omit 中的字段跳过。
def cpu_fields(instance, *, omit=()):
    # 结果字典。
    result = {}
    # 遍历 dataclass 字段。
    for item in fields(instance):
        if item.name in omit:
            # 跳过不可/不必序列化的字段（如接触快照）。
            continue
        # 取出字段值。
        value = getattr(instance, item.name)
        # 张量转为 CPU 上的 detach 副本，避免检查点持有 GPU 内存。
        if isinstance(value, torch.Tensor):
            value = value.detach().cpu()
        # 嵌套 dataclass 递归转换。
        elif is_dataclass(value):
            value = cpu_fields(value)
        # 其他基本类型原样保留。
        result[item.name] = value
    return result


# 单个训练回合：一条动作窗口 + 一个物理模型/求解器 + 当前状态 + 控制输入。
# cloth_contact 表示该回合是否启用布料-布料接触。
@dataclass
class Episode:
    sequence: Sequence
    solver: Solver
    state: State
    # 当前帧的控制输入（当前/下一帧人体与可选 pin 目标）。
    control: Control
    cloth_contact: bool
    # 每个回合的缓存：静态轨迹模板与物理梯度，减少重复计算。
    _cache: EpisodeCache = field(default_factory=EpisodeCache, repr=False)

    # 构造检查点字典，只保留可从数据重算的状态：
    #   sequence: 动作/网格快照；
    #   state: 当前状态（省略 body_contact/collision_snapshot，恢复时重算）；
    #   material: 随机材质；
    #   cloth_contact: 是否启用布料接触；
    #   iterations: 内层迭代预算。
    def checkpoint(self):
        return {
            # Sequence 字段逐个转 CPU。
            "sequence": cpu_fields(self.sequence),
            # State 中接触相关字段不保存，恢复时用当前几何重新查询。
            "state": cpu_fields(self.state, omit=("body_contact", "collision_snapshot")),
            # 材质是 frozen dataclass，asdict 后可直接重建。
            "material": asdict(self.solver.model.material),
            # 保存布料接触开关与迭代预算。
            "cloth_contact": self.cloth_contact,
            "iterations": self.solver.config.iterations,
        }


# 训练回合池：负责 episode 的创建、重置、接受与检查点。
class EpisodePool:
    # 参数：
    #   config: TrainingConfig；
    #   network: 学习型优化器（多个 Solver 共享同一网络）；
    #   device: 训练设备；
    #   generator: 数据采样用的 torch.Generator；
    #   saved: 可选，从 EpisodePool.checkpoint() 恢复；
    #   step: 当前训练步（用于课程学习）。
    def __init__(self, config, network, device, generator, *, saved=None, step=0):
        # 基础成员。
        self.config = config
        # 网络由所有 episode 的 Solver 共享。
        self.network = network
        # 训练设备。
        self.device = device
        # 数据采样用的随机数生成器。
        self.generator = generator
        # 数据集在构造时加载 garment 资产与全部动作缓存。
        self.dataset = GarmentDataset(config.data, device=device)
        # 当前 episode 列表，长度等于 pool_size。
        self.episodes = []
        # 累计重置次数，用于日志。
        self.resets = 0
        # 按 (garment, 是否有 pin) 缓存 ModelBuilder，复用预处理几何与接触过滤。
        self._builder_cache = {}
        # 缓存 MeshGraph，避免相同拓扑重复建图。
        self._graph_cache = {}
        # 缓存 pin 顶点索引。
        self._pin_cache = {}
        # 缓存可复用的 Detector，减少空间哈希缓冲重新分配。
        self._detector_pool = {}
        # 等待 prepare_batch 处理的新建/重置 episode。
        self._pending = []
        # 从头训练：创建 pool_size 个初始 episode。
        if saved is None:
            for _ in range(config.train.pool_size):
                self.episodes.append(self.new_episode(step))
        else:
            # 恢复训练：恢复重置计数与动作采样队列。
            self.resets = saved["resets"]
            # 恢复无放回采样队列，保证续训时采样顺序一致。
            self.dataset.queue = list(saved["motion_queue"])
            # 逐个重建 episode。
            for record in saved["episodes"]:
                # Sequence 是 frozen dataclass，可直接用字段字典重建。
                sequence = Sequence(**record["sequence"])
                # State 中的张量搬到训练设备，其余字段原样保留。
                state = {name: value.to(device) if isinstance(value, torch.Tensor) else value
                         for name, value in record["state"].items()}
                # 历史状态需要单独重建为 History。
                if state["history"] is not None:
                    state["history"] = History(**{k: v.to(device) for k, v in state["history"].items()})
                # 用保存的材质、布料开关与迭代预算重建 solver/episode。
                self.episodes.append(self.build_episode(sequence, Material(**record["material"]),
                                                        record["cloth_contact"], State(**state),
                                                        iterations=record["iterations"]))

        # 为所有新建/恢复但尚未准备状态的 episode 计算接触与惯性目标。
        self.prepare_pending()

    # 批量准备待处理 episode，然后清空队列。
    def prepare_pending(self):
        # prepare_batch 会就地写入 state 并缓存轨迹模板。
        prepare_batch(self._pending)
        # 清空后等待下一轮新 episode。
        self._pending.clear()

    # 构建（或重建）一个 episode。
    # 参数：
    #   sequence: 数据采样结果；
    #   material: 该 episode 的随机材质；
    #   cloth_contact: 是否启用布料接触；
    #   state: 可选，恢复时传入；None 表示从初始帧开始；
    #   iterations: 可选，覆盖 solver 内层迭代数；
    #   replacing: 可选，被替换的旧 episode，用于复用 body_query/detector/graph 等资源。
    def build_episode(self, sequence, material, cloth_contact, state=None, *, iterations=None, replacing=None):
        # 缓存键：相同 garment 与 pin 状态的 episode 共享模型拓扑与构建器。
        key = (sequence.garment, sequence.pin_frames is not None)
        # 尝试复用 ModelBuilder。
        builder = self._builder_cache.get(key)
        if builder is None:
            # 首次遇到该键时创建构建器；pinned 掩码决定哪些顶点固定。
            builder = ModelBuilder(sequence.rest.to(self.device), sequence.faces.to(self.device),
                                   pinned=sequence.pin_mask.to(self.device))
            self._builder_cache[key] = builder
        # 物理 dt 用 sequence.dt（30Hz 上采样后可能为 1/300 s），其余物理参数来自配置。
        model = builder.build(material, replace(self.config.physics, dt=sequence.dt),
                              filter_rings=self.config.solver.filter_rings)
        # 迭代预算：恢复/采样时可能覆盖默认 solver.iterations。
        if iterations is None:
            solver_config = self.config.solver
        # 否则用 replace 构造只修改 iterations 的 solver 配置。
        else:
            solver_config = replace(self.config.solver, iterations=iterations)

        # body_query 只有拓扑兼容时才复用。
        body_query = None
        # 从被替换的旧 episode 回收 detector 与 body_query。
        if replacing is not None:
            old_key = (replacing.sequence.garment, replacing.sequence.pin_frames is not None)
            # detector 按缓存键分池，供同拓扑 episode 复用。
            self._detector_pool.setdefault(old_key, []).append(replacing.solver.detector)
            # 取旧 body_query；只有面数一致（同一人体拓扑）时才可复用。
            old_bq = replacing.solver.body_query
            # reset_mesh 清空 BVH 缓存但保留面分量；随后作为新 solver 的 body_query。
            if old_bq is not None and len(old_bq.faces) == len(sequence.body_faces):
                old_bq.reset_mesh()
                body_query = old_bq
        # 尝试从 detector 池取一个。
        det_list = self._detector_pool.get(key)
        detector = det_list.pop() if det_list else None
        # 取缓存的图与 pin 索引。
        cached_graph = self._graph_cache.get(key)
        cached_pins = self._pin_cache.get(key)
        # 构造 Solver；传入缓存对象可避免重复建图/建查询器。
        solver = Solver(model, self.network, sequence.body_faces.to(self.device),
                        config=solver_config, body_query=body_query,
                        detector=detector, graph=cached_graph, pin_indices=cached_pins)
        # 首次构建的 graph/pin_indices 写入缓存。
        if cached_graph is None:
            self._graph_cache[key] = solver.graph
        if cached_pins is None:
            self._pin_cache[key] = solver.pin_indices
        # 新 episode：初始位置为 sequence.initial_positions，速度为零。
        if state is None:
            positions = sequence.initial_positions.to(self.device)
            state = State(positions, torch.zeros_like(positions))
        # 根据已推进的帧号构造当前控制输入。
        control = control_at(sequence, state.frame, self.device)
        # 组装 Episode。
        episode = Episode(sequence, solver, state, control, cloth_contact)
        # 新 episode 尚未准备接触/惯性，加入 pending 等待 prepare_batch。
        if state.candidate is None:
            self._pending.append(episode)
        # 恢复的 episode 已经有 candidate/inertial，直接重建当前帧的接触与轨迹缓存。
        else:
            # 人体接触与布料碰撞快照；detect 使用当前惯性位置作为参考。
            state.body_contact = solver.body_query.query(state.positions, control.body_next, control.body_current)
            state.collision_snapshot = solver.detect(state.inertial)
            # 缓存静态轨迹模板。
            cache_episode_trajectory(episode)
        return episode

    # 新建一个 episode，并按课程学习与随机配置采样。
    # replacing 用于资源复用（reset 时传入旧 episode）。
    def new_episode(self, step, replacing=None):
        # 训练调度配置。
        config = self.config.train
        # 当前步可用的 horizon 列表。
        available = horizons(config, step)
        # 统计每个 horizon 已有多少 episode（排除即将被替换的）。
        counts = {h: sum(e.sequence.num_steps == h for e in self.episodes if e is not replacing)
                  for h in available}
        # 过滤掉达到 horizon_caps 上限的 horizon。
        available = [h for h in available if counts[h] < config.horizon_caps.get(h, config.pool_size)]
        # 所有可用 horizon 都满了，说明池配置或解锁逻辑有误。
        if not available:
            raise ValueError("no unlocked episode horizon has room for another slot")
        # 在可用 horizon 中均匀选择。
        horizon = available[int(torch.randint(len(available), (), generator=self.generator))]
        # 时间上采样倍数的候选。
        subdivisions = config.dt_subdivisions
        # 采样动作窗口；steps=horizon 是目标长度，动作过短时会被截断。
        sequence = self.dataset.sample(
            self.generator, steps=horizon,
            factor=subdivisions[int(torch.randint(len(subdivisions), (), generator=self.generator))])

        # 按 material_ranges 采样材质参数。
        values = {}
        # 每个参数先取 [0,1) 随机数，再映射到区间；
        # edge_ke 用对数均匀采样以覆盖多个数量级，其余线性均匀。
        for name, (low, high) in config.material_ranges.items():
            fraction = float(torch.rand((), generator=self.generator))
            if name == "edge_ke":
                values[name] = math.exp(math.log(low) + fraction * math.log(high / low))
            else:
                values[name] = low + fraction * (high - low)
        # 以 cloth_contact_prob 的概率启用布料-布料接触。
        contact = float(torch.rand((), generator=self.generator)) < config.cloth_contact_prob
        # 默认迭代预算来自 solver 配置。
        iterations = self.config.solver.iterations
        # 若配置了候选预算，则随机选择一个。
        if config.iteration_budgets is not None:
            budgets = config.iteration_budgets
            iterations = budgets[int(torch.randint(len(budgets), (), generator=self.generator))]
        # 构造 episode；replace 只覆盖被随机化的材质字段。
        return self.build_episode(sequence, replace(self.config.material, **values), contact,
                                  iterations=iterations, replacing=replacing)

    # 重置指定 episode：用新采样的 episode 替换，并累计重置次数。
    def reset(self, index, step):
        self.episodes[index] = self.new_episode(step, self.episodes[index])
        self.resets += 1

    # 接受本 batch 的 StepResult 列表（来自 TrainingBatch.iterate*）。
    # 对每个 episode：更新 candidate/history 与迭代计数。
    # 若内层迭代达到预算，则结算该帧：
    #   - 检查边拉伸是否在允许范围；
    #   - 计算本帧速度；
    #   - 正常则 finish 推进到下一帧（或序列结束后重置），失败则重置。
    # 未达到预算的 episode 提交物理梯度缓存，等待下一次迭代。
    @torch.no_grad()
    def accept_many(self, completed, step):
        # 已完成当前帧、等待结算的 episode 索引。
        ready = []
        # 按 garment 分组，因为 edge_ratios 需要同一模型的静止拓扑。
        groups = {}
        # 逐个接受 StepResult。
        for index, result in completed:
            # 取出该 episode 并接受本步结果。
            episode = self.episodes[index]
            # solver.accept 会更新 state.candidate/history 并 iteration += 1。
            episode.solver.accept(episode.state, result)
            # 达到内层迭代预算：本帧结束。
            if episode.state.iteration == episode.solver.config.iterations:
                # 清空梯度缓存，下一帧重新计算。
                episode._cache.clear_gradient()
                # 记录待结算索引，并按 garment 分组。
                ready.append(index)
                groups.setdefault(episode.sequence.garment, []).append(index)
            else:
                # 未达到预算：提交本步梯度缓存供下一次迭代复用。
                episode._cache.commit_gradient()

        # bad: 每个待结算 episode 是否因边拉伸过大而失败；
        # velocities: 每个待结算 episode 的帧速度。
        bad = {}
        velocities = {}
        checks = []
        # checked_indices 与 checks 的拼接顺序一致。
        checked_indices = []
        # 逐 garment 组检查。
        for indices in groups.values():
            # 同组共享同一 garment 的静止拓扑；edge_ratios 只依赖 edges 与 rest_edge_length。
            model = self.episodes[indices[0]].solver.model
            # 候选位置与上一帧位置，形状 [G,N,3]。
            positions = torch.stack([self.episodes[i].state.candidate for i in indices])
            previous = torch.stack([self.episodes[i].state.positions for i in indices])
            # 当前候选位置相对静止网格的边拉伸比。
            ratios = model.edge_ratios(positions)
            # 坏边比例超过阈值即判定该 episode 失败。
            failed = ((ratios > self.config.train.max_edge_ratio).float().mean(-1)
                      > self.config.train.max_bad_edge_fraction)
            # 收集失败标志与对应索引。
            checks.append(failed)
            checked_indices.extend(indices)
            # 本帧速度 = (candidate - previous_positions)/dt。
            timesteps = positions.new_tensor([self.episodes[i].solver.model.config.dt for i in indices])[:, None, None]
            # 按 episode 索引记录速度。
            velocities.update(zip(indices, (positions - previous) / timesteps))
        # 汇总所有组的失败标志。
        if checks:
            bad.update(zip(checked_indices, torch.cat(checks).cpu().tolist()))

        # 逐个结算待处理 episode。
        for index in ready:
            episode = self.episodes[index]
            state = episode.state
            # 失败样本直接重置，避免污染训练数据。
            if bad[index]:
                self.reset(index, step)
                continue
            # 正常结算：用本帧速度推进状态（frame += 1）。
            episode.solver.finish(state, velocity=velocities[index])
            # 序列结束时重置为新 episode。
            if state.frame == episode.sequence.num_steps:
                self.reset(index, step)
            # 否则更新到下一帧的控制输入，并加入 pending 等待 prepare_batch。
            else:
                episode.control = control_at(episode.sequence, state.frame, self.device)
                self._pending.append(episode)

    # 生成池检查点：重置计数、动作采样队列与所有 episode 状态。
    def checkpoint(self):
        return {
            # 保存为普通 dict，供 torch.save。
            "resets": self.resets,
            # 恢复时写回 dataset.queue。
            "motion_queue": list(self.dataset.queue),
            # 每个 episode 的可恢复状态。
            "episodes": [episode.checkpoint() for episode in self.episodes],
        }
