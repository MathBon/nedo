"""Coupled cloth + deformable body solver with shared NeDO weights, joint DAT, and CUDA Graph."""
from dataclasses import dataclass, replace
import math
from weakref import proxy

import torch
import triton
import warp as wp

from ..collision import GridQuery, pack
from ..collision.joint import BodyDAT, JointBodyConfig
from ..collision.topology import mesh_topology
from ..energy import StitchEnergy
from ..energy.kernels import (
    build_primitive_boxes,
    cloth_ee_gradient,
    cloth_vt_gradient,
    combined_ee_gradient,
    combined_vt_gradient,
    elasticity_gradient,
    vertex_gradient,
)
from ..energy.physical import _stretching_coefficients
from ..nn.fused import FusedOptimizer
from ..nn.network import MeshGraph
from ..state import ContactPairs, ContactSnapshot, History
from ..warp_utils import from_torch, stream_from_torch, warp_stream
from .solver import _INIT_MODES, _predict_step

wp.set_module_options({"enable_backward": False})

# Status buffer layout (slots 4 & 5 match CountingEngine._scatter_bucketed_impl).
_ITER, _REFRESH, _LIMIT, _UPDATED = wp.constant(0), wp.constant(1), wp.constant(2), wp.constant(3)
_VT_COUNT, _EE_COUNT, _OVERFLOW, _DETECTIONS = wp.constant(4), wp.constant(5), wp.constant(6), wp.constant(7)
_STATUS_SIZE = 8


@wp.kernel(enable_backward=False)
def _reset_step_status(status: wp.array[int], prepare_pending: wp.array[int], finish_flag: wp.array[int],
                       condition: wp.array[int], limit: int, do_finish: int, first_step: int):
    if first_step != 0:
        status[_OVERFLOW] = 0
        status[_DETECTIONS] = 0
    elif status[_REFRESH] != 0:
        status[_OVERFLOW] = 1
    if status[_OVERFLOW] == 0:
        status[_ITER] = 0
        status[_REFRESH] = 0
        status[_LIMIT] = limit
        status[_UPDATED] = 0
        prepare_pending[0] = 1
        finish_flag[0] = do_finish
    else:
        prepare_pending[0] = 0
        status[_ITER] = limit
        condition[0] = 0
        finish_flag[0] = 0


@wp.kernel(enable_backward=False)
def _body_anim_delta(x_prev: wp.array[wp.vec3], body_curr: wp.array[wp.vec3],
                     body_next: wp.array[wp.vec3], x_pred: wp.array[wp.vec3], nv: int):
    i = wp.tid()
    x_pred[nv + i] = x_prev[nv + i] + (body_next[i] - body_curr[i])


@wp.kernel(enable_backward=False)
def _body_rest_shape(target_surf: wp.array[wp.vec3], surf_faces: wp.array2d[wp.int32],
                     dm_out: wp.array3d[float], area_out: wp.array[float]):
    idx = wp.tid()
    a, b, c = target_surf[surf_faces[idx, 0]], target_surf[surf_faces[idx, 1]], target_surf[surf_faces[idx, 2]]
    e1, e2 = b - a, c - a
    l1 = wp.max(wp.length(e1), 1.0e-8)
    u1 = e1 / l1
    n = wp.cross(e1, e2)
    area2 = wp.max(wp.length(n), 1.0e-12)
    u2 = wp.cross(n / area2, u1)
    x2 = wp.dot(e2, u1)
    y2 = wp.max(wp.dot(e2, u2), 1.0e-8)
    dm_out[idx, 0, 0] = 1.0 / l1
    dm_out[idx, 0, 1] = -x2 / (l1 * y2)
    dm_out[idx, 1, 0] = 0.0
    dm_out[idx, 1, 1] = 1.0 / y2
    area_out[idx] = 0.5 * area2


@wp.kernel(enable_backward=False)
def _attachment_targets_surf(x_curr: wp.array[wp.vec3], att_body_ids: wp.array2d[wp.int32],
                             att_bary: wp.array2d[float], att_offsets: wp.array[wp.vec3],
                             targets_out: wp.array[wp.vec3], nv: int):
    row = wp.tid()
    p0 = x_curr[nv + att_body_ids[row, 0]]
    p1 = x_curr[nv + att_body_ids[row, 1]]
    p2 = x_curr[nv + att_body_ids[row, 2]]
    e1 = p1 - p0
    first = e1 / wp.max(wp.length(e1), 1.0e-12)
    n_raw = wp.cross(first, p2 - p0)
    normal = n_raw / wp.max(wp.length(n_raw), 1.0e-12)
    second = wp.cross(normal, first)
    off = att_offsets[row]
    targets_out[row] = (
        att_bary[row, 0] * p0 + att_bary[row, 1] * p1 + att_bary[row, 2] * p2
        + off[0] * first + off[1] * second + off[2] * normal
    )


@wp.kernel(enable_backward=False)
def _init_body_spring_gradient(x_curr: wp.array[wp.vec3], body_target: wp.array[wp.vec3],
                               grad: wp.array[wp.vec3], nv: int, k_target: float):
    i = wp.tid()
    grad[nv + i] = k_target * (x_curr[nv + i] - body_target[i])


@wp.kernel(enable_backward=False)
def _body_laplacian_gradient(x_curr: wp.array[wp.vec3], body_target: wp.array[wp.vec3],
                             edges: wp.array2d[wp.int32], grad: wp.array[wp.vec3], nv: int, k_lap: float):
    idx = wp.tid()
    u, v = edges[idx, 0], edges[idx, 1]
    d = k_lap * ((x_curr[nv + u] - body_target[u]) - (x_curr[nv + v] - body_target[v]))
    wp.atomic_add(grad, nv + u, d)
    wp.atomic_add(grad, nv + v, -d)


@wp.kernel(enable_backward=False)
def _apply_joint_updates(x_curr: wp.array[wp.vec3], c_upd: wp.array[wp.vec3],
                         b_upd: wp.array[wp.vec3], x_prop: wp.array[wp.vec3], nv: int):
    i = wp.tid()
    x_prop[i] = x_curr[i] + (c_upd[i] if i < nv else b_upd[i - nv])


@wp.kernel(enable_backward=False)
def _apply_pins(x_prop: wp.array[wp.vec3], pin_indices: wp.array[wp.int64], pin_targets: wp.array[wp.vec3]):
    i = wp.tid()
    x_prop[pin_indices[i]] = pin_targets[i]


@wp.kernel(enable_backward=False)
def _accept_joint(x_curr: wp.array[wp.vec3], x_new: wp.array[wp.vec3],
                  c_g: wp.array[wp.vec3], c_ls: wp.array[wp.vec3],
                  b_g: wp.array[wp.vec3], b_ls: wp.array[wp.vec3],
                  c_lg: wp.array[wp.vec3], c_lu: wp.array[wp.vec3], c_log_scale: wp.array[wp.vec3],
                  b_lg: wp.array[wp.vec3], b_lu: wp.array[wp.vec3], b_log_scale: wp.array[wp.vec3],
                  status: wp.array[int], condition: wp.array[int], host_refresh: wp.array[int],
                  nv: int, max_ls: float):
    i = wp.tid()
    d = x_new[i] - x_curr[i]
    x_curr[i] = x_new[i]
    if i < nv:
        c_lu[i] = d
        c_lg[i] = c_g[i]
    else:
        j = i - nv
        b_lu[j] = d
        b_lg[j] = b_g[j]
    if i == 0:
        cs, bs = c_ls[0], b_ls[0]
        c_log_scale[0] = wp.vec3(wp.min(cs[0], max_ls), wp.min(cs[1], max_ls), wp.min(cs[2], max_ls))
        b_log_scale[0] = wp.vec3(wp.min(bs[0], max_ls), wp.min(bs[1], max_ls), wp.min(bs[2], max_ls))
        status[_ITER] += 1
        status[_REFRESH] = host_refresh[0]
        condition[0] = wp.int32(status[_ITER] < status[_LIMIT] and status[_REFRESH] == 0)


@wp.kernel(enable_backward=False)
def _maybe_finish_joint(x_curr: wp.array[wp.vec3], x_prev: wp.array[wp.vec3],
                        c_vel: wp.array[wp.vec3], c_prev_vel: wp.array[wp.vec3],
                        status: wp.array[int], finish_flag: wp.array[int],
                        dt: float, total_iters: int, nv: int):
    if finish_flag[0] == 0 or status[_ITER] != total_iters or status[_REFRESH] != 0:
        return
    i = wp.tid()
    if i < nv:
        c_prev_vel[i] = c_vel[i]
        c_vel[i] = (x_curr[i] - x_prev[i]) / dt
    x_prev[i] = x_curr[i]


@wp.kernel(enable_backward=False)
def _check_capacity(summary: wp.array[wp.int64], vt_cap: int, ee_cap: int, vt_rows: int, ee_rows: int,
                    vt_unbounded: bool, ee_unbounded: bool,
                    safe: wp.array[int], status: wp.array[int], condition: wp.array[int]):
    vt_total, vt_max, ee_total, ee_max = summary[0], summary[1], summary[2], summary[3]
    fits = (vt_total <= wp.int64(vt_cap) and ee_total <= wp.int64(ee_cap)
            and (not vt_unbounded or vt_max <= wp.int64(vt_rows))
            and (not ee_unbounded or ee_max <= wp.int64(ee_rows)))
    safe[0] = wp.int32(fits)
    if not fits:
        status[_REFRESH] = 1
        condition[0] = 0
        return
    status[_UPDATED] = 1
    status[_VT_COUNT] = wp.int32(vt_total)
    status[_EE_COUNT] = wp.int32(ee_total)
    status[_DETECTIONS] += 1


@wp.kernel(enable_backward=False)
def _predictor_init(refresh: wp.array[int], remaining: wp.array[int], status: wp.array[int],
                    cond: wp.array[int], max_extra: int):
    remaining[0] = max_extra
    cond[0] = wp.int32(refresh[0] != 0 and max_extra > 0 and status[_REFRESH] == 0)


@wp.kernel(enable_backward=False)
def _predictor_advance(refresh: wp.array[int], remaining: wp.array[int], status: wp.array[int], cond: wp.array[int]):
    remaining[0] -= 1
    cond[0] = wp.int32(refresh[0] != 0 and remaining[0] > 0 and status[_REFRESH] == 0)


@dataclass(frozen=True)
class DeformableBodyConfig:
    """Configuration for co-simulating an animated surface body with shared NeDO + joint DAT."""

    target_stiffness: float = 100.0
    membrane_stiffness: float = 800.0
    regularization: str = "membrane"  # "membrane" (3 terms), "laplacian" (3 terms), or "none" (2 terms)
    refresh_interval: int | None = None
    init_substeps: int = 8
    self_contact: bool = False
    query_radius_scale: float = 1.2

    def __post_init__(self):
        if self.regularization not in ("membrane", "laplacian", "none"):
            raise ValueError(f"Unknown body regularization: {self.regularization!r}")
        if self.query_radius_scale <= 0.0:
            raise ValueError(f"query_radius_scale must be positive, got {self.query_radius_scale}")


class _DeformableBodyGraph:
    """Resident multi-step CUDA Graph backed by CountingEngine + FP16 bucketed DAT/contact."""

    def __init__(self, owner: "DeformableBody", state, control):
        self.owner = proxy(owner)
        self.solver = proxy(owner.solver)
        self.cloth_net = owner.solver.inference_network()
        self.body_net = owner.body_net
        self.resident = None
        self.last_status = [0] * _STATUS_SIZE
        self._init_state(owner, state, control)
        self._init_contact_buffers(owner)
        self._capture_graph(owner, state, control)

    def _init_state(self, owner: "DeformableBody", state, control):
        dev, nv, n_surf = owner.device, owner.nv, owner.n_surf
        n_tot = nv + n_surf
        self.x_prev, self.x_curr, self.x_next, self.x_prop, self.x_pred, self.grad = [
            torch.empty((n_tot, 3), dtype=torch.float32, device=dev) for _ in range(6)
        ]
        self.cloth_prev, self.cloth_curr, self.cloth_pred, self.cloth_grad = (
            self.x_prev[:nv], self.x_curr[:nv], self.x_pred[:nv], self.grad[:nv]
        )
        self.body_curr, self.body_grad = self.x_curr[nv:], self.grad[nv:]

        prev_vel = state.velocity if state.previous_velocity is None else state.previous_velocity
        self.cloth_vel, self.cloth_prev_vel = state.velocity.clone(), prev_vel.clone()
        self.cloth_inertial = torch.empty((nv, 3), dtype=torch.float32, device=dev)
        self.cloth_history, self.body_history = state.history.clone(), owner.body_history.clone()
        self.body_curr_target = torch.empty((n_surf, 3), dtype=torch.float32, device=dev)
        self.body_next_target = torch.empty((n_surf, 3), dtype=torch.float32, device=dev)
        self.pin_targets = None if control.pin_targets is None else control.pin_targets.clone()
        self.body_dm = torch.empty((len(owner.surf_faces), 2, 2), dtype=torch.float32, device=dev)
        self.body_area = torch.empty((len(owner.surf_faces),), dtype=torch.float32, device=dev)

        for name in ("x_prev", "x_curr", "x_next", "x_prop", "x_pred", "grad",
                     "cloth_prev", "cloth_curr", "cloth_pred", "cloth_grad", "body_curr", "body_grad",
                     "cloth_vel", "cloth_prev_vel", "cloth_inertial", "body_curr_target", "body_next_target"):
            setattr(self, f"{name}_wp", from_torch(getattr(self, name), dtype=wp.vec3))
        self.body_dm_wp, self.body_area_wp = from_torch(self.body_dm), from_torch(self.body_area)
        self.pin_indices_wp = from_torch(owner.solver.pin_indices) if owner.solver.has_pins else None
        self.pin_targets_wp = None if self.pin_targets is None else from_torch(self.pin_targets, dtype=wp.vec3)

        self.cloth_lg_wp, self.cloth_lu_wp, self.cloth_ls_wp = (
            from_torch(t.reshape(-1, 3), dtype=wp.vec3)
            for t in (self.cloth_history.last_gradient, self.cloth_history.last_update, self.cloth_history.log_scale)
        )
        self.body_lg_wp, self.body_lu_wp, self.body_ls_wp = (
            from_torch(t.reshape(-1, 3), dtype=wp.vec3)
            for t in (self.body_history.last_gradient, self.body_history.last_update, self.body_history.log_scale)
        )
        if isinstance(owner.solver.energy, StitchEnergy):
            s = owner.solver.energy
            self.stitch = StitchEnergy(s.base, s.indices, s.ratios, s.stiffness, s.attachment_ids, s.attachment_stiffness)
            if len(s.attachment_ids):
                self.stitch.targets = torch.empty((len(s.attachment_ids), 3), dtype=torch.float32, device=dev)
                self.att_targets_wp = from_torch(self.stitch.targets, dtype=wp.vec3)
            else:
                self.att_targets_wp = None
        else:
            self.stitch, self.att_targets_wp = None, None

    def _init_contact_buffers(self, owner: "DeformableBody"):
        dev = owner.device
        raw = owner.joint.snapshot.contacts
        vt_res, ee_res = owner.solver.config.graph_pair_reserve or (0, 0)
        vt_cap = max(4 * triton.next_power_of_2(max(len(raw.vertex_ids), 1)), 131072, vt_res)
        ee_cap = max(4 * triton.next_power_of_2(max(len(raw.edge_a), 1)), 262144, ee_res)
        self.bucket_ends = torch.zeros(32, dtype=torch.int32, device=dev)
        self.bucket_ends_wp = wp.from_torch(self.bucket_ends)
        self.pairs = ContactPairs(
            torch.empty(vt_cap, dtype=torch.int32, device=dev), torch.empty(vt_cap, dtype=torch.int32, device=dev),
            torch.empty(ee_cap, dtype=torch.int32, device=dev), torch.empty(ee_cap, dtype=torch.int32, device=dev),
            bucket_ends=self.bucket_ends, bucket_radius=float(owner.joint.dat.query_radius),
        )
        self.snapshot = ContactSnapshot(owner.joint.snapshot.reference.clone(), self.pairs)
        self.snapshot_ref_wp = from_torch(self.snapshot.reference, dtype=wp.vec3)
        self.vt_v_wp, self.vt_f_wp, self.ee_a_wp, self.ee_b_wp = (from_torch(t) for t in self.pairs.tensors())
        self.snapshot_source = None

        self.status = torch.zeros(_STATUS_SIZE, dtype=torch.int32, device=dev)
        self.pair_counts = self.status[_VT_COUNT:_EE_COUNT + 1]
        self.refresh_flag = torch.zeros(1, dtype=torch.int32, device=dev)
        self.condition = torch.ones(1, dtype=torch.int32, device=dev)
        self.no_refresh = torch.zeros_like(self.condition)
        self.safe = torch.ones_like(self.condition)
        self.prepare_pending = torch.zeros_like(self.condition)
        self.finish_flag = torch.zeros_like(self.condition)
        self.pred_remaining = torch.zeros_like(self.condition)
        self.pred_cond = torch.zeros_like(self.condition)
        self.drift_stats = torch.zeros(11, dtype=torch.int32, device=dev)
        for name in ("status", "pair_counts", "refresh_flag", "condition", "no_refresh", "safe",
                     "prepare_pending", "finish_flag", "pred_remaining", "pred_cond", "drift_stats"):
            setattr(self, f"{name}_wp", wp.from_torch(getattr(self, name)))

        in_graph_det = not owner.joint.has_large and (
            owner.config.self_contact or owner.solver.config.collision_backend == "counting"
        )
        src = owner.joint.detector.captured_query if in_graph_det else None
        self.query_source = src
        self.query = (
            GridQuery(owner.joint.detector, src.positions, src.radius, src.epsilon, src.capacities, capture=False)
            if src is not None else None
        )
        self.prepare_in_graph = self.query is not None and owner.solver.config.reuse_contacts

    def _capture_graph(self, owner: "DeformableBody", state, control):
        dev = owner.device
        self.load(owner, state, control)
        stream = torch.cuda.Stream(device=dev)
        stream.wait_stream(torch.cuda.current_stream(dev))
        wstream = stream_from_torch(stream)
        with torch.cuda.stream(stream), wp.ScopedStream(wstream, sync_enter=False, sync_exit=False):
            if self.prepare_in_graph:
                self.prepare()
                self._predictor_step()
            self.snapshot_source = None
            self.load(owner, state, control)
            self.iteration()
            if self.query is not None:
                self.refresh()
            self.finish_flag.zero_()
            self._launch_finish()
            self.snapshot_source = None
            self.load(owner, state, control)
        torch.cuda.current_stream(dev).wait_stream(stream)
        self.pool = torch.cuda.MemPool()
        self.graph = torch.cuda.CUDAGraph()
        with (torch.cuda.graph(self.graph, stream=stream), torch.cuda.use_mem_pool(self.pool),
              wp.ScopedStream(wstream, sync_enter=False, sync_exit=False)):
            wp.capture_begin(stream=wstream, external=True)
            try:
                if self.prepare_in_graph:
                    wp.capture_if(self.prepare_pending_wp, self.prepare, stream=wstream)
                wp.capture_while(self.condition_wp, self.iteration, stream=wstream)
                self._launch_finish()
            finally:
                self.wp_graph = wp.capture_end(stream=wstream)
        self.snapshot_source = None

    def _launch_finish(self):
        owner = self.owner
        wp.launch(_maybe_finish_joint, owner.nv + owner.n_surf, inputs=[
            self.x_curr_wp, self.x_prev_wp, self.cloth_vel_wp, self.cloth_prev_vel_wp,
            self.status_wp, self.finish_flag_wp,
            float(owner.solver.model.config.dt), int(owner.solver.config.iterations), int(owner.nv),
        ])

    def mark_resident(self, state):
        self.resident = (state, state.frame)

    def is_resident(self, state):
        return (self.prepare_in_graph and self.resident is not None
                and self.resident[0] is state and self.resident[1] == state.frame
                and self.query_source is self.owner.joint.detector.captured_query)

    def fits(self, snapshot: ContactSnapshot) -> bool:
        if self.query is not None and self.query_source is not self.owner.joint.detector.captured_query:
            return False
        return all(s.numel() <= d.numel() for s, d in zip(snapshot.contacts.tensors(), self.pairs.tensors()))

    def load_snapshot(self, snapshot: ContactSnapshot):
        if snapshot is self.snapshot_source:
            return
        c = snapshot.contacts
        self.snapshot.reference.copy_(snapshot.reference)
        for dst, src in zip(self.pairs.tensors(), c.tensors()):
            dst[:len(src)].copy_(src)
        vt_n, ee_n = len(c.vertex_ids), len(c.edge_a)
        self.status[_VT_COUNT].fill_(vt_n)
        self.status[_EE_COUNT].fill_(ee_n)
        if c.bucket_ends is not None and c.bucket_radius == self.pairs.bucket_radius:
            self.bucket_ends.copy_(c.bucket_ends)
        else:
            self.bucket_ends[:16].fill_(vt_n)
            self.bucket_ends[16:].fill_(ee_n)
        self.snapshot_source = snapshot

    def load_controls(self, control):
        owner = self.owner
        if owner.has_unused:
            torch.index_select(control.body_current, 0, owner.surf_ids, out=self.body_curr_target)
            torch.index_select(control.body_next, 0, owner.surf_ids, out=self.body_next_target)
        else:
            self.body_curr_target.copy_(control.body_current)
            self.body_next_target.copy_(control.body_next)
        if self.pin_targets is not None and control.pin_targets is not None:
            self.pin_targets.copy_(control.pin_targets)

    def load(self, owner: "DeformableBody", state, control):
        nv = owner.nv
        self.x_prev[:nv].copy_(state.positions)
        self.x_prev[nv:].copy_(owner.body_surf_prev)
        self.x_curr[:nv].copy_(state.candidate)
        self.x_curr[nv:].copy_(owner.body_surf)
        prev_vel = state.velocity if state.previous_velocity is None else state.previous_velocity
        torch._foreach_copy_(
            [self.cloth_vel, self.cloth_prev_vel, self.cloth_inertial,
             self.cloth_history.last_gradient, self.cloth_history.last_update, self.cloth_history.log_scale,
             self.body_history.last_gradient, self.body_history.last_update, self.body_history.log_scale],
            [state.velocity, prev_vel, state.inertial,
             state.history.last_gradient, state.history.last_update, state.history.log_scale,
             owner.body_history.last_gradient, owner.body_history.last_update, owner.body_history.log_scale],
        )
        self.load_controls(control)
        owner._launch_body_rest_shape(self.body_next_target_wp, self.body_dm_wp, self.body_area_wp)
        self.status[_ITER].fill_(state.iteration)
        self.status[_UPDATED].zero_()
        self.status[_DETECTIONS].zero_()
        self.prepare_pending.zero_()
        self.finish_flag.zero_()
        self.load_snapshot(owner.joint.snapshot)

    def prepare(self):
        owner, solver = self.owner, self.solver
        nv, n_surf = owner.nv, owner.n_surf
        self.status[_REFRESH:_REFRESH + 1].zero_()
        dt = solver.model.config.dt
        damping = math.exp(-solver.model.config.damping_rate * dt) if solver.model.config.damping_rate else 1.0
        wp.launch(_predict_step, nv, inputs=[
            self.cloth_prev_wp, self.cloth_vel_wp, self.cloth_prev_vel_wp,
            float(dt * damping), float(dt), float(solver.model.config.gravity * dt * dt),
            int(_INIT_MODES[solver.config.initialization]), self.cloth_inertial_wp, self.cloth_pred_wp,
        ])
        if solver.has_pins and self.pin_targets_wp is not None:
            wp.launch(_apply_pins, len(solver.pin_indices), inputs=[self.cloth_inertial_wp, self.pin_indices_wp, self.pin_targets_wp])
            wp.launch(_apply_pins, len(solver.pin_indices), inputs=[self.x_pred_wp, self.pin_indices_wp, self.pin_targets_wp])
        wp.launch(_body_anim_delta, n_surf,
                  inputs=[self.x_prev_wp, self.body_curr_target_wp, self.body_next_target_wp, self.x_pred_wp, int(nv)])
        owner._launch_body_rest_shape(self.body_next_target_wp, self.body_dm_wp, self.body_area_wp)
        owner.joint.dat.project(self.snapshot, self.x_pred, self.x_prev, pair_counts=self.pair_counts,
                                positions_out=self.x_curr, refresh_out=self.refresh_flag)
        wp.capture_if(self.refresh_flag_wp, self.refresh)
        extra = max(owner.config.init_substeps - 1, 0)
        if extra > 0:
            wp.launch(_predictor_init, 1,
                      inputs=[self.refresh_flag_wp, self.pred_remaining_wp, self.status_wp, self.pred_cond_wp, int(extra)])
            wp.capture_while(self.pred_cond_wp, self._predictor_step)
        self.condition.copy_(1 - self.status[_REFRESH:_REFRESH + 1])
        self.prepare_pending.zero_()

    def _predictor_step(self):
        self.owner.joint.dat.project(self.snapshot, self.x_pred, self.x_curr, pair_counts=self.pair_counts,
                                     positions_out=self.x_next, refresh_out=self.refresh_flag)
        self.x_curr.copy_(self.x_next)
        wp.capture_if(self.refresh_flag_wp, self.refresh)
        wp.launch(_predictor_advance, 1,
                  inputs=[self.refresh_flag_wp, self.pred_remaining_wp, self.status_wp, self.pred_cond_wp])

    def iteration(self):
        owner, solver = self.owner, self.solver
        nv, n_surf = owner.nv, owner.n_surf
        n_tot = nv + n_surf
        cfg, mat = solver.model.config, solver.model.material
        base_energy = self.stitch.base if self.stitch is not None else solver.energy
        mass, faces, dm, area, hinges, bending_weight, _ = base_energy.static
        bulk, slope = _stretching_coefficients(mat)

        wp.launch(vertex_gradient, nv, inputs=[
            self.cloth_curr_wp, self.cloth_inertial_wp, self.cloth_prev_wp, mass,
            float(cfg.dt), float(cfg.gravity),
            base_energy._empty_planes, base_energy._empty_planes, base_energy._empty_planes,
            float(cfg.body_contact_radius), 0.0, float(mat.friction), float(cfg.friction_eps * cfg.dt),
            self.cloth_grad_wp, self.drift_stats_wp,
        ])
        elastic_count = max(len(solver.model.faces), len(solver.model.bending_indices))
        if elastic_count:
            wp.launch(elasticity_gradient, elastic_count, inputs=[
                self.cloth_curr_wp, faces, dm, area, hinges, bending_weight,
                float(mat.tri_ke), float(bulk), float(slope), self.cloth_grad_wp,
            ])
        if self.stitch is not None:
            if self.att_targets_wp is not None and owner._att_surf_ids_wp is not None:
                wp.launch(_attachment_targets_surf, len(self.stitch.attachment_ids), inputs=[
                    self.x_curr_wp, owner._att_surf_ids_wp, owner._att_bary_wp,
                    owner._att_offsets_wp, self.att_targets_wp, int(nv),
                ])
            self.stitch._constraints(self.cloth_curr, self.stitch.empty_values, self.cloth_grad)

        wp.launch(_init_body_spring_gradient, n_surf,
                  inputs=[self.x_curr_wp, self.body_next_target_wp, self.grad_wp, int(nv), float(owner.config.target_stiffness)])
        owner._launch_contact_gradients(
            self.x_curr_wp, self.x_prev_wp, self.snapshot_ref_wp,
            self.vt_v_wp, self.vt_f_wp, len(self.pairs.vertex_ids),
            self.ee_a_wp, self.ee_b_wp, len(self.pairs.edge_a),
            self.pair_counts_wp, self.drift_stats_wp, self.bucket_ends_wp,
            float(self.pairs.bucket_radius), self.grad_wp,
        )
        owner._launch_body_regularization(
            self.x_curr_wp, self.body_curr_wp, self.body_next_target_wp,
            self.body_dm_wp, self.body_area_wp, self.grad_wp, self.body_grad_wp,
        )

        c_update, c_hist = self.cloth_net(
            gradient=self.cloth_grad[None], history=self.cloth_history, pinned=solver.model.pinned, graph=solver.graph)
        b_update, b_hist = self.body_net(
            gradient=self.body_grad[None], history=self.body_history, pinned=owner.body_pinned, graph=owner.body_graph)
        wp.launch(_apply_joint_updates, n_tot, inputs=[
            self.x_curr_wp, from_torch(c_update[0], dtype=wp.vec3),
            from_torch(b_update[0], dtype=wp.vec3), self.x_prop_wp, int(nv),
        ])
        if solver.has_pins and self.pin_targets_wp is not None:
            wp.launch(_apply_pins, len(solver.pin_indices), inputs=[self.x_prop_wp, self.pin_indices_wp, self.pin_targets_wp])

        owner.joint.dat.project(self.snapshot, self.x_prop, self.x_curr, pair_counts=self.pair_counts,
                                positions_out=self.x_next, refresh_out=self.refresh_flag)
        host_refresh_wp = self.no_refresh_wp if self.query is not None else self.refresh_flag_wp
        wp.launch(_accept_joint, n_tot, inputs=[
            self.x_curr_wp, self.x_next_wp,
            from_torch(c_hist.last_gradient.reshape(-1, 3), dtype=wp.vec3),
            from_torch(c_hist.log_scale.reshape(-1, 3), dtype=wp.vec3),
            from_torch(b_hist.last_gradient.reshape(-1, 3), dtype=wp.vec3),
            from_torch(b_hist.log_scale.reshape(-1, 3), dtype=wp.vec3),
            self.cloth_lg_wp, self.cloth_lu_wp, self.cloth_ls_wp,
            self.body_lg_wp, self.body_lu_wp, self.body_ls_wp,
            self.status_wp, self.condition_wp, host_refresh_wp, int(nv), float(owner.max_log_scale),
        ])
        if self.query is not None:
            wp.capture_if(self.refresh_flag_wp, self.refresh)

    def refresh(self):
        self.query.positions.copy_(self.x_curr)
        self.query.calculate()
        wp.launch(_check_capacity, 1, inputs=[
            wp.from_torch(self.query.summary), len(self.pairs.vertex_ids), len(self.pairs.edge_a),
            self.query.vt.capacity, self.query.ee.capacity,
            self.query.vt.limit is None, self.query.ee.limit is None,
            self.safe_wp, self.status_wp, self.condition_wp,
        ])
        wp.capture_if(self.safe_wp, self.pack_snapshot)

    def pack_snapshot(self):
        self.snapshot.reference.copy_(self.x_curr)
        if self.query.counting is not None:
            self.query.counting.copy_pairs_into(self.pairs, self.status_wp, None, self.bucket_ends_wp)
            return
        for slot, src_t, dst_t in ((self.query.vt, self.pairs.vertex_ids, self.pairs.face_ids),
                                   (self.query.ee, self.pairs.edge_a, self.pairs.edge_b)):
            pack[(triton.cdiv(slot.counts.numel(), 4),)](
                slot.kept, slot.targets, slot.offsets, src_t, dst_t,
                slot.counts.numel(), slot.capacity, 4, 32, not slot.is_vt, num_warps=4,
            )
        self.bucket_ends[:16].copy_(self.status[_VT_COUNT:_VT_COUNT + 1].expand(16))
        self.bucket_ends[16:].copy_(self.status[_EE_COUNT:_EE_COUNT + 1].expand(16))

    def _sync_detector_buffers(self):
        if self.query is not None and self.last_status[_UPDATED] and self.query.counting is None:
            self.owner.joint.detector.buffers["vt"] = (self.query.vt.targets, self.query.vt.counts)
            self.owner.joint.detector.buffers["ee"] = (self.query.ee.targets, self.query.ee.counts)

    def run(self):
        self.status[_LIMIT].fill_(self.solver.config.iterations)
        self.condition.fill_(1)
        self.graph.replay()
        self.last_status = self.status.tolist()
        self._sync_detector_buffers()
        return self.last_status[_ITER], self.last_status[_REFRESH]

    def run_resident_batch(self, controls, *, do_finish_last: bool) -> bool:
        stream = stream_from_torch(torch.cuda.current_stream(self.owner.device))
        last_idx = len(controls) - 1
        for idx, control in enumerate(controls):
            self.load_controls(control)
            do_finish = int(do_finish_last) if idx == last_idx else 1
            with wp.ScopedStream(stream, sync_enter=False, sync_exit=False):
                wp.launch(_reset_step_status, 1, inputs=[
                    self.status_wp, self.prepare_pending_wp, self.finish_flag_wp, self.condition_wp,
                    int(self.solver.config.iterations), do_finish, int(idx == 0),
                ])
            self.graph.replay()
        self.last_status = self.status.tolist()
        self._sync_detector_buffers()
        return bool(self.last_status[_OVERFLOW] or self.last_status[_REFRESH])

    def store_snapshot(self, owner: "DeformableBody"):
        if self.query is not None and self.last_status[_UPDATED] and not self.last_status[_REFRESH]:
            vt_n, ee_n = self.last_status[_VT_COUNT], self.last_status[_EE_COUNT]
            pairs = ContactPairs(
                self.pairs.vertex_ids[:vt_n].clone(), self.pairs.face_ids[:vt_n].clone(),
                self.pairs.edge_a[:ee_n].clone(), self.pairs.edge_b[:ee_n].clone(),
                bucket_ends=self.bucket_ends.clone(), bucket_radius=self.pairs.bucket_radius,
            )
            owner.joint.snapshot = ContactSnapshot(self.snapshot.reference.clone(), pairs)
            self.snapshot_source = owner.joint.snapshot

    def store(self, owner: "DeformableBody", state, *, materialize_snapshot: bool = True):
        state.candidate, state.inertial = self.cloth_curr.clone(), self.cloth_inertial.clone()
        state.history = self.cloth_history.clone()
        owner.body_surf, owner.body_history = self.body_curr.clone(), self.body_history.clone()
        if materialize_snapshot:
            self.store_snapshot(owner)


class DeformableBody:
    """Coupled cloth + deformable surface body stepper with minimal 3-term body gradient:
        g_b = k_target * (x_b - x_target) + g_reg(x_b; x_target) + g_contact(x_c, x_b).
    """

    def __init__(self, solver, body: torch.Tensor, body_faces: torch.Tensor,
                 config: DeformableBodyConfig | None = None, targets=None, attachments=None):
        if not len(body_faces):
            raise ValueError("DeformableBody requires a non-empty body surface mesh")
        wp.init()
        self.solver, self.config, self.targets = solver, config or DeformableBodyConfig(), targets
        self.device, self.nv, self.nb = body.device, len(solver.model.rest), len(body)
        self.positions = body.clone()

        body_surface = torch.zeros(self.nb, dtype=torch.bool, device=self.device)
        body_surface[body_faces.flatten()] = True
        self.surf_ids = body_surface.nonzero().flatten()
        self.n_surf = len(self.surf_ids)
        self.has_unused = not bool(body_surface.all())

        local_map = torch.full((self.nb,), -1, dtype=torch.long, device=self.device)
        local_map[self.surf_ids] = torch.arange(self.n_surf, device=self.device)
        surf_faces = local_map[body_faces].contiguous()
        surf_edges, _, _ = mesh_topology(surf_faces)
        self.surf_faces = surf_faces.int().contiguous()
        self.surf_edges = surf_edges.int().contiguous()
        self.surf_faces_wp, self.surf_edges_wp = from_torch(self.surf_faces), from_torch(self.surf_edges)
        self.body_surf = body[self.surf_ids].contiguous().clone()
        self.body_surf_prev = self.body_surf.clone()

        jb_cfg = JointBodyConfig(refresh_interval=self.config.refresh_interval, self_contact=self.config.self_contact)
        joint_cfg = replace(solver.config, query_radius=solver.config.query_radius * self.config.query_radius_scale)
        self.joint = BodyDAT(solver.model, self.body_surf, surf_faces, joint_cfg, jb_cfg)
        self.max_log_scale = math.log(0.5 * self.joint.dat.gamma * self.joint.dat.query_radius)

        self._empty_hinges = from_torch(torch.empty((0, 4), dtype=torch.int32, device=self.device))
        self._empty_bweight = from_torch(torch.empty(0, dtype=torch.float32, device=self.device))
        self._att_surf_ids_wp = self._att_bary_wp = self._att_offsets_wp = None
        if attachments is not None and attachments[0].numel():
            remapped = local_map[attachments[0]]
            if bool((remapped >= 0).all()):
                self._att_surf_ids = remapped.int().contiguous()
                self._att_bary = attachments[1].float().contiguous()
                self._att_offsets = attachments[2].float().contiguous()
                self._att_surf_ids_wp = from_torch(self._att_surf_ids)
                self._att_bary_wp = from_torch(self._att_bary)
                self._att_offsets_wp = from_torch(self._att_offsets, dtype=wp.vec3)

        loops = torch.arange(self.n_surf, device=self.device).expand(2, -1)
        self.body_graph = MeshGraph.build(torch.cat((surf_edges.T, surf_edges.T.flip(0), loops), dim=1), self.n_surf)
        self.body_pinned = torch.zeros(self.n_surf, dtype=torch.bool, device=self.device)
        self.body_net = (
            FusedOptimizer(solver.network, self.body_graph, self.n_surf)
            if FusedOptimizer.supports(solver.network) else solver.network
        )
        self.body_history: History | None = None

        sm = wp.get_device(str(self.device)).sm_count
        self._contact_launch_size = sm * 16 * 256 if sm else (1 << 30)
        n_tot, nf_tot, ne_tot = self.nv + self.n_surf, len(self.joint.model.faces), len(self.joint.model.edges)
        self._vert_hx = torch.empty(n_tot, dtype=torch.int32, device=self.device)
        self._vert_hyz = torch.empty((n_tot, 2), dtype=torch.int32, device=self.device)
        self._face_hx = torch.empty(nf_tot, dtype=torch.int32, device=self.device)
        self._face_hyz = torch.empty((nf_tot, 2), dtype=torch.int32, device=self.device)
        self._edge_hx = torch.empty(ne_tot, dtype=torch.int32, device=self.device)
        self._edge_hyz = torch.empty((ne_tot, 2), dtype=torch.int32, device=self.device)
        self._vert_hx_wp, self._face_hx_wp, self._edge_hx_wp = (
            from_torch(t) for t in (self._vert_hx, self._face_hx, self._edge_hx)
        )
        self._vert_hyz_wp, self._face_hyz_wp, self._edge_hyz_wp = (
            from_torch(t, dtype=wp.vec2i) for t in (self._vert_hyz, self._face_hyz, self._edge_hyz)
        )
        self._empty_hx = from_torch(torch.empty(0, dtype=torch.int32, device=self.device))
        self._empty_hyz = from_torch(torch.empty((0, 2), dtype=torch.int32, device=self.device), dtype=wp.vec2i)
        self._empty_counts_wp = from_torch(torch.empty(0, dtype=torch.int32, device=self.device))
        self._eager_bufs = None
        self.iteration_graph = None
        self.metrics: dict = {}

    def _launch_body_rest_shape(self, target_wp, dm_wp, area_wp):
        if self.config.regularization == "membrane" and self.config.membrane_stiffness > 0.0:
            wp.launch(_body_rest_shape, len(self.surf_faces),
                      inputs=[target_wp, self.surf_faces_wp, dm_wp, area_wp])

    def _launch_contact_gradients(self, x_curr_wp, x_prev_wp, ref_wp, vt_v_wp, vt_f_wp, vt_cap: int,
                                  ee_a_wp, ee_b_wp, ee_cap: int, pair_counts_wp, drift_stats_wp,
                                  bucket_ends_wp, bucket_radius: float, grad_wp):
        if not (vt_cap or ee_cap):
            return
        cfg, mat = self.solver.model.config, self.solver.model.material
        vhx, vhyz = (self._vert_hx_wp, self._vert_hyz_wp) if vt_cap else (self._empty_hx, self._empty_hyz)
        fhx, fhyz = (self._face_hx_wp, self._face_hyz_wp) if vt_cap else (self._empty_hx, self._empty_hyz)
        ehx, ehyz = (self._edge_hx_wp, self._edge_hyz_wp) if ee_cap else (self._empty_hx, self._empty_hyz)
        prim_raw = max(self.nv + self.n_surf, len(self.joint.model.faces) if vt_cap else 0,
                       len(self.joint.model.edges) if ee_cap else 0)
        wp.launch(build_primitive_boxes, ((prim_raw + 255) // 256) * 256, inputs=[
            x_curr_wp, ref_wp, self.joint.faces_wp, self.joint.edges_wp,
            vhx, vhyz, fhx, fhyz, ehx, ehyz,
            float(max(cfg.cloth_contact_radius, cfg.body_contact_radius)), drift_stats_wp,
        ])
        cf = mat.friction if mat.cloth_friction is None else mat.cloth_friction
        eps = float(cfg.friction_eps * cfg.dt)
        same = (cfg.cloth_contact_radius == cfg.body_contact_radius
                and cfg.cloth_contact_stiffness == cfg.body_contact_stiffness and cf == mat.friction)
        if vt_cap:
            s = min(vt_cap, self._contact_launch_size)
            if same:
                wp.launch(cloth_vt_gradient, s, inputs=[
                    x_curr_wp, x_prev_wp, self.joint.faces_wp, vhx, vhyz, fhx, fhyz, vt_v_wp, vt_f_wp,
                    float(cfg.cloth_contact_radius), float(cfg.cloth_contact_stiffness), float(cf), eps,
                    pair_counts_wp, drift_stats_wp, bucket_ends_wp, bucket_radius, int(s), grad_wp,
                ])
            else:
                wp.launch(combined_vt_gradient, s, inputs=[
                    x_curr_wp, x_prev_wp, self.joint.faces_wp, vhx, vhyz, fhx, fhyz, vt_v_wp, vt_f_wp,
                    int(self.nv), int(self.joint.nf),
                    float(cfg.cloth_contact_radius), float(cfg.cloth_contact_stiffness), float(cf),
                    float(cfg.body_contact_radius), float(cfg.body_contact_stiffness), float(mat.friction), eps,
                    pair_counts_wp, drift_stats_wp, bucket_ends_wp, bucket_radius, int(s), grad_wp,
                ])
        if ee_cap:
            s = min(ee_cap, self._contact_launch_size)
            if same:
                wp.launch(cloth_ee_gradient, s, inputs=[
                    x_curr_wp, x_prev_wp, self.joint.edges_wp, ehx, ehyz, ee_a_wp, ee_b_wp,
                    float(cfg.cloth_contact_radius), float(cfg.cloth_contact_stiffness), float(cf), eps,
                    float(self.solver.config.edge_eps),
                    pair_counts_wp, drift_stats_wp, bucket_ends_wp, bucket_radius, int(s), grad_wp,
                ])
            else:
                wp.launch(combined_ee_gradient, s, inputs=[
                    x_curr_wp, x_prev_wp, self.joint.edges_wp, ehx, ehyz, ee_a_wp, ee_b_wp, int(self.joint.ne),
                    float(cfg.cloth_contact_radius), float(cfg.cloth_contact_stiffness), float(cf),
                    float(cfg.body_contact_radius), float(cfg.body_contact_stiffness), float(mat.friction),
                    eps, float(self.solver.config.edge_eps),
                    pair_counts_wp, drift_stats_wp, bucket_ends_wp, bucket_radius, int(s), grad_wp,
                ])

    def _launch_body_regularization(self, x_curr_wp, body_curr_wp, body_target_wp,
                                    body_dm_wp, body_area_wp, grad_wp, body_grad_wp):
        reg, k_reg = self.config.regularization, float(self.config.membrane_stiffness)
        if reg == "membrane" and k_reg > 0.0:
            bulk_b = 3.0 * k_reg
            slope_b = (bulk_b * (1.0e-10 - 1.0) - k_reg) / 2.0e-10
            wp.launch(elasticity_gradient, len(self.surf_faces), inputs=[
                body_curr_wp, self.surf_faces_wp, body_dm_wp, body_area_wp,
                self._empty_hinges, self._empty_bweight, k_reg, bulk_b, slope_b, body_grad_wp,
            ])
        elif reg == "laplacian" and k_reg > 0.0:
            wp.launch(_body_laplacian_gradient, len(self.surf_edges),
                      inputs=[x_curr_wp, body_target_wp, self.surf_edges_wp, grad_wp, int(self.nv), k_reg])

    def _sync_full_positions(self, target_full: torch.Tensor):
        if self.has_unused:
            self.positions.copy_(target_full)
            self.positions[self.surf_ids] = self.body_surf
        else:
            self.positions.copy_(self.body_surf)

    def _compute_metrics(self, prev_body_full: torch.Tensor, target_full: torch.Tensor, detections: int):
        surf_tgt = target_full[self.surf_ids] if self.has_unused else target_full
        err = (self.body_surf - surf_tgt).norm(dim=-1)
        e0, e1 = self.surf_edges[:, 0].long(), self.surf_edges[:, 1].long()
        e_cur = (self.body_surf[e1] - self.body_surf[e0]).norm(dim=-1)
        e_tgt = (surf_tgt[e1] - surf_tgt[e0]).norm(dim=-1).clamp_min(1e-6)
        self.metrics = {
            "iterations": self.solver.config.iterations,
            "body_motion_max_mm": float((target_full - prev_body_full).norm(dim=-1).max()) * 1000.0,
            "body_target_mean_mm": float(err.mean() * 1000.0),
            "body_target_rms_mm": float(err.square().mean().sqrt() * 1000.0),
            "body_target_p99_mm": float(torch.quantile(err, 0.99) * 1000.0),
            "body_target_max_mm": float(err.max() * 1000.0),
            "body_edge_max": float((e_cur / e_tgt).max()),
            "joint_detections": detections,
        }

    def _can_use_graph(self) -> bool:
        if not self.solver.config.cuda_graph or self.solver.network.training or self.device.type != "cuda":
            return False
        if isinstance(self.solver.energy, StitchEnergy) and len(self.solver.energy.attachment_ids):
            return self._att_surf_ids_wp is not None
        return True

    def _prepare_host(self, state, control):
        solver = self.solver
        self.body_surf_prev.copy_(self.body_surf)
        target_surf = control.body_next[self.surf_ids].contiguous() if self.has_unused else control.body_next
        curr_surf = control.body_current[self.surf_ids].contiguous() if self.has_unused else control.body_current
        if state.previous_velocity is None:
            state.previous_velocity = state.velocity.clone()
        state.inertial, cloth_tgt = solver.predict(state, control)
        body_tgt = self.body_surf_prev + (target_surf - curr_surf)
        state.candidate = state.positions.clone()
        for _ in range(self.config.init_substeps):
            c_prev, b_prev = state.candidate, self.body_surf
            state.candidate, self.body_surf = self.joint.project(c_prev, b_prev, cloth_tgt, body_tgt)
            if not self.joint.last_body_moved and (cloth_tgt - state.candidate).abs().max() < 1e-6:
                break
            if (cloth_tgt - state.candidate).abs().max() < 1e-6 and (body_tgt - self.body_surf).abs().max() < 1e-6:
                break
            if (state.candidate - c_prev).abs().max() < 1e-7 and (self.body_surf - b_prev).abs().max() < 1e-7:
                break
        state.collision_snapshot = self.joint.cloth_snapshot
        state.iteration = 0
        if state.history is None:
            state.history = solver.network.initial_history(state.positions[None])
        if self.body_history is None:
            self.body_history = solver.network.initial_history(self.body_surf[None])
        return target_surf

    def _step_graph(self, state, control, *, compute_energy: bool):
        prev_body_full = self.positions.clone()
        det_before = self.joint.detections
        graph, loaded = self.iteration_graph, False
        while state.iteration < self.solver.config.iterations:
            if graph is None or not graph.fits(self.joint.snapshot):
                if loaded:
                    graph.store(self, state)
                graph = _DeformableBodyGraph(self, state, control)
                self.iteration_graph, loaded = graph, False
            if not loaded:
                graph.load(self, state, control)
                loaded = True
            else:
                graph.load_snapshot(self.joint.snapshot)
            state.iteration, refresh = graph.run()
            state.candidate, self.body_surf = graph.cloth_curr, graph.body_curr
            if refresh:
                self.joint.detect(self.joint.pack(state.candidate, self.body_surf))
        graph.store(self, state, materialize_snapshot=compute_energy or not graph.prepare_in_graph)
        can_reside = graph.prepare_in_graph and graph.fits(self.joint.snapshot)
        self.joint.detections += graph.last_status[_DETECTIONS]
        self._sync_full_positions(control.body_next)
        self.body_surf_prev.copy_(self.body_surf)
        self.metrics = {}
        if compute_energy:
            self._compute_metrics(prev_body_full, control.body_next, self.joint.detections - det_before)
        self.solver.finish(state)
        if can_reside:
            graph.x_prev[:self.nv].copy_(state.positions)
            graph.x_prev[self.nv:].copy_(self.body_surf)
            graph.cloth_vel.copy_(state.velocity)
            graph.cloth_prev_vel.copy_(state.previous_velocity)
            graph.mark_resident(state)
        return {}

    def _finalize_resident(self, graph: _DeformableBodyGraph, state, controls, *, compute_energy: bool):
        last_control = controls[-1]
        dets = graph.last_status[_DETECTIONS]
        self.joint.detections += dets
        if compute_energy:
            dt = self.solver.model.config.dt
            graph.cloth_prev_vel.copy_(graph.cloth_vel)
            graph.cloth_vel.copy_((graph.cloth_curr - graph.cloth_prev) / dt)
            graph.x_prev.copy_(graph.x_curr)
            graph.store_snapshot(self)
        state.positions.copy_(graph.cloth_prev)
        state.velocity.copy_(graph.cloth_vel)
        if state.previous_velocity is None:
            state.previous_velocity = graph.cloth_prev_vel.clone()
        else:
            state.previous_velocity.copy_(graph.cloth_prev_vel)
        state.history = graph.cloth_history.clone()
        state.candidate = state.inertial = state.body_contact = None
        state.iteration = 0
        state.frame += len(controls)
        self.body_surf.copy_(graph.x_prev[self.nv:])
        self.body_surf_prev.copy_(self.body_surf)
        self.body_history = graph.body_history.clone()
        self._sync_full_positions(last_control.body_next)
        self.metrics = {}
        if compute_energy:
            self._compute_metrics(last_control.body_current, last_control.body_next, dets)
        graph.mark_resident(state)
        return {}

    def _get_eager_buffers(self):
        if self._eager_bufs is None:
            n_tot = self.nv + self.n_surf
            drift_init = torch.tensor(
                [0, 0, 0x7F800000, 0x7F800000, 0x7F800000, -0x7F800001, -0x7F800001, -0x7F800001, 0, 0, 0],
                dtype=torch.int32, device=self.device,
            )
            self._eager_bufs = (
                torch.empty((n_tot, 3), device=self.device), torch.empty((n_tot, 3), device=self.device),
                torch.empty((len(self.surf_faces), 2, 2), device=self.device),
                torch.empty((len(self.surf_faces),), device=self.device),
                torch.empty(11, dtype=torch.int32, device=self.device), drift_init,
            )
        return self._eager_bufs

    def _step_eager(self, state, control, *, compute_energy: bool):
        solver = self.solver
        prev_body_full, det_before = self.positions.clone(), self.joint.detections
        target_surf = self._prepare_host(state, control)
        comb_grad, prev_comb, body_dm, body_area, drift_stats, drift_init = self._get_eager_buffers()
        torch.cat((state.positions, self.body_surf_prev), out=prev_comb)
        prev_wp, grad_wp = from_torch(prev_comb, dtype=wp.vec3), from_torch(comb_grad, dtype=wp.vec3)
        body_grad_wp, target_wp = from_torch(comb_grad[self.nv:], dtype=wp.vec3), from_torch(target_surf, dtype=wp.vec3)
        dm_wp, area_wp, drift_wp = from_torch(body_dm), from_torch(body_area), from_torch(drift_stats)
        with wp.ScopedStream(warp_stream(self.device), sync_enter=False, sync_exit=False):
            self._launch_body_rest_shape(target_wp, dm_wp, area_wp)
        cloth_net = solver.inference_network()
        for _ in range(solver.config.iterations):
            comb_x = self.joint.pack(state.candidate, self.body_surf)
            if self.targets is not None:
                self._sync_full_positions(control.body_next)
                solver.energy.targets = self.targets(self.positions)
            comb_grad[:self.nv].copy_(solver.energy.gradient(
                state.candidate, state.inertial, state.positions, None,
                cloth_pairs=None, cloth_stiffness=0.0, body_stiffness=0.0,
            ))
            snap = self.joint.snapshot
            pairs = snap.contacts
            use_bkt = pairs.bucket_ends is not None and pairs.bucket_radius > 0.0
            drift_stats.copy_(drift_init)
            with wp.ScopedStream(warp_stream(self.device), sync_enter=False, sync_exit=False):
                cx_wp = from_torch(comb_x, dtype=wp.vec3)
                wp.launch(_init_body_spring_gradient, self.n_surf,
                          inputs=[cx_wp, target_wp, grad_wp, int(self.nv), float(self.config.target_stiffness)])
                self._launch_contact_gradients(
                    cx_wp, prev_wp, from_torch(snap.reference, dtype=wp.vec3),
                    from_torch(pairs.vertex_ids), from_torch(pairs.face_ids), len(pairs.vertex_ids),
                    from_torch(pairs.edge_a), from_torch(pairs.edge_b), len(pairs.edge_a),
                    self._empty_counts_wp, drift_wp,
                    from_torch(pairs.bucket_ends) if use_bkt else self._empty_counts_wp,
                    float(pairs.bucket_radius) if use_bkt else 0.0, grad_wp,
                )
                self._launch_body_regularization(
                    cx_wp, from_torch(comb_x[self.nv:], dtype=wp.vec3), target_wp, dm_wp, area_wp, grad_wp, body_grad_wp)
            c_upd, c_hist = cloth_net(gradient=comb_grad[:self.nv][None], history=state.history,
                                      pinned=solver.model.pinned, graph=solver.graph)
            b_upd, b_hist = self.body_net(gradient=comb_grad[self.nv:][None], history=self.body_history,
                                          pinned=self.body_pinned, graph=self.body_graph)
            c_new, b_new = self.joint.project(
                state.candidate, self.body_surf, solver.constrain(state.candidate + c_upd[0], control), self.body_surf + b_upd[0])
            state.history = History(c_hist.last_gradient, (c_new - state.candidate)[None], c_hist.log_scale.clamp_max(self.max_log_scale))
            self.body_history = History(b_hist.last_gradient, (b_new - self.body_surf)[None], b_hist.log_scale.clamp_max(self.max_log_scale))
            state.candidate, self.body_surf = c_new, b_new
            state.iteration += 1
        self._sync_full_positions(control.body_next)
        self.body_surf_prev.copy_(self.body_surf)
        self.metrics = {}
        if compute_energy:
            self._compute_metrics(prev_body_full, control.body_next, self.joint.detections - det_before)
        solver.finish(state)
        return {}

    @torch.no_grad()
    def step(self, state, control, *, compute_energy: bool = True):
        if self._can_use_graph():
            self.solver.inference_network()
            graph = self.iteration_graph
            if graph is not None and graph.is_resident(state):
                if not graph.run_resident_batch([control], do_finish_last=not compute_energy):
                    return self._finalize_resident(graph, state, [control], compute_energy=compute_energy)
                state.iteration = graph.last_status[_ITER]
                state.positions.copy_(graph.cloth_prev)
                state.velocity.copy_(graph.cloth_vel)
                state.previous_velocity.copy_(graph.cloth_prev_vel)
                self.body_surf_prev.copy_(graph.x_prev[self.nv:])
                graph.store(self, state, materialize_snapshot=False)
                self.joint.detect(self.joint.pack(state.candidate, self.body_surf))
                return self._step_graph(state, control, compute_energy=compute_energy)
            self._prepare_host(state, control)
            return self._step_graph(state, control, compute_energy=compute_energy)
        return self._step_eager(state, control, compute_energy=compute_energy)

    @torch.no_grad()
    def step_many(self, state, controls, *, compute_last_energy: bool = False):
        if not controls:
            return {}
        if len(controls) > 1 and self._can_use_graph():
            self.solver.inference_network()
            graph = self.iteration_graph
            if graph is None or not graph.is_resident(state):
                first, *controls = controls
                self.step(state, first, compute_energy=False)
                graph = self.iteration_graph
                if not controls:
                    return {}
            if graph is not None and graph.is_resident(state):
                if not graph.run_resident_batch(controls, do_finish_last=not compute_last_energy):
                    return self._finalize_resident(graph, state, controls, compute_energy=compute_last_energy)
                graph.resident = None
                self.joint.snapshot = None
        terms = {}
        for index, control in enumerate(controls, 1):
            terms = self.step(state, control, compute_energy=compute_last_energy and index == len(controls))
        return terms
