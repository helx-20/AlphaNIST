"""Adapted reward math from the supplied NIST 2026-12-18 recipe."""
import math
import torch
PI = math.pi

def ramp(x, lo, hi):
    return ((x - lo) / (hi - lo)).clamp(0, 1)


def prog(d, s):
    return 1 - torch.tanh(d.clamp(min=0) / s)


def multiscale(d, scales):
    return sum((prog(d, s) for s in scales)) / len(scales)


def kernel(d, w):
    return torch.exp(-(d / w) ** 2)


def two_width(d, wide, narrow):
    return 0.5 * kernel(d, wide) + 0.5 * kernel(d, narrow)


def with_floor(gate, floor: float=0.3):
    return floor + (1 - floor) * gate


def latch(term, zone):
    return torch.maximum(term, zone)


def depth_progress(x, start, end):
    return ramp(x, start, end)


def action_ramp(a, lo, hi):
    return ramp(a, lo, hi)


def quat_rotate(q, v):
    qv, w = (q[..., :3], q[..., 3:4])
    t = 2 * torch.cross(qv, v.expand_as(qv), dim=-1)
    return v + w * t + torch.cross(qv, t, dim=-1)


def body_axis(q, axis):
    a = torch.as_tensor(axis, dtype=q.dtype, device=q.device)
    return quat_rotate(q, a)


def orient_progress(ang, sigma: float=0.4):
    return 0.5 * (1 - ang / PI) + 0.5 * (1 - torch.tanh(ang / sigma))


def axial_angle(q, axis):
    a = torch.as_tensor(axis, dtype=q.dtype, device=q.device)
    a = a / a.norm()
    p = (q[..., :3] * a).sum(-1)
    ang = 2 * torch.atan2(p, q[..., 3])
    return torch.atan2(torch.sin(ang), torch.cos(ang))
