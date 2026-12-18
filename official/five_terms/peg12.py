"""Adapted reward math from the supplied NIST 2026-12-18 recipe."""
import math
import torch
from .common import quat_rotate, ramp
GRASP_Z = 0.035
Z_MOUTH = 0.009
S_LO, S_HI = (0.035, 0.05)
GRIP_EMPTY, GRIP_MIN, GRIP_MAX, GRIP_OPEN = (0.002, 0.0035, 0.0068, 0.008)
RHO_IN, RHO_OUT = (0.007, 0.011)
S_BOT0, S_BOT1 = (-0.01, -0.006)
S_TOP1, S_TOP0 = (0.054, 0.058)

def _conj(q):
    return torch.cat([-q[..., :3], q[..., 3:]], -1)


def derive(f, C=None):
    C = C or {}
    gz = float(C.get('offsets', {}).get('held_grasp_point', [0, 0, GRASP_Z])[2]) if isinstance(C, dict) else GRASP_Z
    zm = float(C.get('insert_depth', Z_MOUTH)) if isinstance(C, dict) else Z_MOUTH
    rp, rq = (f['rel_pos'], f['rel_quat'])
    xy = rp[..., :2].norm(dim=-1)
    z = rp[..., 2]
    dz = (z - zm).clamp(min=0)
    d_tip = torch.sqrt(xy * xy + dz * dz)
    ez = torch.tensor([0.0, 0.0, 1.0], dtype=rq.dtype, device=rq.device)
    ex = torch.tensor([1.0, 0.0, 0.0], dtype=rq.dtype, device=rq.device)
    ey = torch.tensor([0.0, 1.0, 0.0], dtype=rq.dtype, device=rq.device)
    zax = quat_rotate(rq, ez)
    axis_ang = torch.atan2(zax[..., :2].norm(dim=-1), zax[..., 2])
    xax = quat_rotate(rq, ex)
    yaw = torch.atan2(xax[..., 1], xax[..., 0])
    yaw_err = torch.atan2(torch.sin(2 * yaw), torch.cos(2 * yaw)).abs() / 2
    qc = _conj(f['obj_in_ee_quat'])
    ee_in_peg = quat_rotate(qc, -f['obj_in_ee'])
    s = ee_in_peg[..., 2] + gz
    rho = ee_in_peg[..., :2].norm(dim=-1)
    ds = s - s.clamp(S_LO, S_HI)
    d_pinch = torch.sqrt(rho * rho + ds * ds)
    cy = quat_rotate(qc, ey)
    close_ang = torch.atan2(cy[..., :2].norm(dim=-1), cy[..., 2].abs())
    g = f['grip_q']
    held = ramp(g, GRIP_OPEN, GRIP_MAX) * ramp(g, GRIP_EMPTY, GRIP_MIN) * ramp(rho, RHO_OUT, RHO_IN) * ramp(s, S_BOT0, S_BOT1) * ramp(s, S_TOP0, S_TOP1)
    return dict(xy=xy, z=z, d_tip=d_tip, axis_ang=axis_ang, yaw_err=yaw_err, s=s, rho=rho, d_pinch=d_pinch, close_ang=close_ang, held=held)

HALF_PI = math.pi / 2
from .common import action_ramp, body_axis, depth_progress, kernel, latch, multiscale, orient_progress, ramp, two_width, with_floor
VERSION = 'v4'
SUCCESS = 2.0
W = dict(reach=0.05, face=0.02, hold=0.03, post=0.08, hang=0.16, carry=0.24, yaw=0.07, align=0.06, insert=0.06, release=0.03)
HANG_SIGMA = 0.8
CARRY_SCALES = [1.0, 0.25, 0.06]
POST_OUT, POST_IN = (1.2, 0.6)

def terms(f, C, d):
    held, ang = (d['held'], d['axis_ang'])
    z_tol = float(C.get('z_tol', 0.001)) if isinstance(C, dict) else 0.001
    in_xy = ramp(d['xy'], 0.004, 0.0025)
    inhole = ramp(d['z'], 0.0085, 0.0065) * in_xy * ramp(ang, 0.3, 0.15)
    hangness = ramp(ang, 1.0, 0.4)
    upright = ramp(ang, 0.8, 0.3)
    reach = multiscale(d['d_pinch'], [0.2, 0.05, 0.012])
    face = kernel(d['d_pinch'], 0.06) * (d['close_ang'] / HALF_PI)
    g_tilt = torch.acos(body_axis(f['ee_quat'], (0.0, 0.0, 1.0))[..., 2].clamp(-1.0, 1.0))
    post = held * ramp(g_tilt, POST_OUT, POST_IN)
    hang = held * orient_progress(ang, HANG_SIGMA)
    carry = multiscale(d['d_tip'], CARRY_SCALES) * held * with_floor(hangness, 0.5)
    yaw = multiscale(d['yaw_err'], [0.8, 0.2, 0.04]) * held * upright
    align = two_width(d['d_tip'], 0.006, 0.001) * held * with_floor(hangness, 0.5)
    insert = depth_progress(d['z'], Z_MOUTH, z_tol) * in_xy * ramp(ang, 0.5, 0.3)
    release = action_ramp(f['act'][..., 7], -1.0, 0.0) * inhole
    return dict(reach=latch(reach, inhole), face=latch(face, inhole), hold=latch(held, inhole), post=latch(post, inhole), hang=latch(hang, inhole), carry=latch(carry, inhole), yaw=latch(yaw, inhole), align=latch(align, inhole), insert=insert, release=release)


def parts(f, C):
    return terms(f, C, derive(f, C))
