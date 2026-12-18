"""Adapted reward math from the supplied NIST 2026-12-18 recipe."""
import math
import torch
from .common import axial_angle, body_axis, quat_rotate, ramp
PEG_LEN = 0.05
PEG_HALF = 0.025
GRASP_PT = 0.035
GRASP_AX = 0.049
SEG_LO, SEG_HI = (0.035, 0.05)
GRIP_ON_LO, GRIP_ON_HI = (0.003, 0.0105)
NEAR_HOLD = 0.03
HOLD_R = 0.015
LIFT_H = 0.014
Z_AXIS = (0.0, 0.0, 1.0)

def _conj(q):
    return torch.cat([-q[..., :3], q[..., 3:]], dim=-1)


def derive(f, C=None):
    C = C or {}
    z_m = float(C.get('insert_depth', 0.009))
    rel, rq = (f['rel_pos'], f['rel_quat'])
    xy = rel[..., :2].norm(dim=-1)
    z = rel[..., 2]
    zax = body_axis(rq, Z_AXIS)
    tilt = torch.acos(zax[..., 2].clamp(-1.0, 1.0))
    yaw = axial_angle(rq, Z_AXIS).abs()
    yawf = torch.minimum(yaw, math.pi - yaw)
    over = ramp(xy, 0.005, 0.0025)
    dz = z - z_m
    dz = torch.where(dz > 0, dz, -dz * (1.0 - over))
    d_tm = torch.sqrt(xy * xy + dz * dz)
    h = z + PEG_HALF * zax[..., 2]
    oe, oq = (f['obj_in_ee'], f['obj_in_ee_quat'])
    p = -quat_rotate(_conj(oq), oe)
    ax = p[..., 2] + GRASP_PT
    rad = p[..., :2].norm(dim=-1)
    d_top = torch.sqrt(rad * rad + (ax - GRASP_AX) ** 2)
    d_seg = torch.sqrt(rad * rad + (ax - ax.clamp(SEG_LO, SEG_HI)) ** 2)
    pz = body_axis(oq, Z_AXIS)
    perp_err = torch.asin(pz[..., 1].abs().clamp(max=1.0))
    inhand = torch.acos(pz[..., 2].clamp(-1.0, 1.0))
    g = f['grip_q']
    on = ramp(g, 0.0125, GRIP_ON_HI) * ramp(g, 0.002, 0.004)
    return dict(xy=xy, z=z, tilt=tilt, yawf=yawf, d_tm=d_tm, over=over, h=h, ax=ax, rad=rad, d_top=d_top, d_seg=d_seg, perp_err=perp_err, inhand=inhand, grip_on=on, z_m=torch.full_like(z, z_m))

from .common import action_ramp, kernel, latch, multiscale, orient_progress, ramp, two_width, with_floor
VERSION = 'v0'
SUCCESS = 2.0
W = dict(reach=0.05, perp=0.02, grasp=0.05, lift=0.05, transport=0.15, tilt=0.12, yaw=0.07, align=0.1, insert=0.15, release=0.04)
GRIP_ACT = 7

def zone_of(d):
    z_m = d['z_m']
    return ramp(d['z'], z_m, z_m - 0.0012) * ramp(d['xy'], 0.003, 0.0015) * ramp(d['tilt'], 0.3, 0.15)


def yaw_progress(yawf, sigma=0.15):
    return 0.5 * (1 - yawf / (math.pi / 2)) + 0.5 * (1 - torch.tanh(yawf / sigma))


def parts(f, C):
    d = derive(f, C)
    z_tol = float(C.get('z_tol', 0.001))
    xy_tol = float(C.get('xy_tol', 0.0025))
    zone = zone_of(d)
    reach = latch(multiscale(d['d_top'], [0.3, 0.075, 0.02]), zone)
    perp = latch((1 - d['perp_err'] / (math.pi / 2)) * kernel(d['d_top'], 0.04), zone)
    hold = d['grip_on'] * ramp(d['d_seg'], 0.03, 0.015)
    grasp = latch(hold, zone)
    lift = latch(hold * ramp(d['h'], -0.016, 0.02), zone)
    carry = with_floor(grasp, 0.2)
    up = ramp(d['tilt'], 1.3, 0.6)
    transport = multiscale(d['d_tm'], [0.6, 0.15, 0.04]) * carry * with_floor(up, 0.4)
    tilt = orient_progress(d['tilt'], 0.4) * carry
    yaw = yaw_progress(d['yawf']) * carry * with_floor(up, 0.3)
    align = two_width(d['xy'], 0.012, xy_tol) * carry * up
    insert = ramp(d['z'], d['z_m'] + 0.001, z_tol) * d['over'] * ramp(d['tilt'], 0.5, 0.25) * carry
    release = action_ramp(f['act'][..., GRIP_ACT], -2.0, 0.0) * zone
    return dict(reach=reach, perp=perp, grasp=grasp, lift=lift, transport=transport, tilt=tilt, yaw=yaw, align=align, insert=insert, release=release, zone=zone)
