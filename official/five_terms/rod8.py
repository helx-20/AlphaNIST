"""Adapted reward math from the supplied NIST 2026-12-18 recipe."""
import math
import torch
from .common import body_axis
Z_AXIS = (0.0, 0.0, 1.0)
GRASP_S = 0.035
Z_MOUTH = 0.009
Z_PRE = 0.0095
PZ_LO, PZ_HI = (-0.011, 0.006)
S_LO, S_HI = (0.0, 0.062)
SEG_LO, SEG_HI = (0.034, 0.052)
PZ_T_LO, PZ_T_HI = (-0.006, 0.002)
GRIP_HELD_LO, GRIP_HELD_HI = (0.003, 0.0055)
LOW_LIFTED = 0.027

def geom(f) -> dict:
    p = f['rel_pos']
    xy = p[:, :2].norm(dim=-1)
    z = p[:, 2]
    ax = body_axis(f['rel_quat'], Z_AXIS)
    ax_ang = torch.acos(ax[:, 2].clamp(-1.0, 1.0))
    inside = ((0.006 - xy) / (0.006 - 0.0025)).clamp(0.0, 1.0)
    above = (z - Z_PRE).clamp(min=0.0)
    below = (Z_PRE - z).clamp(min=0.0)
    d_pre = torch.sqrt(xy ** 2 + (above + (1.0 - inside) * below) ** 2)
    oe = f['obj_in_ee']
    axe = body_axis(f['obj_in_ee_quat'], Z_AXIS)
    s_rel = -(oe * axe).sum(-1)
    perp = oe + s_rel.unsqueeze(-1) * axe
    s = GRASP_S + s_rel
    px, py, pz = perp.unbind(-1)
    rho = perp.norm(dim=-1)

    def ex(v, lo, hi):
        return (lo - v).clamp(min=0.0) + (v - hi).clamp(min=0.0)
    d_reach = torch.sqrt(px ** 2 + py ** 2 + ex(pz, PZ_T_LO, PZ_T_HI) ** 2 + ex(s, SEG_LO, SEG_HI) ** 2)
    d_btw = torch.sqrt(px ** 2 + py ** 2 + ex(pz, PZ_LO, PZ_HI) ** 2 + ex(s, S_LO, S_HI) ** 2)
    perp_close = torch.acos(axe[:, 1].abs().clamp(max=1.0)) / (torch.pi / 2)
    low_h = torch.minimum(f['align_pos'][:, 2], f['grasp_pos'][:, 2])
    grip = f['grip_q']
    return dict(xy=xy, z=z, ax_ang=ax_ang, inside=inside, d_pre=d_pre, s=s, px=px, py=py, pz=pz, rho=rho, d_reach=d_reach, d_btw=d_btw, perp_close=perp_close, axe_z=axe[:, 2], low_h=low_h, grip=grip)

from .common import action_ramp, kernel, latch, multiscale, orient_progress, ramp, two_width, with_floor
VERSION = 'rod8-v2'
SUCCESS = 2.0
W = dict(reach=0.02, gorient=0.015, hold=0.05, lift=0.045, transport=0.25, upright=0.1, align=0.08, descend=0.05, straight=0.05, depth=0.1, release=0.04)

def zone_of(g):
    return ramp(g['z'], 0.0075, 0.0055) * ramp(g['xy'], 0.003, 0.001) * ramp(g['ax_ang'], 0.08, 0.04)


def column(g):
    above = (g['z'] - Z_PRE).clamp(min=0.0)
    below = (Z_PRE - g['z']).clamp(min=0.0)
    xy_c = torch.sqrt(g['xy'] ** 2 + ((1.0 - g['inside']) * below) ** 2)
    return (above, xy_c)


def parts(f, C):
    g = geom(f)
    zone = zone_of(g)
    above, xy_c = column(g)
    reach = latch(multiscale(g['d_reach'], [0.3, 0.075, 0.02, 0.006]), zone)
    gorient = latch(g['perp_close'] * kernel(g['d_reach'], 0.04), zone)
    closed = ramp(g['grip'], 0.014, 0.0046) * ramp(g['grip'], 0.002, 0.0036)
    seat = ramp(g['d_btw'], 0.02, 0.01)
    hold = latch(closed * seat, zone)
    lift = ramp(g['low_h'], 0.0055, 0.0195) * hold
    transport = multiscale(g['d_pre'], [0.5, 0.12, 0.03]) * with_floor(hold, 0.08)
    upright = orient_progress(g['ax_ang'], 0.4) * with_floor(hold, 0.15)
    align = two_width(xy_c, 0.012, 0.003) * ramp(above, 0.06, 0.03)
    descend = (0.5 * ramp(above, 0.04, 0.0) + 0.5 * ramp(above, 0.01, 0.0)) * kernel(xy_c, 0.005)
    straight = two_width(g['ax_ang'], 0.2, 0.03) * kernel(g['d_pre'], 0.02)
    depth = ramp(g['z'], 0.0105, 0.0045) * g['inside']
    release = action_ramp(f['act'][:, 7], -3.0, 0.0) * zone
    return dict(reach=reach, gorient=gorient, hold=hold, lift=lift, transport=transport, upright=upright, align=align, descend=descend, straight=straight, depth=depth, release=release, zone=zone)
