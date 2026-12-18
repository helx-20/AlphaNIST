"""Adapted reward math from the supplied NIST 2026-12-18 recipe."""
import math
import torch
VERSION = 'rj45-b0'
SUCCESS = 2.0
STD_REACH = 1.0
STD_ALIGN = 1.0
W = dict(reach=0.25, align=0.25)

def parts(f, C):
    d = (f['ee_pos'] - f['obj_pos']).norm(dim=1)
    reach = 1.0 - torch.tanh(d / STD_REACH)
    align = torch.exp(-f['rel_tilt'] / STD_ALIGN)
    return dict(reach=reach, align=align, d_ee=d)
