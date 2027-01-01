"""Exact conditional trace variances for fixed weighted gradients. CPU, float64.

Usage: r = phase_moment(q, counts)  # q from clean_four.measure, counts from allocate
r['phase']['m20'] is [B], r['phase']['prefix'] is [B,20] for k=1,...,20.
Keys 'shuffle' and 'repeat' have the same layout. Each quartet contributes
one weighted gradient per step (scale 5/n_i). For B independent quartets,
sum the per-quartet variances and divide by B**2 for the minibatch mean.
No parameter changes, bias correction, Adam denominator, or random initial m.
"""
import torch
from clean_twenty import schedule


def _weights():
    j = torch.arange(20, dtype=torch.float64)
    prefix = (j[None, :] <= j[:, None]).double() / (j[:, None]+1)
    return torch.cat((prefix, (.1 * .9**(19-j))[None, :]))


def _factor(a):
    # Permutation without replacement: cov(X_i,X_j) = -Var(X_i)/(N-1).
    n = a.shape[1]
    return (a-a.mean(1, keepdim=True)).square().sum(1)*n/(n-1)


def _phase_cov(counts, a):
    # Rows correspond to all 20 equiprobable offsets, not independent steps.
    b = len(counts)
    offset = torch.arange(20).repeat(b).view(-1, 1)
    idx = schedule(counts.repeat_interleave(20, 0), offset).view(b, 20, 20)
    draw = (idx[..., None] == torch.arange(4)).double()
    draw *= 5.0/counts.double()[:, None, None, :]
    coef = (a @ draw).transpose(1, 2)  # [quota, statistic, offset, row]
    delta = coef-coef.mean(2, keepdim=True)
    return (delta.transpose(-1, -2) @ delta)/20


@torch.no_grad()
def phase_moment(q, counts):
    """Compare systematic offsets, a uniform shuffle of the quotas, and a
    uniform permutation of four unscaled rows repeated identically five times.
    The repeat variance is over the one initial permutation. Conditional on
    that permutation as well, the repeat sequence is deterministic.
    """
    if (q.device.type != 'cpu' or counts.device.type != 'cpu' or q.ndim != 3
            or q.shape[1:] != (4, 4) or counts.shape != (len(q), 4) or not len(q)
            or not q.is_floating_point() or counts.dtype not in (torch.int32, torch.int64)):
        raise ValueError('expected CPU floating Gram [B,4,4] and integer counts [B,4]')
    if not ((counts >= 1).all() and (counts.sum(1) == 20).all()):
        raise ValueError('four positive counts must sum to 20')
    if not torch.isfinite(q).all() or not torch.allclose(q, q.transpose(1, 2)):
        raise ValueError('nonfinite or asymmetric Gram')
    q, counts = q.double(), counts.long()
    a = _weights()
    # At most 969 distinct positive compositions. Reuse the coefficient tensors.
    code = counts[:, 0]*400 + counts[:, 1]*20 + counts[:, 2]
    keys, inv = code.unique(return_inverse=True)
    c = torch.stack((keys//400, keys//20 % 20, keys % 20), 1)
    c = torch.cat((c, 20-c.sum(1, keepdim=True)), 1)
    cov = _phase_cov(c, a).flatten(2)
    phase = torch.cat([torch.bmm(cov[i], g.reshape(-1, 16, 1)).squeeze(-1)
                       for i, g in zip(inv.split(4096), q.split(4096))])
    diag = q.diagonal(dim1=1, dim2=2)
    mean_sq = q.sum((1, 2))/16
    v = (diag*1.25/counts).sum(1)-mean_sq
    v0 = diag.mean(1)-mean_sq
    # Collapse all five passes into four coefficients before permuting.
    repeat = v0[:, None]*_factor(a.view(21, 5, 4).sum(1))
    shuffle = v[:, None]*_factor(a)
    result = {}
    for name, z in [('phase', phase), ('shuffle', shuffle), ('repeat', repeat)]:
        z = z.clamp_min(0)
        z[:, 19] = 0.  # all three use each weighted row exactly in aggregate
        if name == 'repeat':
            z[:, 3:20:4] = 0.
        result[name] = dict(prefix=z[:, :20], m20=z[:, 20])
    return result
