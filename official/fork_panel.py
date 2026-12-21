"""Pre-action ring buffer for retrospective fork probes. No policy updates."""
import torch

LEADS = (5, 10, 20)
FLAGS = ('solver_fault', 'abnormal', 'assembly_contact_force', 'oob', 'success', 'time_out')


def outcomes(flags):
    fault = flags[..., 0]
    fail = (flags[..., 1:4].any(-1) | ~flags[..., 4]) & ~fault
    return fault, fail


def cat(rows):
    return {k: torch.cat([r[k] for r in rows]).cpu() for k in rows[0]}


def matched(frame, src, gen):
    """Independent draw among other live lanes with the same task and exact age."""
    a, task = frame['age'], frame['cell'] % 5
    ok = (a[None] == a[src, None]) & (task[None] == task[src, None])
    ok[torch.arange(len(src), device=a.device), src] = False
    x = torch.rand(ok.shape, device=a.device, generator=gen)
    picked = x.masked_fill_(~ok, -1.).argmax(1)
    return picked, ok.any(1)


class Panel:
    def __init__(self, device, seed):
        self.gen = torch.Generator(device=device).manual_seed(seed)
        self.ring = []
        self.records = []
        self.snaps = []
        self.n = 0

    def push(self, frame):
        self.ring.append(frame)
        if len(self.ring) > max(LEADS):
            self.ring.pop(0)

    def collect(self, tick, failed_lanes, flags):
        # tick counts actions already executed, including the one just ended.
        if not len(failed_lanes):
            return
        assert len(self.ring) == max(LEADS)
        f = self.ring[-1]
        length = f['age'][failed_lanes] + 1
        ids = torch.arange(self.n, self.n+len(length), device=length.device)
        self.n += len(ids)
        record = dict(id=ids, tick=torch.full_like(ids, tick), lane=failed_lanes,
                      cell=f['cell'][failed_lanes], slot=f['slot'][failed_lanes],
                      length=length, flags=flags[failed_lanes])
        # Count potential hits on the unmodified stream, even for short failures.
        prev = torch.arange(20, 0, -1, device=length.device)
        live = prev[None] < length[:, None]  # split rule excludes age zero
        top = torch.stack([z['top'][failed_lanes] for z in self.ring], 1) & live
        for interval in (1, 8, 32):
            # tick is one-based. Just before the last action, tick-1 steps are complete.
            at = (((tick-prev) > 0) & ((tick-prev) % interval == 0))[None]
            for k in LEADS:
                enabled = at & (prev <= k)[None]
                record[f'eligible_{interval}_{k}'] = (live & enabled).any(1)
                record[f'hit_{interval}_{k}'] = (top & enabled).any(1)
        self.records.append(record)
        for k in LEADS:
            valid = length >= k
            src = failed_lanes[valid]
            if not len(src):
                continue
            frame = self.ring[-k]
            torch._assert_async((frame['age'][src] == length[valid]-k).all(), 'age discontinuity')
            torch._assert_async((frame['slot'][src] == record['slot'][valid]).all(), 'slot discontinuity')
            ref, ok = matched(frame, src, self.gen)
            both = torch.cat((src, ref[ok]))
            # First the future-failure states, then only the available matches.
            snap = {name: x[both] for name,x in frame.items() if name != 'sent'}
            snap['lane'] = both
            snap['id'] = torch.cat((ids[valid], ids[valid][ok]))
            snap['lead'] = torch.full_like(both, k)
            snap['control'] = torch.arange(len(both), device=both.device) >= len(src)
            snap['tape'] = frame['sent'].new_zeros((len(both), max(LEADS), 8))
            snap['path'] = frame['state'].new_zeros((len(both), max(LEADS), frame['state'].size(1)))
            snap['tape'][:len(src), :k] = torch.stack([z['sent'][src] for z in self.ring[-k:]], 1)
            snap['path'][:len(src), :k] = torch.stack([z['state'][src] for z in self.ring[-k:]], 1)
            self.snaps.append(snap)

    def finish(self):
        if not self.snaps:
            raise ValueError('No failures reached the smallest lead in this stream')
        rows, x = cat(self.records), cat(self.snaps)
        validate(rows, x)
        return rows, x


def validate(rows, x):
    """Reject duplicate rows, bad termination labels and off-by-one lead errors."""
    n = len(rows['id'])
    assert torch.equal(rows['id'], torch.arange(n))
    assert outcomes(rows['flags'])[1].all() and rows['flags'].any(1).all()
    assert len(set(zip(rows['tick'].tolist(), rows['lane'].tolist()))) == n
    i = x['id']
    src = ~x['control']
    assert torch.equal(rows['length'][i], x['age']+x['lead'])
    assert torch.equal(rows['cell'][i]%5, x['cell']%5)
    assert torch.equal(rows['slot'][i[src]], x['slot'][src])
    assert torch.equal(rows['lane'][i] == x['lane'], src)
    assert torch.equal(x['path'][src, 0], x['state'][src])
    assert set(x['lead'].tolist()) <= set(LEADS)
    for k in LEADS:
        use = x['lead'] == k
        b = torch.bincount(i[use & src], minlength=n)
        c = torch.bincount(i[use & ~src], minlength=n)
        assert torch.equal(b, (rows['length'] >= k).long()) and (c <= b).all()
        assert (x['tape'][use, k:] == 0).all()
    assert all(torch.isfinite(v).all() for v in x.values() if v.is_floating_point())
