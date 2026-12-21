"""Observe pre-step weights and the two correlated descendants of each split.

Optional per-rank sidecars contain no states or policy actions. All terminal
counts stop at the training cutoff, before the verification tail.
"""
from pathlib import Path
import torch
import torch.distributed as dist


class SplitAudit:
    def __init__(self, n, device, prefix=None):
        self.bucket = torch.zeros((15, 3), device=device, dtype=torch.long)
        self.ids = torch.zeros(n, device=device, dtype=torch.long)
        self.prefix = prefix
        self.events = []
        self.n = 0
        # Zero is a discard slot for ordinary lanes. Each event owns three IDs.
        self.closed = torch.zeros(1, device=device, dtype=torch.long)

    def open(self, tick, task, age, score, src, dst, keep):
        if not self.prefix:
            return
        group = torch.stack((src, dst, keep), 1)
        end = self.n + len(src)
        if len(self.closed) < 1 + 3 * end:
            size = max(3 * end + 1, 2 * len(self.closed), 4096)
            self.closed = torch.cat((self.closed, self.closed.new_zeros(size-len(self.closed))))
        torch._assert_async((self.ids[group] == 0).all(), 'resplit lane')
        self.ids[group] = torch.arange(1 + 3*self.n, 1 + 3*end, device=age.device).view(-1, 3)
        # Snapshot all three ages before the destination is overwritten.
        self.events.append(torch.stack((torch.full_like(age[src], tick), task[src],
                                        age[src], age[dst], age[keep],
                                        score[src], score[dst], score[keep]), 1))
        self.n = end

    def add(self, tick, task, w, done, failed):
        # Group order: branch, ordinary (including prefixes), low-risk survivor.
        torch._assert_async(((w == .5) | (w == 1) | (w == 2)).all(), 'unexpected split weight')
        key = task + 5 * ((w >= 1).long() + (w == 2).long())
        value = torch.stack((torch.ones_like(done), done, failed), 1).long()
        self.bucket.index_add_(0, key, value)
        if self.prefix:
            # Each positive ID has at most one terminal. 0 means censored.
            self.closed.scatter_add_(0, self.ids, done.long() * (2*tick) + failed.long())
            self.ids.masked_fill_(done, 0)

    @torch.inference_mode()
    def flush(self, tick, multi, primary):
        if multi:
            dist.all_reduce(self.bucket)
        if primary:
            print('SPLIT_BUCKETS', tick, self.bucket.view(3, 5, 3).tolist(), flush=True)
        self.bucket.zero_()

    @torch.inference_mode()
    def save(self, tick, rank):
        if not self.prefix:
            return
        path = Path(f'{self.prefix}-{rank}.pt')
        events = torch.cat(self.events).cpu() if self.events else torch.empty(0, 8)
        end = self.closed[1:1+3*self.n].view(-1, 3).cpu()
        assert len(events) == len(end) == self.n
        assert ((end == 0) | ((end//2 > events[:, :1]) & (end//2 <= tick))).all()
        assert int((end == 0).sum()) == int((self.ids != 0).sum())
        with path.open('xb') as stream:
            torch.save(dict(ticks=tick, rank=rank, events=events, end=end), stream)
        print('SPLIT_EVENTS', rank, self.n, int((end == 0).sum()), flush=True)
