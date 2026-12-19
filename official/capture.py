"""Optional pre-action recorder for independent five-task rollout banks."""
from pathlib import Path
import torch
from cloud_codec import snapshot, restore


def pack(frames, row):
    """Lane-major ragged frames. row already omits all solver-fault lanes."""
    lanes = torch.tensor(row['lane'], dtype=torch.long)
    lengths = torch.tensor(row['length'], dtype=torch.long)
    if not len(lanes) or len(lanes.unique()) != len(lanes) or lanes.min() < 0:
        raise ValueError('Invalid lanes')
    if lengths.shape != lanes.shape or lengths.min() < 1 or lengths.max() > len(frames):
        raise ValueError('Invalid lengths')
    episode, tick = (torch.arange(len(frames))[None] < lengths[:, None]).nonzero(as_tuple=True)
    policy, mesh, poses = (torch.stack(x)[tick, lanes[episode]] for x in zip(*frames, strict=True))
    if not torch.isfinite(policy).all() or not torch.isfinite(poses).all():
        raise ValueError('Invalid retained observation')
    if not torch.equal(mesh.long(), torch.tensor(row['task'])[episode]):
        raise ValueError('Mesh changed within first episode')
    assert row['flags'] == ['abnormal','assembly_contact_force','oob','success','time_out']
    flags = torch.tensor(row['outcome'], dtype=torch.bool)
    assert flags.shape == (len(lanes),5) and flags.any(1).all()
    failed = flags[:,:3].any(1) | ~flags[:,3]
    return dict(policy=policy, poses=poses, mesh=mesh,
                offsets=torch.cat((torch.zeros(1,dtype=torch.long),lengths.cumsum(0))),
                failed=failed, step_failed=failed[episode])


class Capture:
    def __init__(self, raw):
        manager = raw.observation_manager
        assert list(manager.active_terms['perception']) == ['scene_point_cloud']
        self.term = manager._group_obs_term_cfgs['perception'][0].func
        self.frames = []
        self.errors = []

    def record(self, obs):
        if not self.frames:
            frame, tables = snapshot(self.term, True)
            self.tables = tables
        else:
            frame = snapshot(self.term)
        ids, poses = frame
        policy = obs['policy']
        assert policy.shape == (len(ids),150) and policy.dtype == torch.float32
        # Check every recorded pre-action observation, including the last action.
        error = (restore(self.tables, frame)-obs['perception']).abs().amax(1)
        self.errors.append(error.cpu())
        self.frames.append((policy.to('cpu',copy=True), ids.cpu(), poses.cpu()))

    def save(self, directory, bank, row):
        data = pack(self.frames,row)
        length = torch.tensor(row['length'])
        mask = torch.arange(len(self.frames))[:,None] < length[None]
        error = torch.stack(self.errors)[:,row['lane']][mask].max().item()
        if not error <= 1e-5:
            raise ValueError(f'Point reconstruction error {error}')
        dest = Path(directory) / f"batch-{row['seed']}.pt"
        with dest.open('xb') as out:
            torch.save(dict(**data, tables=tuple(t.cpu() for t in self.tables), bank=bank,
                            row=row, max_error=error),out)
        print('CAPTURE',dest,len(length),len(data['policy']),error,flush=True)


def check_disjoint(candidate, reference):
    """Compare actual slot content even if the serialization or slot order changed."""
    def keys(bank):
        state, cells = bank['state'].cpu(), bank['cells'].cpu()
        assert state.dtype == torch.float32 and state.shape == (len(cells),72)
        assert torch.isfinite(state).all()
        # Ignore reset-family labels and normalize signed zero.
        return {(int(cell)%5, row.tobytes()) for cell,row in zip(cells.tolist(),(state+0.).numpy(),strict=True)}
    if candidate['info'] != reference['info']:
        raise ValueError('Bank metadata mismatch')
    overlap = keys(candidate) & keys(reference)
    if overlap:
        raise ValueError(f'{len(overlap)} exact task/state matches with evaluation bank')
