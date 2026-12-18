"""Compact replay of Isaac Lab NIST perception. Store tables once per shard.
Snapshot before env.step; never use reconstructed data to drive the actor.
"""
import torch


def snapshot(term, include_tables=False):
    import warp as wp
    # Read precisely the buffers consumed by scene_point_cloud_b.
    fixed, held, robot, bodies, ids, f, h, r, root, _ = term._kernel_inputs
    poses = torch.cat([wp.to_torch(f)[:, :1], wp.to_torch(h)[:, :1],
                       wp.to_torch(r), wp.to_torch(root)[:, None]], dim=1)
    if poses.dtype != torch.float32:
        raise ValueError("Capture requires float32 world poses")
    frame = (wp.to_torch(ids).clone(), poses)
    if not include_tables:
        return frame
    return frame, tuple(wp.to_torch(x).clone() for x in (fixed, held, robot, bodies))


def rotate(q, p):
    # Warp quaternion layout xyzw. Inputs represent rigid transforms.
    xyz, w = q[..., :3], q[..., 3:]
    return (2*w*w-1)*p + 2*xyz*(xyz*p).sum(-1, keepdim=True) + 2*w*torch.linalg.cross(xyz, p)


def _raw_cloud(tables, frame):
    fixed, held, robot, bodies = tables
    ids, poses = frame
    if poses.dtype != torch.float32:
        raise ValueError("Replay requires float32 world poses")
    ids = ids.long()
    if ids.ndim != 1 or poses.shape != (len(ids), poses.size(1), 7):
        raise ValueError('Expected flattened lane batches of xyz+xyzw transforms')
    if ((ids < 0) | (ids >= min(len(fixed),len(held)))).any():
        raise ValueError('Invalid mesh variant')
    if ((bodies < 0) | (bodies >= poses.size(1)-3)).any():
        raise ValueError('Invalid robot link')
    def world(p, t):
        return rotate(t[..., 3:], p) + t[..., :3]
    points = torch.cat([world(fixed[ids], poses[:, :1]),
                        world(held[ids], poses[:, 1:2]),
                        world(robot[None], poses[:, bodies.long()+2])], dim=1)
    root = poses[:, -1:]
    inverse = torch.cat([-root[..., 3:6],root[..., 6:]], dim=-1)
    return rotate(inverse, points-root[..., :3]).flatten(1)


def restore(tables, frame):
    """Apply pinned PerceptionCfg.scene_point_cloud clip after the Warp transform."""
    return _raw_cloud(tables, frame).clamp(-2.0, 2.0)
