"""Bounded scratch buffers for training with accumulated physics overflow telemetry."""
from stable_engine import configure,backend,digest

ROWS=384
CONTACTS=64


def setup(cfg):
    import mujoco_warp._src.sort as s
    assert digest(s.__file__)=='5245b9a73961a976a0f6433a7f7998bbcd826fbac53f4cbf14db5a8ab1a8174e'
    configure(cfg)
    cfg.sim.physics.debug_mode=True
    solver=cfg.sim.physics.solver_cfg
    solver.njmax=ROWS
    solver.nconmax=CONTACTS
    assert s._ROW_RANK_NJMAX==256 and s._BUCKET_NCONMAX==128
    s._ROW_RANK_NJMAX=ROWS


def valid(raw,initial=False):
    import warp as wp,mujoco_warp as mjw
    core=raw.sim.backend_manager.backend
    ops=core.solver_ops
    if initial:
        backend(raw)
        d=core.solver.mjw_data
        assert d.njmax==ROWS and d.naconmax==CONTACTS*d.nworld
        print('CLEAN_BOUNDS',d.nworld,d.njmax,d.naconmax,flush=True)
    assert core.cfg.debug_mode and ops._overflow is not None
    ignore=int(mjw.OverflowType.ITERATIONS|mjw.OverflowType.LS_ITERATIONS)
    # Debug check_step latches non-iteration failures before clearing its buffer.
    assert not ops._warned_overflow_bits,('physics capacity',ops._warned_overflow_bits)
    assert not (wp.to_torch(ops._overflow) & ~ignore).any(),'undrained physics overflow'
