"""Continue a verified five-task run with fresh environment state."""
from pathlib import Path
import math
from run_event import event


def restore(runner, checkpoint, factor):
    path = Path(checkpoint).resolve(strict=True)
    suffix = f"_five_{runner.env.num_envs}_{factor:g}"
    if runner.is_distributed:
        import torch.distributed as dist
        if not dist.is_initialized() or dist.get_world_size() != 2:
            raise ValueError("Expected two synchronized ranks")
        checkpoints = [None, None]
        dist.all_gather_object(checkpoints, str(path))
        if checkpoints[0] != checkpoints[1]:
            raise ValueError("Different checkpoint paths across ranks")
    if not path.parent.name.endswith(suffix):
        raise ValueError(f'Expected run ending in {suffix}')
    if path.suffix != '.pt' or not path.stem.startswith('model_'):
        raise ValueError('Only published model_N.pt files are allowed')
    index = int(path.stem[6:])
    if index < 0 or runner.current_learning_iteration != 0:
        raise ValueError('Expected fresh runner and nonnegative iteration')
    runner.load(str(path), strict=True, map_location=runner.env.device)
    alg = runner.alg
    lr = alg.learning_rate
    if runner.current_learning_iteration != index or not alg.optimizer.state:
        raise RuntimeError('Missing optimizer state or iteration mismatch')
    if not math.isfinite(lr) or lr <= 0 or any(g['lr'] != lr for g in alg.optimizer.param_groups):
        raise RuntimeError('Inconsistent optimizer learning rate')
    # The pinned runner saves the zero-based index AFTER update().
    runner.current_learning_iteration = index + 1
    event('CONTINUE', path, 'next', index + 1, 'lr', lr, 'fresh reset statistics', flush=True)
