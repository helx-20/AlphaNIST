"""Training-only task marginal after upstream four-pass balancing."""
import warp as wp
from isaaclab_tasks.contrib.nist.utils.variant_sampling import BalancedVariantScore


@wp.kernel
def _scale(weights: wp.array(dtype=float), cells: wp.array(dtype=wp.int64)):
    i = wp.tid()
    if wp.int32(cells[i]) % 5 == 4:
        weights[i] *= 2.0
    else:
        weights[i] *= 0.75


class PriorityScore(BalancedVariantScore):
    def __init__(self, cfg):
        if cfg.num_variants != 5 or cfg.num_labels != 7:
            raise ValueError('Expected 7 labels and 5 tasks')
        super().__init__(cfg)

    def score(self, metrics, out):
        super().score(metrics, out)
        wp.launch(_scale, dim=out.shape[0], inputs=[out, metrics["cell_indices"]], device=out.device)


def enable(cfg):
    params = cfg.events.reset_strategies.params
    sampler = params['sampling']
    if sampler.uniform_weight != 0 or len(sampler.scores) != 1:
        raise ValueError('Expected a single balanced score and no uniform mixing')
    params['sampling'] = sampler.replace(scores=[sampler.scores[0].replace(class_type=PriorityScore)])
    print('TASK_SHARE', [0.15]*4+[0.4], flush=True)
