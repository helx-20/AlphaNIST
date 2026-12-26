"""Training-only stratification. Keep the missing clocks and all failures visible."""
from dataclasses import dataclass
import numpy as np

TASKS = ('gear_mesh_large', 'peg_insert_16mm', 'peg_insert_12mm', 'rod_insert_8mm', 'rj45')
NAMES = ('all', 'success', 'low', 'low_success', 'ordinary')
HISTORY = ('unseen', 'once_success', 'only_fail', 'mixed', 'prior_high', 'low')
REST = ('missing', 'warning', 'ordinary')
COLUMNS = ('n', 'steps', 'weight', 'weighted_steps', 'sq_raw', 'sq_scaled', 'proj_raw',
           'proj_scaled', 'proj2_raw', 'proj2_scaled')
GROUPS = NAMES[:4] + REST + HISTORY[:-1] + ('safety', 'timeout')


def project(squares, costs, steps, weights, inner, size):
    """Recover signed projections. Norms are unweighted, costs already contain w^2."""
    assert steps.shape == weights.shape == (len(steps),)
    assert (steps > 0).all() and (weights > 0.).all() and (size > 0.).all()
    assert inner.shape == size.shape == (2,)
    assert squares.shape == costs.shape == (len(steps), 2)
    assert (squares >= 0).all()
    w, t = weights.astype('f8')[:, None], steps.astype('f8')[:, None]
    x = w * (squares + t*t*inner - costs/(w*w)) / (t*size)
    assert np.isfinite(x).all()
    assert (x*x <= (w*w*squares)*(1.+1e-8)+1.e-10).all()
    return x


def first_pair(clocks, birth, lane, steps):
    """Return -1 for an incomplete pair. Final action is part of the episode."""
    assert clocks.ndim == 2 and len(clocks) == 8
    assert birth.shape == lane.shape == steps.shape
    assert ((birth >= 352) & (birth < 416) & (steps > 0)).all()
    assert ((0 <= lane) & (lane < clocks.shape[1])).all()
    j = (birth-352+7)//8
    end = 352+8*(j+1)
    assert ((end-birth >= 8) & (end-birth < 16)).all()
    ok = (end < 416) & (end < birth+steps)
    x = np.full(len(j), -1., dtype='f8')
    x[ok] = np.maximum(clocks[j[ok], lane[ok]], clocks[j[ok]+1, lane[ok]])
    assert np.isfinite(x).all() and ((x[ok] >= 0.) & (x[ok] <= 1.)).all()
    return x


def quantile90(x, w):
    assert x.shape == w.shape and x.ndim == 1 and len(x) and np.isfinite(x).all()
    assert (w > 0.).all() and np.isfinite(w).all()
    i = x.argsort(kind='stable')
    c = np.cumsum(w[i], dtype=np.float64)
    return float(x[i[np.searchsorted(c, .9*c[-1], side='left')]])


def categories(count, failed, score, cut):
    assert count.shape == failed.shape == score.shape == cut.shape
    assert ((count >= failed) & (failed >= 0)).all()
    h = np.select([count == 0, (count == 1) & (failed == 0), count == failed,
                   failed > 0, score >= cut], np.arange(5), default=5)
    assert np.array_equal(h == 5, (count >= 2) & (failed == 0) & (score < cut))
    return h


@dataclass
class Rule:
    tasks: np.ndarray
    history: np.ndarray
    initial: np.ndarray
    duration: np.ndarray
    early: np.ndarray

    def labels(self, slot, code, steps, peak):
        task = self.tasks[slot]
        h = self.history[slot]
        success = code == 0
        low = h == 5
        ok = low & success
        missing = peak < 0.
        warning = (peak >= self.early[task]) | (steps > self.duration[task])
        out = dict(all=np.ones(len(task), bool), success=success, low=low,
                   low_success=ok, missing=ok & missing, warning=ok & ~missing & warning,
                   ordinary=ok & ~missing & ~warning, safety=code == 1, timeout=code == 2)
        out.update({name: h == j for j, name in enumerate(HISTORY[:-1])})
        assert out.keys() == set(GROUPS)
        for keys, target in [(HISTORY, 'all'), (REST, 'low_success'),
                             (('success', 'safety', 'timeout'), 'all')]:
            np.testing.assert_array_equal(sum(out[k].astype(int) for k in keys), out[target])
        return out


def fit(tasks, score, slot, code, steps, weight, peak):
    """Only the ten-bin original candidate lanes enter here."""
    assert len(tasks) == len(score) and np.isfinite(score).all()
    assert slot.shape == code.shape == steps.shape == weight.shape == peak.shape
    assert (steps > 0).all() and (weight > 0).all() and np.isin(code, [0, 1, 2]).all()
    n = np.bincount(slot, minlength=len(tasks))
    fail = np.bincount(slot[code != 0], minlength=len(n))
    scores, times, risks = [], [], []
    for j in range(len(TASKS)):
        t = tasks == j
        scores.append(quantile90(score[t], np.ones(t.sum())))
        start = t[slot]
        win = start & (code == 0)
        good = start & (peak >= 0.)
        times.append(quantile90(steps[win], weight[win]))
        risks.append(quantile90(peak[good], weight[good]))
    levels = np.asarray(scores)
    hist = categories(n, fail, score, levels[tasks])
    return Rule(tasks, hist, levels, np.asarray(times), np.asarray(risks))


def matrix(masks, steps, weights, norm, x):
    w = weights.astype('f8')
    z = np.column_stack([np.ones(len(w)), steps, w, w*steps,
                         w[:, None]**2*norm, x, x*x])
    assert z.shape == (len(w), len(COLUMNS)) and np.isfinite(z).all()
    return np.stack([z[masks[k]].sum(0) for k in GROUPS])
