"""Check the identities in FENG_TRAIN_CN.md without using a simulator or RL framework."""
from itertools import product
from math import fsum, isclose


def same(x, y):
    assert isclose(x, y, abs_tol=1e-12, rel_tol=1e-12), (x, y)


def edited_gae(r, v, gaps, gamma, lam, kappa=1.0):
    """Linked residuals, with a separate discount for intervening skipped states."""
    assert len(r) + 1 == len(v) == len(gaps) + 2
    out = r[-1] + gamma * v[-1] - v[-2]
    for t in reversed(range(len(gaps))):
        out = r[t] + gamma * v[t+1] - v[t] + gamma * lam * kappa**gaps[t] * out
    return out


def check_links():
    n = 0
    for g, l, m, v0, v1, last in product(
            (.95, .99, 1.), (.9, 1.), (0, 1, 7), (-.2, 0.), (-.3, .2), (-1., 0.)):
        v, r = (v0, v1, 0.), (0., last)
        for k in (.7, 1.):
            a = edited_gae(r, v, (m,), g, l, k)
            same(a, -v0 + g * (1. - l*k**m)*v1 + g*l*k**m*last)
            if l == k == 1.:
                same(a, g*last-v0)
            n += 1
    # No additional gap discount. Terminal zero rewards and lambda=1 telescope.
    for length in (1, 2, 8, 32):
        v = tuple((i % 5 - 2) * .125 for i in range(length)) + (0.,)
        same(edited_gae([0.]*length, v, [7]*(length-1), .99, 1.), -v[0])
        # Nonterminal rollouts keep a bootstrap and interior value terms.
        v = v[:-1] + (.43,)
        g, l = .995, .9
        a = edited_gae([0.]*length, v, [0]*(length-1), g, l)
        interior = fsum((g*l)**(j-1)*v[j] for j in range(1, length))
        same(a, -v[0] + g*(1.-l)*interior + g*(g*l)**(length-1)*v[-1])
    return n


def check_success():
    # Equiprobable actions. The second crashes with probability .02.
    # The score is d(log pi) / d(first action logit).
    states = ((.50, .5, 0.), (.49, -.5, 0.), (.01, -.5, -1.))
    v = fsum(p*r for p, _, r in states)
    same(v, -.01)
    same(fsum(p*score for p, score, _ in states), 0.)
    same(fsum(p*score*r for p, score, r in states), .005)
    success = fsum(p*score*(r-v) for p, score, r in states if not r)
    all_paths = fsum(p*score*(r-v) for p, score, r in states)
    same(success, .00005)
    same(all_paths, .005)
    mass = fsum(p*(score*(r-v))**2 for p, score, r in states)
    part = fsum(p*(score*(r-v))**2 for p, score, r in states if not r)
    same(part/mass, .01)
    # Omitting successes after subtracting a baseline loses a nonzero component.
    assert not isclose(all_paths-success, all_paths)


def check_omission():
    # Discarded gradients have small individual magnitude and a different direction.
    elementary = ((.99, (0., 1./99.)), (.01, (1., 0.)))
    full = [fsum(p*vec[k] for p, vec in elementary) for k in range(2)]
    kept = [elementary[1][0]*x for x in elementary[1][1]]
    for k in range(2):
        same(full[k], .01)
        same(kept[k]-full[k], -elementary[0][0]*elementary[0][1][k])
    assert kept[1] == 0. and full[1] > 0.


if __name__ == "__main__":
    count = check_links()
    check_success()
    check_omission()
    print(f"{count} two-step cases, four rollout lengths, binary success and omission checks passed")
