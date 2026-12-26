"""Check inclusive lookups, outcomes independent from pre-split groups and A/C accounting."""
import numpy as np
from informative_extra import at_birth, assigned, summarize
from informative_groups import Rule


if __name__ == '__main__':
    t0 = np.array([352, 352, 352, 389, 389])
    dur = np.array([16, 17, 64, 28, 27])
    window = np.zeros((8, 5))
    window[2, :2] = .5
    window[6, 4] = .5  # This lies in the original pair, not a later alarm.
    category = at_birth(t0, window, np.arange(5), dur, np.full(5, .5))
    np.testing.assert_array_equal(category, [1, 0, 1, 2, 1])
    rule = Rule(np.zeros(3, int), np.array([5, 5, 0]), np.ones(1), np.array([18]), np.array([.8]))
    age = np.array([8, 15, 15, 8, 8])
    birth = np.array([352, 353, 345, 352, 353])
    outcomes = np.array([[0, 2, 1], [0, 0, 0], [1, 1, 1], [1, 1, 0], [1, 2, 2]])
    args = (birth, birth+age, dur, np.array([0, 1, 0, 2, 1]), np.array([.4, .8, -1., .4, -1.]))
    m = assigned(*args, outcomes, rule)
    m2 = assigned(*args, np.zeros_like(outcomes), rule)
    np.testing.assert_array_equal(m[:4], m2[:4])
    np.testing.assert_array_equal(m.sum(1), [5, 3, 1, 2, 1, 1])
    t = np.ones((5, 3), int)
    t[:, 0] = dur-age
    u = summarize(age, t, outcomes, np.ones(5), m)
    np.testing.assert_array_equal(u[0, :5], [5, 1, 1, 1, 2])
    assert u[4, 3] == u[4, 12] == 1 and u[0, 10] == 1
    print('Verified late clocks, split timing, separate outcomes, and A/C costs')
