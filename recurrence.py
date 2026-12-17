"""Compare matched training resets. Each pair contributes one difference."""
import json
from pathlib import Path
import numpy as np
from frozen_fit import ROOT, TASKS, dataset


def summarize(counts, inference=False):
    d = counts[:, 0] - counts[:, 1]
    summary = dict(pairs=len(d), trials_per_group=8 * len(d),
                   failures_per_group=counts.sum(axis=0).tolist(),
                   resets_with_any_failure=(counts > 0).sum(axis=0).tolist(),
                   more_equal_less=[int((d > 0).sum()), int((d == 0).sum()), int((d < 0).sum())],
                   difference_pp=float(d.mean() * 100 / 8))
    if inference:
        # Resample pairs together, preserving the eight runs attached to each reset.
        draws = np.random.default_rng(124).choice(d, size=(50000, len(d)))
        summary["paired_percentile_95_pp"] = np.percentile(draws.mean(1)*12.5, [2.5,97.5]).tolist()
        # Exact two-sided paired sign-flip reference under within-pair exchangeability.
        pmf = np.array([1.])
        for delta in np.abs(d[d != 0]):
            pmf = .5 * (np.pad(pmf, (2*delta, 0)) + np.pad(pmf, (0, 2*delta)))
        support = np.arange(len(pmf)) - len(pmf)//2
        summary["paired_randomization_p"] = float(pmf[np.abs(support) >= abs(d.sum())].sum())
    return summary


def main():
    assert str(ROOT) == "frozen317"
    data = json.loads((ROOT/"repeat.json").read_text())
    _, tasks, families, y = dataset("train")
    pairs = np.array([row["rows"] for row in data])
    a,b = pairs.T
    assert len(np.unique(pairs)) == 2*len(data)
    assert np.array_equal(np.sort(a),np.flatnonzero(y[:,0]==0))
    assert (y[b,0]==1).all() and (tasks[a]==tasks[b]).all() and (families[a]==families[b]).all()
    counts = np.array([[r["prior_fail"],r["prior_success"]] for r in data])
    assert counts.min()>=0 and counts.max()<=8
    for i,row in enumerate(data):
        assert row["task"] == TASKS[tasks[a[i]]] and row["family"] == families[a[i]] and row["repeats"]==8
    report = dict(group_order=["prior_failure","prior_success"], overall=summarize(counts, True),
                  original_safety=summarize(counts[y[a,1]==1]),
                  original_timeout=summarize(counts[y[a,2]==1]))
    Path("recurrence_results.json").write_text(json.dumps(report, indent=2)+"\n")
    print(report)


if __name__=="__main__":
    main()
