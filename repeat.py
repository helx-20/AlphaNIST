"""Repeat original training failures and equally many within-cell successes on fresh action noise."""
import json
import numpy as np
from frozen_fit import dataset
from frozen_rollout import BASE, ROOT, TASKS, TorchPolicy, roll, verify


def main():
    assert str(ROOT) == "frozen317"
    verify(BASE)
    states, task, family, outcomes = dataset("train")
    rng = np.random.default_rng(1919)
    records = []
    policy = TorchPolicy(BASE, TASKS)
    policy.model.requires_grad_(False)
    for j, name in enumerate(TASKS):
        pairs = []
        for f in range(5):
            mask = (task == j) & (family == f)
            failed = np.where(mask & (outcomes[:, 0] == 0))[0]
            good = np.where(mask & (outcomes[:, 0] == 1))[0]
            pairs.extend(zip(failed, rng.choice(good, len(failed), replace=False)))
        if not pairs:
            continue
        rows = np.array(pairs, dtype=int).ravel()
        # Use the same full point tables and map local task 0 to this task.
        policy.remap[0] = j
        result = roll(policy, name, np.repeat(states[rows], 8, axis=0), 66100+j, 6)
        failed_again = (1-result[:, 0]).reshape(len(pairs), 2, 8).sum(2)
        for pair, counts in zip(pairs, failed_again):
            records.append(dict(task=name, family=int(family[pair[0]]), rows=list(map(int,pair)),
                                repeats=8, prior_fail=int(counts[0]), prior_success=int(counts[1])))
        print(name,len(pairs),failed_again.sum(0),flush=True)
    assert len(records) == (outcomes[:, 0] == 0).sum()
    (ROOT/"repeat.json").write_text(json.dumps(records, indent=2))


if __name__=="__main__":
    main()
