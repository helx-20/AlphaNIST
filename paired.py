"""Compare the same reset/noise pairs. No threshold is optimized on evaluation data."""
import json
from pathlib import Path
import numpy as np
import torch
from scipy.stats import binomtest
from frozen_fit import ROOT, TASKS, dataset, digest, BASE, RiskSampler


def compare(nominal, candidate):
    old, new = nominal[:, 0].astype(bool), candidate[:, 0].astype(bool)
    fixed = int((~old & new).sum())
    broken = int((old & ~new).sum())
    n = fixed + broken
    return dict(n=len(old), success=int(new.sum()), safety=int(candidate[:, 1].sum()),
                timeout=int(candidate[:, 2].sum()), repaired=fixed, regressed=broken,
                net_success=fixed-broken, mcnemar_p=binomtest(fixed, n).pvalue if n else 1.)


def summary(method_only=False):
    assert str(ROOT) == "frozen317"
    s, t, f, _ = dataset("train")
    v, vt, vf, ref = dataset("eval")
    fitted = torch.load(ROOT / "risk.pt", map_location="cpu", weights_only=False)
    sampler = RiskSampler(s, t, f, 0)
    sampler.load_state_dict(fitted["sampler"])
    x = np.column_stack([((v[:, 1:] - fitted["mean"]) / fitted["sd"]).clip(-8, 8),
                         np.eye(20)[vt], np.eye(5)[vf]])
    with torch.no_grad():
        threshold = torch.quantile(sampler.net(sampler.x).sigmoid(), .90).item()
        gate = sampler.net(torch.Tensor(x)).sigmoid().flatten().numpy() >= threshold
    report = dict(baseline=compare(ref, ref), criticality=json.loads((ROOT/"metrics.json").read_text()),
                  threshold=threshold, routed=int(gate.sum()), arms={})
    all_out = {}
    modes = ["risk_iw"] if method_only else ["beta","risk_iw","uniform"]
    for mode in modes:
        folder = Path("runs") / ("warm-"+mode)
        zero = torch.load(folder/"model_000000.pt", map_location="cpu", weights_only=True)
        nominal = torch.load(BASE, map_location="cpu", weights_only=True)
        assert zero["model"].keys() == nominal["model"].keys()
        assert all(torch.equal(w,nominal["model"][k]) for k,w in zero["model"].items())
        rows = list(map(json.loads,(folder/"log.jsonl").read_text().splitlines()))
        assert len(rows)==40 and rows[-1]["transitions"]==327680
        assert all(0 < r["lr"] <= 1e-5 and np.isfinite(r["kl"]) for r in rows)
        for name in TASKS:
            fn = name+"_eval.npz"
            assert np.load(ROOT/mode/fn)["seed"] == np.load(ROOT/"base"/fn)["seed"]
        _,_,_,out = dataset("eval",mode)
        all_out[mode] = out
        report["arms"][mode] = dict(standalone=compare(ref,out),
            gated=compare(ref,np.where(gate[:,None],out,ref)),
            per_task={task:compare(ref[vt==i],out[vt==i]) for i,task in enumerate(TASKS)},
            model_sha256=digest(folder/"model_000040.pt"), completed=sum(r["episodes"] for r in rows),
            mean_kl=float(np.mean([r["kl"] for r in rows])))
    if method_only:
        Path("method_results.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
        print("Threshold",threshold,"routed",int(gate.sum()))
        print(report["arms"]["risk_iw"]["standalone"],report["arms"]["risk_iw"]["gated"])
        return
    report["risk_vs_beta"] = compare(all_out["beta"],all_out["risk_iw"])
    report["risk_vs_uniform"] = compare(all_out["uniform"],all_out["risk_iw"])
    Path("paired_results.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    for mode,a in report["arms"].items():
        print(mode,a["standalone"],a["gated"])


if __name__=="__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--method-only",action="store_true")
    summary(parser.parse_args().method_only)
