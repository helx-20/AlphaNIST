"""Additional training resets using the original reset-generation runtime only."""
import os
import sys
from pathlib import Path
from multiprocessing import Pool
import numpy as np
from scripts.build_banks import build, row_hashes, EnvConfig

if __name__=="__main__":
    os.environ["BANK_NAMESPACE"]="rsi_splitting_train_v1"
    task=sys.argv[1]
    folder=Path("frozen317/extra")
    folder.mkdir(exist_ok=True)
    name=folder/(task+"_train.npz")
    if not name.exists():
        with Pool(6) as pool:
            build(task,"train",64,pool,6,folder,EnvConfig.fine_families)
    keys=row_hashes(np.load(name)["states"])
    assert len(keys)==320
    for split in ("train","eval"):
        bank=Path("frozen317/banks")/f"{task}_{split}.npz"
        assert keys.isdisjoint(row_hashes(np.load(bank)["states"]))
