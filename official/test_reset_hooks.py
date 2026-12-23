"""Use the installed collector and minibatch code for the final 24 reset proposals."""
import contextlib
import io
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from five_development import ORDERS
from test_online_transition import run


def check(methods):
    # At step 3,200 the actual counters issue distributed reductions.
    # Exercise them in a temporary one-process group with no external store.
    with TemporaryDirectory() as folder:
        file=(Path(folder)/'rdzv').resolve().as_uri()
        assert not torch.distributed.is_initialized()
        torch.distributed.init_process_group('gloo',rank=0,world_size=1,init_method=file)
        try:
            run_checks(methods)
        finally:
            torch.distributed.destroy_process_group()


def run_checks(methods):
    torch.set_num_threads(1)
    assert len(set(methods))==len(methods)
    for m in methods:
        with TemporaryDirectory() as folder:
            log=io.StringIO()
            print('checking',m,flush=True)
            with contextlib.redirect_stdout(log):
                run(Path(folder),m)
            assert 'ONLINE_TRANSITION_OK '+m+' ' in log.getvalue()
    print('RESET_HOOKS_OK',len(methods))


if __name__=='__main__':
    check([m for w in range(17,29) for m in ORDERS[w]])
