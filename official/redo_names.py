"""New physical jobs keep the original experimental definitions."""
from focus_live import ARMS as OLD, ranking as original, BUNDLE
PRIOR={'baseredo':'focusbase','meanredo':'focusmean'}
ARMS={k:OLD[v] for k,v in PRIOR.items()}


def ranking(tag):
    return original(PRIOR[tag])
