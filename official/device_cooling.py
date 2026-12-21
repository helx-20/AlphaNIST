"""Optional wall-clock cooling between simulation steps, without changing simulator time."""
import os
import subprocess
import time


def temperature():
    device = os.environ['CUDA_VISIBLE_DEVICES']
    assert device.isdigit()
    return int(subprocess.check_output(['nvidia-smi','-i',device,
              '--query-gpu=temperature.gpu','--format=csv,noheader,nounits']))


def cool(*,trigger=84,resume=75,seconds=5):
    assert 0<resume<trigger and seconds in (2,5)
    temp = temperature()
    if temp < trigger:
        return temp
    print('COOLING', temp, flush=True)
    for _ in range(120//seconds):
        time.sleep(seconds)
        temp = temperature()
        if temp <= resume:
            print('RESUME',temp,flush=True)
            return temp
    raise RuntimeError('Device remains hot after 120 seconds')


def evaluation_pause(step,extra_margin=False):
    """Default cadence, or closer monitoring with a cooler restart on a busy host."""
    if step%32==0:
        return cool(resume=73,seconds=2) if extra_margin else cool()
    if extra_margin and step%8==0:
        return cool(trigger=88,resume=73,seconds=2)


def replay_pause(step):
    """Frequent high-temperature checks between uncapped replay actions."""
    if step%16==0:
        return cool(trigger=81,resume=73,seconds=2)
    if step%4==0:
        return cool(trigger=87,resume=73,seconds=2)
