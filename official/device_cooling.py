"""Optional wall-clock cooling between simulation steps, without changing simulator time."""
import os
import subprocess
import time


def temperature():
    device = os.environ['CUDA_VISIBLE_DEVICES']
    assert device.isdigit()
    return int(subprocess.check_output(['nvidia-smi','-i',device,
              '--query-gpu=temperature.gpu','--format=csv,noheader,nounits']))


def cool():
    temp = temperature()
    if temp < 84:
        return temp
    print('COOLING', temp, flush=True)
    for _ in range(24):
        time.sleep(5)
        temp = temperature()
        if temp <= 75:
            print('RESUME',temp,flush=True)
            return temp
    raise RuntimeError('Device remains hot after 120 seconds')
