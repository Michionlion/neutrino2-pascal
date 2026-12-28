import subprocess
import time


def cool(start=False):
    def temperature():
        data = subprocess.check_output(['nvidia-smi', '-i', '0', '--query-gpu=temperature.gpu',
                                        '--format=csv,noheader,nounits'], text=True)
        return int(data.strip())
    if not start and temperature() < 89:
        return
    until = time.monotonic() + (360 if start else 180)
    while temperature() > (74 if start else 76):
        if time.monotonic() >= until:
            raise RuntimeError('GPU did not cool down')
        time.sleep(3)


if __name__ == "__main__":
    cool(start=True)
