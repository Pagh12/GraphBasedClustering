import os
import threading
from time import perf_counter

import psutil


def measure(function, *args, **kwargs):

    process = psutil.Process(os.getpid())

    baseline = process.memory_info().rss
    peak = baseline

    stop = threading.Event()

    def monitor():
        nonlocal peak

        while not stop.is_set():
            peak = max(peak, process.memory_info().rss)
            stop.wait(0.01)

    thread = threading.Thread(target=monitor)
    thread.start()

    start = perf_counter()

    try:
        result = function(*args, **kwargs)
    finally:
        runtime = perf_counter() - start
        peak = max(peak, process.memory_info().rss)

        stop.set()
        thread.join()

    peak_memory = peak / (1024 ** 2)
    additional_memory = (peak - baseline) / (1024 ** 2)

    return result, runtime, peak_memory, additional_memory