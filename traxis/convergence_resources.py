"""Low-overhead host sampling across initialization and propagation."""
import threading,time
import psutil


class HostPeak:
    def __init__(self):self.peak=0;self.stop=threading.Event();self.thread=None
    def start(self):
        process=psutil.Process()
        def sample():
            while not self.stop.is_set():
                self.peak=max(self.peak,process.memory_info().rss);self.stop.wait(.1)
        self.thread=threading.Thread(target=sample,daemon=True);self.thread.start();return self
    def finish(self):
        self.stop.set()
        if self.thread:self.thread.join(timeout=2)
        return dict(sampled_peak_host_rss_bytes=self.peak,sampling_interval_seconds=.1,includes_initialization=True,
            qualification='Sampled process RSS, not an exact instantaneous allocation bound')
