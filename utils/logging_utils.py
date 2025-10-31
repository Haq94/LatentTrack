import time


class Meter:
    def __init__(self):
        self.t0 = time.time()
        self.buf = {}
    def update(self, **kvs):
        self.buf.update(kvs)
    def flush(self):
        out = dict(elapsed=time.time()-self.t0, **self.buf)
        self.buf.clear()
        self.t0 = time.time()
        return out