# utils/timing.py
import time, math, functools, torch

def _gpu_time_s():
    if torch.cuda.is_available():
        start = torch.cuda.Event(enable_timing=True)
        end   = torch.cuda.Event(enable_timing=True)
        start.record()
        def stop():
            end.record()
            torch.cuda.synchronize()
            return end.elapsed_time(start) / 1000.0
        return stop
    else:
        t0 = time.perf_counter()
        return lambda: time.perf_counter() - t0

def _wrap_timed_method(obj, name, steps=None):
    fn = getattr(obj, name)
    @functools.wraps(fn)
    def wrapped(*args, **kwargs):
        stop = _gpu_time_s()
        out = fn(*args, **kwargs)
        dt = stop()
        out = dict(out)
        total_steps = steps if steps is not None else kwargs.get("steps")
        out["train_sec"] = dt
        if total_steps:
            out["steps_per_sec"] = total_steps / dt if dt > 0 else float("inf")
            out["ms_per_step"]   = 1000.0 * dt / total_steps
        return out
    setattr(obj, name, wrapped)

def wrap_trainer_for_timing(trainer, steps_default=None):
    for name in ("train_exact_window", "train_chunk", "train_approx_stride"):
        if hasattr(trainer, name):
            _wrap_timed_method(trainer, name, steps=steps_default)
