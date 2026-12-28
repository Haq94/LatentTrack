"""Change to Haq's setup, approved Dec 28 ("Test stride 32"): an overlapping-window training style for the sequential
trainer, so sequence models get as many weight updates per epoch as his static trainer (window 256, stride 32).
His training/trainer.py is NOT edited: this module loads its source, adds style "overlap" next to his "exact" style,
and registers the patched module as training.trainer before anything imports it.
"overlap" = his "exact" style (every S steps, replay the last W steps with gradients, his recency weights, his beta
schedule, clipping and Adam step) except that the state at the window start is taken from a running no-gradient
filter pass instead of re-filtering the whole prefix from t=0 after every update (that re-filtering makes "exact"
cost O(T^2) per epoch). The running pass uses the parameters current at each step, so the start state can be up to
W/S = 8 updates old."""
import sys, types, importlib.util, pathlib
REPO = pathlib.Path(__file__).resolve().parents[2]
src = (REPO / "training" / "trainer.py").read_text()
old_check = 'if train_style not in ["exact", "chunk", "approx"]:'
assert src.count(old_check) == 1
src = src.replace(old_check, 'if train_style not in ["exact", "chunk", "approx", "overlap"]:')
i0 = src.index('                if train_style == "exact":'); i1 = src.index('                elif train_style == "chunk":')
exact = src[i0:i1]
pre_old = exact[exact.index("                        # 1) recompute prefix state"):exact.index("                        # 2) replay window with grad")]
ov = exact.replace('                if train_style == "exact":', '                elif train_style == "overlap":', 1).replace(pre_old,
    "                        h_prefix = _ov_hist[start]  # running-filter state at the window start (detached)\n\n")
ov = ov.replace("                    for t in range(T):\n                        end = t + 1\n",
    "                    _ov_hist = [model.init_state(batch_size=1, device=device, double=double).detach()]\n"
    "                    for t in range(T):\n"
    "                        with torch.no_grad():\n"
    "                            _ov_hist.append(model.update_state(_ov_hist[-1], _ensure_BND(x_seq[t : t + 1]), _ensure_BND(y_seq[t : t + 1]), K=1, double=double).detach())\n"
    "                        end = t + 1\n", 1)
assert "_ov_hist[start]" in ov and "_ov_hist.append" in ov
src = src[:i1] + ov + src[i1:]
mod = types.ModuleType("training.trainer"); mod.__file__ = str(REPO / "training" / "trainer.py"); mod.__package__ = "training"
sys.path.insert(0, str(REPO)); import training
sys.modules["training.trainer"] = mod; training.trainer = mod
exec(compile(src, mod.__file__, "exec"), mod.__dict__)
