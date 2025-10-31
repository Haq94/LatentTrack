from dataclasses import dataclass


@dataclass
class WindowCfg:
    W: int = 256
    S: int = 1
    weighting: str = 'fixed_recency' # or 'surprise_aware'


# TODO: implement Exact, Chunk, Approx trainers (Algorithms 1–4)