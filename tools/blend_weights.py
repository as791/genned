"""Average two fine-tunes of the same model (a "model soup"), used by build_models.py
--bundled-blend. Kept apart from build_models.py so it imports nothing but torch tensors."""

from __future__ import annotations


def blend_state(first: dict, second: dict, alpha: float) -> dict:
    """(1 - alpha) * first + alpha * second for every floating-point tensor; other tensors
    (BatchNorm's num_batches_tracked) are kept from `first`. Both must have the same keys
    and shapes: averaging only makes sense for two fine-tunes of the same weights."""
    if set(first) != set(second):
        raise ValueError(f"checkpoints differ in keys: {sorted(set(first) ^ set(second))[:5]}")
    out = {}
    for key, a in first.items():
        b = second[key]
        if a.shape != b.shape:
            raise ValueError(f"{key}: shape {tuple(a.shape)} vs {tuple(b.shape)}")
        out[key] = ((1.0 - alpha) * a + alpha * b.to(a.dtype)) if a.is_floating_point() else a.clone()
    return out
