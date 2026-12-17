"""Sample 10% of an existing training mask without changing the model RNG."""
from __future__ import annotations

import numpy as np
import torch


def sample(tr, y, i):
    """Return a bool mask and JSON-compatible audit details for one frozen split.

    The initial apportionment reproduces the Cora / Chameleon validation pilot.
    Only a class present in the original training set can receive a quota.
    """
    if tr.dtype != torch.bool or tr.ndim != 1 or y.shape != tr.shape:
        raise ValueError("Expected a flat boolean mask and a matching label vector")
    if int(i) != i or not 0 <= int(i) < 5:
        raise ValueError("The validation pilot uses splits 0 through 4")
    ids = torch.where(tr)[0].detach().cpu().numpy()
    lab = y[tr].detach().cpu().numpy()
    if not len(ids) or np.any(lab < 0) or not np.issubdtype(lab.dtype, np.integer):
        raise ValueError("Each training index needs a known integer class")
    classes, counts = np.unique(lab, return_counts=True)
    target = (len(ids) + 5) // 10
    if target < len(classes):
        raise ValueError("The rounded budget is smaller than the observed class count")
    quotas, remainders = np.divmod(target * counts, len(ids))
    order = np.argsort(-remainders, kind="stable")
    quotas[order[:target - int(quotas.sum())]] += 1

    # Repair only a zero quota. Transfer one slot from the most overallocated
    # eligible class. Integer residuals and sorted classes make ties deterministic.
    missing = np.flatnonzero(quotas == 0)
    for recipient in missing:
        donors = np.flatnonzero(quotas > 1)
        excess = quotas[donors] * len(ids) - target * counts[donors]
        donor = donors[np.argmax(excess)]
        quotas[donor] -= 1
        quotas[recipient] += 1
    if quotas.sum() != target or (quotas < 1).any() or (quotas > counts).any():
        raise RuntimeError("Invalid training-label allocation")

    seed = 20261215 + int(i)
    rng = np.random.default_rng(seed)
    kept = np.sort(np.concatenate([
        rng.choice(ids[lab == c], size=int(num), replace=False)
        for c, num in zip(classes, quotas)
    ]))
    keep = torch.zeros_like(tr)
    keep[torch.from_numpy(kept).to(device=tr.device)] = True
    return keep, dict(sample_seed=seed, selected_ids=kept.tolist(), counts=counts.tolist(),
                      quotas=quotas.tolist(), classes=classes.tolist(),
                      quota_repaired=bool(len(missing)))
