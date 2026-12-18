"""Inference interface. No labels, goals or response trajectories are accepted."""
import numpy as np
from .bank import candidates
from .baselines import v11, inverse_drag
from .protocol import PREFIX, HORIZON


def forecast(models, probe, actions):
    import torch
    from .gru import ActionGRU
    from .structured import Evidence
    from .train import restore
    torch.set_num_threads(2)
    n, b = actions.shape[:2]
    if (actions.shape != (n, b, PREFIX+HORIZON, 2) or probe.shape != (n, 5, 2, 2)
            or min(n, b) < 1 or not np.isfinite(actions).all()):
        raise ValueError("Invalid observation or action batch")
    features, paths = candidates(probe, actions)
    with torch.no_grad():
        gru = restore(ActionGRU(), models/"gru.npz")
        net = restore(Evidence(), models/"evidence.npz")
        obs = torch.as_tensor(np.repeat(probe, b, axis=0), dtype=torch.float32)
        ctrl = torch.as_tensor(actions[:, :, PREFIX:].reshape(n*b, HORIZON, 2), dtype=torch.float32)
        direct = gru(obs, ctrl).numpy().reshape(n, b, HORIZON, 2, 2)
        weights = net(torch.as_tensor(features)).numpy()
    # A simple fixed likelihood comparator on the identical hypothesis bank.
    # The residuals are squared millimetres. Noise is 0.3 mm per coordinate.
    likelihood = np.exp(-np.expm1(features[..., 0])/10/(2*.30**2))
    likelihood /= likelihood.sum(axis=1, keepdims=True)
    average = lambda w: np.einsum("nd,ndbtij->nbtij", w, paths)
    predictions = dict(v11=v11(probe, actions), inverse=inverse_drag(probe, actions),
                       gru=direct, uniform=paths.mean(axis=1), likelihood=average(likelihood),
                       learned=average(weights))
    return {k: v.astype(np.float32) for k, v in predictions.items()}, weights
