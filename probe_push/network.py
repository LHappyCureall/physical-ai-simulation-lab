"""Small system-identification MLP for the 5 N, 50 ms probe.

Inputs are 18 x displacements in metres, sampled at 60 Hz starting at
1/60 s. Two quadratic fits on the coasting interval expose slope and
curvature to the network, with a shorter window for early stops. These
are additional input features only. The network learns both log outputs
directly, without a physics predictor or residual correction.

Only the training split determines the feature and target scaling. Adam
uses fresh independent Gaussian position noise (0.5 mm standard deviation)
each epoch. Model selection uses the lowest mean squared log error on
the supplied, already noisy validation traces.
"""

import numpy as np


def _projection(last_frame):
    # Fit x = b * (t - 25 ms) + c * t**2 after the pulse. The pulse
    # midpoint centers the linear term. Columns 0 and 1 are b and c.
    t = np.arange(3, last_frame + 1) / 60.0
    design = np.column_stack((t - 0.025, t**2))
    return np.linalg.pinv(design).T


_SHORT, _FULL = _projection(9), _projection(18)


def _features(x):
    return np.column_stack((x, x[:, 2:9] @ _SHORT, x[:, 2:] @ _FULL))


def _check(x, width):
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != width or not len(x) or not np.isfinite(x).all():
        raise ValueError(f"Expected a finite, nonempty (n, {width}) array")
    return x


def _targets(y, n):
    y = _check(y, 2)
    if len(y) != n or np.any(y <= 0):
        raise ValueError("Provide one positive (mass, friction) pair per trace")
    return np.log(y)


def _forward(p, x):
    hidden = np.tanh(x @ p["w1"] + p["b1"])
    return hidden, hidden @ p["w2"] + p["b2"]


def predict(weights_dict, x):
    """Return (n, 2) estimates of mass in kg and effective friction."""
    p = weights_dict
    z = (_features(_check(x, 18)) - p["x_mean"]) / p["x_scale"]
    _, output = _forward(p, z)
    return np.exp(output * p["y_scale"] + p["y_mean"])


def fit(x_train, y_train, x_val, y_val, seed=42):
    """Fit a 22 → 32 tanh → 2 MLP. Return NPZ-ready weights and history."""
    x_train, x_val = _check(x_train, 18), _check(x_val, 18)
    y, yv = _targets(y_train, len(x_train)), _targets(y_val, len(x_val))
    inputs = _features(x_train)
    scaling = {
        "x_mean": inputs.mean(axis=0),
        "x_scale": np.maximum(inputs.std(axis=0), 1e-8),
        "y_mean": y.mean(axis=0),
        "y_scale": np.maximum(y.std(axis=0), 1e-8),
    }
    # The 18 highly correlated positions together carry about as much
    # initial input variance as one standardized polynomial coefficient.
    scaling["x_scale"][:18] *= np.sqrt(18)
    targets = (y - scaling["y_mean"]) / scaling["y_scale"]
    val = (_features(x_val) - scaling["x_mean"]) / scaling["x_scale"]
    rng = np.random.default_rng(seed)
    width = 32
    p = {
        "w1": rng.normal(0, 0.04, (inputs.shape[1], width)),
        "b1": np.zeros(width),
        "w2": rng.normal(0, 0.15, (width, 2)),
        "b2": np.zeros(2),
    }
    m = {k: np.zeros_like(v) for k, v in p.items()}
    v = {k: np.zeros_like(w) for k, w in p.items()}
    best, best_loss, history = {}, np.inf, []
    step = 0
    epochs, batch = 900, 64
    for epoch in range(1, epochs + 1):
        noisy = x_train + rng.normal(0, 0.0005, x_train.shape)
        train = (_features(noisy) - scaling["x_mean"]) / scaling["x_scale"]
        order = rng.permutation(len(train))
        lr = 0.006 * 0.5 * (1 + np.cos(np.pi * (epoch - 1) / epochs))
        for start in range(0, len(train), batch):
            idx = order[start:start + batch]
            z = train[idx]
            h, estimate = _forward(p, z)
            d = (estimate - targets[idx]) / len(idx)
            dh = (d @ p["w2"].T) * (1 - h**2)
            grads = {
                "w1": z.T @ dh, "b1": dh.sum(axis=0),
                "w2": h.T @ d, "b2": d.sum(axis=0),
            }
            step += 1
            for key, g in grads.items():
                m[key] = 0.9 * m[key] + 0.1 * g
                v[key] = 0.999 * v[key] + 0.001 * g**2
                corrected_m = m[key] / (1 - 0.9**step)
                corrected_v = v[key] / (1 - 0.999**step)
                p[key] -= lr * corrected_m / (np.sqrt(corrected_v) + 1e-8)

        train_error = (_forward(p, train)[1] - targets) * scaling["y_scale"]
        val_error = _forward(p, val)[1] * scaling["y_scale"] + scaling["y_mean"] - yv
        loss = float(np.mean(val_error**2))
        history.append({"epoch": epoch, "train_log_mse": float(np.mean(train_error**2)),
                        "val_log_mse": loss})
        if loss < best_loss:
            best_loss = loss
            best = {k: w.copy() for k, w in p.items()}
    if not best:
        raise FloatingPointError("No finite validation checkpoint")
    return {**scaling, **best}, history
