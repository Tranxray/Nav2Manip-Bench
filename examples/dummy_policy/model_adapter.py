"""Example of loading a joint22 + RGB policy once, then predicting per request."""

from __future__ import annotations

import numpy as np


def load(metadata, checkpoint):
    """Return a predictor for a linear model with H x 11 outputs."""
    if checkpoint is None:
        raise ValueError("Pass --checkpoint path/to/weights.npz")
    cameras = metadata["image_keys"]
    inputs = metadata["state_dim"] + 3 * len(cameras)
    shape = (metadata["action_horizon"], metadata["output_action_dim"])
    outputs = shape[0] * shape[1]
    with np.load(checkpoint, allow_pickle=False) as weights:
        weight = weights["weight"].astype(np.float32)
        bias = weights["bias"].astype(np.float32)
    if weight.shape != (inputs, outputs) or bias.shape != (outputs,):
        raise ValueError(f"Expected weight {(inputs, outputs)} and bias {(outputs,)}")

    def predict(request):
        # A language-conditioned policy would also tokenize request["prompt"] here.
        state = request["observation/state"]
        images = request["observation/images"]
        colors = [images[key].mean(axis=(0, 1), dtype=np.float32) / 255.0 for key in cameras]
        features = np.concatenate([state, *colors])
        return (features @ weight + bias).reshape(shape)

    return predict
