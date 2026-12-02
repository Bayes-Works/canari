"""Inspect what one missing observation does to state and noise uncertainty."""

import numpy as np

from canari import Model
from canari.component import LocalLevel, LocalTrend, LstmNetwork, WhiteNoise


if __name__ == "__main__":
    level = Model(LocalLevel(std_error=0.1, var_states=[1.0]), WhiteNoise(std_error=0.2))
    level.forward()
    prior = level.var_states_prior[0, 0]
    _, _, _, posterior = level.backward(np.nan)
    print(f"Level variance before missing target: {prior:.6f}")
    print(f"Level variance after missing target:  {posterior[0, 0]:.6f} (expected {prior:.6f})")

    model = Model(
        LocalTrend(),
        LstmNetwork(
            look_back_len=2,
            num_features=1,
            num_layer=1,
            num_hidden_unit=4,
            device="cpu",
            manual_seed=1,
            model_noise=True,
            smoother=False,
        ),
    )
    model.forward(np.array([]))
    model.backward(np.nan)
    # update_lstm_param uses these two corrections for the network's noise output.
    mean_delta, variance_delta = model._delta_hete_noise()
    print(f"LSTM noise mean correction:     {np.asarray(mean_delta).item():.6f} (expected 0)")
    print(f"LSTM noise variance correction: {np.asarray(variance_delta).item():.6f} (expected 0)")
