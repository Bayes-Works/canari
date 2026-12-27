"""
Convert intervention networks saved by the legacy `hsl_classification` code, together with the
constants that were hard-coded in the example scripts, into the dictionary loaded by
:meth:`canari.RSIC.load_dict`.

Add an entry to LEGACY_MODELS for each data set to convert, then run:
    python -m examples.anm_classifier.convert_legacy_intervention_models
"""

import pickle
import numpy as np

LEGACY_MODELS = {
    "saved_params/rsic_syn_simple_phi05.pkl": {
        "lt_network_path": "saved_params/NN_intervention_LT_model_syn_simple_phi05.pkl",
        "ll_network_path": "saved_params/NN_intervention_LL_model_syn_simple_phi05.pkl",
        "mu_LTd": 2.83129300946429e-07,
        "std_LTd": 4.9551180011919054e-05,
        "detection_threshold": 0.5545706309885293,
        "input_mean": 2.0454983e-05,
        "input_std": 0.000387628,
        "lt_target_mean": np.array([0.00014448, 0.01961236]),
        "lt_target_std": np.array([0.00675291, 0.8995139]),
        "ll_target_mean": np.array([0.00261593]),
        "ll_target_std": np.array([0.6945869]),
    },
}

# Hyperparameters of the legacy code
LEGACY_HYPERPARAMETERS = {
    "look_back_window": 128,
    "drift_model_process_error_std": 1e-5,
    "anomaly_prior_prob": 0.002,
}


def convert(legacy: dict) -> dict:
    """
    Build the dictionary for :meth:`canari.RSIC.load_dict` from a legacy entry.
    """

    save_dict = {
        key: value
        for key, value in legacy.items()
        if key not in ("lt_network_path", "ll_network_path")
    }
    with open(legacy["lt_network_path"], "rb") as f:
        save_dict["lt_network_params"] = pickle.load(f)
    with open(legacy["ll_network_path"], "rb") as f:
        save_dict["ll_network_params"] = pickle.load(f)
    save_dict.update(LEGACY_HYPERPARAMETERS)
    return save_dict


if __name__ == "__main__":
    for save_path, legacy in LEGACY_MODELS.items():
        with open(save_path, "wb") as f:
            pickle.dump(convert(legacy), f)
        print(f"Saved {save_path}")
