"""
RSIC configuration for one time series. To analyze another time series, copy this file and
change the values. Run from the repository root, see run_rsic.py for the options:

    python examples/anm_classifier/run_rsic.py examples/anm_classifier/configs/syn_simple_phi05.py

Values used for the other time series in the RSIC experiments:
    - Detrended time series: "look_back_len": 17.
    - Real time series: "skip_first_rows": 52, "train_split": 0.289, "validation_split": 0.0693,
      "look_back_len": 17, "ar_error_var_prior": 1e3, "auto_initial_states": True.
"""

config = {
    # Each run saves its outputs in a new folder <output_dir>/<name>_<date>_<time>
    "name": "syn_simple_phi05",
    "output_dir": "saved_params/rsic_runs",
    # Csv file with the time in the first column
    "data": {
        "file": "./data/toy_time_series/syn_data_anmtype_simple_phi05.csv",
        "column": 0,  # Column analyzed, counted after the time column
        "skip_first_rows": 0,
        "time_covariates": ["week_of_year"],
        "train_split": 0.3,
        "validation_split": 0.1,
    },
    # Synthetic anomalies added in the test set to evaluate RSIC, [] for none. Each one is
    # (type, start time step, magnitude), with type "LL" for a change in level, or "LT" for a
    # change in trend with the magnitude per time step, e.g., ("LT", 52 * 5, 12 / 52).
    # "anomalies": [("LL", 52 * 5, 35), ("LL", 52 * 8, 35)],
    "anomalies": [("LL", 52 * 5, 35), ("LL", 52 * 8, 35)],
    # Base model: LocalTrend + LstmNetwork + Autoregression. These hyperparameters are used as
    # they are, without tuning (no Optuna or Ray Tune)
    "base_model": {
        "look_back_len": 52,
        "num_layer": 1,
        "num_hidden_unit": 50,
        "ar_error_var_prior": 1e2,  # Prior variance of the AR process error
        "auto_initial_states": False,  # True: initial level and trend from the training set
        "num_epoch": 300,
    },
    "rsic": {
        "drift_model_process_error_std": 1e-5,
        "num_training_time_series": 1000,
        "max_training_epoch": 50,
    },
}
