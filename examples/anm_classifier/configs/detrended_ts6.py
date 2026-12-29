"""
RSIC configuration for the detrended real time series 6, with the settings of
examples/anm_classifier/detrended_real_ts/detrended_ts6_rsic.py and
examples/detrended_real_ts/detrended_ts6_train.py on the branch
dev-anm-type/data-likelihood-intervention-models. Run from the repository root:

    python examples/anm_classifier/run_rsic.py examples/anm_classifier/configs/detrended_ts6.py
"""

config = {
    # Each run saves its outputs in a new folder <output_dir>/<name>_<date>_<time>
    "name": "detrended_ts6",
    "output_dir": "saved_params/rsic_runs",
    # Csv file with the time in the first column
    "data": {
        "file": "./data/benchmark_data/detrended_data/test_6_data_detrended.csv",
        "column": 0,  # Column analyzed, counted after the time column
        "skip_first_rows": 0,
        "time_covariates": ["week_of_year"],
        "train_split": 0.3,
        "validation_split": 0.1,
    },
    # Synthetic anomalies added in the test set to evaluate RSIC, [] for none. Each one is
    # (type, start time step, magnitude), with type "LL" for a change in level, or "LT" for a
    # change in trend with the magnitude per time step. Anomalies tried in the old script:
    # ("LL", 52 * 7, 17), ("LT", 52 * 7, 0.1 / 52), ("LL", 52 * 10, 0.4), ("LT", 52 * 10, 0.1 / 52).
    "anomalies": [("LT", 52 * 7, 0.4/52)],
    # Base model: LocalTrend + LstmNetwork + Autoregression. These hyperparameters are used as
    # they are, without tuning (no Optuna or Ray Tune)
    "base_model": {
        "look_back_len": 17,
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
