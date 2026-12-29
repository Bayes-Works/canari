"""
RSIC configuration for the real time series 1, which is the real time series 11
(test_11_data.csv) of the branch dev-anm-type/data-likelihood-intervention-models, with the
settings of examples/anm_classifier/real_ts/rsic_real_ts11.py and
examples/raw_real_ts/real_ts11_train_raw.py on that branch, except that, as for real_ts6, the
standardization constants and the initial level and trend come from the whole training set
(old ts11: the first 52 rows and the first 52 * 3 time steps). Run from the repository root:

    python examples/anm_classifier/run_rsic.py examples/anm_classifier/configs/real_ts1.py
"""

config = {
    # Each run saves its outputs in a new folder <output_dir>/<name>_<date>_<time>
    "name": "real_ts1",
    "output_dir": "saved_params/rsic_runs",
    # Csv file with the time in the first column
    "data": {
        "file": "./data/benchmark_data/test_11_data.csv",
        "column": 0,  # Column analyzed, counted after the time column
        "skip_first_rows": 0,
        "time_covariates": ["week_of_year"],
        "train_split": 0.25,
        "validation_split": 0.1,
    },
    # Synthetic anomalies added in the test set to evaluate RSIC, [] for none. Each one is
    # (type, start time step, magnitude), with type "LL" for a change in level, or "LT" for a
    # change in trend with the magnitude per time step.
    "anomalies": [],
    # Base model: LocalTrend + LstmNetwork + Autoregression. These hyperparameters are used as
    # they are, without tuning (no Optuna or Ray Tune)
    "base_model": {
        "look_back_len": 24,
        "num_layer": 1,
        "num_hidden_unit": 50,
        "ar_error_var_prior": 1e4,  # Prior variance of the AR process error
        "auto_initial_states": True,  # True: initial level and trend from the training set
        "num_epoch": 300,
    },
    "rsic": {
        "drift_model_process_error_std": 1e-5,
        "num_training_time_series": 1000,
        "max_training_epoch": 50,
    },
}
