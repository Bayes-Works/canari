"""
Run RSIC on one time series described by a configuration file, e.g.,
examples/anm_classifier/configs/syn_simple_phi05.py. Run from the repository root.

By default, everything is trained from scratch: the base model (LSTM + SSM), then the RSIC
calibration (distribution of LTd, detection threshold) and the intervention networks, before
detecting and classifying anomalies in the test set.

The base model is trained with the fixed hyperparameters of the configuration (look_back_len,
num_layer, num_hidden_unit, prior of the AR process error...): there is no hyperparameter
tuning, e.g., with Optuna or Ray Tune. Only the LSTM parameters are learned, with early
stopping on the validation log-likelihood, and the AR parameters (phi, W2bar) are estimated
as hidden states. To tune the hyperparameters, see canari.optimizer.Optimizer and
examples/anomaly_detection_tune.py.

Saved models can be reused instead of trained:

    # Train everything
    python examples/anm_classifier/run_rsic.py CONFIG
    # Reuse a base model, train RSIC
    python examples/anm_classifier/run_rsic.py CONFIG --base-model BASE_MODEL.pkl
    # Reuse a base model and the RSIC trained with it: only detect
    python examples/anm_classifier/run_rsic.py CONFIG --base-model BASE_MODEL.pkl \
        --rsic-model RSIC.pkl

Each run saves its outputs in a new folder <output_dir>/<name>_<date>_<time>: a copy of the
configuration, the trained models (base_model.pkl, rsic.pkl), the training samples of the
intervention networks, the detection results and their figure. Existing files are never
overwritten.
"""

import argparse
import copy
import importlib.util
import os
import pickle
import shutil
import sys
from datetime import datetime
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import gridspec
import pytagi.metric as metric
from pytagi import Normalizer as normalizer
from tqdm import tqdm
from canari import DataProcess, Model, RSIC, plot_data, plot_states
from canari.component import LocalTrend, LstmNetwork, Autoregression
from canari.data_visualization import _add_dynamic_grids


def load_config(path: str) -> dict:
    """Load the dictionary `config` from a configuration file."""

    spec = importlib.util.spec_from_file_location("rsic_config", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.config


def load_data(cfg: dict) -> DataProcess:
    """Read the time series, add the synthetic anomalies and split the data."""

    data_cfg = cfg["data"]
    df_raw = pd.read_csv(data_cfg["file"], skiprows=1, delimiter=",", header=None)
    df = df_raw.iloc[:, [data_cfg["column"] + 1]].copy()
    df.index = pd.to_datetime(df_raw.iloc[:, 0])
    df.index.name = "date_time"
    df.columns = ["obs"]
    df = df.iloc[data_cfg["skip_first_rows"] :]

    for anomaly_type, start, magnitude in cfg["anomalies"]:
        if anomaly_type == "LT":
            anomaly_baseline = np.arange(len(df)) * magnitude
            anomaly_baseline[start:] -= anomaly_baseline[start]
        elif anomaly_type == "LL":
            anomaly_baseline = np.ones(len(df)) * magnitude
        else:
            raise ValueError(f"Unknown anomaly type {anomaly_type}, use 'LL' or 'LT'.")
        anomaly_baseline[:start] = 0
        df = df.add(anomaly_baseline, axis=0)

    data_processor = DataProcess(
        data=df,
        time_covariates=data_cfg["time_covariates"],
        train_split=data_cfg["train_split"],
        validation_split=data_cfg["validation_split"],
        output_col=[0],
    )
    for _, start, _ in cfg["anomalies"]:
        if start < data_processor.validation_end:
            raise ValueError(
                f"Synthetic anomalies must start in the test set, at time step "
                f"{data_processor.validation_end} or later."
            )
    return data_processor


def create_lstm(cfg: dict, num_features: int) -> LstmNetwork:
    """LSTM network of the base model, without the smoother as required by RSIC."""

    return LstmNetwork(
        look_back_len=cfg["base_model"]["look_back_len"],
        num_features=num_features,
        num_layer=cfg["base_model"]["num_layer"],
        num_hidden_unit=cfg["base_model"]["num_hidden_unit"],
        device="cpu",
        smoother=False,
    )


def filter_with_obs_variance(model: Model, data: dict):
    """
    Kalman filter in which each observation data["y"] has the variance data["y_var"].
    Model.filter does not use data["y_var"]. Used here for a model without LSTM.
    """

    model.initialize_states_history()
    for x, y, y_var in zip(data["x"], data["y"], data["y_var"]):
        model.forward(x)
        _, _, mu_states_posterior, var_states_posterior = model.backward(
            y, var_obs=y_var
        )
        model.save_states_history()
        model.set_states(mu_states_posterior, var_states_posterior)


def train_base_model(cfg: dict, data_processor: DataProcess) -> dict:
    """
    Train the base model, with the fixed hyperparameters of the configuration (no tuning),
    and early stopping on the validation log-likelihood, then fit the
    AR process of the model generating synthetic time series on the white noise of the
    optimal base model. Returns the dictionary saved as base_model.pkl.
    """

    base_cfg = cfg["base_model"]
    train_data, validation_data, _, _ = data_processor.get_splits()
    output_col = data_processor.output_col
    lstm = create_lstm(cfg, num_features=train_data["x"].shape[1] + 1)
    ar_var = base_cfg["ar_error_var_prior"]
    autoregression = Autoregression(
        mu_states=[0, 0, 0, 0, 0, ar_var],
        var_states=[1e-06, 0.01, 0, ar_var, 0, ar_var],
    )
    if base_cfg["auto_initial_states"]:
        model = Model(LocalTrend(), lstm, autoregression)
        model.auto_initialize_baseline_states(train_data["y"])
    else:
        model = Model(LocalTrend(mu_states=[0, 0]), lstm, autoregression)
        model._mu_local_level = 0

    # Training. When training stops, the LSTM parameters of the optimal epoch are restored
    # and the memory is reset to the first time step.
    num_epoch = base_cfg["num_epoch"]
    validation_obs = data_processor.get_data("validation").flatten()
    progress_bar = tqdm(total=num_epoch, desc="Base model training (epochs)")
    for epoch in range(num_epoch):
        mu_validation_preds, std_validation_preds, states = model.lstm_train(
            train_data=train_data, validation_data=validation_data
        )
        validation_log_lik = metric.log_likelihood(
            prediction=normalizer.unstandardize(
                mu_validation_preds,
                data_processor.scale_const_mean[output_col],
                data_processor.scale_const_std[output_col],
            ),
            observation=validation_obs,
            std=normalizer.unstandardize_std(
                std_validation_preds, data_processor.scale_const_std[output_col]
            ),
        )
        model.early_stopping(
            evaluate_metric=-validation_log_lik,
            mode="min",
            current_epoch=epoch,
            max_epoch=num_epoch,
        )
        progress_bar.update()
        if epoch == model.optimal_epoch:
            states_optim = copy.copy(states)
        if model.stop_training:
            break
    progress_bar.close()
    print(
        f"Base model: trained {epoch + 1} epochs, kept epoch {model.optimal_epoch} "
        f"(early stopping)"
    )

    # Filter the training set with the optimal model
    model_dict = model.get_dict()
    mu_states_init = model_dict["memory"]["mu_states"]
    var_states_init = model_dict["memory"]["var_states"]
    phi_index = model_dict["states_name"].index("phi")
    W2bar_index = model_dict["states_name"].index("W2bar")
    ar_index = model_dict["states_name"].index("autoregression")
    op_model = Model(
        LocalTrend(
            mu_states=states_optim.mu_prior[0][0:2].reshape(-1),
            var_states=np.diag(states_optim.var_prior[0][0:2, 0:2]),
        ),
        lstm,
        Autoregression(
            std_error=np.sqrt(states_optim.mu_prior[-1][W2bar_index].item()),
            phi=states_optim.mu_prior[-1][phi_index].item(),
            mu_states=[mu_states_init[ar_index].item()],
            var_states=[var_states_init[ar_index, ar_index].item()],
        ),
    )
    op_model.lstm_net.load_state_dict(model.lstm_net.state_dict())
    op_model.filter(train_data, train_lstm=False)

    # White noise of the optimal model (LSTM residual + AR), observed with its variance by an
    # AR model that learns the parameters of the generation model
    mu_lstm_residual = op_model.states.get_mean(
        states_type="posterior", states_name="lstm", standardization=True
    ) - op_model.states.get_mean(
        states_type="prior", states_name="lstm", standardization=True
    )
    residual_obs = copy.deepcopy(train_data)
    residual_obs["y"] = (
        mu_lstm_residual
        + op_model.states.get_mean(
            states_type="posterior", states_name="autoregression", standardization=True
        )
    ).reshape(-1, 1)
    residual_obs["y_var"] = (
        op_model.states.get_std(
            states_type="posterior", states_name="autoregression", standardization=True
        ).reshape(-1, 1)
        ** 2
    )
    ar_model = Model(
        Autoregression(
            mu_states=[0, 0.5, 0, 0, 0, 1], var_states=[1e-06, 0.25, 0, 1, 0, 1]
        )
    )
    filter_with_obs_variance(ar_model, residual_obs)

    model_dict["states_optimal"] = states_optim
    model_dict["gen_phi_ar"] = ar_model.states.get_mean(
        states_type="prior", states_name="phi"
    )[-1]
    model_dict["gen_sigma_ar"] = np.sqrt(
        ar_model.states.get_mean(states_type="prior", states_name="W2bar")[-1]
    )
    return model_dict


def build_model(
    cfg: dict, model_dict: dict, num_features: int, generate: bool
) -> Model:
    """
    Base model (`generate` False) or model generating synthetic time series (`generate`
    True) from a saved base model, starting from the prior hidden states at the first time
    step of the optimal epoch.
    """

    states = model_dict["states_optimal"]
    mu_states_init, var_states_init = states.mu_prior[0], states.var_prior[0]
    ar_index = model_dict["states_name"].index("autoregression")
    if generate:
        std_error, phi = model_dict["gen_sigma_ar"], model_dict["gen_phi_ar"]
    else:
        W2bar_index = model_dict["states_name"].index("W2bar")
        phi_index = model_dict["states_name"].index("phi")
        std_error = np.sqrt(states.mu_prior[-1][W2bar_index].item())
        phi = states.mu_prior[-1][phi_index].item()
    model = Model(
        LocalTrend(
            mu_states=mu_states_init[0:2].reshape(-1), var_states=[1e-12, 1e-12]
        ),
        create_lstm(cfg, num_features),
        Autoregression(
            std_error=std_error,
            phi=phi,
            mu_states=[mu_states_init[ar_index].item()],
            var_states=[var_states_init[ar_index, ar_index].item()],
        ),
    )
    model.lstm_net.load_state_dict(model_dict["lstm_network_params"])
    return model


def train_rsic(
    cfg: dict,
    model_dict: dict,
    data_processor: DataProcess,
    train_val_data: dict,
    run_dir: str,
) -> dict:
    """
    Calibrate RSIC and train its intervention networks. Returns the dictionary saved as
    rsic.pkl.
    """

    num_features = train_val_data["x"].shape[1] + 1
    rsic = RSIC(
        base_model=build_model(cfg, model_dict, num_features, generate=False),
        generate_model=build_model(cfg, model_dict, num_features, generate=True),
        data_processor=data_processor,
        drift_model_process_error_std=cfg["rsic"]["drift_model_process_error_std"],
    )
    rsic.initialize_drift_model(train_val_data)
    rsic.filter(train_val_data)
    rsic.estimate_LTd_distribution()
    rsic.tune_detection_threshold(train_val_data)
    print(f"RSIC: LTd mean {rsic.mu_LTd:.3e}, std {rsic.std_LTd:.3e}")
    print(f"RSIC: detection threshold {rsic.detection_threshold:.4f}")
    samples_path = os.path.join(run_dir, "training_samples.csv")
    rsic.collect_training_samples(
        num_time_series=cfg["rsic"]["num_training_time_series"],
        save_to_path=samples_path,
    )
    test_mse = rsic.learn_intervention(
        samples_path, max_training_epoch=cfg["rsic"]["max_training_epoch"]
    )
    print(f"RSIC: test MSE of the intervention networks {test_mse}")
    return rsic.get_dict()


def plot_results(
    rsic: RSIC, data_processor: DataProcess, cfg: dict, model_dict: dict, path: str
):
    """Plot the hidden states, the probability of an anomaly and the classification."""

    time = data_processor.get_time(split="all")
    plt.figure(figsize=(10, 8))
    gs = gridspec.GridSpec(7, 1)
    ax = [plt.subplot(gs[i]) for i in range(7)]

    plot_data(
        data_processor=data_processor,
        standardization=True,
        plot_column=data_processor.output_col,
        validation_label="y",
        sub_plot=ax[0],
    )
    for axis, states_name in zip(ax[0:4], ["level", "trend", "lstm", "autoregression"]):
        plot_states(
            data_processor=data_processor,
            standardization=True,
            states=rsic.base_model.states,
            states_type="posterior",
            states_to_plot=[states_name],
            sub_plot=axis,
        )

    ax[4].plot(time, rsic.p_anm)
    ax[4].axhline(rsic.detection_threshold, color="k", linestyle=":")
    for _, start, _ in cfg["anomalies"]:
        ax[4].axvline(x=time[start], color="gray", linestyle="-", linewidth=1)
    for intervention in rsic.itv_log:
        ax[4].axvline(
            x=time[intervention["detection_time_step"]], color="red", linestyle="--"
        )
    ax[4].set_ylabel("p_anm")
    ax[4].set_ylim(-0.05, 1.05)

    stationary_ar_std = np.sqrt(
        model_dict["gen_sigma_ar"] ** 2 / (1 - model_dict["gen_phi_ar"] ** 2)
    )
    ax[5].fill_between(
        time,
        -2 * stationary_ar_std,
        2 * stationary_ar_std,
        color="gray",
        alpha=0.3,
        label=r"$\pm2\sigma_{AR}$",
    )
    ax[5].plot(time, rsic.ll_itv_baseline, color="tab:blue", label="LL")
    ax[5].plot(time, rsic.lt_itv_baseline, color="tab:orange", label="LT")
    ax[5].set_ylabel("Level itv")
    ax[5].legend(loc="upper left", fontsize=7)

    class_probs = np.array(rsic.class_probs)
    for class_index, (label, color) in enumerate(
        zip(["LL", "LT"], ["tab:blue", "tab:orange"])
    ):
        ax[6].plot(time, class_probs[:, class_index], color=color, label=label)
        ax[6].fill_between(
            time,
            class_probs[:, class_index] - class_probs[:, 2],
            class_probs[:, class_index] + class_probs[:, 2],
            color=color,
            alpha=0.3,
        )
    ax[6].set_ylabel("Pr(class)")
    ax[6].set_ylim(-0.05, 1.05)
    ax[6].legend(loc="upper left", fontsize=7)

    for axis in ax[4:]:
        axis.set_xlim(ax[0].get_xlim())
        _add_dynamic_grids(axis, time)
    for axis in ax[:-1]:
        axis.set_xticklabels([])
    plt.tight_layout()
    plt.savefig(path)


def main():
    parser = argparse.ArgumentParser(
        description="Run RSIC on one time series described by a configuration file."
    )
    parser.add_argument("config", help="Path of the configuration file.")
    parser.add_argument(
        "--base-model", help="Saved base model (.pkl) to reuse instead of training one."
    )
    parser.add_argument(
        "--rsic-model",
        help="Saved RSIC (.pkl) to reuse instead of training one. Needs --base-model, "
        "the base model it was trained with.",
    )
    args = parser.parse_args()
    if args.rsic_model and not args.base_model:
        parser.error(
            "--rsic-model needs --base-model, the base model it was trained with."
        )

    cfg = load_config(args.config)
    data_processor = load_data(cfg)
    train_data, validation_data, test_data, all_data = data_processor.get_splits()
    train_val_data = copy.deepcopy(all_data)
    train_val_data["x"] = train_val_data["x"][0 : data_processor.validation_end, :]
    train_val_data["y"] = train_val_data["y"][0 : data_processor.validation_end, :]
    num_features = train_val_data["x"].shape[1] + 1

    # New folder for the outputs of this run: nothing existing is overwritten
    run_dir = os.path.join(
        cfg["output_dir"], f"{cfg['name']}_{datetime.now():%Y%m%d_%H%M%S}"
    )
    os.makedirs(run_dir)
    shutil.copy(args.config, os.path.join(run_dir, "config.py"))
    print(f"Outputs saved in {run_dir}")

    if args.base_model:
        base_model_path = args.base_model
        with open(base_model_path, "rb") as f:
            model_dict = pickle.load(f)
    else:
        model_dict = train_base_model(cfg, data_processor)
        base_model_path = os.path.join(run_dir, "base_model.pkl")
        with open(base_model_path, "xb") as f:
            pickle.dump(model_dict, f)

    if args.rsic_model:
        rsic_model_path = args.rsic_model
        with open(rsic_model_path, "rb") as f:
            rsic_dict = pickle.load(f)
    else:
        rsic_dict = train_rsic(cfg, model_dict, data_processor, train_val_data, run_dir)
        rsic_model_path = os.path.join(run_dir, "rsic.pkl")
        with open(rsic_model_path, "xb") as f:
            pickle.dump(rsic_dict, f)

    # Anomaly detection and classification in the test set
    rsic = RSIC(
        base_model=build_model(cfg, model_dict, num_features, generate=False),
        drift_model_process_error_std=cfg["rsic"]["drift_model_process_error_std"],
    )
    rsic.load_dict(rsic_dict)
    rsic.initialize_drift_model(train_val_data)
    mu_train_val_preds, std_train_val_preds, _ = rsic.filter(train_val_data)
    mu_test_preds, std_test_preds, _ = rsic.detect(test_data)
    for intervention in rsic.itv_log:
        print(
            f"{intervention['type']} intervention applied from time step "
            f"{intervention['applied_time_step']} (anomaly detected at time step "
            f"{intervention['detection_time_step']})."
        )

    # Results over time, standardized as in the models
    class_probs = np.array(rsic.class_probs)
    pd.DataFrame(
        {
            "time": data_processor.get_time(split="all"),
            "obs_norm": all_data["y"].flatten(),
            "mu_pred_norm": np.concatenate([mu_train_val_preds, mu_test_preds]),
            "std_pred_norm": np.concatenate([std_train_val_preds, std_test_preds]),
            "p_anm": rsic.p_anm,
            "prob_LL": class_probs[:, 0],
            "prob_LT": class_probs[:, 1],
            "std_prob": class_probs[:, 2],
            "itv_decision": rsic.itv_decisions,
        }
    ).to_csv(os.path.join(run_dir, "detection_results.csv"), index=False)
    plot_results(
        rsic, data_processor, cfg, model_dict, os.path.join(run_dir, "detection.png")
    )

    print(
        "To reuse these models:\n"
        f"python {sys.argv[0]} {args.config} --base-model {base_model_path} "
        f"--rsic-model {rsic_model_path}"
    )
    plt.show()


if __name__ == "__main__":
    main()
