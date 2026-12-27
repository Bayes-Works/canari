import copy
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import gridspec
from canari import DataProcess, Model, RSIC, plot_data, plot_states
from canari.component import LocalTrend, LstmNetwork, Autoregression
from canari.data_visualization import _add_dynamic_grids

# # Read data
data_file = "./data/toy_time_series/syn_data_anmtype_simple_phi05.csv"
df_raw = pd.read_csv(data_file, skiprows=1, delimiter=",", header=None)
time_series = pd.to_datetime(df_raw.iloc[:, 0])
df_raw = df_raw.iloc[:, 1:]
df_raw.index = time_series
df_raw.index.name = "date_time"
df_raw.columns = ["obs"]

# Add synthetic anomalies to data: a list of (type, start time step), with type "LL"
# (change in level) or "LT" (change in trend), e.g., [] for no anomaly, [("LT", 52 * 5)]
# for one anomaly, or [("LL", 52 * 5), ("LT", 52 * 8)] for two anomalies.
anomalies = [("LL", 52 * 5), ("LL", 52 * 8)]
anomaly_magnitudes = {"LL": 35, "LT": 12 / 52}
for anomaly_type, time_anomaly in anomalies:
    if anomaly_type == "LT":
        anomaly_baseline = np.arange(len(df_raw)) * anomaly_magnitudes["LT"]
        anomaly_baseline[time_anomaly:] -= anomaly_baseline[time_anomaly]
    else:
        anomaly_baseline = np.ones(len(df_raw)) * anomaly_magnitudes["LL"]
    anomaly_baseline[:time_anomaly] = 0
    df_raw = df_raw.add(anomaly_baseline, axis=0)

# Data pre-processing
output_col = [0]
data_processor = DataProcess(
    data=df_raw,
    time_covariates=["week_of_year"],
    train_split=0.3,
    validation_split=0.1,
    output_col=output_col,
)
train_data, validation_data, test_data, all_data = data_processor.get_splits()
train_val_data = copy.deepcopy(all_data)
train_val_data["x"] = train_val_data["x"][0 : data_processor.validation_end, :]
train_val_data["y"] = train_val_data["y"][0 : data_processor.validation_end, :]

# Pretrained model
with open("saved_params/ssm_ts_anmtype_simple_phi05.pkl", "rb") as f:
    model_dict = pickle.load(f)
phi_index = model_dict["states_name"].index("phi")
W2bar_index = model_dict["states_name"].index("W2bar")
ar_index = model_dict["states_name"].index("autoregression")
# Initial hidden states: prior at the first time step of the optimal epoch
mu_states_init = model_dict["states_optimal"].mu_prior[0]
var_states_init = model_dict["states_optimal"].var_prior[0]

# The LSTM network was trained without the smoother
lstm_network = LstmNetwork(
    look_back_len=52,
    num_features=2,
    num_layer=1,
    num_hidden_unit=50,
    device="cpu",
    smoother=False,
)
model = Model(
    LocalTrend(mu_states=mu_states_init[0:2].reshape(-1), var_states=[1e-12, 1e-12]),
    lstm_network,
    Autoregression(
        std_error=np.sqrt(
            model_dict["states_optimal"].mu_prior[-1][W2bar_index].item()
        ),
        phi=model_dict["states_optimal"].mu_prior[-1][phi_index].item(),
        mu_states=[mu_states_init[ar_index].item()],
        var_states=[var_states_init[ar_index, ar_index].item()],
    ),
)
model.lstm_net.load_state_dict(model_dict["lstm_network_params"])

# Model generating synthetic time series without anomaly
generate_model = Model(
    LocalTrend(mu_states=mu_states_init[0:2].reshape(-1), var_states=[1e-12, 1e-12]),
    lstm_network,
    Autoregression(
        std_error=model_dict["gen_sigma_ar"],
        phi=model_dict["gen_phi_ar"],
        mu_states=[mu_states_init[ar_index].item()],
        var_states=[var_states_init[ar_index, ar_index].item()],
    ),
)
generate_model.lstm_net.load_state_dict(model_dict["lstm_network_params"])

# RSIC with the intervention networks trained by train_rsic.py
rsic = RSIC(
    base_model=model,
    generate_model=generate_model,
    data_processor=data_processor,
    drift_model_process_error_std=1e-5,
)
with open("saved_params/rsic_syn_simple_phi05.pkl", "rb") as f:
    rsic.load_dict(pickle.load(f))

# # Anomaly detection and classification
rsic.initialize_drift_model(train_val_data)
rsic.filter(train_val_data)
rsic.detect(test_data)

for intervention in rsic.itv_log:
    print(
        f"{intervention['type']} intervention applied from time step "
        f"{intervention['applied_time_step']} (anomaly detected at time step "
        f"{intervention['detection_time_step']})."
    )

# # Plot
time = data_processor.get_time(split="all")
fig = plt.figure(figsize=(10, 8))
gs = gridspec.GridSpec(7, 1)
ax = [plt.subplot(gs[i]) for i in range(7)]

plot_data(
    data_processor=data_processor,
    standardization=True,
    plot_column=output_col,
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
for _, time_anomaly in anomalies:
    ax[4].axvline(x=time[time_anomaly], color="gray", linestyle="-", linewidth=1)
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
plt.show()
