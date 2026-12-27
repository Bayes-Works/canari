import copy
import pickle
import numpy as np
import pandas as pd
from canari import DataProcess, Model, RSIC
from canari.component import LocalTrend, LstmNetwork, Autoregression

# # Read data
data_file = "./data/toy_time_series/syn_data_anmtype_simple_phi05.csv"
df_raw = pd.read_csv(data_file, skiprows=1, delimiter=",", header=None)
time_series = pd.to_datetime(df_raw.iloc[:, 0])
df_raw = df_raw.iloc[:, 1:]
df_raw.index = time_series
df_raw.index.name = "date_time"
df_raw.columns = ["obs"]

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

rsic = RSIC(
    base_model=model,
    generate_model=generate_model,
    data_processor=data_processor,
    drift_model_process_error_std=1e-5,
)

# # Calibration on the data without anomaly
rsic.initialize_drift_model(train_val_data)
rsic.filter(train_val_data)
rsic.estimate_LTd_distribution()
rsic.tune_detection_threshold(train_val_data)
print(f"LTd distribution    : mean {rsic.mu_LTd:.3e}, std {rsic.std_LTd:.3e}")
print(f"Detection threshold : {rsic.detection_threshold:.4f}")

# # Intervention networks
training_samples_path = (
    "data/anm_type_class_train_samples/rsic_training_samples_syn_simple_phi05.csv"
)
rsic.collect_training_samples(num_time_series=1000, save_to_path=training_samples_path)
test_mse = rsic.learn_intervention(training_samples_path, max_training_epoch=50)
print(f"Test MSE            : {test_mse}")

# # Save the intervention networks and the calibration constants
with open("saved_params/rsic_syn_simple_phi05.pkl", "wb") as f:
    pickle.dump(rsic.get_dict(), f)
