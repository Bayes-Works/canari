import copy
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import gridspec
import pytagi.metric as metric
from pytagi import Normalizer as normalizer
from canari import DataProcess, Model, plot_data, plot_prediction, plot_states
from canari.component import LocalTrend, LstmNetwork, Autoregression

# Saved to a new file so that saved_params/ssm_ts_anmtype_simple_phi05.pkl is kept
save_path = "saved_params/ssm_ts_anmtype_simple_phi05_retrained.pkl"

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
train_data, validation_data, test_data, normalized_data = data_processor.get_splits()
num_epoch = 300

# # Model: LSTM + AR with online learning of phi and of the process error variance
AR_process_error_var_prior = 1e2
var_W2bar_prior = 1e2
AR = Autoregression(
    mu_states=[0, 0, 0, 0, 0, AR_process_error_var_prior],
    var_states=[1e-06, 0.01, 0, AR_process_error_var_prior, 0, var_W2bar_prior],
)
# smoother=False: standard LSTM, as used by the RSIC examples (the default is the smoothed LSTM)
LSTM = LstmNetwork(
    look_back_len=52,
    num_features=2,
    num_layer=1,
    num_hidden_unit=50,
    device="cpu",
    smoother=False,
)
model = Model(
    LocalTrend(mu_states=[0, 0]),
    LSTM,
    AR,
)
model._mu_local_level = 0

# # Training
for epoch in range(num_epoch):
    # lstm_train ends by resetting the memory to the first time step,
    # i.e. model.set_memory(time_step=0)
    mu_validation_preds, std_validation_preds, states = model.lstm_train(
        train_data=train_data,
        validation_data=validation_data,
    )

    # Unstandardize the predictions
    mu_validation_preds_unnorm = normalizer.unstandardize(
        mu_validation_preds,
        data_processor.scale_const_mean[output_col],
        data_processor.scale_const_std[output_col],
    )
    std_validation_preds_unnorm = normalizer.unstandardize_std(
        std_validation_preds,
        data_processor.scale_const_std[output_col],
    )

    # Calculate the evaluation metric
    validation_obs = data_processor.get_data("validation").flatten()
    mse = metric.mse(mu_validation_preds_unnorm, validation_obs)
    validation_log_lik = metric.log_likelihood(
        prediction=mu_validation_preds_unnorm,
        observation=validation_obs,
        std=std_validation_preds_unnorm,
    )

    # Early-stopping. When training stops, the LSTM parameters and the states of the
    # optimal epoch are restored, and the memory is reset to the first time step.
    model.early_stopping(
        evaluate_metric=-validation_log_lik,
        mode="min",
        current_epoch=epoch,
        max_epoch=num_epoch,
    )
    if epoch == model.optimal_epoch:
        mu_validation_preds_optim = mu_validation_preds.copy()
        std_validation_preds_optim = std_validation_preds.copy()
        states_optim = copy.copy(states)
    if model.stop_training:
        break

print(f"Optimal epoch       : {model.optimal_epoch}")
print(f"Validation MSE      :{model.early_stop_metric: 0.4f}")

# Hidden states at the first time step of the optimal epoch
model_dict = model.get_dict()
mu_states_init = model_dict["memory"]["mu_states"]
var_states_init = model_dict["memory"]["var_states"]
phi_index = model_dict["states_name"].index("phi")
W2bar_index = model_dict["states_name"].index("W2bar")
autoregression_index = model_dict["states_name"].index("autoregression")

# # Run the training data with the optimal model
op_model = Model(
    LocalTrend(
        mu_states=states_optim.mu_prior[0][0:2].reshape(-1),
        var_states=np.diag(states_optim.var_prior[0][0:2, 0:2]),
    ),
    LSTM,
    Autoregression(
        std_error=np.sqrt(states_optim.mu_prior[-1][W2bar_index].item()),
        phi=states_optim.mu_prior[-1][phi_index].item(),
        mu_states=[mu_states_init[autoregression_index].item()],
        var_states=[var_states_init[autoregression_index, autoregression_index].item()],
    ),
)
op_model.lstm_net.load_state_dict(model.lstm_net.state_dict())
op_model.filter(train_data, train_lstm=False)

# # Model the posterior of the white noise using AR, for the generation model
AR_process_error_var_prior = 1
var_W2bar_prior = 1
ar_model = Model(
    Autoregression(
        mu_states=[0, 0.5, 0, 0, 0, AR_process_error_var_prior],
        var_states=[1e-06, 0.25, 0, AR_process_error_var_prior, 0, var_W2bar_prior],
    ),
)

# White noise from the optimal model: LSTM residual + AR
mu_lstm_posterior = op_model.states.get_mean(
    states_type="posterior", states_name="lstm", standardization=True
)
mu_lstm_prior = op_model.states.get_mean(
    states_type="prior", states_name="lstm", standardization=True
)
lstm_residual = mu_lstm_posterior - mu_lstm_prior
ar_noise_mu = op_model.states.get_mean(
    states_type="posterior", states_name="autoregression", standardization=True
)
ar_noise_std = op_model.states.get_std(
    states_type="posterior", states_name="autoregression", standardization=True
)
sum_residual_mu = lstm_residual + ar_noise_mu
sum_residual_std = ar_noise_std

# Plot the white noise
fig, ax = plt.subplots(figsize=(10, 6))
ax.plot(sum_residual_mu, label="Total noise mean")
ax.fill_between(
    np.arange(len(sum_residual_mu)),
    sum_residual_mu - sum_residual_std,
    sum_residual_mu + sum_residual_std,
    alpha=0.2,
    label="Total noise std",
)

# The white noise is observed with its variance
residual_obs = copy.deepcopy(train_data)
residual_obs["y"] = sum_residual_mu.reshape(-1, 1)
residual_obs["y_var"] = sum_residual_std.reshape(-1, 1) ** 2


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


filter_with_obs_variance(ar_model, residual_obs)
gen_phi_ar = ar_model.states.get_mean(states_type="prior", states_name="phi")[-1]
gen_sigma_ar = np.sqrt(
    ar_model.states.get_mean(states_type="prior", states_name="W2bar")[-1]
)
print("The phi for generation model is:", gen_phi_ar)
print("The sigma_ar for generation model is:", gen_sigma_ar)

# Plot the states of ar_model
for state_type, title in [("posterior", "Posterior"), ("prior", "Prior")]:
    fig = plt.figure(figsize=(10, 6))
    gs = gridspec.GridSpec(4, 1)
    for i, states_name in enumerate(["autoregression", "phi", "AR_error", "W2bar"]):
        ax_i = plt.subplot(gs[i])
        plot_states(
            data_processor=data_processor,
            standardization=True,
            states=ar_model.states,
            states_type=state_type,
            states_to_plot=[states_name],
            sub_plot=ax_i,
        )
        ax_i.set_xticklabels([])
        if i == 0:
            ax_i.set_title(title)
plt.show()

# # Save the parameters of the two models
model_dict["states_optimal"] = states_optim
model_dict["gen_phi_ar"] = gen_phi_ar
model_dict["gen_sigma_ar"] = gen_sigma_ar
# Keys of the previous format, for scripts reading model_dict["mu_states"] etc.
model_dict["mu_states"] = mu_states_init
model_dict["var_states"] = var_states_init
model_dict["early_stop_init_mu_states"] = mu_states_init
model_dict["early_stop_init_var_states"] = var_states_init
with open(save_path, "wb") as f:
    pickle.dump(model_dict, f)

# # Pretrained model
print("phi_AR for base_model =", states_optim.mu_prior[-1][phi_index].item())
print(
    "sigma_AR for base_model =",
    np.sqrt(states_optim.mu_prior[-1][W2bar_index].item()),
)
pretrained_model = Model(
    LocalTrend(
        mu_states=states_optim.mu_prior[0][0:2].reshape(-1), var_states=[1e-12, 1e-12]
    ),
    LSTM,
    Autoregression(
        std_error=np.sqrt(states_optim.mu_prior[-1][W2bar_index].item()),
        phi=states_optim.mu_prior[-1][phi_index].item(),
        mu_states=[mu_states_init[autoregression_index].item()],
        var_states=[var_states_init[autoregression_index, autoregression_index].item()],
    ),
)
pretrained_model.lstm_net.load_state_dict(model.lstm_net.state_dict())
mu_y_preds, std_y_preds, _ = pretrained_model.filter(normalized_data, train_lstm=False)
pretrained_model.smoother()

# Plot the states of the pretrained model
state_type = "prior"
fig = plt.figure(figsize=(10, 6))
gs = gridspec.GridSpec(4, 1)
axes = [plt.subplot(gs[i]) for i in range(4)]
plot_data(
    data_processor=data_processor,
    standardization=True,
    plot_column=output_col,
    validation_label="y",
    sub_plot=axes[0],
)
time = data_processor.get_time(split="all")
axes[0].plot(time, mu_y_preds, color="tab:blue", label="Predicted mean")
axes[0].fill_between(
    time,
    mu_y_preds - std_y_preds,
    mu_y_preds + std_y_preds,
    color="tab:blue",
    alpha=0.2,
    label="Predicted std",
)
for ax_i, states_name in zip(axes, ["level", "trend", "lstm", "autoregression"]):
    plot_states(
        data_processor=data_processor,
        standardization=True,
        states=pretrained_model.states,
        states_type=state_type,
        states_to_plot=[states_name],
        sub_plot=ax_i,
    )
    ax_i.set_xticklabels([])
axes[0].set_title("Hidden states estimated by the pre-trained model")

# Plot the states at the optimal epoch
state_type = "prior"
fig = plt.figure(figsize=(10, 6))
gs = gridspec.GridSpec(6, 1)
axes = [plt.subplot(gs[i]) for i in range(6)]
plot_data(
    data_processor=data_processor,
    standardization=True,
    plot_column=output_col,
    validation_label="y",
    sub_plot=axes[0],
)
plot_prediction(
    data_processor=data_processor,
    mean_validation_pred=mu_validation_preds_optim,
    std_validation_pred=std_validation_preds_optim,
    sub_plot=axes[0],
)
for ax_i, states_name in zip(
    axes, ["level", "trend", "lstm", "autoregression", "phi", "W2bar"]
):
    if states_name not in model.states_name:
        continue
    plot_states(
        data_processor=data_processor,
        standardization=True,
        states=states_optim,
        states_type=state_type,
        states_to_plot=[states_name],
        sub_plot=ax_i,
    )
    if states_name != "W2bar":
        ax_i.set_xticklabels([])
axes[0].set_title("Hidden states at the optimal epoch in training")
plt.show()
