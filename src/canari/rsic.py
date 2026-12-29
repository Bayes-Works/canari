"""
RSIC for detecting anomalies in time series data and classifying them as a change in the local
level (LL) or in the local trend (LT). It takes as inputs a pretrained instance of
:class:`~canari.model.Model` that includes `level`, `trend`, and `autoregression` hidden states.

A drift model, made of a local trend and an autoregression component, filters the
autoregression hidden state of the base model. Its local trend, referred to as `LTd`, captures
drifts that the base model fails to explain.

On time series data, this model can:

    - Detect anomalies online by comparing the likelihoods of the observation and of `LTd`
      with and without an intervention on the base model.
    - Classify a detected anomaly as an LL or an LT anomaly. Two Bayesian neural networks predict
      the LL and LT interventions from the recent history of `LTd`, and the data are re-filtered
      from the detection time under each intervention to compare their likelihoods.
    - Retract the base model to the detection time, apply the selected intervention to its
      hidden states, and re-filter the data from there.

The intervention networks and the calibration constants they rely on are exported together
with :meth:`RSIC.get_dict` and restored with :meth:`RSIC.load_dict`.
"""

from contextlib import contextmanager
from typing import Dict, List, Optional, Tuple
import copy
import numpy as np
import pandas as pd
from scipy.stats import beta
from tqdm import tqdm
from pytagi.nn import EvenExp, Linear, MixtureReLU, OutputUpdater, Sequential
from canari.component import Autoregression, LocalTrend
from canari.data_process import DataProcess
from canari.data_struct import StatesHistory
from canari.model import Model


class RSIC:
    """
    `RSIC` class for detecting and classifying LL and LT anomalies.

    Args:
        base_model (Model): Pretrained model with `level`, `trend` and `autoregression` hidden
            states, e.g., built from :class:`~canari.component.baseline_component.LocalTrend`,
            :class:`~canari.component.lstm_component.LstmNetwork` and
            :class:`~canari.component.autoregression_component.Autoregression` components.
        generate_model (Optional[Model]): Model with the same components as `base_model`,
            used to generate synthetic time series without anomaly in
            :meth:`estimate_LTd_distribution` and :meth:`collect_training_samples`, i.e., to
            calibrate RSIC and to train the intervention networks from scratch.
            :meth:`filter` keeps it in step with `base_model`, so it must be given here. It is
            not needed when the calibration constants and the intervention networks are
            loaded with :meth:`load_dict`. Defaults to None.
        data_processor (Optional[DataProcess]): Data processor of the time series, needed
            together with `generate_model` to generate synthetic time series. Defaults to None.
        drift_model_process_error_std (Optional[float]): Process error standard deviation for
            the local trend component of the drift model. Defaults to 1e-5.
        anomaly_prior_prob (Optional[float]): Prior probability of an anomaly at each time
            step. Defaults to 0.002.
        look_back_window (Optional[int]): Number of past time steps covered by the input of the
            intervention networks. The input is the history of `LTd` at 1, 2, 3, 5, 9, ...,
            `look_back_window + 1` time steps back. Defaults to 128.
        max_trigger_steps (Optional[int]): Maximum number of time steps after a detection
            during which the anomaly is classified. If no intervention is selected within this
            window, a new detection can be triggered. Defaults to 260.
        credible_level (Optional[float]): Level of the credible interval of the Beta
            distribution on the probability of an LL anomaly. An intervention is selected once
            this interval excludes 0.5. Defaults to 0.99.

    Examples:
        >>> from canari import RSIC
        >>> # Calibrate and train the intervention networks from scratch
        >>> rsic = RSIC(base_model=model, generate_model=generate_model,
                        data_processor=data_processor)
        >>> rsic.initialize_drift_model(train_val_data)
        >>> rsic.filter(train_val_data)
        >>> rsic.estimate_LTd_distribution()
        >>> rsic.tune_detection_threshold(train_val_data)
        >>> rsic.collect_training_samples(1000, "data/rsic_training_samples.csv")
        >>> rsic.learn_intervention("data/rsic_training_samples.csv")
        >>> saved_dict = rsic.get_dict()
        >>> # Detect with the saved calibration and networks: no generation model needed
        >>> rsic = RSIC(base_model=model)
        >>> rsic.load_dict(saved_dict)
        >>> rsic.initialize_drift_model(train_val_data)
        >>> rsic.filter(train_val_data)
        >>> mu_preds, std_preds, states = rsic.detect(test_data)

    Attributes:
        drift_model (Model): Drift model filtering the autoregression hidden state of
            `base_model`. Its hidden states are `level`, `trend` (`LTd`) and `autoregression`.
        current_time_step (int): Number of time steps processed so far by :meth:`filter` and
            :meth:`detect`.

        # Calibration and intervention networks, exported by :meth:`get_dict`

        mu_LTd (float): Mean of `LTd` when there is no anomaly.
        std_LTd (float): Standard deviation of `LTd` when there is no anomaly.
        detection_threshold (float): Threshold on :attr:`p_anm` that triggers a detection.
        lt_network (:class:`pytagi.nn.Sequential`): Network predicting the LT intervention,
            i.e., the change in trend and the resulting change in level at the current time.
        ll_network (:class:`pytagi.nn.Sequential`): Network predicting the LL intervention,
            i.e., the change in level.
        input_mean (float): Mean used to standardize the inputs of the networks.
        input_std (float): Standard deviation used to standardize the inputs of the networks.
        lt_target_mean (np.ndarray): Means used to standardize the targets of `lt_network`.
        lt_target_std (np.ndarray): Standard deviations used to standardize the targets of
            `lt_network`.
        ll_target_mean (np.ndarray): Mean used to standardize the target of `ll_network`.
        ll_target_std (np.ndarray): Standard deviation used to standardize the target of
            `ll_network`.

        # History over time, one entry per time step

        p_anm (List[float]): Probability of an anomaly. Set to 0 while an anomaly is being
            classified, and during :meth:`filter`.
        class_probs (List[List[float]]): Probabilities of an LL anomaly and of an LT anomaly,
            and the standard deviation of these probabilities.
        itv_decisions (List[int]): Selected intervention: 0 for none, 1 for LL, 2 for LT.
        ll_itv_baseline (List[float]): Level at the current time step after re-filtering the
            data under the LL intervention.
        lt_itv_baseline (List[float]): Level at the current time step after re-filtering the
            data under the LT intervention.
        mu_states_no_itv (List[np.ndarray]): Posterior mean of the base model's hidden states
            before an intervention is applied, for the time steps that are re-filtered after
            the intervention. NaN at the other time steps.
        var_states_no_itv (List[np.ndarray]): Posterior covariance matrix associated with
            :attr:`mu_states_no_itv`.
        itv_log (List[dict]): Applied interventions with keys "type" ("LL" or "LT"),
            "mu_level" and "var_level" (and "mu_trend" and "var_trend" for LT), the changes
            added to the hidden states; "detection_time_step", the time step at which the
            anomaly was detected; "applied_time_step", the first time step re-filtered with
            the intervention; and "num_steps_retract".
    """

    def __init__(
        self,
        base_model: Model,
        generate_model: Optional[Model] = None,
        data_processor: Optional[DataProcess] = None,
        drift_model_process_error_std: Optional[float] = 1e-5,
        anomaly_prior_prob: Optional[float] = 0.002,
        look_back_window: Optional[int] = 128,
        max_trigger_steps: Optional[int] = 260,
        credible_level: Optional[float] = 0.99,
    ):
        """
        Initialization
        """

        self.base_model = base_model
        self.generate_model = generate_model
        self.data_processor = data_processor
        self.drift_model_process_error_std = drift_model_process_error_std
        self.anomaly_prior_prob = anomaly_prior_prob
        self.look_back_window = look_back_window
        self.max_trigger_steps = max_trigger_steps
        self.credible_level = credible_level
        self._initialize_attributes()
        self._initialize_models()

    def _initialize_attributes(self):
        """
        Initialize all attributes.
        """

        # Calibration and intervention networks
        self.mu_LTd = None
        self.std_LTd = None
        self.detection_threshold = None
        self.lt_network = None
        self.ll_network = None
        self.input_mean = None
        self.input_std = None
        self.lt_target_mean = None
        self.lt_target_std = None
        self.ll_target_mean = None
        self.ll_target_std = None

        # History over time
        self.current_time_step = 0
        self.p_anm = []
        self.class_probs = []
        self.itv_decisions = []
        self.ll_itv_baseline = []
        self.lt_itv_baseline = []
        self.mu_states_no_itv = []
        self.var_states_no_itv = []
        self.itv_log = []

        # Memory of the time steps processed by detect, used to retract the base model
        self._mu_obs_preds = []
        self._std_obs_preds = []
        self._lstm_memory_history = []

    def _initialize_models(self):
        """
        Create the drift model and initialize the states history of all models.
        """

        self._level_index = self.base_model.get_states_index("level")
        self._trend_index = self.base_model.get_states_index("trend")
        self._ar_index = self.base_model.get_states_index("autoregression")

        self.drift_model = self._create_drift_model()
        self._drift_init_var_states = self.drift_model.var_states.copy()

        self.base_model.initialize_states_history()
        self._materialize_lstm_states(self.base_model)
        self._base_init_memory = self.base_model.get_memory()
        if self.generate_model is not None:
            self.generate_model.initialize_states_history()
            self._materialize_lstm_states(self.generate_model)

    @staticmethod
    def _materialize_lstm_states(model: Model):
        """
        Set empty LSTM states to zeros. Before its first forward pass, a pytagi LSTM network
        has empty states, and setting these empty states back later does not reset the
        network. Zeros are equivalent to the initial states and can be restored.
        """

        if model.lstm_net is None:
            return
        num_hidden_unit = next(
            component.num_hidden_unit
            for component in model.components.values()
            if component.component_name == "lstm"
        )
        lstm_states = model.lstm_net.get_lstm_states()
        if isinstance(num_hidden_unit, int):
            num_hidden_unit = [num_hidden_unit] * len(lstm_states)
        for layer, states in lstm_states.items():
            if any(len(state) == 0 for state in states):
                lstm_states[layer] = tuple(
                    [0.0] * num_hidden_unit[layer] for _ in states
                )
        model.lstm_net.set_lstm_states(lstm_states)

    def _create_drift_model(self) -> Model:
        """
        Create the drift model: a local trend and a copy of the base model's
        autoregression component.
        """

        ar_component = next(
            component
            for component in self.base_model.components.values()
            if component.component_name == "autoregression"
        )
        std = self.drift_model_process_error_std
        drift_model = Model(
            LocalTrend(
                mu_states=[0, 0],
                var_states=[std**2, std**2],
                std_error=std,
            ),
            Autoregression(
                std_error=ar_component.std_error,
                phi=ar_component.phi,
                mu_states=ar_component.mu_states,
                var_states=ar_component.var_states,
            ),
        )
        drift_model.initialize_states_history()
        return drift_model

    @staticmethod
    def _copy_model(model: Model) -> Model:
        """
        Copy a model with an empty states history. The LSTM network is shared with the
        original model, so its LSTM states must be restored after using the copy, see
        :meth:`_preserve_lstm_states`.
        """

        # Substitute a new StatesHistory for the original one to avoid copying the history
        model_copy = copy.deepcopy(model, memo={id(model.states): StatesHistory()})
        model_copy.lstm_net = model.lstm_net
        model_copy.initialize_states_history()
        return model_copy

    @staticmethod
    @contextmanager
    def _preserve_lstm_states(model: Model):
        """
        Context manager restoring the LSTM states of `model` on exit. Yields the LSTM states
        at entry, or None if `model` has no LSTM network.
        """

        if model.lstm_net is None:
            yield None
            return
        lstm_states = model.lstm_net.get_lstm_states()
        try:
            yield lstm_states
        finally:
            model.lstm_net.set_lstm_states(lstm_states)

    @staticmethod
    def _base_filter_step(
        model: Model, input_covariates: np.ndarray, obs: float
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Run the Kalman prediction and update steps of a base model for one time step.
        """

        mu_obs_pred, var_obs_pred, _, _ = model.forward(input_covariates)
        _, _, mu_states_posterior, var_states_posterior = model.backward(obs)
        if model.lstm_net:
            model.update_lstm_output_history(mu_states_posterior, var_states_posterior)
        model.save_states_history()
        model.set_states(mu_states_posterior, var_states_posterior)
        return mu_obs_pred, var_obs_pred

    def _drift_filter_step(
        self, drift_model: Model, base_model: Model
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Run the Kalman prediction and update steps of a drift model for one time step. The
        observation is the posterior autoregression hidden state of `base_model`.

        Returns:
            Tuple[np.ndarray, np.ndarray]: Prior and posterior means of the drift model's
            hidden states.
        """

        _, _, mu_states_prior, _ = drift_model.forward()
        _, _, mu_states_posterior, var_states_posterior = drift_model.backward(
            obs=base_model.mu_states_posterior[self._ar_index],
            var_obs=base_model.var_states_posterior[self._ar_index, self._ar_index],
        )
        drift_model.save_states_history()
        drift_model.set_states(mu_states_posterior, var_states_posterior)
        return mu_states_prior, mu_states_posterior

    def _generate_model_filter_step(self, input_covariates: np.ndarray, obs: float):
        """
        Filter the generation model for one time step to keep its LSTM memory up to date,
        then set its hidden states to the base model's posterior.
        """

        self._base_filter_step(self.generate_model, input_covariates, obs)
        self.generate_model.set_states(
            self.base_model.mu_states, self.base_model.var_states
        )

    def _append_default_history(self):
        """
        Append the history values for a time step without a detected anomaly.
        """

        self.class_probs.append([0.5, 0.5, 0.0])
        self.itv_decisions.append(0)
        self.ll_itv_baseline.append(0.0)
        self.lt_itv_baseline.append(0.0)

    def _append_nan_states_no_itv(self):
        """
        Append NaN placeholders to :attr:`mu_states_no_itv` and :attr:`var_states_no_itv`.
        """

        self.mu_states_no_itv.append(np.full_like(self.base_model.mu_states, np.nan))
        self.var_states_no_itv.append(np.full_like(self.base_model.var_states, np.nan))

    def _get_look_back_steps(self) -> List[int]:
        """
        Number of time steps back for the inputs of the intervention networks:
        0, 1, 2, 4, ..., up to `look_back_window`.
        """

        steps = [0]
        step = 1
        while step <= self.look_back_window:
            steps.append(step)
            step *= 2
        return steps

    def _get_LTd_history(self, drift_model: Model, time_step: int) -> np.ndarray:
        """
        Collect the prior mean of `LTd` at the look-back steps before `time_step`.
        """

        if time_step < self.look_back_window:
            raise ValueError(
                f"At least {self.look_back_window + 1} time steps of the drift model are "
                f"needed to build the inputs of the intervention networks."
            )
        mu_prior = drift_model.states.mu_prior
        return np.array(
            [mu_prior[time_step - step][1, 0] for step in self._get_look_back_steps()]
        )

    def _one_step_likelihoods(
        self,
        base_model: Model,
        drift_model: Model,
        input_covariates: np.ndarray,
        obs: float,
        base_model_prior: Optional[Tuple[np.ndarray, np.ndarray]] = None,
        drift_model_prior: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    ) -> Tuple[float, float]:
        """
        Compute the likelihood of the observation and of `LTd` at the next time step, without
        modifying the models. The current hidden states can be replaced by
        `base_model_prior` and `drift_model_prior`, given as (mean, covariance) tuples.
        """

        with self._preserve_lstm_states(base_model):
            base_model_copy = self._copy_model(base_model)
            drift_model_copy = self._copy_model(drift_model)
            if base_model_prior is not None:
                base_model_copy.mu_states, base_model_copy.var_states = base_model_prior
                drift_model_copy.mu_states, drift_model_copy.var_states = (
                    drift_model_prior
                )

            mu_obs_pred, var_obs_pred, _, _ = base_model_copy.forward(input_covariates)
            base_model_copy.backward(obs)
            drift_model_copy.forward()
            _, _, mu_drift_posterior, _ = drift_model_copy.backward(
                obs=base_model_copy.mu_states_posterior[self._ar_index],
                var_obs=base_model_copy.var_states_posterior[
                    self._ar_index, self._ar_index
                ],
            )

        obs_likelihood = _gaussian_pdf(obs, mu_obs_pred, np.sqrt(var_obs_pred)).item()
        LTd_likelihood = _gaussian_pdf(
            mu_drift_posterior[1].item(), self.mu_LTd, self.std_LTd
        )
        return obs_likelihood, LTd_likelihood

    def _intervene_current_priors(
        self, base_model: Model, drift_model: Model
    ) -> Tuple[Tuple[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray]]:
        """
        Move the drift in level and trend from the drift model to the base model, and reset
        the drift model to the no-anomaly mean of `LTd`.
        """

        mu_base = base_model.mu_states.copy()
        var_base = base_model.var_states.copy()
        mu_drift = drift_model.mu_states.copy()
        var_drift = drift_model.var_states.copy()

        mu_base[self._level_index] += mu_drift[0]
        mu_base[self._trend_index] += mu_drift[1]
        var_base[self._level_index, self._level_index] += var_drift[0, 0]
        var_base[self._trend_index, self._trend_index] += var_drift[1, 1]
        mu_drift[0] = 0
        mu_drift[1] = self.mu_LTd
        return (mu_base, var_base), (mu_drift, var_drift)

    def _compute_anomaly_probability(
        self,
        base_model: Model,
        drift_model: Model,
        input_covariates: np.ndarray,
        obs: float,
        likelihood_floor: Optional[float] = 0.0,
    ) -> float:
        """
        Compute the posterior probability of an anomaly at the next time step.
        `likelihood_floor` bounds the no-anomaly term from below.
        """

        obs_lik_na, LTd_lik_na = self._one_step_likelihoods(
            base_model, drift_model, input_covariates, obs
        )
        base_model_prior, drift_model_prior = self._intervene_current_priors(
            base_model, drift_model
        )
        obs_lik_a, LTd_lik_a = self._one_step_likelihoods(
            base_model,
            drift_model,
            input_covariates,
            obs,
            base_model_prior,
            drift_model_prior,
        )
        joint_na = obs_lik_na * LTd_lik_na * (1 - self.anomaly_prior_prob)
        joint_a = obs_lik_a * LTd_lik_a * self.anomaly_prior_prob
        if likelihood_floor > 0:
            joint_na = np.maximum(joint_na, likelihood_floor)
        return (joint_a / (joint_na + joint_a)).item()

    def _generate_time_series(
        self, num_time_series: int, num_time_steps: int
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate synthetic time series without anomaly that continue the validation set.
        """

        if self.generate_model is None or self.data_processor is None:
            raise ValueError(
                "Generating synthetic time series, in estimate_LTd_distribution and "
                "collect_training_samples, needs generate_model and data_processor. Create "
                "RSIC with both, then call filter on the training and validation sets."
            )
        covariates_col = self.data_processor.covariates_col
        _, validation_index, _ = self.data_processor.get_split_indices()
        time_covariate_info = {
            "initial_time_covariate": self.data_processor.data.values[
                validation_index[-1], covariates_col
            ].item(),
            "mu": self.data_processor.scale_const_mean[covariates_col],
            "std": self.data_processor.scale_const_std[covariates_col],
        }
        generate_model = self._copy_model(self.generate_model)
        generated_ts, input_covariates, _, _ = generate_model.generate_time_series(
            num_time_series=num_time_series,
            num_time_steps=num_time_steps,
            time_covariates=self.data_processor.time_covariates,
            time_covariate_info=time_covariate_info,
            add_anomaly=False,
            sample_from_lstm_pred=False,
        )
        return generated_ts, input_covariates

    def initialize_drift_model(self, data: Dict[str, np.ndarray]):
        """
        Initialize the covariance matrix of the drift model's hidden states. The base and
        drift models are filtered on `data` from their initial hidden states, and the final
        posterior covariance becomes the initial covariance of :attr:`drift_model`.
        The models themselves are not modified. Call it before :meth:`filter`.

        Args:
            data (Dict[str, np.ndarray]): Includes 'x' and 'y', e.g., the training and
                validation sets.

        Examples:
            >>> rsic.initialize_drift_model(train_val_data)
        """

        base_model = self._copy_model(self.base_model)
        drift_model = self._create_drift_model()
        with self._preserve_lstm_states(self.base_model):
            base_model.set_memory(memory=self._base_init_memory)
            for x, y in zip(data["x"], data["y"]):
                self._base_filter_step(base_model, x, y)
                self._drift_filter_step(drift_model, base_model)

        self._drift_init_var_states = drift_model.var_states.copy()
        self.drift_model.var_states = drift_model.var_states.copy()

    def filter(
        self, data: Dict[str, np.ndarray]
    ) -> Tuple[np.ndarray, np.ndarray, StatesHistory]:
        """
        Filter the base and drift models, and the generation model if given, over `data`
        without detecting anomalies, e.g., on the training and validation sets before
        :meth:`detect`.

        Args:
            data (Dict[str, np.ndarray]): Includes 'x' and 'y'.

        Returns:
            Tuple[np.ndarray, np.ndarray, StatesHistory]:
                A tuple containing:

                - **mu_obs_preds** (np.ndarray):
                    The means for forecasts.
                - **std_obs_preds** (np.ndarray):
                    The standard deviations for forecasts.
                - **states** (StatesHistory):
                    The history of the base model's hidden states over time.

        Examples:
            >>> mu_preds, std_preds, states = rsic.filter(train_val_data)
        """

        mu_obs_preds = []
        std_obs_preds = []
        for x, y in zip(data["x"], data["y"]):
            mu_obs_pred, var_obs_pred = self._base_filter_step(self.base_model, x, y)
            if self.generate_model is not None:
                self._generate_model_filter_step(x, y)
            self._drift_filter_step(self.drift_model, self.base_model)

            self.p_anm.append(0.0)
            self._append_default_history()
            self._append_nan_states_no_itv()
            self.current_time_step += 1
            mu_obs_preds.append(mu_obs_pred)
            std_obs_preds.append(var_obs_pred**0.5)

        return (
            np.array(mu_obs_preds).flatten(),
            np.array(std_obs_preds).flatten(),
            self.base_model.states,
        )

    def estimate_LTd_distribution(
        self,
        num_time_series: Optional[int] = 10,
        num_time_steps: Optional[int] = 312,
    ):
        """
        Estimate :attr:`mu_LTd` and :attr:`std_LTd`, the distribution of `LTd` without
        anomaly. The samples are the prior means of `LTd` on the data filtered so far, and on
        synthetic time series generated by the generation model, which requires
        `generate_model` and `data_processor`. Call it after :meth:`filter`.

        Args:
            num_time_series (Optional[int]): Number of synthetic time series. Defaults to 10.
            num_time_steps (Optional[int]): Number of time steps per synthetic time series.
                Defaults to 312.

        Examples:
            >>> rsic.estimate_LTd_distribution()
        """

        LTd_samples = [
            mu_prior[1].item() for mu_prior in self.drift_model.states.mu_prior
        ]
        generated_ts, input_covariates = self._generate_time_series(
            num_time_series, num_time_steps
        )
        with self._preserve_lstm_states(self.base_model) as lstm_states:
            for one_time_series in tqdm(
                generated_ts, desc="LTd distribution (synthetic series)"
            ):
                base_model = self._copy_model(self.base_model)
                if lstm_states is not None:
                    base_model.lstm_net.set_lstm_states(lstm_states)
                drift_model = self._copy_model(self.drift_model)
                for x, y in zip(input_covariates, one_time_series):
                    self._base_filter_step(base_model, x, y)
                    mu_drift_prior, _ = self._drift_filter_step(drift_model, base_model)
                    LTd_samples.append(mu_drift_prior[1].item())

        self.mu_LTd = np.mean(LTd_samples)
        self.std_LTd = np.std(LTd_samples)

    def tune_detection_threshold(
        self,
        data: Dict[str, np.ndarray],
        margin: Optional[float] = 1.1,
        min_threshold: Optional[float] = 0.1,
    ):
        """
        Tune :attr:`detection_threshold` on data without anomaly. The base and drift models
        are filtered on `data` from their initial hidden states, and the threshold is set to
        `margin` times the largest probability of an anomaly, and at least `min_threshold`.
        The models themselves are not modified. Call it after
        :meth:`estimate_LTd_distribution`.

        Args:
            data (Dict[str, np.ndarray]): Includes 'x' and 'y', e.g., the training and
                validation sets.
            margin (Optional[float]): Multiplier of the largest probability of an anomaly.
                Defaults to 1.1.
            min_threshold (Optional[float]): Minimum threshold. Defaults to 0.1.

        Examples:
            >>> rsic.tune_detection_threshold(train_val_data)
        """

        base_model = self._copy_model(self.base_model)
        drift_model = self._create_drift_model()
        drift_model.var_states = self._drift_init_var_states.copy()
        p_anm = []
        with self._preserve_lstm_states(self.base_model):
            base_model.set_memory(memory=self._base_init_memory)
            for x, y in zip(data["x"], data["y"]):
                p_anm.append(
                    self._compute_anomaly_probability(base_model, drift_model, x, y)
                )
                self._base_filter_step(base_model, x, y)
                self._drift_filter_step(drift_model, base_model)

        self.detection_threshold = max(np.nanmax(p_anm) * margin, min_threshold)

    def collect_training_samples(
        self,
        num_time_series: int,
        save_to_path: str,
        num_time_steps: Optional[int] = 416,
        anomaly_start_range: Optional[Tuple[int, int]] = (130, 260),
        lt_magnitude_range: Optional[Tuple[float, float]] = (-1 / 52, 1 / 52),
        ll_magnitude_range: Optional[Tuple[float, float]] = (-2, 2),
    ):
        """
        Collect training samples for the intervention networks and save them to a csv file.
        Synthetic time series are generated by the generation model, which requires
        `generate_model` and `data_processor`, and each one receives
        either no anomaly, an LT anomaly or an LL anomaly with a random start and magnitude.
        At each time step, a sample stores the history of `LTd` (the input of the networks),
        the anomaly type (0: none, 1: LT, 2: LL), its magnitude and the number of time steps
        since its start. Call it after :meth:`estimate_LTd_distribution`.

        Args:
            num_time_series (int): Number of synthetic time series.
            save_to_path (str): Path of the csv file.
            num_time_steps (Optional[int]): Number of time steps per synthetic time series.
                Defaults to 416.
            anomaly_start_range (Optional[Tuple[int, int]]): Range of the anomaly start time
                step. The lower bound must be at least `look_back_window + 2`, the first time
                step at which samples are collected. Defaults to (130, 260).
            lt_magnitude_range (Optional[Tuple[float, float]]): Range of the change in trend
                for LT anomalies. Defaults to (-1/52, 1/52).
            ll_magnitude_range (Optional[Tuple[float, float]]): Range of the change in level
                for LL anomalies. Defaults to (-2, 2).

        Examples:
            >>> rsic.collect_training_samples(1000, "data/rsic_training_samples.csv")
        """

        first_sample_step = self.look_back_window + 2
        if anomaly_start_range[0] < first_sample_step:
            raise ValueError(
                f"anomaly_start_range must start at {first_sample_step} or later."
            )

        generated_ts, input_covariates = self._generate_time_series(
            num_time_series, num_time_steps
        )
        anomaly_types, anomaly_magnitudes, anomaly_starts = [], [], []
        for one_time_series in generated_ts:
            anomaly_type = np.random.choice(["no_anm", "LT", "LL"])
            if anomaly_type == "no_anm":
                anomaly_types.append(0)
                anomaly_magnitudes.append(0)
                anomaly_starts.append(num_time_steps)
            elif anomaly_type == "LT":
                anomaly_start = np.random.randint(*anomaly_start_range)
                anomaly_magnitude = np.random.uniform(*lt_magnitude_range)
                anomaly_baseline = np.arange(num_time_steps) * anomaly_magnitude
                anomaly_baseline[anomaly_start:] -= anomaly_baseline[anomaly_start]
                anomaly_baseline[:anomaly_start] = 0
                one_time_series += anomaly_baseline
                anomaly_types.append(1)
                anomaly_magnitudes.append(anomaly_magnitude)
                anomaly_starts.append(anomaly_start)
            else:
                anomaly_start = np.random.randint(*anomaly_start_range)
                anomaly_magnitude = np.random.uniform(*ll_magnitude_range)
                anomaly_baseline = np.ones(num_time_steps) * anomaly_magnitude
                anomaly_baseline[:anomaly_start] = 0
                one_time_series += anomaly_baseline
                anomaly_types.append(2)
                anomaly_magnitudes.append(anomaly_magnitude)
                anomaly_starts.append(anomaly_start)

        samples = {
            "LTd_history": [],
            "anm_type": [],
            "itv_LT": [],
            "itv_LL": [],
            "anm_develop_time": [],
            "p_anm": [],
        }
        with self._preserve_lstm_states(self.base_model) as lstm_states:
            for k, one_time_series in enumerate(
                tqdm(generated_ts, desc="Training samples (synthetic series)")
            ):
                base_model = self._copy_model(self.base_model)
                if lstm_states is not None:
                    base_model.lstm_net.set_lstm_states(lstm_states)
                drift_model = self._copy_model(self.drift_model)

                for i, (x, y) in enumerate(zip(input_covariates, one_time_series)):
                    p_anm = self._compute_anomaly_probability(
                        base_model, drift_model, x, y, likelihood_floor=1e-12
                    )
                    if i >= first_sample_step:
                        samples["LTd_history"].append(
                            self._get_LTd_history(drift_model, i - 1).tolist()
                        )
                        is_anomaly = i >= anomaly_starts[k]
                        magnitude = anomaly_magnitudes[k] if is_anomaly else 0.0
                        samples["anm_type"].append(
                            anomaly_types[k] if is_anomaly else 0
                        )
                        samples["p_anm"].append(p_anm if is_anomaly else 0.0)
                        samples["itv_LT"].append(
                            magnitude if anomaly_types[k] == 1 else 0.0
                        )
                        samples["itv_LL"].append(
                            magnitude if anomaly_types[k] == 2 else 0.0
                        )
                        samples["anm_develop_time"].append(
                            i - anomaly_starts[k] if is_anomaly else 0.0
                        )

                    self._base_filter_step(base_model, x, y)
                    self._drift_filter_step(drift_model, base_model)

        pd.DataFrame(samples).to_csv(save_to_path, index=False)

    def learn_intervention(
        self,
        training_samples_path: str,
        max_training_epoch: Optional[int] = 50,
        batch_size: Optional[int] = 20,
        patience: Optional[int] = 10,
    ) -> Dict[str, float]:
        """
        Train :attr:`lt_network` and :attr:`ll_network` on the samples collected by
        :meth:`collect_training_samples`. The LT network is trained on the samples without
        anomaly or with an LT anomaly, and the LL network on the samples without anomaly or
        with an LL anomaly. Each set is split into 80% training, 10% validation for early
        stopping, and 10% test.

        Args:
            training_samples_path (str): Path of the csv file with the training samples.
            max_training_epoch (Optional[int]): Maximum number of epochs. Defaults to 50.
            batch_size (Optional[int]): Batch size. Defaults to 20.
            patience (Optional[int]): Number of epochs without improvement of the validation
                loss before stopping. Defaults to 10.

        Returns:
            Dict[str, float]: Mean squared error of the standardized predictions on the test
            set, for "lt_network" and "ll_network".

        Examples:
            >>> test_mse = rsic.learn_intervention("data/rsic_training_samples.csv")
        """

        samples = pd.read_csv(training_samples_path)
        samples["LTd_history"] = samples["LTd_history"].apply(
            lambda x: list(map(float, x[1:-1].split(",")))
        )
        samples["anm_develop_time"] = samples["anm_develop_time"].astype(float)
        # Change in level at the current time step caused by an LT anomaly
        samples["itv_LLcLT"] = samples["itv_LT"] * samples["anm_develop_time"]
        samples = samples.sample(frac=1).reset_index(drop=True)

        num_train = int(len(samples) * 0.8)
        inputs = np.array(samples["LTd_history"].values.tolist())
        train_inputs = inputs[:num_train].astype(np.float32)
        self.input_mean = float(np.nanmean(train_inputs))
        self.input_std = float(np.nanstd(train_inputs))
        inputs = ((inputs - self.input_mean) / self.input_std).astype(np.float32)

        anomaly_type = samples["anm_type"].values
        lt_sets, self.lt_target_mean, self.lt_target_std = _split_and_standardize(
            inputs[anomaly_type != 2],
            samples.loc[anomaly_type != 2, ["itv_LT", "itv_LLcLT"]].values,
        )
        ll_sets, self.ll_target_mean, self.ll_target_std = _split_and_standardize(
            inputs[anomaly_type != 1],
            samples.loc[anomaly_type != 1, ["itv_LL"]].values,
        )

        num_inputs = inputs.shape[1]
        self.lt_network = _build_intervention_network(num_inputs, 2)
        self.ll_network = _build_intervention_network(num_inputs, 1)
        test_mse = {}
        for name, label, network, data_sets in (
            ("lt_network", "LT", self.lt_network, lt_sets),
            ("ll_network", "LL", self.ll_network, ll_sets),
        ):
            test_mse[name] = _train_intervention_network(
                network,
                data_sets,
                max_training_epoch,
                batch_size,
                patience,
                desc=f"{label} network training (epochs)",
            )
        return test_mse

    def get_dict(self) -> dict:
        """
        Export the intervention networks and the calibration constants into a serializable
        dictionary. Together with the dictionary of the base model, it is all that is needed
        to run :meth:`detect` later.

        Returns:
            dict: Dictionary with the parameters of :attr:`lt_network` and :attr:`ll_network`,
            the standardization constants of their inputs and targets, :attr:`mu_LTd`,
            :attr:`std_LTd`, :attr:`detection_threshold`, and the hyperparameters they
            depend on.

        Examples:
            >>> saved_dict = rsic.get_dict()
        """

        return {
            "lt_network_params": self.lt_network.state_dict(),
            "ll_network_params": self.ll_network.state_dict(),
            "input_mean": self.input_mean,
            "input_std": self.input_std,
            "lt_target_mean": self.lt_target_mean,
            "lt_target_std": self.lt_target_std,
            "ll_target_mean": self.ll_target_mean,
            "ll_target_std": self.ll_target_std,
            "mu_LTd": self.mu_LTd,
            "std_LTd": self.std_LTd,
            "detection_threshold": self.detection_threshold,
            "look_back_window": self.look_back_window,
            "drift_model_process_error_std": self.drift_model_process_error_std,
            "anomaly_prior_prob": self.anomaly_prior_prob,
        }

    def load_dict(self, save_dict: dict):
        """
        Load the intervention networks and the calibration constants exported by
        :meth:`get_dict`.

        Args:
            save_dict (dict): Dictionary exported by :meth:`get_dict`.

        Raises:
            ValueError: If the hyperparameters in `save_dict` differ from this instance's.

        Examples:
            >>> rsic.load_dict(saved_dict)
        """

        for key in (
            "look_back_window",
            "drift_model_process_error_std",
            "anomaly_prior_prob",
        ):
            if save_dict[key] != getattr(self, key):
                raise ValueError(
                    f"The saved {key} ({save_dict[key]}) differs from this instance's "
                    f"({getattr(self, key)})."
                )

        num_inputs = len(self._get_look_back_steps())
        self.lt_network = _build_intervention_network(num_inputs, 2)
        self.lt_network.load_state_dict(save_dict["lt_network_params"])
        self.ll_network = _build_intervention_network(num_inputs, 1)
        self.ll_network.load_state_dict(save_dict["ll_network_params"])
        self.input_mean = save_dict["input_mean"]
        self.input_std = save_dict["input_std"]
        self.lt_target_mean = save_dict["lt_target_mean"]
        self.lt_target_std = save_dict["lt_target_std"]
        self.ll_target_mean = save_dict["ll_target_mean"]
        self.ll_target_std = save_dict["ll_target_std"]
        self.mu_LTd = save_dict["mu_LTd"]
        self.std_LTd = save_dict["std_LTd"]
        self.detection_threshold = save_dict["detection_threshold"]

    def _predict_intervention(
        self,
        network: Sequential,
        nn_input: np.ndarray,
        target_mean: np.ndarray,
        target_std: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Predict the mean and variance of an intervention. The variance includes the
        heteroscedastic noise predicted by the network.
        """

        mu_output, var_output = network(nn_input)
        mu_pred = mu_output[::2]
        var_pred = mu_output[1::2] + var_output[::2]
        return mu_pred * target_std + target_mean, var_pred * target_std**2

    def _set_retracted_memory(
        self, model: Model, num_steps_retract: int, states: StatesHistory
    ):
        """
        Set the hidden states of `model` to the posterior in `states` and its LSTM memory
        to the ones `num_steps_retract` time steps before the current time step.
        """

        model.set_states(
            states.mu_posterior[-num_steps_retract - 1],
            states.var_posterior[-num_steps_retract - 1],
        )
        if model.lstm_net:
            memory = self._lstm_memory_history[-num_steps_retract - 1]
            model.lstm_output_history = copy.deepcopy(memory["lstm_output_history"])
            model.lstm_net.set_lstm_states(memory["lstm_states"])

    def _estimate_likelihoods_with_intervention(
        self,
        data: Dict[str, np.ndarray],
        index: int,
        num_steps_retract: int,
        level_itv: Tuple[float, float],
        trend_itv: Optional[Tuple[float, float]] = None,
    ) -> Tuple[List[float], List[float], float]:
        """
        Re-filter the last `num_steps_retract` time steps of `data` before `index` under an
        intervention given as (mean, variance) tuples for the level and, for LT, the trend.

        The intervention is applied at the retraction time and the data are filtered. The
        smoothed level (and trend) at the retraction time then replace the intervened means,
        and the data are filtered again, together with the drift model reset to
        :attr:`mu_LTd`, to compute the likelihoods.

        Returns:
            Tuple[List[float], List[float], float]: Likelihoods of the observations and of
            `LTd` at each re-filtered time step, and the prior mean of the level at the last
            one.
        """

        if num_steps_retract == 0:
            return [], [], 0.0
        input_covariates = data["x"][index - num_steps_retract : index]
        obs = data["y"][index - num_steps_retract : index]

        with self._preserve_lstm_states(self.base_model):
            # Filter with the intervention, then smooth the hidden states
            base_model = self._copy_model(self.base_model)
            self._set_retracted_memory(
                base_model, num_steps_retract, self.base_model.states
            )
            base_model.mu_states[self._level_index] += level_itv[0]
            base_model.var_states[self._level_index, self._level_index] += level_itv[1]
            if trend_itv is not None:
                base_model.mu_states[self._trend_index] += trend_itv[0]
                base_model.var_states[
                    self._trend_index, self._trend_index
                ] += trend_itv[1]
            for x, y in zip(input_covariates, obs):
                self._base_filter_step(base_model, x, y)
            base_model.smoother()
            mu_level_smooth = base_model.states.mu_smooth[0][self._level_index]
            mu_trend_smooth = base_model.states.mu_smooth[0][self._trend_index]

            # Filter again from the smoothed hidden states
            base_model = self._copy_model(self.base_model)
            self._set_retracted_memory(
                base_model, num_steps_retract, self.base_model.states
            )
            drift_model = self._copy_model(self.drift_model)
            drift_model.set_states(
                self.drift_model.states.mu_posterior[-num_steps_retract - 1],
                self.drift_model.states.var_posterior[-num_steps_retract - 1],
            )
            base_model.mu_states[self._level_index] = mu_level_smooth
            if trend_itv is not None:
                base_model.mu_states[self._trend_index] = mu_trend_smooth
            drift_model.mu_states[0] = 0
            drift_model.mu_states[1] = self.mu_LTd

            obs_likelihoods, LTd_likelihoods = [], []
            for x, y in zip(input_covariates, obs):
                mu_obs_pred, var_obs_pred = self._base_filter_step(base_model, x, y)
                _, mu_drift_posterior = self._drift_filter_step(drift_model, base_model)
                obs_likelihoods.append(
                    _gaussian_pdf(y, mu_obs_pred, np.sqrt(var_obs_pred)).item()
                )
                LTd_likelihoods.append(
                    _gaussian_pdf(
                        mu_drift_posterior[1].item(), self.mu_LTd, self.std_LTd
                    ).item()
                )

        level_baseline = base_model.mu_states_prior[self._level_index].item()
        return obs_likelihoods, LTd_likelihoods, level_baseline

    def _classify_anomaly(
        self, data: Dict[str, np.ndarray], index: int, trigger_step: int
    ) -> Tuple[int, dict]:
        """
        Classify the anomaly detected at `trigger_step`. The intervention networks predict the
        LL and LT interventions, the data since the detection are re-filtered under each, and
        the per-time-step posterior probabilities of LL and LT are accumulated into a Beta
        distribution on the probability of an LL anomaly.

        Returns:
            Tuple[int, dict]: The decision (0: undecided, 1: LL, 2: LT) and the intervention
            selected if the decision were LL or LT respectively.
        """

        LTd_history = self._get_LTd_history(
            self.drift_model, self.current_time_step - 1
        )
        nn_input = ((LTd_history - self.input_mean) / self.input_std).astype(np.float32)
        mu_lt, var_lt = self._predict_intervention(
            self.lt_network, nn_input, self.lt_target_mean, self.lt_target_std
        )
        mu_ll, var_ll = self._predict_intervention(
            self.ll_network, nn_input, self.ll_target_mean, self.ll_target_std
        )

        # The LT network predicts the change in trend and in level at the current time
        # step; move the change in level back to the detection time.
        steps_since_trigger = self.current_time_step - trigger_step + 1
        mu_trend_itv, var_trend_itv = mu_lt[0], var_lt[0]
        mu_level_lt_itv = mu_lt[1] - steps_since_trigger * mu_trend_itv
        var_level_lt_itv = (
            var_lt[1] + steps_since_trigger * var_trend_itv * steps_since_trigger
        )
        mu_level_ll_itv, var_level_ll_itv = mu_ll[0], var_ll[0]

        num_steps_retract = min(steps_since_trigger, index)
        obs_lik_ll, LTd_lik_ll, ll_baseline = (
            self._estimate_likelihoods_with_intervention(
                data, index, num_steps_retract, (mu_level_ll_itv, var_level_ll_itv)
            )
        )
        obs_lik_lt, LTd_lik_lt, lt_baseline = (
            self._estimate_likelihoods_with_intervention(
                data,
                index,
                num_steps_retract,
                (mu_level_lt_itv, var_level_lt_itv),
                (mu_trend_itv, var_trend_itv),
            )
        )
        self.ll_itv_baseline.append(ll_baseline)
        self.lt_itv_baseline.append(lt_baseline)

        # Beta(1, 1) prior updated with the posterior probability of LL (alpha) and
        # LT (beta) at each re-filtered time step
        alpha, beta_ = 1, 1
        if len(obs_lik_ll) > 0 and len(obs_lik_lt) > 0:
            joint_ll = np.array(obs_lik_ll) * np.array(LTd_lik_ll)
            joint_lt = np.array(obs_lik_lt) * np.array(LTd_lik_lt)
            alpha = 1 + np.nansum(joint_ll / (joint_ll + joint_lt))
            beta_ = 1 + np.nansum(joint_lt / (joint_ll + joint_lt))
        prob_ll = alpha / (alpha + beta_)
        prob_lt = beta_ / (alpha + beta_)
        std_prob = np.sqrt(alpha * beta_ / (alpha + beta_) ** 2 / (alpha + beta_ + 1))
        self.class_probs.append([prob_ll, prob_lt, std_prob])

        lower = beta.ppf((1 - self.credible_level) / 2, alpha, beta_)
        upper = beta.ppf(1 - (1 - self.credible_level) / 2, alpha, beta_)
        if lower > 0.5:
            decision = 1
            intervention = {
                "type": "LL",
                "mu_level": mu_level_ll_itv,
                "var_level": var_level_ll_itv,
            }
        elif upper < 0.5:
            decision = 2
            intervention = {
                "type": "LT",
                "mu_level": mu_level_lt_itv,
                "var_level": var_level_lt_itv,
                "mu_trend": mu_trend_itv,
                "var_trend": var_trend_itv,
            }
        else:
            return 0, None
        intervention["detection_time_step"] = trigger_step
        intervention["num_steps_retract"] = num_steps_retract
        return decision, intervention

    def _save_lstm_memory(self):
        """
        Save the LSTM memory of the base model before filtering the current time step of
        :meth:`detect`. Entries after the current time step, left by a retraction, are
        discarded.
        """

        if self.base_model.lstm_net is None:
            return
        del self._lstm_memory_history[len(self._mu_obs_preds) :]
        self._lstm_memory_history.append(
            {
                "lstm_output_history": copy.deepcopy(
                    self.base_model.lstm_output_history
                ),
                "lstm_states": self.base_model.lstm_net.get_lstm_states(),
            }
        )

    @staticmethod
    def _truncate_states_history(states: StatesHistory, num_steps: int):
        """
        Remove the last `num_steps` time steps from a states history.
        """

        for name in (
            "mu_prior",
            "var_prior",
            "mu_posterior",
            "var_posterior",
            "mu_smooth",
            "var_smooth",
            "cov_states",
        ):
            setattr(states, name, getattr(states, name)[:-num_steps])

    def _retract(self, num_steps: int):
        """
        Retract the base and drift models by `num_steps` time steps before the current one.
        The posterior hidden states of these time steps are kept in
        :attr:`mu_states_no_itv` and :attr:`var_states_no_itv`.
        """

        if num_steps == 0:
            return
        # The current time step already has a NaN placeholder but no posterior yet
        self.mu_states_no_itv[-num_steps - 1 : -1] = (
            self.base_model.states.mu_posterior[-num_steps:]
        )
        self.var_states_no_itv[-num_steps - 1 : -1] = (
            self.base_model.states.var_posterior[-num_steps:]
        )

        for model in (self.base_model, self.drift_model):
            self._truncate_states_history(model.states, num_steps)
            model.set_states(
                model.states.mu_posterior[-1], model.states.var_posterior[-1]
            )
        del self._mu_obs_preds[-num_steps:]
        del self._std_obs_preds[-num_steps:]
        if self.base_model.lstm_net:
            del self._lstm_memory_history[-num_steps:]
            memory = self._lstm_memory_history[-1]
            self.base_model.lstm_output_history = copy.deepcopy(
                memory["lstm_output_history"]
            )
            self.base_model.lstm_net.set_lstm_states(memory["lstm_states"])

    def _apply_intervention(self, intervention: dict):
        """
        Add the intervention to the base model's hidden states and reset the drift model to
        the no-anomaly mean of `LTd`.
        """

        level, trend = self._level_index, self._trend_index
        self.base_model.mu_states[level] += intervention["mu_level"]
        self.base_model.var_states[level, level] += intervention["var_level"]
        if intervention["type"] == "LT":
            self.base_model.mu_states[trend] += intervention["mu_trend"]
            self.base_model.var_states[trend, trend] += intervention["var_trend"]
        self.drift_model.mu_states[0] = 0
        self.drift_model.mu_states[1] = self.mu_LTd

    def _check_ready_to_detect(self):
        """
        Check that the intervention networks and the calibration constants are set.
        """

        missing = [
            name
            for name in (
                "lt_network",
                "ll_network",
                "input_mean",
                "input_std",
                "lt_target_mean",
                "lt_target_std",
                "ll_target_mean",
                "ll_target_std",
                "mu_LTd",
                "std_LTd",
                "detection_threshold",
            )
            if getattr(self, name) is None
        ]
        if missing:
            raise ValueError(
                f"{', '.join(missing)} must be set before detection, e.g., with load_dict."
            )

    def detect(
        self, data: Dict[str, np.ndarray]
    ) -> Tuple[np.ndarray, np.ndarray, StatesHistory]:
        """
        Filter the data while detecting and classifying anomalies.

        At each time step, the probability of an anomaly is computed. Once it exceeds
        :attr:`detection_threshold`, the anomaly is classified at each subsequent time step
        until an LL or LT intervention is selected, or until :attr:`max_trigger_steps` time
        steps have passed. When an intervention is selected, the base and drift models are
        retracted to the detection time step, the intervention is applied to the base model's
        hidden states, and the data are re-filtered from there.

        Args:
            data (Dict[str, np.ndarray]): Includes 'x' and 'y'. It continues the data
                processed by :meth:`filter`.

        Returns:
            Tuple[np.ndarray, np.ndarray, StatesHistory]:
                A tuple containing:

                - **mu_obs_preds** (np.ndarray):
                    The means for forecasts.
                - **std_obs_preds** (np.ndarray):
                    The standard deviations for forecasts.
                - **states** (StatesHistory):
                    The history of the base model's hidden states over time.

        Examples:
            >>> mu_preds, std_preds, states = rsic.detect(test_data)
        """

        self._check_ready_to_detect()
        self.lt_network.eval()
        self.ll_network.eval()

        num_preds_before = len(self._mu_obs_preds)
        index = 0
        rerun_until = -1
        triggered = False
        trigger_step = None
        while index < len(data["y"]):
            is_rerun = index <= rerun_until
            if not is_rerun:
                p_anm = self._compute_anomaly_probability(
                    self.base_model,
                    self.drift_model,
                    data["x"][index],
                    data["y"][index],
                )
            self._save_lstm_memory()

            if (
                triggered
                and self.current_time_step - trigger_step >= self.max_trigger_steps
            ):
                triggered = False

            if not is_rerun:
                self.p_anm.append(0.0 if triggered else p_anm)
                if not triggered and p_anm > self.detection_threshold:
                    triggered = True
                    trigger_step = self.current_time_step

                if triggered:
                    decision, intervention = self._classify_anomaly(
                        data, index, trigger_step
                    )
                    self.itv_decisions.append(decision)
                else:
                    self._append_default_history()
                self._append_nan_states_no_itv()

                if triggered and decision != 0:
                    num_steps_retract = intervention["num_steps_retract"]
                    self._retract(num_steps_retract)
                    self._apply_intervention(intervention)
                    rerun_until = index
                    index -= num_steps_retract
                    self.current_time_step -= num_steps_retract
                    intervention["applied_time_step"] = self.current_time_step
                    self.itv_log.append(intervention)
                    triggered = False

            mu_obs_pred, var_obs_pred = self._base_filter_step(
                self.base_model, data["x"][index], data["y"][index]
            )
            self._drift_filter_step(self.drift_model, self.base_model)
            self._mu_obs_preds.append(mu_obs_pred)
            self._std_obs_preds.append(var_obs_pred**0.5)
            self.current_time_step += 1
            index += 1

        return (
            np.array(self._mu_obs_preds[num_preds_before:]).flatten(),
            np.array(self._std_obs_preds[num_preds_before:]).flatten(),
            self.base_model.states,
        )


def _gaussian_pdf(x, mu, std):
    """
    Probability density function of a Gaussian distribution.
    """

    return np.exp(-0.5 * ((x - mu) / std) ** 2) / (std * np.sqrt(2 * np.pi))


def _build_intervention_network(num_inputs: int, num_outputs: int) -> Sequential:
    """
    Build an intervention network. Each output has a mean and a heteroscedastic noise
    variance.
    """

    return Sequential(
        Linear(num_inputs, 64),
        MixtureReLU(),
        Linear(64, 32),
        MixtureReLU(),
        Linear(32, num_outputs * 2),
        EvenExp(),
    )


def _split_and_standardize(
    inputs: np.ndarray, targets: np.ndarray
) -> Tuple[Dict[str, Tuple[np.ndarray, np.ndarray]], np.ndarray, np.ndarray]:
    """
    Split samples into 80% training, 10% validation and 10% test sets, and standardize the
    targets with the moments of the training set.

    Returns:
        Tuple[Dict[str, Tuple[np.ndarray, np.ndarray]], np.ndarray, np.ndarray]:
        The (inputs, targets) of the "train", "validation" and "test" sets, and the mean and
        standard deviation of the training targets.
    """

    targets = np.array(targets, dtype=np.float32)
    num_samples = len(targets)
    num_train = int(num_samples * 0.8)
    num_val = int(num_samples * 0.1)
    num_test = int(num_samples * 0.1)
    target_mean = targets[:num_train].mean(axis=0)
    target_std = targets[:num_train].std(axis=0)
    if np.any(target_std == 0):
        raise ValueError(
            "A target is constant over the training set. Collect more training samples so "
            "that both LL and LT anomalies are included."
        )
    targets = (targets - target_mean) / target_std

    bounds = {
        "train": (0, num_train),
        "validation": (num_train, num_train + num_val),
        "test": (num_train + num_val, num_train + num_val + num_test),
    }
    data_sets = {
        name: (inputs[start:end], targets[start:end])
        for name, (start, end) in bounds.items()
    }
    return data_sets, target_mean, target_std


def _batch_mse(
    network: Sequential, inputs: np.ndarray, targets: np.ndarray, batch_size: int
) -> float:
    """
    Mean squared error of the predicted means over full batches.
    """

    num_outputs = targets.shape[1]
    num_batches = len(targets) // batch_size
    loss = 0
    for j in range(num_batches):
        batch = slice(j * batch_size, (j + 1) * batch_size)
        mu_pred, _ = network(inputs[batch])
        mu_pred = mu_pred.reshape(batch_size, num_outputs * 2)[:, ::2]
        loss += ((mu_pred - targets[batch]) ** 2).mean()
    return loss / num_batches


def _train_intervention_network(
    network: Sequential,
    data_sets: Dict[str, Tuple[np.ndarray, np.ndarray]],
    max_training_epoch: int,
    batch_size: int,
    patience: int,
    desc: Optional[str] = None,
) -> float:
    """
    Train an intervention network with early stopping on the validation loss, rounded to
    three decimals. `desc` labels the progress bar over the epochs.

    Returns:
        float: Mean squared error on the test set.
    """

    train_inputs, train_targets = data_sets["train"]
    num_batches = len(train_targets) // batch_size
    best_loss = float("inf")
    epochs_left = patience
    progress_bar = tqdm(total=max_training_epoch, desc=desc)
    for _ in range(max_training_epoch):
        for i in range(num_batches):
            batch = slice(i * batch_size, (i + 1) * batch_size)
            network(train_inputs[batch])
            output_updater = OutputUpdater(network.device)
            output_updater.update_heteros(
                output_states=network.output_z_buffer,
                mu_obs=train_targets[batch].flatten(),
                delta_states=network.input_delta_z_buffer,
            )
            network.backward()
            network.step()

        validation_loss = round(
            _batch_mse(network, *data_sets["validation"], batch_size), 3
        )
        progress_bar.update()
        if validation_loss < best_loss:
            best_loss = validation_loss
            epochs_left = patience
        else:
            epochs_left -= 1
            if epochs_left == 0:
                break
    progress_bar.close()

    return _batch_mse(network, *data_sets["test"], batch_size)
