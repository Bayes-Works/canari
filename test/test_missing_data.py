import numpy as np
import numpy.testing as npt
import pytest
from canari import Model, common
from canari.component import LocalLevel, LocalTrend, WhiteNoise


def level_model():
    return Model(
        LocalLevel(std_error=0.1, var_states=[1.0]),
        WhiteNoise(std_error=0.2),
    )


@pytest.mark.parametrize("obs", [np.nan, [np.nan], np.array([np.nan])])
def test_common_backward_ignores_missing_observation(obs):
    """A missing observation carries no information: zero mean and variance updates"""

    model = level_model()
    model.forward()
    delta_mu, delta_var = common.backward(
        obs,
        model.mu_obs_predict,
        model.var_obs_predict,
        model.var_states_prior,
        model.observation_matrix,
    )

    npt.assert_array_equal(delta_mu, np.zeros((2, 1)))
    npt.assert_array_equal(delta_var, np.zeros((2, 2)))


def test_backward_keeps_prior_on_missing_observation():
    """Posterior equals prior for a missing observation, variance included"""

    model = level_model()
    model.forward()
    _, _, mu_posterior, var_posterior = model.backward(np.nan)

    npt.assert_array_equal(mu_posterior, model.mu_states_prior)
    npt.assert_array_equal(var_posterior, model.var_states_prior)


def test_filter_matches_forecast_over_missing_data():
    """Filtering an all-missing series must let uncertainty grow like a forecast"""

    def trend_model():
        return Model(
            LocalTrend(std_error=0.01, mu_states=[0, 0], var_states=[1.0, 0.01]),
            WhiteNoise(std_error=0.2),
        )

    num_steps = 5
    data = {
        "x": np.zeros((num_steps, 0)),
        "y": np.full((num_steps, 1), np.nan),
        "time": np.arange(num_steps),
    }

    filter_model = trend_model()
    mu_filter, std_filter, _ = filter_model.filter(data)
    forecast_model = trend_model()
    forecast_model.initialize_states_history()
    mu_forecast, std_forecast, _ = forecast_model.forecast(data)

    npt.assert_allclose(mu_filter, mu_forecast)
    npt.assert_allclose(std_filter, std_forecast)
    npt.assert_allclose(filter_model.var_states, forecast_model.var_states)
