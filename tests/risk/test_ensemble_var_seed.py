"""The outer simulation seed controls EOD Monte Carlo VaR streams."""

from types import SimpleNamespace

from marketsim.risk import eod_var
from marketsim.utils.seed import derive_seed


def _configured_stream(monkeypatch, root_seed: int, stream_salt: int = 67) -> int:
    observed = []

    class CapturingEodVar:
        def __init__(self, calibration, config, *, greeks_config):
            observed.append(config["montecarlo_seed"])

        def rows_for_agent(self, agent, day):
            return {"parametric": [], "historical": [], "montecarlo": []}

    monkeypatch.setattr(eod_var, "EodVaR", CapturingEodVar)
    repo = SimpleNamespace(
        save_eod_agent_var_parametric=lambda _: None,
        save_eod_agent_var_historical=lambda _: None,
        save_eod_agent_var_montecarlo=lambda _: None,
    )
    simulator = SimpleNamespace(
        seed=root_seed,
        risk_greeks={},
        agents={11: SimpleNamespace(agent_id=11)},
        repository=repo,
    )
    config = {"montecarlo_seed": stream_salt, "enabled": True}
    eod_var.write_eod_var(simulator, 0, object(), config)
    assert config == {"montecarlo_seed": stream_salt, "enabled": True}
    assert len(observed) == 1
    return observed[0]


def test_ensemble_members_receive_different_inner_var_seeds(monkeypatch):
    first = _configured_stream(monkeypatch, 10001)
    second = _configured_stream(monkeypatch, 10002)
    assert first != second
    assert first == derive_seed(10001, "risk_var_montecarlo", 67)
    assert second == derive_seed(10002, "risk_var_montecarlo", 67)


def test_var_seed_is_reproducible_and_stream_salt_still_matters(monkeypatch):
    first = _configured_stream(monkeypatch, 10001, 67)
    assert _configured_stream(monkeypatch, 10001, 67) == first
    assert _configured_stream(monkeypatch, 10001, 68) != first
