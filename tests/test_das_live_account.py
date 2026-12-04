"""The LIVE account id comes from the environment, never the source."""
import pytest

from falcon_trader import das_execution
from falcon_trader.das_execution import DASExecutionClient


def test_refuses_live_account_from_env(monkeypatch):
    monkeypatch.setenv("DAS_LIVE_ACCOUNT", "LIVE123")
    with pytest.raises(ValueError):
        DASExecutionClient(account="LIVE123")


def test_sim_account_allowed(monkeypatch):
    monkeypatch.setenv("DAS_LIVE_ACCOUNT", "LIVE123")
    assert DASExecutionClient(account="SIM9").account == "SIM9"


def test_live_firing_off_without_live_id(monkeypatch):
    monkeypatch.delenv("DAS_LIVE_ACCOUNT", raising=False)
    monkeypatch.setenv("FALCON_DAS_LIVE", "1")
    assert DASExecutionClient(account="SIM9", live=True).live is False


def test_live_firing_on_with_live_id(monkeypatch):
    monkeypatch.setenv("DAS_LIVE_ACCOUNT", "LIVE123")
    monkeypatch.setenv("FALCON_DAS_LIVE", "1")
    assert DASExecutionClient(account="SIM9", live=True).live is True


def test_no_account_id_in_source():
    src = open(das_execution.__file__).read()
    assert "LIVE_ACCOUNT =" not in src
