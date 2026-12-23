"""The LIVE account id comes from the environment, never the source."""
import pytest

from falcon_trader import das_execution
from falcon_trader.das_execution import DASExecutionClient


def test_refuses_live_account_from_env(monkeypatch):
    monkeypatch.setenv("DAS_ACCOUNT_LIVE", "LIVE123")
    with pytest.raises(ValueError):
        DASExecutionClient(account="LIVE123")


def test_sim_account_allowed(monkeypatch):
    monkeypatch.setenv("DAS_ACCOUNT_LIVE", "LIVE123")
    assert DASExecutionClient(account="SIM9").account == "SIM9"


def test_refuses_without_live_id(monkeypatch):
    monkeypatch.delenv("DAS_ACCOUNT_LIVE", raising=False)
    with pytest.raises(ValueError):
        DASExecutionClient(account="SIM9")


def test_refuses_duplicated_account_key(monkeypatch, tmp_path):
    env = tmp_path / ".env"
    env.write_text("DAS_ACCOUNT_SIM=SIM9\nDAS_ACCOUNT_LIVE=LIVE123\nDAS_ACCOUNT_SIM=LIVE123\n")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DAS_ACCOUNT_LIVE", "LIVE123")
    assert das_execution.dotenv_duplicates() == ["DAS_ACCOUNT_SIM"]
    with pytest.raises(ValueError, match="more than once"):
        DASExecutionClient(account="SIM9")


def test_health_check_reports_refusal(monkeypatch):
    monkeypatch.delenv("DAS_ACCOUNT_LIVE", raising=False)
    out = das_execution.health_check()
    assert out["connected"] is False


def test_live_firing_on_with_live_id(monkeypatch):
    monkeypatch.setenv("DAS_ACCOUNT_LIVE", "LIVE123")
    monkeypatch.setenv("FALCON_DAS_LIVE", "1")
    assert DASExecutionClient(account="SIM9", live=True).live is True


def test_no_account_id_in_source():
    src = open(das_execution.__file__).read()
    assert "LIVE_ACCOUNT =" not in src


@pytest.fixture(autouse=True)
def _clean_account_env(monkeypatch):
    for k in ("DAS_ACCOUNT", "DAS_ACCOUNT_SIM", "DAS_ACCOUNT_LIVE", "DAS_LIVE_ACCOUNT"):
        monkeypatch.delenv(k, raising=False)


def test_sim_account_read_from_sim_key(monkeypatch):
    monkeypatch.setenv("DAS_ACCOUNT_LIVE", "LIVE123")
    monkeypatch.setenv("DAS_ACCOUNT_SIM", "SIM9")
    monkeypatch.setenv("DAS_ACCOUNT", "LIVE123")  # bare key is ignored
    assert DASExecutionClient().account == "SIM9"


def test_legacy_live_key_still_refuses(monkeypatch):
    monkeypatch.setenv("DAS_LIVE_ACCOUNT", "LIVE123")
    with pytest.raises(ValueError):
        DASExecutionClient(account="LIVE123")
