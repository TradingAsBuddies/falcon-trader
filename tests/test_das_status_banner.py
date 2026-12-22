"""The DAS status pill must not alarm when DAS isn't the execution backend."""
from pathlib import Path

PAGE = Path(__file__).resolve().parents[1] / "src" / "falcon_trader" / "www" / "trading.html"


def test_das_failure_is_neutral_unless_das_is_the_backend():
    src = PAGE.read_text()
    start = src.index("async function loadDasStatus")
    body = src[start:src.index("async function loadBotStatus")]
    assert "dasSelected(" in body
    assert "DAS: not in use" in body
    # The raw socket error goes to the tooltip, not the pill text.
    assert "el.textContent = 'DAS: ' + (d.error" not in body
