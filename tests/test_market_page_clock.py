"""The market page labels its clock ET, so it must format in New York time."""
import re
from pathlib import Path

PAGE = Path(__file__).resolve().parents[1] / "src" / "falcon_trader" / "www" / "market.html"


def test_every_time_on_the_market_page_is_formatted_in_new_york_time():
    src = PAGE.read_text()
    calls = re.findall(r"toLocaleTimeString\(([^)]*)\)", src)
    assert calls, "expected the page to format times"
    for args in calls:
        assert "America/New_York" in args, args
