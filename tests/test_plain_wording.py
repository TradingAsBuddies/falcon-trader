"""User-facing pages speak to traders, not to whoever deployed the stack."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "src" / "falcon_trader"


def test_login_page_does_not_name_the_environment_variable():
    src = (ROOT / "auth.py").read_text()
    start = src.index('<form method="post" action="/login">')
    form = src[start:src.index("</form>", start)]
    assert "FALCON_API_TOKEN" not in form


def test_advisor_empty_states_do_not_send_users_to_the_cli():
    assert "Run falcon-advisor" not in (ROOT / "www" / "advisor.html").read_text()
