"""Signed-in test clients of the web application (every route is behind the sign-in: ``web/access.py``)."""
from fastapi.testclient import TestClient

from data_engine.accounts import Accounts
from data_engine.web import app as web_app
from data_engine.web.access import HEADER, HEADER_VALUE

PASSWORD = "a test password"  # test accounts only, in a temporary directory


def client_for(site, name: str = "admin", role: str = "admin", **more) -> TestClient:
    """A client signed in as ``name`` (created with ``role`` when it does not exist yet)."""
    with Accounts(site.data_root) as book:
        if book.user(name) is None:
            book.add_user(name, PASSWORD, role, **more)
    client = TestClient(web_app.create_app(site), headers={HEADER: HEADER_VALUE})
    assert client.post("/api/login", json={"name": name, "password": PASSWORD}).status_code == 200
    return client


def admin_client(site) -> TestClient:
    return client_for(site)
