"""Accounts, sessions and who works on which dataset (accounts.py)."""
import pytest

from data_engine import accounts
from data_engine.accounts import AccountError, Accounts

PASSWORD = "a test password"


@pytest.fixture()
def book(tmp_path):
    with Accounts(tmp_path) as found:
        yield found


def test_a_password_is_stored_as_a_hash_and_checked(book):
    user = book.add_user("Ana", PASSWORD, "labeler", display="Ana P.", language="es")
    assert user == {**user, "name": "ana", "role": "labeler", "language": "es", "display": "Ana P.", "active": 1}
    assert "password" not in user and PASSWORD not in book.user("ana")["password"]
    assert accounts.check_password(PASSWORD, book.user("ana")["password"])
    assert not accounts.check_password(PASSWORD + "x", book.user("ana")["password"])
    assert not accounts.check_password(PASSWORD, "not a hash")
    for bad in (("ana", PASSWORD, "labeler"), ("x", PASSWORD, "labeler"), ("bo b", PASSWORD, "labeler"),
                ("bob", "short", "labeler"), ("bob", PASSWORD, "owner")):
        with pytest.raises(AccountError):
            book.add_user(*bad)
    with pytest.raises(AccountError):
        book.add_user("bob", PASSWORD, "labeler", language="fr")


def test_signing_in_gives_a_session_and_signing_out_ends_it(book):
    book.add_user("ana", PASSWORD, "labeler")
    token, user = book.sign_in("ANA ", PASSWORD)
    assert user["name"] == "ana" and book.session_user(token)["name"] == "ana"
    assert book.session_user("something else") is None and book.session_user(None) is None
    assert token not in str(book._rows("SELECT * FROM sessions")), "only a hash of the token is kept"
    assert book.session_user(token, now=book._rows("SELECT expires FROM sessions")[0]["expires"] + 1) is None
    book.sign_out(token)
    assert book.session_user(token) is None


def test_wrong_passwords_lock_the_name_for_a_while(book):
    book.add_user("ana", PASSWORD, "labeler")
    for _ in range(accounts.MAX_FAILURES):
        with pytest.raises(AccountError, match="not right"):
            book.sign_in("ana", "wrong password", now=1000.0)
    with pytest.raises(AccountError, match="too many"):
        book.sign_in("ana", PASSWORD, now=1001.0)
    with pytest.raises(AccountError, match="not right"):
        book.sign_in("nobody", PASSWORD, now=1001.0)  # the same answer for a name nobody has
    token, _ = book.sign_in("ana", PASSWORD, now=1000.0 + accounts.LOCK_SECONDS + 1)
    assert token


def test_changes_that_take_access_away_end_the_sessions(book):
    book.add_user("root", PASSWORD, "admin")
    book.add_user("ana", PASSWORD, "labeler")
    token, _ = book.sign_in("ana", PASSWORD)
    book.update_user("ana", language="es")
    assert book.session_user(token)["language"] == "es"
    book.update_user("ana", active=False)
    assert book.session_user(token) is None
    with pytest.raises(AccountError, match="not right"):
        book.sign_in("ana", PASSWORD)
    with pytest.raises(AccountError, match="only active admin"):
        book.update_user("root", active=False)
    with pytest.raises(AccountError, match="only active admin"):
        book.update_user("root", role="labeler")


def test_one_dataset_in_a_labelers_hands(book):
    book.add_user("root", PASSWORD, "admin")
    ana, vera = book.add_user("ana", PASSWORD, "labeler"), book.add_user("vera", PASSWORD, "validator")
    assert book.assignment("a")["stage"] == "setup" and not book.datasets_of(ana)
    with pytest.raises(AccountError, match="needs a labeler"):
        book.assign("a", by="root", stage="people")
    with pytest.raises(AccountError, match="not a validator"):
        book.assign("a", by="root", validator="ana")
    book.assign("a", by="root", stage="people", labeler="ana", validator="vera")
    assert book.in_hand(ana["id"]) == ["a"] and [row["dataset_id"] for row in book.datasets_of(ana)] == ["a"]
    with pytest.raises(AccountError, match="one dataset per person"):
        book.assign("b", by="root", stage="people", labeler="ana")
    # while the first waits for the engine the labeler takes the next one; the first cannot come back meanwhile
    book.assign("a", by="ana", stage="engine")
    book.assign("b", by="root", stage="people", labeler="ana")
    with pytest.raises(AccountError, match="one dataset per person"):
        book.assign("a", by="server", stage="questions")
    book.assign("b", by="ana", stage="engine")
    assert book.assign("a", by="server", stage="questions")["stage"] == "questions"
    assert not book.datasets_of(vera), "a validator sees a dataset from its final check on"
    book.assign("a", by="ana", stage="check")
    assert [row["as"] for row in book.datasets_of(vera)] == ["validator"]
    assert [entry["by"] for entry in book.assignment("a")["history"]] == ["root", "ana", "server", "ana"]


def test_which_task_types_a_user_is_offered(book):
    every = ["operator_decision", "calibration_review", "answer_conflict", "cluster", "continuity", "reidentify", "audit"]
    root = book.add_user("root", PASSWORD, "admin")
    ana, vera = book.add_user("ana", PASSWORD, "labeler"), book.add_user("vera", PASSWORD, "validator")
    row = book.assign("a", by="root", stage="people", labeler="ana", validator="vera")
    assert accounts.task_types(root, row, every) == every
    assert accounts.task_types(ana, row, every) == ["cluster"], "the other questions are held until the people are built"
    assert accounts.task_types(vera, row, every) == [] and not accounts.may_see(vera, row)
    row = book.assign("a", by="root", stage="questions")
    assert accounts.task_types(ana, row, every) == ["cluster", "continuity", "reidentify"]
    row = book.assign("a", by="root", stage="check")
    assert accounts.task_types(ana, row, every) == [] and accounts.may_see(ana, row), "theirs to look at, not to work on"
    assert accounts.task_types(vera, row, every) == ["answer_conflict", "cluster", "continuity", "reidentify", "audit"]
    row = book.assign("a", by="root", stage="setup")
    assert not accounts.may_see(ana, row) and accounts.may_see(root, row)
