import safe_guard_api


def test_version_is_set() -> None:
    assert safe_guard_api.__version__ == "0.1.0"
