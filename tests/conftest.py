import os

import pytest

from agrigee_lite.ee_utils import ee_quick_start

# Environment variables ee_quick_start() knows how to authenticate from.
_EE_CREDENTIAL_VARS = ("GEE_KEY", "GEE_KEY_MULTIPLE_ACCOUNTS")


def _has_ee_credentials() -> bool:
    return any(os.environ.get(var) for var in _EE_CREDENTIAL_VARS)


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Skip tests marked ``integration`` when no Earth Engine credentials are configured.

    Offline tests still run everywhere (including CI without secrets); set GEE_KEY to run the
    integration tests as well.
    """
    if _has_ee_credentials():
        return

    skip_integration = pytest.mark.skip(reason="needs Earth Engine credentials (set GEE_KEY)")
    for item in items:
        if "integration" in item.keywords:
            item.add_marker(skip_integration)


@pytest.fixture(scope="session", autouse=True)
def ee_auth() -> None:
    if _has_ee_credentials():
        ee_quick_start()
