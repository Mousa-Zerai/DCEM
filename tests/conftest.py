"""Shared test setup: isolated cache, and fast skipping of network tests when offline."""

import socket

import pytest

OPEN_METEO = ("archive-api.open-meteo.com", 443)


@pytest.fixture(autouse=True)
def _isolated_cache(tmp_path_factory, monkeypatch, request):
    """Offline tests use an empty cache; network tests keep the user's cache."""
    if "network" not in request.keywords:
        monkeypatch.setenv("DCEM_CACHE_DIR", str(tmp_path_factory.mktemp("dcem_cache")))


def _online(timeout: float = 3.0) -> bool:
    try:
        with socket.create_connection(OPEN_METEO, timeout=timeout):
            return True
    except OSError:
        return False


def pytest_collection_modifyitems(config, items):
    network = [it for it in items if "network" in it.keywords]
    if network and not _online():
        skip = pytest.mark.skip(reason="Open-Meteo not reachable (offline)")
        for it in network:
            it.add_marker(skip)
