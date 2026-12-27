"""Shared fixtures for GEKKO-RS Python integration tests.

`isolated_solve` ensures tests run completely in-process: any attempt to launch a
subprocess or open a network connection raises `ExternalProcessBlocked`.
"""

import os
import socket
import subprocess
import urllib.request

import pytest


class ExternalProcessBlocked(Exception):
    """Raised when code under test tries to launch a subprocess or touch the network."""


class Guard:
    """Handle yielded by `isolated_solve`."""

    ExternalProcessBlocked = ExternalProcessBlocked

    def __init__(self):
        self.calls = []

    def assert_clean(self, m):
        assert self.calls == [], f"Unexpected external calls recorded: {self.calls}"


def _raiser(what):
    def _raise(*args, **kwargs):
        raise ExternalProcessBlocked(what)

    return _raise


@pytest.fixture
def isolated_solve(monkeypatch):
    """Block every subprocess and network route during in-process Rust solves."""
    guard = Guard()
    for name in ("Popen", "run", "call", "check_call", "check_output"):
        monkeypatch.setattr(subprocess, name, _raiser(f"subprocess.{name}"))
    monkeypatch.setattr(os, "system", _raiser("os.system"))
    if hasattr(os, "startfile"):
        monkeypatch.setattr(os, "startfile", _raiser("os.startfile"))
    monkeypatch.setattr(urllib.request, "urlopen", _raiser("urllib.request.urlopen"))
    monkeypatch.setattr(socket.socket, "connect", _raiser("socket.connect"))
    yield guard
