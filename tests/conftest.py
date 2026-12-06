"""Shared pytest fixtures so fresh CI runners auto-download Stanza models once and reuse across tests."""

from __future__ import annotations

import pytest

from flash_l2sca import FlashL2SCA


@pytest.fixture(scope="session")
def cpu_engine() -> FlashL2SCA:
    """Session-scoped CPU engine (`auto_download=True` so fresh clones & CI never fail)."""
    return FlashL2SCA(device="cpu", batch_size=32, auto_download=True)
