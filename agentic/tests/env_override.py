"""Set environment variables for one unittest case and put the old values back afterwards."""
from __future__ import annotations

import os
import unittest


def set_env(case: unittest.TestCase, values: dict[str, str]) -> None:
    for name, value in values.items():
        case.addCleanup(_restore, name, os.environ.get(name))
        os.environ[name] = value


def _restore(name: str, value: str | None) -> None:
    if value is None:
        os.environ.pop(name, None)
    else:
        os.environ[name] = value
