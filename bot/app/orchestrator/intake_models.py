"""Typed coverage summary structure for orchestrator state."""

from __future__ import annotations

from typing import TypedDict


class CoverageReport(TypedDict):
    ready_for_disposition: bool
    missing_slots: list[str]
