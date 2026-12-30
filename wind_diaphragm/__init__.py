"""Isolated deterministic engineering solver for `wind-diaphragm-shear`."""

from .deliverables import build_submission_zip
from .solver import solve_design

__all__ = ["build_submission_zip", "solve_design"]
