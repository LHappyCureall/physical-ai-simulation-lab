"""V79 keeps the V75 value, policy and joint-pass inference interface."""
from pathlib import Path

from stage_lab.learn import SHAPES, features, forward, infer, load, predict, sigmoid

ROOT = Path(__file__).resolve().parents[1]/'reference/drive'
