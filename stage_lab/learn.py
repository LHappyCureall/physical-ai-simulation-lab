"""V75 model weights use the V71 value, policy and joint-pass heads."""
from pathlib import Path

from cycle_lab.learn import SHAPES, features, forward, infer, load, predict, sigmoid

ROOT = Path(__file__).resolve().parents[1]/'reference/stage'
