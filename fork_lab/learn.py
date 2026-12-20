"""Keep the V63 three-head inference interface for the V67 branch updates."""
from pathlib import Path

from clearance_lab.learn import SHAPES, features, forward, infer, load, predict, sigmoid

ROOT = Path(__file__).resolve().parents[1]/'reference/fork'
