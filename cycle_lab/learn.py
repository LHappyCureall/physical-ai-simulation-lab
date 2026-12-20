"""V71 preserves the V67 three-output checkpoint and inference API."""
from pathlib import Path

from clearance_lab.learn import SHAPES, features, forward, infer, load, predict, sigmoid

ROOT = Path(__file__).resolve().parents[1]/'reference/cycle'
