"""Shared SI dimensions. Identity colour does not encode contact properties."""
import numpy as np

FPS, HZ, FRAMES = 30, 240, 120
LIMIT = np.array([.28, .15])
SHAPES = np.array([[1,.036,.023],[0,.029,.029],[1,.028,.028],[0,.025,.025]])
COLORS = np.array([[1.,.72,.015],[.95,.045,.025],[.025,.74,.09],[.48,.04,.88]])
MATERIALS = np.array([[.12,.06,.92],[.18,.23,.72],[.24,.40,.48]])
