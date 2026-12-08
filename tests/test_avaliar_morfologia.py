import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import avaliar_morfologia as am  # noqa: E402


def test_buracos():
    m = np.zeros((50, 50), np.uint8)
    m[10:30, 10:40] = 255
    assert am.buracos(m) == 0
    m[15:17, 20:22] = 0                    # buraco de 4 px
    m[20, 30] = 0                          # e outro de 1 px
    assert am.buracos(m) == 5
    m[10:12, 12:14] = 0                    # recorte na borda não é buraco
    assert am.buracos(m) == 5
