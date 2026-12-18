"""Chapter 7: dot product and cosine similarity. Run: python ch07_math/cosine.py"""
import numpy as np


def cosine(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


if __name__ == "__main__":
    print(round(cosine([0.9, 0.1, 0.3], [0.8, 0.2, 0.25]), 3))   # close to 1: similar
    print(round(cosine([1, 0], [0, 1]), 3))                       # 0: unrelated
    print(round(cosine([1, 0], [-1, 0]), 3))                      # -1: opposite
