#!/usr/bin/env python3
"""
Keyboard Layout Optimization via Simulated Annealing
(Object-Oriented Refactored Version – Same Logic, Different Structure)
"""

import os
import math
import time
import random
from dataclasses import dataclass
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt  # type: ignore

Point = Tuple[float, float]
Layout = Dict[str, Point]


@dataclass
class AnnealParams:
    iterations: int = 50000
    startTemp: float = 1.0
    decay: float = 0.999
    step: int = 1


class KeyboardOptimizer:
    def __init__(self, text: str, chars: str, rng: random.Random):
        self.text = self.preprocessText(text, chars)
        self.allowed = chars
        self.rng = rng
        self.initialLayout = self.qwertyLayout(chars)

    # ---------------- Layout Helpers ---------------- #
    def qwertyLayout(self, chars: str) -> Layout:
        """Return initial QWERTY-based layout."""
        row0, row1, row2 = "qwertyuiop", "asdfghjkl", "zxcvbnm"
        coords: Layout = {}
        for i, c in enumerate(row0):
            coords[c] = (float(i), 0.0)
        for i, c in enumerate(row1):
            coords[c] = (0.5 + float(i), 1.0)
        for i, c in enumerate(row2):
            coords[c] = (1.0 + float(i), 2.0)
        coords[" "] = (4.5, 3.0)
        fallback = coords[" "]
        for ch in chars:
            coords.setdefault(ch, fallback)
        return coords

    def preprocessText(self, text: str, chars: str) -> str:
        """Lowercase and map non-allowed characters to space."""
        text = text.lower()
        return "".join(ch if ch in chars else " " for ch in text)

    # ---------------- Cost + Moves ---------------- #
    def layoutCost(self, layout: Layout) -> float:
        """Total Euclidean distance traveled across text."""
        cost = 0.0
        for i in range(len(self.text) - 1):
            x1, y1 = layout[self.text[i]]
            x2, y2 = layout[self.text[i + 1]]
            cost += math.dist((x1, y1), (x2, y2))
        return cost

    def swapRandomKeys(self, layout: Layout) -> Layout:
        """Produce a neighbor layout by swapping two random keys."""
        keys = list(layout.keys())
        a, b = self.rng.sample(keys, 2)
        newLayout = layout.copy()
        newLayout[a], newLayout[b] = newLayout[b], newLayout[a]
        return newLayout

    # ---------------- Optimization ---------------- #
    def anneal(self, params: AnnealParams) -> Tuple[Layout, float, List[float], List[float]]:
        """Simulated annealing optimization."""
        current = self.initialLayout.copy()
        best = current.copy()

        currCost = self.layoutCost(current)
        bestCost = currCost

        T = params.startTemp
        bestHistory, currHistory = [], []

        for i in range(params.iterations):
            candidate = self.swapRandomKeys(current)
            candCost = self.layoutCost(candidate)
            delta = candCost - currCost

            if candCost < currCost or self.rng.random() < math.exp(-delta / T):
                current, currCost = candidate, candCost

            if currCost < bestCost:
                best, bestCost = current.copy(), currCost

            if (i + 1) % params.step == 0:
                T *= params.decay

            bestHistory.append(bestCost)
            currHistory.append(currCost)

        return best, bestCost, bestHistory, currHistory

    # ---------------- Plotting ---------------- #
    def plotResults(self, layout: Layout, bestTrace: List[float], currTrace: List[float]) -> None:
        """Generate and save plots of cost trace and final layout."""
        outDir = "."

        # Cost trace
        plt.figure(figsize=(6, 3))
        plt.plot(bestTrace, label="Best")
        plt.plot(currTrace, label="Current", alpha=0.7)
        plt.xlabel("Iteration")
        plt.ylabel("Cost")
        plt.title("Annealing Progress")
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(outDir, "cost_trace.png"), dpi=150)
        plt.close()

        # Final layout
        xs, ys, labels = zip(*[(x, y, ch) for ch, (x, y) in layout.items()])
        plt.figure(figsize=(6, 3))
        plt.scatter(xs, ys, s=250, c="#1f77b4")
        for x, y, ch in zip(xs, ys, labels):
            plt.text(x, y, ch, ha="center", va="center", color="white", fontsize=9,
                     bbox=dict(boxstyle="round,pad=0.15", fc="#1f77b4", ec="none", alpha=0.9))
        plt.gca().invert_yaxis()
        plt.title("Optimized Keyboard Layout")
        plt.axis("equal")
        plt.tight_layout()
        plt.savefig(os.path.join(outDir, "layout.png"), dpi=150)
        plt.close()


# ---------------- Main Runner ---------------- #
def loadText(filename: str | None) -> str:
    if filename and os.path.exists(filename):
        with open(filename, "r", encoding="utf-8") as f:
            return f.read()
    return "the quick brown fox jumps over the lazy dog\nAPL is the best course ever\n"


def main(filename: str | None = None) -> None:
    rng = random.Random(99)
    chars = "abcdefghijklmnopqrstuvwxyz "
    text = loadText(filename)

    optimizer = KeyboardOptimizer(text, chars, rng)

    baseline = optimizer.layoutCost(optimizer.initialLayout)
    print(f"Baseline (QWERTY) cost: {baseline:.4f}")

    params = AnnealParams()
    start = time.time()
    bestLayout, bestCost, bestHist, currHist = optimizer.anneal(params)
    duration = time.time() - start

    print(f"Optimized cost: {bestCost:.4f}  (improvement {baseline - bestCost:.4f})")
    print(f"Runtime: {duration:.2f}s over {params.iterations} iterations")

    optimizer.plotResults(bestLayout, bestHist, currHist)


if __name__ == "__main__":
    main()
