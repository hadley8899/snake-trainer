from __future__ import annotations

import matplotlib.pyplot as plt
try:
    from IPython import display
except ImportError:  # pragma: no cover - optional in plain script mode.
    display = None


def plot(scores, mean_scores):
    plt.ion()
    if display is not None:
        display.clear_output(wait=True)
        display.display(plt.gcf())
    plt.clf()
    plt.title("Training...")
    plt.xlabel("Number of Games")
    plt.ylabel("Score")
    plt.plot(scores, label="Score")
    plt.plot(mean_scores, label="Mean Score")
    plt.ylim(ymin=0)
    plt.text(len(scores) - 1, scores[-1], str(scores[-1]))
    plt.text(len(mean_scores) - 1, mean_scores[-1], str(round(mean_scores[-1], 2)))
    plt.legend()
    plt.show(block=False)
    plt.pause(0.1)
