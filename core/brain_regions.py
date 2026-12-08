import numpy as np


def analyze_brain_regions(heatmap):

    h, w, _ = heatmap.shape

    gray = np.mean(heatmap, axis=2)

    regions = {
        "Frontal": gray[:, :w//4],
        "Temporal": gray[:, w//4:w//2],
        "Central": gray[:, w//2:(3*w)//4],
        "Occipital": gray[:, (3*w)//4:]
    }

    scores = {}

    total = 0

    for name, region in regions.items():
        score = np.sum(region)
        scores[name] = score
        total += score

    for k in scores:
        scores[k] = float(scores[k] / total)

    return scores