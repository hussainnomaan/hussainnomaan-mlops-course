import numpy as np

def paired_diff(challenger_p, champion_p, y):
    d = (challenger_p - y) ** 2 - (champion_p - y) ** 2
    se = d.std(ddof=1) / np.sqrt(len(d))
    return float(d.mean()), float(d.mean() - 1.96 * se), float(d.mean() + 1.96 * se)
