"""How far the law with fewer nodes is from the log-normal: the evidence of a pull and the effect's posterior mean and variance, against a grid of 2,001 nodes out to 9 widths.

    python -m trial.nodes"""
import numpy as np

WIDTHS, CENTRES, PULLS = (0.3, 0.7, 1.0, 1.5, 2.0, 3.0, 4.2), np.arange(-12.0, 6.1, 0.25), np.array([0.0, 0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 10.0, 30.0])


def of(spread, width):
    """[centres, pulls]: log evidence beside a pull of no effect, posterior mean and variance, in standard errors; and the same with 99 % of the records at a hundredth of the middle's variance."""
    shares = np.exp(-0.5 * spread**2)
    shares = np.log(shares / shares.sum())
    said = []
    for acting in (1.0, 0.01):
        logs, places = shares + np.log(acting), width * spread
        if acting < 1.0:
            logs, places = np.append(logs, np.log(1.0 - acting)), np.append(places, np.log(0.01))
        y = CENTRES[:, None, None] + places
        share = 1.0 / (1.0 + np.exp(-y))
        height = logs - 0.5 * np.logaddexp(0.0, y) + 0.5 * share * np.square(PULLS)[None, :, None]
        top = height.max(axis=2, keepdims=True)
        chance = np.exp(height - top)
        whole = chance.sum(axis=2)
        chance /= whole[:, :, None]
        mean = PULLS * (chance * share).sum(axis=2)
        said.append((np.log(whole) + top[:, :, 0], mean, (chance * share).sum(axis=2) + (chance * np.square(PULLS[None, :, None] * share)).sum(axis=2) - mean**2))
    return said


def main():
    grids = {"19 to 4.5": np.arange(-4.5, 4.51, 0.5), "15 to 4.5": np.linspace(-4.5, 4.5, 15), "15 to 4.2": np.linspace(-4.2, 4.2, 15), "15 to 4": np.linspace(-4.0, 4.0, 15), "2001 to 4.5": np.linspace(-4.5, 4.5, 2001)}
    for width in WIDTHS:
        right = of(np.linspace(-9.0, 9.0, 2001), width)
        for name, grid in grids.items():
            line = []
            for kind, (log, mean, variance), (log_right, mean_right, variance_right) in zip(("all act", "1 % act"), of(grid, width), right):
                line.append(f"{kind}: log evidence {np.abs(log - log_right).max():.1e}, mean {(np.abs(mean - mean_right) / np.sqrt(variance_right)).max():.1e} posterior sd, variance {np.abs(variance / variance_right - 1.0).max():.1e}")
            print(f"NODES width {width}, {name}: {'; '.join(line)}", flush=True)


if __name__ == "__main__":
    main()
