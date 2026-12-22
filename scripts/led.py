import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def fit(x, y):
    slope, bias = np.polyfit(x, y, 1)
    predicted = slope * x + bias
    r2 = 1 - np.sum((y - predicted)**2) / np.sum((y - y.mean())**2)
    return slope, bias, r2


def main():
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), layout="constrained")
    for ax, mode in zip(axes, ["current", "distance"]):
        x, y = np.loadtxt(f"configs/led_{mode}.csv", delimiter=",", skiprows=1).T
        label = "Current (mA)"
        if mode == "distance":
            x = (100 / x)**2
            label = "Inverse squared distance (1/m²)"
        slope, bias, r2 = fit(x, y)
        print(mode, slope, bias, r2)
        ax.scatter(x, y)
        ax.plot(x, slope*x + bias, color="coral")
        ax.set(xlabel=label, ylabel="Illuminance (lx)", title=f"R² = {r2:.5f}")
    fig.savefig("results/led.png", dpi=160)


if __name__ == "__main__":
    main()
