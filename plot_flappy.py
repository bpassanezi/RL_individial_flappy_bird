import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_values_flappybird(v_data, title="Value Function Heatmap", output_path=None):
    # Convert dict to DataFrame
    df = pd.DataFrame([{"x": k[0], "y": k[1], "v": v} for k, v in v_data.items()])

    # Pivot to create a grid
    pivot_df = df.pivot(index="y", columns="x", values="v")

    # Sort index so y increases upwards in the plot
    pivot_df = pivot_df.sort_index(ascending=False)

    plt.imshow(pivot_df, aspect="auto", interpolation="nearest", cmap="viridis")
    plt.colorbar(label="Value $V(s)$")

    # Set ticks
    plt.xticks(np.arange(len(pivot_df.columns)), pivot_df.columns)
    plt.yticks(np.arange(len(pivot_df.index)), pivot_df.index)

    plt.xlabel("Horizontal Distance to Pipe ($x$)")
    plt.ylabel("Vertical Distance to Pipe Gap ($y$)")
    plt.title(title)

    if output_path:
        plt.savefig(output_path)
        print(f"Value function heatmap saved to {output_path}")

    plt.show()


def plot_policy_flappybird(
    policy_data, title="Policy function heatmap", output_path=None
):
    # Converting dictionary to a DataFrame
    df_policy = pd.DataFrame(
        [{"x": k[0], "y": k[1], "action": v} for k, v in policy_data.items()]
    )

    # Create a pivot table for the heatmap
    # We handle the case where we might have only one action type in the subset
    pivot_policy = df_policy.pivot(index="y", columns="x", values="action")

    # Sort y-axis descending so higher y values are at the top
    pivot_policy = pivot_policy.sort_index(ascending=False)

    # Plotting
    fig = plt.figure(figsize=(6, 6))
    im = plt.imshow(pivot_policy, aspect="auto", interpolation="nearest")

    # Add gridlines to see cells clearly
    plt.grid(which="both", color="gray", linestyle="-", linewidth=0.5)

    # Setting ticks
    plt.xticks(np.arange(len(pivot_policy.columns)), pivot_policy.columns)
    plt.yticks(np.arange(len(pivot_policy.index)), pivot_policy.index)

    plt.xlabel("Horizontal Distance ($x$)")
    plt.ylabel("Vertical Distance ($y$)")
    plt.title(title)

    # Add a legend-like colorbar
    cbar = plt.colorbar(im, ticks=[0.25, 0.75])
    cbar.ax.set_yticklabels(["Stay (0)", "Flap (1)"])

    if output_path:
        plt.savefig(output_path)
        print(f"Value function heatmap saved to {output_path}")
    fig.show()


def plot_learning_curves(
    histories, labels, window=50, title="Learning Curves", output_path=None
):
    plt.figure(figsize=(6, 4))

    # Calculate moving averages
    def moving_average(data, w):
        return np.convolve(data, np.ones(w), "valid") / w

    for history, label in zip(histories, labels):
        if len(history) >= window:
            smooth = moving_average(history, window)
            plt.plot(smooth, label=label)
        else:
            plt.plot(history, label=label)

    plt.xlabel("Episodes")
    plt.ylabel("Total Reward")
    plt.legend()
    plt.title(title)

    if output_path:
        plt.savefig(output_path)
        print(f"Learning curves saved to {output_path}")
    plt.show()
