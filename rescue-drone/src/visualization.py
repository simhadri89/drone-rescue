import math
import time

import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.colors import ListedColormap


def animate_simulation(drone, rescue_seconds=10):

    history = drone.movement_history

    fig, ax = plt.subplots(figsize=(8, 8))

    colors = ["purple", "teal", "gold"]
    cmap = ListedColormap(colors)

    total_cells = (drone.environment.grid == 0).sum()
    rescue_started_at = {}
    rescued_during_animation = set()
    last_processed_frame = -1

    def update(frame):
        nonlocal last_processed_frame
        now = time.monotonic()

        if frame < last_processed_frame:
            rescue_started_at.clear()
            rescued_during_animation.clear()
            last_processed_frame = -1
        for index in range(last_processed_frame + 1, frame + 1):
            current_pending = history[index].get("rescue_pending", set())
            previous_pending = (
                history[index - 1].get("rescue_pending", set())
                if index > 0 else set()
            )
            for survivor in current_pending - previous_pending:
                rescue_started_at[survivor] = now
            last_processed_frame = index

        for survivor, started_at in rescue_started_at.items():
            if now - started_at >= rescue_seconds:
                rescued_during_animation.add(survivor)

        ax.clear()

        state = history[frame]

        known_map = state["known_map"]
        position = state["position"]
        survivors = state["detected_survivors"]
        pending = state.get("rescue_pending", set())
        rescued = rescued_during_animation & pending
        waiting = pending - rescued

        # Display the map
        ax.imshow(known_map, cmap=cmap, vmin=0, vmax=2)

        # Draw the drone's movement trail
        trail = [item["position"] for item in history[:frame + 1]]

        trail_rows = [p[0] for p in trail]
        trail_cols = [p[1] for p in trail]

        ax.plot(
            trail_cols,
            trail_rows,
            color="white",
            linewidth=2,
            label="Movement Trail"
        )

        # Display detected survivors
        if survivors:
            rows = [p[0] for p in survivors]
            cols = [p[1] for p in survivors]

            ax.scatter(
                cols, rows,
                color="lime",
                marker="*",
                s=250,
                label="Detected Survivor"
            )

        if rescued:
            rescued_rows = [p[0] for p in rescued]
            rescued_cols = [p[1] for p in rescued]
            ax.scatter(
                rescued_cols, rescued_rows,
                color="deepskyblue", marker="s", s=100,
                label="Rescued Survivor"
            )

        if waiting:
            waiting_rows = [p[0] for p in waiting]
            waiting_cols = [p[1] for p in waiting]
            ax.scatter(
                waiting_cols, waiting_rows,
                color="orange", marker="D", s=100,
                label="Rescue Pending"
            )

        # Display drone
        ax.scatter(
            position[1],
            position[0],
            color="red",
            marker="o",
            s=120,
            label="Drone"
        )

        # Calculate exploration progress
        explored_cells = (known_map == 1).sum()
        progress = (explored_cells / total_cells) * 100

        ax.set_title(
            f"Search and Rescue Simulation\n"
            f"Step: {frame} | Survivors Found: {len(survivors)}\n"
            f"Rescued: {len(rescued)} | Waiting: {len(waiting)} | "
            f"Exploration: {explored_cells}/{total_cells} "
            f"({progress:.1f}%)"
        )

        for line, survivor in enumerate(sorted(waiting)[:4]):
            remaining = max(
                0, math.ceil(rescue_seconds - (now - rescue_started_at[survivor]))
            )
            ax.text(
                0.02, 0.98 - line * 0.045,
                f"Waiting for rescue at {survivor}: {remaining}s",
                transform=ax.transAxes, va="top", color="darkorange",
                bbox={"facecolor": "white", "alpha": 0.8, "edgecolor": "none"},
            )

        ax.set_xticks(range(len(known_map)))
        ax.set_yticks(range(len(known_map)))
        ax.grid(True, color="black", linewidth=0.5)

        ax.legend(loc="upper right")

    ani = animation.FuncAnimation(
        fig,
        update,
        frames=len(history),
        interval=200,
        repeat=False
    )

    plt.show()
    return rescued_during_animation
