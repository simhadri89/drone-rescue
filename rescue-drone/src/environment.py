import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

class Environment:
    def __init__(self, size=20):
        self.size = size

        # Actual environment: 0 = empty, 1 = obstacle
        self.grid = np.zeros((size, size), dtype=int)
        # Drone's known map:
        # 0 = unexplored, 1 = explored, 2 = obstacle
        self.known_map = np.zeros((size, size), dtype=int)
        # Starting position
        self.drone_position = (0, 0)
        # Hidden survivor locations
        self.survivors = {
            (size * 3 // 20, size * 15 // 20),
            (size // 3, size * 7 // 10),
            (size // 2, size // 2),
            (size * 7 // 10, size * 9 // 10),
            (size * 4 // 5, size * 4 // 5),
            (size * 4 // 5, size * 3 // 10),
        }
        self.detected_survivors = set()
        self.rescued_survivors = set()
        self.rescue_pending = set()
        # Place obstacles
        base_obstacles = [
            (2, 2), (2, 3), (3, 3),
            (5, 4), (5, 5), (7, 2), (7, 7),
            (6, 11), (6, 12), (8, 12),
            (10, 5), (10, 6), (11, 6),
            (12, 14), (13, 14), (13, 15),
            (15, 4), (16, 4), (17, 10), (17, 11), (18, 11)
        ]
        obstacles = {
            (row * size // 20, col * size // 20)
            for row, col in base_obstacles
            if row * size // 20 < size and col * size // 20 < size
        }
        for row, col in obstacles:
            self.grid[row, col] = 1
            self.known_map[row, col] = 2

    def observe(self, detect_survivors=True):
        self.known_map[self.drone_position] = 1

        if detect_survivors and self.drone_position in self.survivors:
            print(f"Survivor detected at {self.drone_position}!")

            self.survivors.remove(self.drone_position)
            self.detected_survivors.add(self.drone_position)

            return True

        return False

    def record_visual_detection(self, position):
        """Record a survivor location supplied by the vision pipeline."""
        row, col = position
        if not (0 <= row < self.size and 0 <= col < self.size):
            raise ValueError(f"Detection outside the grid: {position}")

        if (row, col) in self.detected_survivors:
            return False
        self.detected_survivors.add((row, col))
        self.survivors.discard((row, col))
        if self.grid[row, col] == 0:
            self.known_map[row, col] = 1
        return True

    def display(self, path=None):
        """Display the drone's known map and optional planned path."""
        visual = self.known_map.copy()
        colors = ["purple", "teal", "gold"]
        cmap = ListedColormap(colors)
        fig, ax = plt.subplots(figsize=(8, 8))
        ax.imshow(visual, cmap=cmap, vmin=0, vmax=2)
        # Draw planned path
        if path:
            rows = [position[0] for position in path]
            cols = [position[1] for position in path]
            ax.plot(
                cols, rows,
                color="white",
                linewidth=2,
                marker="o",
                markersize=4,
                label="Planned Path"
            )
        # Draw drone position
        row, col = self.drone_position
        ax.scatter(
            col, row,
            color="red",
            s=150,
            edgecolors="white",
            label="Drone",
            zorder=3
        )
        if self.detected_survivors:
            detected_rows = [p[0] for p in self.detected_survivors]
            detected_cols = [p[1] for p in self.detected_survivors]
            ax.scatter(
                detected_cols, detected_rows,
                color="lime", marker="*", s=250,
                label="Detected Survivor", zorder=4
            )
        # Configure grid
        ax.set_xticks(range(self.size))
        ax.set_yticks(range(self.size))
        ax.set_xticks(np.arange(-0.5, self.size, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, self.size, 1), minor=True)
        ax.grid(
            which="minor",
            color="white",
            linestyle="-",
            linewidth=1
        )
        # Legend
        legend_items = [
            Patch(facecolor="purple", label="Unexplored Area"),
            Patch(facecolor="teal", label="Explored Area"),
            Patch(facecolor="gold", label="Obstacle")
        ]
        if path:
            legend_items.append(
                Patch(facecolor="white", label="Planned Path")
            )
        legend_items.append(
            Patch(facecolor="red", label="Drone Position")
        )
        if self.detected_survivors:
            legend_items.append(
                Patch(facecolor="lime", label="Detected Survivor")
            )
        ax.legend(
            handles=legend_items,
            loc="upper left",
            bbox_to_anchor=(1.02, 1)
        )
        ax.set_title("Search and Rescue Environment")
        plt.tight_layout()
        plt.show()
