import heapq


def heuristic(position, goal):
    """Estimate distance using Manhattan distance."""
    row1, col1 = position
    row2, col2 = goal

    return abs(row1 - row2) + abs(col1 - col2)


def astar(environment, start, goal):
    """Find a path from start to goal using A*."""

    # Priority queue: (estimated_total_cost, position)
    open_list = [(0, start)]

    # Track where each position came from
    came_from = {}

    # Cost from start to each position
    g_cost = {start: 0}

    # Positions waiting to be explored
    open_set = {start}

    directions = [
        (-1, 0),  # Up
        (1, 0),   # Down
        (0, -1),  # Left
        (0, 1)    # Right
    ]

    while open_list:
        _, current = heapq.heappop(open_list)

        if current not in open_set:
            continue

        open_set.remove(current)

        # Goal reached
        if current == goal:
            path = [current]

            while current in came_from:
                current = came_from[current]
                path.append(current)

            path.reverse()
            return path

        row, col = current

        # Explore neighboring cells
        for dr, dc in directions:
            neighbor = (row + dr, col + dc)

            nr, nc = neighbor

            # Check grid boundaries
            if not (
                0 <= nr < environment.size
                and 0 <= nc < environment.size
            ):
                continue

            # Skip obstacles
            if environment.grid[nr, nc] == 1:
                continue

            # Calculate new path cost
            tentative_g = g_cost[current] + 1

            if tentative_g < g_cost.get(neighbor, float("inf")):
                came_from[neighbor] = current
                g_cost[neighbor] = tentative_g

                f_cost = tentative_g + heuristic(neighbor, goal)

                heapq.heappush(
                    open_list,
                    (f_cost, neighbor)
                )

                open_set.add(neighbor)

    # No path found
    return None