from collections import deque


def find_nearest_unexplored(environment, start):
    """Find the nearest reachable unexplored cell with one breadth-first search."""
    known_map = environment.known_map
    queue = deque([start])
    came_from = {start: None}
    directions = [(-1, 0), (1, 0), (0, -1), (0, 1)]

    while queue:
        # Search one distance layer at a time, preserving row/column tie-breaking.
        layer_size = len(queue)
        layer = [queue.popleft() for _ in range(layer_size)]
        unexplored = [position for position in layer if known_map[position] == 0]
        if unexplored:
            target = min(unexplored)
            path = []
            current = target
            while current is not None:
                path.append(current)
                current = came_from[current]
            path.reverse()
            return target, path

        for row, col in layer:
            for row_delta, col_delta in directions:
                neighbor = (row + row_delta, col + col_delta)
                nr, nc = neighbor
                if not (0 <= nr < environment.size and 0 <= nc < environment.size):
                    continue
                if environment.grid[neighbor] == 1 or neighbor in came_from:
                    continue
                came_from[neighbor] = (row, col)
                queue.append(neighbor)

    return None, None
