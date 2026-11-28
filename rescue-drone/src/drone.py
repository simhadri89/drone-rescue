class Drone:

    def __init__(self, environment, camera_observer=None):
        self.environment = environment
        self.position = environment.drone_position
        self.camera_observer = camera_observer

        self.steps = 0
        self.survivors_found = len(environment.detected_survivors)
        self.survivors_rescued = len(environment.rescued_survivors)

        self.path_history = [self.position]
        self.movement_history = []

        if self.camera_observer is not None:
            self._scan_camera_view()
        self._start_rescue_if_at_detected_location()

        # Save the initial state
        self.save_state()

    def _scan_camera_view(self):
        """Record any new detections from the optional camera callback."""
        for position, confidence in self.camera_observer(self.position):
            if self.environment.record_visual_detection(position):
                self.survivors_found += 1
                print(
                    f"Camera detected a survivor at {position} "
                    f"(confidence={confidence:.2f})"
                )

    def _start_rescue_if_at_detected_location(self):
        if (
            self.position in self.environment.detected_survivors
            and self.position not in self.environment.rescued_survivors
            and self.position not in self.environment.rescue_pending
        ):
            self.environment.rescue_pending.add(self.position)
            print(
                f"Rescue team dispatched to {self.position}; "
                "waiting for rescue (10 seconds). Drone continues searching."
            )

    def save_state(self):
        self.movement_history.append({
            "position": self.position,
            "known_map": self.environment.known_map.copy(),
            "detected_survivors": self.environment.detected_survivors.copy(),
            "rescued_survivors": self.environment.rescued_survivors.copy(),
            "rescue_pending": self.environment.rescue_pending.copy(),
        })

    def move_to(self, position):

        row, col = position
        current_row, current_col = self.position

        # Check whether the move is valid
        if abs(row - current_row) + abs(col - current_col) != 1:
            return False

        # Check boundaries
        if not (0 <= row < self.environment.size and
                0 <= col < self.environment.size):
            return False

        # Check obstacles
        if self.environment.grid[row, col] == 1:
            return False

        # Move drone
        self.position = position
        self.environment.drone_position = position

        self.steps += 1
        self.path_history.append(position)

        # Observe the new location
        if self.camera_observer is None:
            if self.environment.observe():
                self.survivors_found += 1
        else:
            self.environment.observe(detect_survivors=False)
            self._scan_camera_view()
        self._start_rescue_if_at_detected_location()

        # Record the updated state
        self.save_state()

        print(f"Drone moved to {position}")

        return True

    def follow_path(self, path):

        if not path or path[0] != self.position:
            return False

        for position in path[1:]:
            if not self.move_to(position):
                return False

        print("Destination reached!")
        return True
