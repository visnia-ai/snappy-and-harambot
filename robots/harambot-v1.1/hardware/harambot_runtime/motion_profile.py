"""Time a supported pose change with zero velocity and acceleration at both ends."""

import math

POSITION_MAX_SPEED = math.radians(25.0)
POSITION_MAX_ACCELERATION = math.radians(90.0)


def minimum_jerk(progress: float) -> float:
    """Interpolation weight for a progress value in [0, 1]."""
    return progress**3 * (10.0 + progress * (-15.0 + 6.0 * progress))


def position_seconds(distance: float, max_speed: float) -> float:
    # Peaks of the first and second derivatives of minimum_jerk on [0, 1].
    speed_time = 1.875 * distance / max_speed
    acceleration_time = math.sqrt(10.0 * distance / (math.sqrt(3.0) * POSITION_MAX_ACCELERATION))
    return max(speed_time, acceleration_time)
