import numpy as np

def calculate_angle(a, b, c):
    """
    Calculates the angle formed at point B by coordinates A and C.

    a, b, c → (x, y) coordinates of joints
    Returns angle in degrees (0° - 180°)
    """

    a = np.array(a)  # First point
    b = np.array(b)  # Middle point (joint)
    c = np.array(c)  # Last point

    # Calculate angle
    radians = np.arctan2(c[1] - b[1], c[0] - b[0]) - \
              np.arctan2(a[1] - b[1], a[0] - b[0])

    angle = np.abs(radians * 180.0 / np.pi)

    # Fix angles >180 (Mediapipe sometimes does this)
    if angle > 180:
        angle = 360 - angle

    return angle
