"""Shared masks for collar fitting in Blender and its external worker."""
import numpy as np


def collar_head_authority(points):
    """Allow neck fitting while protecting the face and outer jaw."""
    x, y, z = points.T

    def taper(value, low, high):
        t = np.clip((value - low) / (high - low), 0., 1.)
        return t*t*(3.-2.*t)

    # The side of the jaw extends farther down than the center of the face.
    jaw_side = taper(abs(x), .022, .047)*taper(z, -.150, -.123)*taper(y, -.108, -.082)
    return (1-jaw_side)*(1-taper(z, -.106, -.090))
