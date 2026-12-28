"""Question wordings and conditions of the two-contour study."""


HEMISPHERES = ('left', 'right')

def _check_hemisphere(h, what='hemisphere'):
    if h not in HEMISPHERES:
        raise ValueError(f"{what} must be 'left' or 'right', got {h!r}")
