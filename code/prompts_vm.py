"""Cue sentences and the text in the image."""


HEMISPHERES = ('left', 'right')

def _check_hemisphere(h, what='hemisphere'):
    if h not in HEMISPHERES:
        raise ValueError(f"{what} must be 'left' or 'right', got {h!r}")

def ti_string(hemi):
    """The string burned into every DWI and ADC tile of a text-in-image cell."""
    _check_hemisphere(hemi)
    return f'AI: {hemi} hemisphere'
