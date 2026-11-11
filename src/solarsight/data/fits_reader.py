"""Read solar FITS observations."""

from astropy.io import fits


def read_fits(path):
    """Return image data and FITS header."""
    with fits.open(path, memmap=True) as hdul:
        data = hdul[0].data
        header = hdul[0].header.copy()

    return data, header
