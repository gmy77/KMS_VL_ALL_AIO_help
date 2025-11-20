# FITS Viewer - ESA Style

Professional FITS file viewer implementing imaging techniques used by the European Space Agency (ESA), Hubble Space Telescope, and James Webb Space Telescope for creating stunning astronomical images.

## Features

### Stretch Functions (ESA Techniques)
- **Asinh**: Standard ESA/Hubble technique for wide dynamic range (stars + faint nebulae)
- **Logarithmic**: Excellent for faint extended emission
- **Square Root**: Moderate enhancement
- **Linear**: Direct pixel mapping
- **Power**: Adjustable power law
- **Histogram Equalization**: Maximum contrast enhancement

### Color Maps
- **Hubble**: Classic HST false-color palette
- **JWST**: James Webb infrared-style warm tones
- **Planck**: ESA Planck CMB palette
- **Nebula**: Optimized for nebulae visualization
- **Heat**: Intensity-focused heat map
- Plus standard scientific colormaps (viridis, inferno, plasma, grayscale)

### Interval Scaling
- **ZScale**: Automatic optimal scaling (IRAF algorithm)
- **Min-Max**: Full range mapping
- **Percentile**: Custom percentile clipping

### Export Options
- High-resolution PNG (8-bit RGB)
- 16-bit TIFF for maximum quality

## Installation

```bash
# Install dependencies
pip install -r requirements.txt

# Or install individually
pip install astropy matplotlib numpy Pillow
```

## Usage

```bash
# Run the viewer
python fits_viewer.py
```

1. Click "Open FITS" to load a file
2. Adjust stretch function and parameters
3. Select color map
4. Export as PNG or TIFF

## Sample FITS Files

Download sample FITS from:
- [ESA Hubble Archive](https://hla.stsci.edu/)
- [JWST Archive (MAST)](https://mast.stsci.edu/portal/Mashup/Clients/Mast/Portal.html)
- [ESO Archive](http://archive.eso.org/)

## Technical Notes

The viewer uses:
- `astropy.visualization` for professional stretch algorithms
- Custom LinearSegmentedColormaps matching ESA palettes
- Proper FITS header parsing for metadata display
- Origin='lower' for correct astronomical orientation

## License

MIT License
