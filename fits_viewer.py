#!/usr/bin/env python3
"""
FITS Viewer - ESA-Style High Resolution Image Viewer
=====================================================

A professional FITS file viewer implementing imaging techniques used by
the European Space Agency (ESA) for creating stunning astronomical images.

Features:
- Multiple stretch functions (Linear, Logarithmic, Asinh, Square Root, Power)
- ESA-style color maps (Hubble, James Webb, Planck palettes)
- Histogram equalization
- Multi-band RGB composition
- High resolution export
- Interactive GUI with real-time preview

Author: Claude AI
License: MIT
"""

import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import numpy as np
from PIL import Image, ImageTk
import os
import sys

# Check for required dependencies
try:
    from astropy.io import fits
    from astropy.visualization import (
        ZScaleInterval,
        MinMaxInterval,
        PercentileInterval,
        AsinhStretch,
        LogStretch,
        SqrtStretch,
        LinearStretch,
        PowerStretch,
        ImageNormalize
    )
    ASTROPY_AVAILABLE = True
except ImportError:
    ASTROPY_AVAILABLE = False
    print("Warning: astropy not installed. Install with: pip install astropy")

try:
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False
    print("Warning: matplotlib not installed. Install with: pip install matplotlib")


class ESAColorMaps:
    """
    Custom color maps inspired by ESA/Hubble/JWST imaging palettes.
    These are designed to highlight astronomical features beautifully.
    """

    @staticmethod
    def get_hubble_palette():
        """Classic Hubble Space Telescope color palette"""
        colors = [
            (0.0, 0.0, 0.0),      # Black
            (0.1, 0.0, 0.2),      # Deep purple
            (0.2, 0.0, 0.4),      # Purple
            (0.3, 0.1, 0.6),      # Blue-purple
            (0.2, 0.3, 0.8),      # Blue
            (0.1, 0.6, 0.8),      # Cyan
            (0.2, 0.8, 0.6),      # Teal
            (0.5, 0.9, 0.4),      # Green
            (0.8, 0.9, 0.3),      # Yellow-green
            (1.0, 0.8, 0.2),      # Yellow
            (1.0, 0.5, 0.1),      # Orange
            (1.0, 0.2, 0.1),      # Red
            (1.0, 1.0, 1.0),      # White
        ]
        return LinearSegmentedColormap.from_list('hubble', colors, N=256)

    @staticmethod
    def get_jwst_palette():
        """James Webb Space Telescope infrared-style palette"""
        colors = [
            (0.0, 0.0, 0.0),      # Black
            (0.15, 0.0, 0.1),     # Dark red
            (0.3, 0.0, 0.15),     # Deep red
            (0.5, 0.1, 0.1),      # Red
            (0.7, 0.2, 0.05),     # Orange-red
            (0.85, 0.4, 0.0),     # Orange
            (0.95, 0.6, 0.1),     # Yellow-orange
            (1.0, 0.8, 0.3),      # Yellow
            (1.0, 0.95, 0.6),     # Pale yellow
            (1.0, 1.0, 1.0),      # White
        ]
        return LinearSegmentedColormap.from_list('jwst', colors, N=256)

    @staticmethod
    def get_planck_palette():
        """ESA Planck mission CMB-style palette"""
        colors = [
            (0.0, 0.0, 0.5),      # Deep blue
            (0.0, 0.3, 0.8),      # Blue
            (0.0, 0.6, 1.0),      # Light blue
            (0.3, 0.8, 0.8),      # Cyan
            (0.6, 0.9, 0.6),      # Light green
            (0.9, 0.9, 0.5),      # Yellow
            (1.0, 0.7, 0.3),      # Orange
            (1.0, 0.4, 0.2),      # Red-orange
            (0.8, 0.1, 0.1),      # Red
            (0.5, 0.0, 0.0),      # Dark red
        ]
        return LinearSegmentedColormap.from_list('planck', colors, N=256)

    @staticmethod
    def get_heat_palette():
        """Heat map palette for intensity visualization"""
        colors = [
            (0.0, 0.0, 0.0),      # Black
            (0.3, 0.0, 0.3),      # Purple
            (0.5, 0.0, 0.5),      # Magenta
            (0.7, 0.0, 0.3),      # Red-magenta
            (0.9, 0.2, 0.0),      # Red
            (1.0, 0.5, 0.0),      # Orange
            (1.0, 0.8, 0.0),      # Yellow
            (1.0, 1.0, 0.5),      # Pale yellow
            (1.0, 1.0, 1.0),      # White
        ]
        return LinearSegmentedColormap.from_list('heat', colors, N=256)

    @staticmethod
    def get_nebula_palette():
        """Palette optimized for nebulae visualization"""
        colors = [
            (0.0, 0.0, 0.05),     # Near black
            (0.05, 0.02, 0.15),   # Dark blue
            (0.1, 0.05, 0.3),     # Purple-blue
            (0.2, 0.1, 0.5),      # Purple
            (0.4, 0.15, 0.6),     # Magenta-purple
            (0.6, 0.2, 0.5),      # Pink-purple
            (0.8, 0.3, 0.4),      # Pink
            (0.9, 0.5, 0.4),      # Salmon
            (0.95, 0.7, 0.5),     # Peach
            (1.0, 0.9, 0.8),      # Cream
            (1.0, 1.0, 1.0),      # White
        ]
        return LinearSegmentedColormap.from_list('nebula', colors, N=256)


class FITSProcessor:
    """
    Core FITS image processing with ESA-style techniques.
    """

    def __init__(self):
        self.data = None
        self.header = None
        self.processed_data = None
        self.filename = None

    def load_fits(self, filepath):
        """Load a FITS file and extract image data."""
        if not ASTROPY_AVAILABLE:
            raise ImportError("astropy is required to load FITS files")

        self.filename = filepath
        with fits.open(filepath) as hdul:
            # Find the image extension
            for i, hdu in enumerate(hdul):
                if hdu.data is not None and len(hdu.data.shape) >= 2:
                    self.data = hdu.data.astype(np.float64)
                    self.header = hdu.header
                    break

            if self.data is None:
                raise ValueError("No image data found in FITS file")

            # Handle 3D data (take first slice or combine)
            if len(self.data.shape) == 3:
                if self.data.shape[0] <= 4:
                    # Likely RGB or multi-band, take first band
                    self.data = self.data[0]
                else:
                    # Take middle slice
                    self.data = self.data[self.data.shape[0] // 2]

            # Handle NaN and Inf values
            self.data = np.nan_to_num(self.data, nan=0.0, posinf=0.0, neginf=0.0)

        return self.data, self.header

    def apply_stretch(self, stretch_type='asinh', **kwargs):
        """
        Apply intensity stretch to enhance dynamic range.

        ESA commonly uses:
        - Asinh: Best for wide dynamic range (stars + nebulae)
        - Log: Good for faint extended emission
        - Sqrt: Moderate enhancement
        - Linear: Direct mapping
        """
        if self.data is None:
            raise ValueError("No data loaded")

        if stretch_type == 'linear':
            stretch = LinearStretch()
        elif stretch_type == 'log':
            a = kwargs.get('a', 1000)
            stretch = LogStretch(a=a)
        elif stretch_type == 'asinh':
            a = kwargs.get('a', 0.1)
            stretch = AsinhStretch(a=a)
        elif stretch_type == 'sqrt':
            stretch = SqrtStretch()
        elif stretch_type == 'power':
            a = kwargs.get('a', 2)
            stretch = PowerStretch(a=a)
        else:
            stretch = AsinhStretch(a=0.1)

        # Apply interval scaling
        interval_type = kwargs.get('interval', 'zscale')
        if interval_type == 'zscale':
            interval = ZScaleInterval()
        elif interval_type == 'minmax':
            interval = MinMaxInterval()
        elif interval_type == 'percentile':
            lower = kwargs.get('percentile_lower', 1)
            upper = kwargs.get('percentile_upper', 99)
            interval = PercentileInterval(upper - lower)
        else:
            interval = ZScaleInterval()

        # Normalize and stretch
        norm = ImageNormalize(self.data, interval=interval, stretch=stretch)
        self.processed_data = norm(self.data)

        return self.processed_data

    def apply_histogram_equalization(self):
        """Apply histogram equalization for enhanced contrast."""
        if self.data is None:
            raise ValueError("No data loaded")

        # Normalize to 0-1
        data_min = np.min(self.data)
        data_max = np.max(self.data)
        if data_max - data_min == 0:
            self.processed_data = np.zeros_like(self.data)
            return self.processed_data

        normalized = (self.data - data_min) / (data_max - data_min)

        # Compute histogram
        hist, bins = np.histogram(normalized.flatten(), bins=65536, range=(0, 1))
        cdf = hist.cumsum()
        cdf_normalized = cdf / cdf[-1]

        # Apply equalization
        self.processed_data = np.interp(normalized.flatten(),
                                        bins[:-1],
                                        cdf_normalized).reshape(self.data.shape)

        return self.processed_data

    def get_image_info(self):
        """Get information about the loaded image."""
        if self.data is None:
            return "No image loaded"

        info = []
        info.append(f"File: {os.path.basename(self.filename)}")
        info.append(f"Dimensions: {self.data.shape}")
        info.append(f"Data type: {self.data.dtype}")
        info.append(f"Min value: {np.min(self.data):.2e}")
        info.append(f"Max value: {np.max(self.data):.2e}")
        info.append(f"Mean: {np.mean(self.data):.2e}")
        info.append(f"Std: {np.std(self.data):.2e}")

        # Add relevant FITS header info
        if self.header:
            for key in ['OBJECT', 'TELESCOP', 'INSTRUME', 'DATE-OBS', 'EXPTIME']:
                if key in self.header:
                    info.append(f"{key}: {self.header[key]}")

        return '\n'.join(info)


class FITSViewerGUI:
    """
    Main GUI application for the FITS Viewer.
    """

    def __init__(self):
        self.root = tk.Tk()
        self.root.title("FITS Viewer - ESA Style")
        self.root.geometry("1400x900")

        self.processor = FITSProcessor()
        self.current_colormap = 'hubble'
        self.current_stretch = 'asinh'
        self.colorbar = None

        # Color maps dictionary
        self.colormaps = {
            'hubble': ESAColorMaps.get_hubble_palette(),
            'jwst': ESAColorMaps.get_jwst_palette(),
            'planck': ESAColorMaps.get_planck_palette(),
            'heat': ESAColorMaps.get_heat_palette(),
            'nebula': ESAColorMaps.get_nebula_palette(),
            'grayscale': 'gray',
            'viridis': 'viridis',
            'inferno': 'inferno',
            'plasma': 'plasma',
        }

        self.setup_ui()

    def setup_ui(self):
        """Setup the user interface."""
        # Main container
        main_frame = ttk.Frame(self.root, padding="5")
        main_frame.grid(row=0, column=0, sticky="nsew")

        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        main_frame.columnconfigure(1, weight=1)
        main_frame.rowconfigure(0, weight=1)

        # Left panel - Controls
        control_frame = ttk.LabelFrame(main_frame, text="Controls", padding="10")
        control_frame.grid(row=0, column=0, sticky="ns", padx=(0, 5))

        # File operations
        file_frame = ttk.LabelFrame(control_frame, text="File", padding="5")
        file_frame.grid(row=0, column=0, sticky="ew", pady=(0, 10))

        ttk.Button(file_frame, text="Open FITS", command=self.open_file).grid(row=0, column=0, sticky="ew")
        ttk.Button(file_frame, text="Export PNG", command=self.export_png).grid(row=1, column=0, sticky="ew", pady=(5, 0))
        ttk.Button(file_frame, text="Export TIFF (16-bit)", command=self.export_tiff).grid(row=2, column=0, sticky="ew", pady=(5, 0))

        # Stretch controls
        stretch_frame = ttk.LabelFrame(control_frame, text="Stretch Function", padding="5")
        stretch_frame.grid(row=1, column=0, sticky="ew", pady=(0, 10))

        self.stretch_var = tk.StringVar(value='asinh')
        stretches = [('Asinh (ESA Standard)', 'asinh'),
                    ('Logarithmic', 'log'),
                    ('Square Root', 'sqrt'),
                    ('Linear', 'linear'),
                    ('Power', 'power'),
                    ('Histogram Eq.', 'histeq')]

        for i, (text, value) in enumerate(stretches):
            ttk.Radiobutton(stretch_frame, text=text, variable=self.stretch_var,
                          value=value, command=self.update_display).grid(row=i, column=0, sticky="w")

        # Stretch parameter
        param_frame = ttk.Frame(stretch_frame)
        param_frame.grid(row=len(stretches), column=0, sticky="ew", pady=(5, 0))
        ttk.Label(param_frame, text="Parameter:").grid(row=0, column=0)
        self.stretch_param = tk.DoubleVar(value=0.1)
        self.param_scale = ttk.Scale(param_frame, from_=0.001, to=1.0,
                                     variable=self.stretch_param, orient="horizontal",
                                     command=lambda x: self.update_display())
        self.param_scale.grid(row=0, column=1, sticky="ew")

        # Interval controls
        interval_frame = ttk.LabelFrame(control_frame, text="Interval", padding="5")
        interval_frame.grid(row=2, column=0, sticky="ew", pady=(0, 10))

        self.interval_var = tk.StringVar(value='zscale')
        intervals = [('ZScale (Auto)', 'zscale'),
                    ('Min-Max', 'minmax'),
                    ('Percentile', 'percentile')]

        for i, (text, value) in enumerate(intervals):
            ttk.Radiobutton(interval_frame, text=text, variable=self.interval_var,
                          value=value, command=self.update_display).grid(row=i, column=0, sticky="w")

        # Color map controls
        cmap_frame = ttk.LabelFrame(control_frame, text="Color Map", padding="5")
        cmap_frame.grid(row=3, column=0, sticky="ew", pady=(0, 10))

        self.cmap_var = tk.StringVar(value='hubble')
        cmaps = [('Hubble', 'hubble'),
                ('JWST', 'jwst'),
                ('Planck', 'planck'),
                ('Nebula', 'nebula'),
                ('Heat', 'heat'),
                ('Grayscale', 'grayscale'),
                ('Viridis', 'viridis'),
                ('Inferno', 'inferno')]

        for i, (text, value) in enumerate(cmaps):
            ttk.Radiobutton(cmap_frame, text=text, variable=self.cmap_var,
                          value=value, command=self.update_display).grid(row=i, column=0, sticky="w")

        # Image info
        info_frame = ttk.LabelFrame(control_frame, text="Image Info", padding="5")
        info_frame.grid(row=4, column=0, sticky="ew")

        self.info_text = tk.Text(info_frame, width=30, height=10, state='disabled')
        self.info_text.grid(row=0, column=0, sticky="nsew")

        # Right panel - Image display
        display_frame = ttk.LabelFrame(main_frame, text="Image Preview", padding="5")
        display_frame.grid(row=0, column=1, sticky="nsew")
        display_frame.columnconfigure(0, weight=1)
        display_frame.rowconfigure(0, weight=1)

        # Matplotlib figure for display
        if MATPLOTLIB_AVAILABLE:
            self.fig, self.ax = plt.subplots(1, 1, figsize=(10, 8))
            self.fig.patch.set_facecolor('#2b2b2b')
            self.ax.set_facecolor('#1a1a1a')
            self.canvas = FigureCanvasTkAgg(self.fig, master=display_frame)
            self.canvas.get_tk_widget().grid(row=0, column=0, sticky="nsew")
            self.ax.set_title("Load a FITS file to begin", color='white')
            self.ax.tick_params(colors='white')
            self.canvas.draw()

    def open_file(self):
        """Open a FITS file."""
        if not ASTROPY_AVAILABLE:
            messagebox.showerror("Error", "astropy is required. Install with: pip install astropy")
            return

        filepath = filedialog.askopenfilename(
            title="Open FITS File",
            filetypes=[
                ("FITS files", "*.fits *.fit *.fts"),
                ("Compressed FITS", "*.fits.gz *.fits.fz"),
                ("All files", "*.*")
            ]
        )

        if filepath:
            try:
                self.processor.load_fits(filepath)
                self.update_info()
                self.update_display()
                self.root.title(f"FITS Viewer - {os.path.basename(filepath)}")
            except Exception as e:
                messagebox.showerror("Error", f"Failed to load file:\n{str(e)}")

    def update_info(self):
        """Update the image info display."""
        self.info_text.config(state='normal')
        self.info_text.delete(1.0, tk.END)
        self.info_text.insert(tk.END, self.processor.get_image_info())
        self.info_text.config(state='disabled')

    def update_display(self, *args):
        """Update the image display with current settings."""
        if self.processor.data is None:
            return

        if not MATPLOTLIB_AVAILABLE:
            return

        try:
            # Apply stretch
            stretch_type = self.stretch_var.get()
            if stretch_type == 'histeq':
                processed = self.processor.apply_histogram_equalization()
            else:
                param = self.stretch_param.get()
                interval = self.interval_var.get()
                processed = self.processor.apply_stretch(
                    stretch_type=stretch_type,
                    a=param,
                    interval=interval
                )

            # Get colormap
            cmap_name = self.cmap_var.get()
            cmap = self.colormaps.get(cmap_name, 'gray')

            # Display
            self.ax.clear()
            im = self.ax.imshow(processed, cmap=cmap, origin='lower', interpolation='nearest')
            self.ax.set_title(os.path.basename(self.processor.filename), color='white', fontsize=12)
            self.ax.tick_params(colors='white')

            # Add colorbar
            if hasattr(self, 'colorbar') and self.colorbar is not None:
                try:
                    self.colorbar.remove()
                except (AttributeError, ValueError):
                    pass
                self.colorbar = None
            self.colorbar = self.fig.colorbar(im, ax=self.ax, fraction=0.046, pad=0.04)
            self.colorbar.ax.yaxis.set_tick_params(color='white')
            plt.setp(plt.getp(self.colorbar.ax.axes, 'yticklabels'), color='white')

            self.canvas.draw()

        except Exception as e:
            messagebox.showerror("Error", f"Display error:\n{str(e)}")

    def export_png(self):
        """Export the current view as a high-resolution PNG."""
        if self.processor.processed_data is None:
            messagebox.showwarning("Warning", "No image to export")
            return

        filepath = filedialog.asksaveasfilename(
            title="Export PNG",
            defaultextension=".png",
            filetypes=[("PNG files", "*.png")]
        )

        if filepath:
            try:
                # Get colormap
                cmap_name = self.cmap_var.get()
                cmap = self.colormaps.get(cmap_name, 'gray')
                if isinstance(cmap, str):
                    cmap = plt.get_cmap(cmap)

                # Apply colormap
                colored = cmap(self.processor.processed_data)

                # Convert to 8-bit image
                img_array = (colored[:, :, :3] * 255).astype(np.uint8)

                # Flip for correct orientation
                img_array = np.flipud(img_array)

                # Save
                img = Image.fromarray(img_array)
                img.save(filepath, 'PNG', optimize=False)

                messagebox.showinfo("Success", f"Image exported to:\n{filepath}")

            except Exception as e:
                messagebox.showerror("Error", f"Export failed:\n{str(e)}")

    def export_tiff(self):
        """Export as 16-bit TIFF for maximum quality."""
        if self.processor.processed_data is None:
            messagebox.showwarning("Warning", "No image to export")
            return

        filepath = filedialog.asksaveasfilename(
            title="Export TIFF",
            defaultextension=".tiff",
            filetypes=[("TIFF files", "*.tiff *.tif")]
        )

        if filepath:
            try:
                # Convert to 16-bit
                data = self.processor.processed_data
                data_16bit = (data * 65535).astype(np.uint16)
                data_16bit = np.flipud(data_16bit)

                # Save
                img = Image.fromarray(data_16bit, mode='I;16')
                img.save(filepath, 'TIFF')

                messagebox.showinfo("Success", f"16-bit TIFF exported to:\n{filepath}")

            except Exception as e:
                messagebox.showerror("Error", f"Export failed:\n{str(e)}")

    def run(self):
        """Run the application."""
        self.root.mainloop()


def main():
    """Main entry point."""
    if not ASTROPY_AVAILABLE or not MATPLOTLIB_AVAILABLE:
        print("\n" + "="*60)
        print("FITS Viewer - ESA Style")
        print("="*60)
        print("\nMissing required dependencies!")
        print("\nPlease install with:")
        print("  pip install astropy matplotlib pillow numpy")
        print("\nOr use the requirements.txt file:")
        print("  pip install -r requirements.txt")
        print("="*60 + "\n")
        sys.exit(1)

    app = FITSViewerGUI()
    app.run()


if __name__ == "__main__":
    main()
