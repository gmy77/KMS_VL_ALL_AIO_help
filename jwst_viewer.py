#!/usr/bin/env python3
"""
JWST Image Viewer - Visualizzatore di immagini del telescopio James Webb
Scarica dati grezzi e crea composizioni RGB per immagini a colori naturali
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button
from astropy.io import fits
from astropy.visualization import AsinhStretch, ImageNormalize
from astropy.coordinates import SkyCoord
import astropy.units as u
from astroquery.mast import Observations
import warnings
warnings.filterwarnings('ignore')

# Mappatura filtri JWST NIRCam a colori RGB approssimativi
NIRCAM_FILTERS = {
    'F070W': {'wavelength': 0.70, 'color': 'blue'},
    'F090W': {'wavelength': 0.90, 'color': 'blue'},
    'F115W': {'wavelength': 1.15, 'color': 'blue'},
    'F150W': {'wavelength': 1.50, 'color': 'cyan'},
    'F200W': {'wavelength': 2.00, 'color': 'green'},
    'F277W': {'wavelength': 2.77, 'color': 'yellow'},
    'F356W': {'wavelength': 3.56, 'color': 'orange'},
    'F444W': {'wavelength': 4.44, 'color': 'red'},
    'F410M': {'wavelength': 4.10, 'color': 'red'},
    'F187N': {'wavelength': 1.87, 'color': 'green'},
    'F335M': {'wavelength': 3.35, 'color': 'orange'},
    'F470N': {'wavelength': 4.70, 'color': 'red'},
}

# Target popolari con coordinate RA/DEC
POPULAR_TARGETS = {
    'NGC 3132': {'ra': 151.755, 'dec': -40.436, 'desc': 'Nebulosa Anello del Sud'},
    'Carina Nebula': {'ra': 161.265, 'dec': -59.684, 'desc': 'Nebulosa stellare spettacolare'},
    'SMACS 0723': {'ra': 110.834, 'dec': -73.454, 'desc': 'Campo profondo'},
    'Stephan Quintet': {'ra': 339.015, 'dec': 33.966, 'desc': 'Quintetto di Stephan'},
    'NGC 1365': {'ra': 53.401, 'dec': -36.140, 'desc': 'Galassia a spirale barrata'},
    'NGC 346': {'ra': 14.770, 'dec': -72.177, 'desc': 'Regione formazione stellare'},
    'Pillars of Creation': {'ra': 274.700, 'dec': -13.807, 'desc': 'Pilastri della Creazione'},
    'Jupiter': {'ra': 0.0, 'dec': 0.0, 'desc': 'Giove (ricerca per nome)'},
    'NGC 7320': {'ra': 339.015, 'dec': 33.948, 'desc': 'Galassia in Quintetto Stephan'},
    'Tarantula Nebula': {'ra': 84.676, 'dec': -69.101, 'desc': 'Nebulosa Tarantola in LMC'},
}

class JWSTImageViewer:
    def __init__(self):
        self.download_dir = "jwst_data"
        os.makedirs(self.download_dir, exist_ok=True)
        self.current_images = {}

    def search_by_coordinates(self, ra, dec, radius=0.2):
        """Cerca osservazioni per coordinate"""
        print(f"\nCercando per coordinate: RA={ra}, DEC={dec}, raggio={radius}°")

        try:
            coords = SkyCoord(ra=ra, dec=dec, unit=(u.deg, u.deg))

            obs = Observations.query_criteria(
                coordinates=coords,
                radius=radius * u.deg,
                obs_collection="JWST",
                instrument_name="NIRCAM",
                dataproduct_type="image",
                calib_level=[2, 3]
            )
            print(f"Trovate {len(obs)} osservazioni per coordinate")
            return obs
        except Exception as e:
            print(f"Errore ricerca coordinate: {e}")
            # Prova senza filtro calib_level
            try:
                obs = Observations.query_criteria(
                    coordinates=coords,
                    radius=radius * u.deg,
                    obs_collection="JWST",
                    instrument_name="NIRCAM",
                    dataproduct_type="image"
                )
                print(f"Trovate {len(obs)} osservazioni (senza filtro calib)")
                return obs
            except Exception as e2:
                print(f"Errore seconda ricerca: {e2}")
                return []

    def search_by_name(self, target_name):
        """Cerca osservazioni per nome target"""
        print(f"\nCercando per nome: {target_name}")

        # Prova ricerca diretta con wildcard
        try:
            obs = Observations.query_criteria(
                obs_collection="JWST",
                instrument_name="NIRCAM",
                target_name=f"*{target_name}*",
                dataproduct_type="image",
                calib_level=[2, 3]
            )
            if len(obs) > 0:
                return obs
        except:
            pass

        # Prova senza wildcard
        try:
            obs = Observations.query_criteria(
                obs_collection="JWST",
                instrument_name="NIRCAM",
                target_name=target_name,
                dataproduct_type="image",
                calib_level=[2, 3]
            )
            if len(obs) > 0:
                return obs
        except:
            pass

        return []

    def search_observations(self, target_name, max_results=100):
        """
        Cerca osservazioni JWST per un target
        """
        # Controlla se è un target popolare con coordinate
        target_key = None
        for key in POPULAR_TARGETS:
            if key.lower() in target_name.lower() or target_name.lower() in key.lower():
                target_key = key
                break

        obs = []

        # Prima prova con coordinate se disponibili
        if target_key and POPULAR_TARGETS[target_key]['ra'] != 0:
            target_info = POPULAR_TARGETS[target_key]
            obs = self.search_by_coordinates(target_info['ra'], target_info['dec'])

        # Se non trova nulla, prova per nome
        if len(obs) == 0:
            obs = self.search_by_name(target_name)

        if len(obs) == 0:
            print("Nessuna osservazione trovata.")
            return None

        print(f"Trovate {len(obs)} osservazioni")

        # Mostra target unici
        unique_targets = list(set(obs['target_name']))
        print("\nTarget trovati:")
        for i, t in enumerate(unique_targets[:15], 1):
            print(f"  {i}. {t}")

        return obs[:max_results]

    def list_popular_targets(self):
        """Mostra lista target popolari"""
        print("\n" + "="*55)
        print("  TARGET POPOLARI DEL JAMES WEBB")
        print("="*55)

        targets = list(POPULAR_TARGETS.keys())
        for i, name in enumerate(targets, 1):
            desc = POPULAR_TARGETS[name]['desc']
            print(f"{i:2}. {name:22} - {desc}")

        print("="*55)
        return targets

    def get_data_products(self, observations):
        """Ottiene i prodotti dati per le osservazioni"""
        print("\nRecuperando prodotti dati...")

        products = Observations.get_product_list(observations)

        # Filtra per file immagine calibrati
        filtered = Observations.filter_products(
            products,
            productType=["SCIENCE"],
            extension="fits",
            calib_level=[2, 3]
        )

        # Preferisci i2d files
        i2d_mask = ['i2d' in str(p['productFilename']).lower() for p in filtered]
        if any(i2d_mask):
            filtered = filtered[i2d_mask]

        print(f"Trovati {len(filtered)} prodotti immagine")
        return filtered

    def download_images(self, products, filters=None):
        """Scarica le immagini FITS"""
        print("\nScaricamento immagini...")

        if filters:
            mask = []
            for p in products:
                filename = str(p['productFilename']).upper()
                match = any(f.upper() in filename for f in filters)
                mask.append(match)
            products = products[mask]

        if len(products) == 0:
            print("Nessun prodotto da scaricare")
            return []

        # Limita download
        if len(products) > 10:
            print(f"Limitando a 10 file (di {len(products)})")
            products = products[:10]

        manifest = Observations.download_products(
            products,
            download_dir=self.download_dir,
            flat=True
        )

        downloaded = [str(f) for f in manifest['Local Path'] if str(f).endswith('.fits')]
        print(f"Scaricati {len(downloaded)} file")
        return downloaded

    def identify_filter(self, filename):
        """Identifica il filtro dal nome del file"""
        filename_upper = filename.upper()
        for filt in NIRCAM_FILTERS:
            if filt in filename_upper:
                return filt
        return None

    def load_fits_image(self, filepath):
        """Carica un'immagine FITS"""
        with fits.open(filepath) as hdul:
            for ext in ['SCI', 1, 0]:
                try:
                    if isinstance(ext, str):
                        data = hdul[ext].data
                    else:
                        data = hdul[ext].data
                    if data is not None and len(data.shape) == 2:
                        return data.astype(np.float64)
                except:
                    continue

            for hdu in hdul:
                if hdu.data is not None and len(hdu.data.shape) == 2:
                    return hdu.data.astype(np.float64)

        raise ValueError(f"Impossibile trovare dati in {filepath}")

    def select_rgb_filters(self, available_filters):
        """Seleziona i migliori filtri per RGB"""
        sorted_filters = sorted(
            [(f, NIRCAM_FILTERS.get(f, {'wavelength': 0})['wavelength'])
             for f in available_filters if f in NIRCAM_FILTERS],
            key=lambda x: x[1]
        )

        if len(sorted_filters) < 3:
            print(f"ATTENZIONE: solo {len(sorted_filters)} filtri disponibili")
            if len(sorted_filters) == 0:
                return None
            # Usa lo stesso filtro per canali mancanti
            while len(sorted_filters) < 3:
                sorted_filters.append(sorted_filters[-1])

        n = len(sorted_filters)
        blue_filter = sorted_filters[0][0]
        red_filter = sorted_filters[-1][0]
        green_filter = sorted_filters[n // 2][0]

        selection = {'R': red_filter, 'G': green_filter, 'B': blue_filter}

        print("\nFiltri RGB selezionati:")
        for ch, filt in selection.items():
            wl = NIRCAM_FILTERS.get(filt, {}).get('wavelength', '?')
            print(f"  {ch}: {filt} ({wl} μm)")

        return selection

    def normalize_channel(self, data, clip_percentile=(0.5, 99.5)):
        """Normalizza un canale per visualizzazione"""
        data = np.nan_to_num(data, nan=0, posinf=0, neginf=0)
        vmin, vmax = np.percentile(data, clip_percentile)
        data = np.clip(data, vmin, vmax)

        norm = ImageNormalize(data, stretch=AsinhStretch())
        normalized = norm(data)
        return np.clip(normalized, 0, 1)

    def align_images(self, images):
        """Allinea le immagini alla stessa dimensione"""
        min_shape = min(img.shape for img in images.values())

        aligned = {}
        for name, img in images.items():
            if img.shape != min_shape:
                y_start = (img.shape[0] - min_shape[0]) // 2
                x_start = (img.shape[1] - min_shape[1]) // 2
                aligned[name] = img[y_start:y_start+min_shape[0],
                                   x_start:x_start+min_shape[1]]
            else:
                aligned[name] = img
        return aligned

    def create_rgb_image(self, red_data, green_data, blue_data, clip_percentile=(0.5, 99.5)):
        """Crea immagine RGB composita"""
        r = self.normalize_channel(red_data, clip_percentile)
        g = self.normalize_channel(green_data, clip_percentile)
        b = self.normalize_channel(blue_data, clip_percentile)
        return np.stack([r, g, b], axis=-1)

    def visualize_interactive(self, images, rgb_selection):
        """Visualizza l'immagine RGB con controlli interattivi"""
        images = self.align_images(images)

        rgb = self.create_rgb_image(
            images[rgb_selection['R']],
            images[rgb_selection['G']],
            images[rgb_selection['B']]
        )

        fig = plt.figure(figsize=(14, 10))
        fig.suptitle('JWST Image Viewer - Composizione RGB', fontsize=14)

        ax_img = plt.axes([0.1, 0.25, 0.8, 0.65])
        img_display = ax_img.imshow(rgb, origin='lower')
        ax_img.set_title(f"R: {rgb_selection['R']} | G: {rgb_selection['G']} | B: {rgb_selection['B']}")
        ax_img.axis('off')

        ax_clip_min = plt.axes([0.2, 0.15, 0.6, 0.03])
        ax_clip_max = plt.axes([0.2, 0.10, 0.6, 0.03])

        slider_min = Slider(ax_clip_min, 'Clip Min %', 0, 10, valinit=0.5)
        slider_max = Slider(ax_clip_max, 'Clip Max %', 90, 100, valinit=99.5)

        def update(val):
            clip = (slider_min.val, slider_max.val)
            rgb_new = self.create_rgb_image(
                images[rgb_selection['R']],
                images[rgb_selection['G']],
                images[rgb_selection['B']],
                clip_percentile=clip
            )
            img_display.set_data(rgb_new)
            fig.canvas.draw_idle()

        slider_min.on_changed(update)
        slider_max.on_changed(update)

        ax_save = plt.axes([0.8, 0.02, 0.1, 0.04])
        btn_save = Button(ax_save, 'Salva')

        def save_image(event):
            filename = f"jwst_rgb_{rgb_selection['R']}_{rgb_selection['G']}_{rgb_selection['B']}.png"
            clip = (slider_min.val, slider_max.val)
            rgb_final = self.create_rgb_image(
                images[rgb_selection['R']],
                images[rgb_selection['G']],
                images[rgb_selection['B']],
                clip_percentile=clip
            )
            plt.imsave(filename, rgb_final, origin='lower')
            print(f"Immagine salvata: {filename}")

        btn_save.on_clicked(save_image)
        plt.show()

    def run_interactive(self):
        """Esegue il viewer in modalità interattiva"""
        print("\n" + "="*55)
        print("  JAMES WEBB SPACE TELESCOPE IMAGE VIEWER")
        print("="*55)

        popular = self.list_popular_targets()

        print("\nInserisci numero target o nome personalizzato:")
        choice = input("> ").strip()

        try:
            idx = int(choice) - 1
            if 0 <= idx < len(popular):
                target = popular[idx]
            else:
                target = choice
        except ValueError:
            target = choice

        print(f"\nTarget selezionato: {target}")

        # Cerca osservazioni
        obs = self.search_observations(target)

        if obs is None or len(obs) == 0:
            return

        # Ottieni prodotti
        products = self.get_data_products(obs[:10])

        if len(products) == 0:
            print("Nessun prodotto disponibile.")
            return

        # Identifica filtri disponibili
        available_filters = set()
        for p in products:
            filt = self.identify_filter(str(p['productFilename']))
            if filt:
                available_filters.add(filt)

        print(f"\nFiltri disponibili: {', '.join(sorted(available_filters))}")

        if len(available_filters) == 0:
            print("Nessun filtro NIRCam riconosciuto")
            return

        # Seleziona RGB
        rgb_selection = self.select_rgb_filters(list(available_filters))

        if rgb_selection is None:
            return

        # Scarica
        filters_to_download = list(set([rgb_selection['R'], rgb_selection['G'], rgb_selection['B']]))
        downloaded = self.download_images(products, filters_to_download)

        if len(downloaded) == 0:
            print("Nessun file scaricato")
            return

        # Carica immagini
        images = {}
        for filepath in downloaded:
            filt = self.identify_filter(filepath)
            if filt and filt in filters_to_download:
                try:
                    images[filt] = self.load_fits_image(filepath)
                    print(f"Caricato: {filt} - shape {images[filt].shape}")
                except Exception as e:
                    print(f"Errore: {e}")

        if len(images) == 0:
            print("Impossibile caricare le immagini")
            return

        # Verifica che tutti i canali siano disponibili
        for ch in ['R', 'G', 'B']:
            if rgb_selection[ch] not in images:
                # Usa un filtro disponibile
                if images:
                    rgb_selection[ch] = list(images.keys())[0]

        print("\nCreazione immagine RGB...")
        self.visualize_interactive(images, rgb_selection)


def main():
    viewer = JWSTImageViewer()
    try:
        viewer.run_interactive()
    except KeyboardInterrupt:
        print("\n\nUscita...")
    except Exception as e:
        print(f"\nErrore: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
