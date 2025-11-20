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
from astroquery.mast import Observations
import warnings
warnings.filterwarnings('ignore')

# Mappatura filtri JWST NIRCam
NIRCAM_FILTERS = {
    'F070W': 0.70, 'F090W': 0.90, 'F115W': 1.15, 'F150W': 1.50,
    'F200W': 2.00, 'F277W': 2.77, 'F356W': 3.56, 'F444W': 4.44,
    'F410M': 4.10, 'F187N': 1.87, 'F335M': 3.35, 'F470N': 4.70,
    'F140M': 1.40, 'F162M': 1.62, 'F182M': 1.82, 'F210M': 2.10,
    'F250M': 2.50, 'F300M': 3.00, 'F360M': 3.60, 'F480M': 4.80,
}

# Target popolari con nomi esatti MAST
POPULAR_TARGETS = [
    ("NGC-3132", "Nebulosa Anello del Sud"),
    ("CARINA-NEBULA", "Nebulosa Carina"),
    ("SMACS-J0723.3-7327", "Campo profondo SMACS"),
    ("STEPHAN-QUINTET", "Quintetto di Stephan"),
    ("NGC-1365", "Galassia a spirale barrata"),
    ("NGC-346", "Regione formazione stellare SMC"),
    ("M16", "Pilastri della Creazione"),
    ("JUPITER", "Giove"),
    ("NGC-7320", "Galassia Quintetto Stephan"),
    ("30-DORADUS", "Nebulosa Tarantola"),
]

class JWSTImageViewer:
    def __init__(self):
        self.download_dir = "jwst_data"
        os.makedirs(self.download_dir, exist_ok=True)

    def search_observations(self, target_name):
        """Cerca osservazioni JWST"""
        print(f"\nCercando: {target_name}")

        # Metodo 1: query_object (più affidabile)
        try:
            obs = Observations.query_object(
                target_name,
                radius="0.2 deg"
            )
            # Filtra per JWST NIRCam
            mask = [(row['obs_collection'] == 'JWST' and
                    'NIRCAM' in str(row['instrument_name']).upper() and
                    row['dataproduct_type'] == 'image')
                   for row in obs]
            obs = obs[mask]
            if len(obs) > 0:
                print(f"Trovate {len(obs)} osservazioni con query_object")
                return obs
        except Exception as e:
            print(f"query_object fallito: {e}")

        # Metodo 2: query_criteria con wildcards
        search_variants = [
            target_name,
            target_name.replace("-", " "),
            target_name.replace("-", ""),
            f"*{target_name}*",
            f"*{target_name.replace('-', '*')}*"
        ]

        for variant in search_variants:
            try:
                obs = Observations.query_criteria(
                    obs_collection="JWST",
                    instrument_name="NIRCAM",
                    target_name=variant,
                    dataproduct_type="image"
                )
                if len(obs) > 0:
                    print(f"Trovate {len(obs)} osservazioni con '{variant}'")
                    return obs
            except:
                continue

        # Metodo 3: cerca tutto JWST e filtra
        print("Ricerca estesa...")
        try:
            obs = Observations.query_criteria(
                obs_collection="JWST",
                instrument_name="NIRCAM",
                dataproduct_type="image",
                intentType="science"
            )
            # Filtra per nome simile
            search_clean = target_name.lower().replace("-", "").replace(" ", "")
            mask = [search_clean in str(row['target_name']).lower().replace("-", "").replace(" ", "")
                   for row in obs]
            obs = obs[mask]
            if len(obs) > 0:
                print(f"Trovate {len(obs)} osservazioni con ricerca estesa")
                return obs
        except Exception as e:
            print(f"Ricerca estesa fallita: {e}")

        print("Nessuna osservazione trovata")
        return None

    def list_targets(self):
        """Mostra lista target"""
        print("\n" + "="*55)
        print("  TARGET POPOLARI JAMES WEBB")
        print("="*55)
        for i, (name, desc) in enumerate(POPULAR_TARGETS, 1):
            print(f"{i:2}. {name:25} - {desc}")
        print("="*55)
        return [t[0] for t in POPULAR_TARGETS]

    def get_products(self, observations):
        """Ottiene prodotti dati"""
        print("\nRecuperando prodotti...")
        products = Observations.get_product_list(observations)

        # Filtra per SCIENCE e FITS
        filtered = Observations.filter_products(
            products,
            productType=["SCIENCE"],
            extension="fits"
        )

        # Preferisci i2d (immagini combinate)
        i2d = [p for p in filtered if 'i2d' in str(p['productFilename']).lower()]
        if i2d:
            from astropy.table import vstack, Table
            filtered = Table(rows=i2d, names=filtered.colnames)

        print(f"Trovati {len(filtered)} prodotti")
        return filtered

    def download(self, products, filters):
        """Scarica immagini"""
        print(f"\nScaricamento filtri: {filters}")

        # Filtra per i filtri richiesti
        to_download = []
        for p in products:
            filename = str(p['productFilename']).upper()
            if any(f in filename for f in filters):
                to_download.append(p)

        if not to_download:
            print("Nessun file corrisponde ai filtri")
            return []

        # Limita a 3 file per filtro
        if len(to_download) > 9:
            to_download = to_download[:9]

        from astropy.table import Table
        to_download = Table(rows=to_download, names=products.colnames)

        manifest = Observations.download_products(
            to_download,
            download_dir=self.download_dir,
            flat=True
        )

        files = [str(f) for f in manifest['Local Path'] if str(f).endswith('.fits')]
        print(f"Scaricati {len(files)} file")
        return files

    def get_filter(self, filename):
        """Estrae filtro dal nome file"""
        name = filename.upper()
        for f in NIRCAM_FILTERS:
            if f in name:
                return f
        return None

    def load_fits(self, filepath):
        """Carica FITS"""
        with fits.open(filepath) as hdul:
            for ext in ['SCI', 1, 0]:
                try:
                    data = hdul[ext].data if isinstance(ext, int) else hdul[ext].data
                    if data is not None and data.ndim == 2:
                        return data.astype(np.float64)
                except:
                    pass
        raise ValueError(f"No data in {filepath}")

    def select_rgb(self, filters):
        """Seleziona filtri RGB"""
        # Ordina per lunghezza d'onda
        sorted_f = sorted(
            [(f, NIRCAM_FILTERS[f]) for f in filters if f in NIRCAM_FILTERS],
            key=lambda x: x[1]
        )

        if len(sorted_f) < 1:
            return None

        # Gestisci casi con pochi filtri
        if len(sorted_f) == 1:
            f = sorted_f[0][0]
            return {'R': f, 'G': f, 'B': f}
        elif len(sorted_f) == 2:
            return {'R': sorted_f[1][0], 'G': sorted_f[0][0], 'B': sorted_f[0][0]}

        n = len(sorted_f)
        rgb = {
            'B': sorted_f[0][0],
            'G': sorted_f[n//2][0],
            'R': sorted_f[-1][0]
        }

        print(f"\nRGB: R={rgb['R']} ({NIRCAM_FILTERS[rgb['R']]}μm), "
              f"G={rgb['G']} ({NIRCAM_FILTERS[rgb['G']]}μm), "
              f"B={rgb['B']} ({NIRCAM_FILTERS[rgb['B']]}μm)")
        return rgb

    def normalize(self, data, clip=(0.5, 99.5)):
        """Normalizza canale"""
        data = np.nan_to_num(data, nan=0, posinf=0, neginf=0)
        vmin, vmax = np.percentile(data, clip)
        data = np.clip(data, vmin, vmax)
        norm = ImageNormalize(data, stretch=AsinhStretch())
        return np.clip(norm(data), 0, 1)

    def align(self, images):
        """Allinea immagini"""
        shapes = [img.shape for img in images.values()]
        min_shape = min(shapes)

        aligned = {}
        for name, img in images.items():
            if img.shape != min_shape:
                dy = (img.shape[0] - min_shape[0]) // 2
                dx = (img.shape[1] - min_shape[1]) // 2
                aligned[name] = img[dy:dy+min_shape[0], dx:dx+min_shape[1]]
            else:
                aligned[name] = img
        return aligned

    def make_rgb(self, images, rgb, clip=(0.5, 99.5)):
        """Crea RGB"""
        r = self.normalize(images[rgb['R']], clip)
        g = self.normalize(images[rgb['G']], clip)
        b = self.normalize(images[rgb['B']], clip)
        return np.stack([r, g, b], axis=-1)

    def show(self, images, rgb):
        """Visualizza con controlli"""
        images = self.align(images)

        fig = plt.figure(figsize=(14, 10))
        fig.suptitle('JWST RGB Composite', fontsize=14)

        ax = plt.axes([0.1, 0.25, 0.8, 0.65])
        img = ax.imshow(self.make_rgb(images, rgb), origin='lower')
        ax.set_title(f"R:{rgb['R']} G:{rgb['G']} B:{rgb['B']}")
        ax.axis('off')

        s_min = Slider(plt.axes([0.2, 0.15, 0.6, 0.03]), 'Min%', 0, 10, valinit=0.5)
        s_max = Slider(plt.axes([0.2, 0.10, 0.6, 0.03]), 'Max%', 90, 100, valinit=99.5)

        def update(val):
            img.set_data(self.make_rgb(images, rgb, (s_min.val, s_max.val)))
            fig.canvas.draw_idle()

        s_min.on_changed(update)
        s_max.on_changed(update)

        def save(event):
            fname = f"jwst_{rgb['R']}_{rgb['G']}_{rgb['B']}.png"
            plt.imsave(fname, self.make_rgb(images, rgb, (s_min.val, s_max.val)), origin='lower')
            print(f"Salvato: {fname}")

        Button(plt.axes([0.8, 0.02, 0.1, 0.04]), 'Salva').on_clicked(save)
        plt.show()

    def run(self):
        """Esegui viewer"""
        print("\n" + "="*55)
        print("  JAMES WEBB SPACE TELESCOPE IMAGE VIEWER")
        print("="*55)

        targets = self.list_targets()

        print("\nNumero o nome target:")
        choice = input("> ").strip()

        try:
            idx = int(choice) - 1
            target = targets[idx] if 0 <= idx < len(targets) else choice
        except:
            target = choice

        print(f"\nTarget: {target}")

        # Cerca
        obs = self.search_observations(target)
        if obs is None or len(obs) == 0:
            return

        # Mostra target trovati
        unique = list(set(obs['target_name']))[:10]
        print(f"\nTarget trovati: {', '.join(unique)}")

        # Prodotti
        products = self.get_products(obs[:20])
        if len(products) == 0:
            print("Nessun prodotto")
            return

        # Filtri disponibili
        filters = set()
        for p in products:
            f = self.get_filter(str(p['productFilename']))
            if f:
                filters.add(f)

        print(f"\nFiltri: {', '.join(sorted(filters))}")

        if not filters:
            print("Nessun filtro NIRCam")
            return

        # RGB
        rgb = self.select_rgb(filters)
        if not rgb:
            return

        # Download
        to_get = list(set([rgb['R'], rgb['G'], rgb['B']]))
        files = self.download(products, to_get)

        if not files:
            return

        # Carica
        images = {}
        for f in files:
            filt = self.get_filter(f)
            if filt in to_get and filt not in images:
                try:
                    images[filt] = self.load_fits(f)
                    print(f"Caricato {filt}: {images[filt].shape}")
                except Exception as e:
                    print(f"Errore {f}: {e}")

        if not images:
            print("Nessuna immagine caricata")
            return

        # Assegna canali mancanti
        available = list(images.keys())
        for ch in ['R', 'G', 'B']:
            if rgb[ch] not in images:
                rgb[ch] = available[0]

        print("\nCreazione RGB...")
        self.show(images, rgb)


if __name__ == "__main__":
    viewer = JWSTImageViewer()
    try:
        viewer.run()
    except KeyboardInterrupt:
        print("\nUscita")
    except Exception as e:
        print(f"Errore: {e}")
        import traceback
        traceback.print_exc()
