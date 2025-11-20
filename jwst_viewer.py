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
from astropy.visualization import ZScaleInterval, ImageNormalize, AsinhStretch
from astroquery.mast import Observations
import warnings
warnings.filterwarnings('ignore')

# Mappatura filtri JWST NIRCam a colori RGB approssimativi
# Ordinati per lunghezza d'onda (dal blu al rosso)
NIRCAM_FILTERS = {
    # Filtri a banda corta (SW) - più blu
    'F070W': {'wavelength': 0.70, 'color': 'blue'},
    'F090W': {'wavelength': 0.90, 'color': 'blue'},
    'F115W': {'wavelength': 1.15, 'color': 'blue'},
    'F150W': {'wavelength': 1.50, 'color': 'cyan'},
    'F200W': {'wavelength': 2.00, 'color': 'green'},
    # Filtri a banda lunga (LW) - più rossi
    'F277W': {'wavelength': 2.77, 'color': 'yellow'},
    'F356W': {'wavelength': 3.56, 'color': 'orange'},
    'F444W': {'wavelength': 4.44, 'color': 'red'},
    'F410M': {'wavelength': 4.10, 'color': 'red'},
}

class JWSTImageViewer:
    def __init__(self):
        self.download_dir = "jwst_data"
        os.makedirs(self.download_dir, exist_ok=True)
        self.current_images = {}

    def search_observations(self, target_name, instrument="NIRCAM", max_results=50):
        """
        Cerca osservazioni JWST per un target specifico

        Args:
            target_name: Nome dell'oggetto (es. "Carina Nebula", "NGC 1365")
            instrument: Strumento JWST (NIRCAM, MIRI, NIRSPEC, NIRISS)
            max_results: Numero massimo di risultati

        Returns:
            Tabella delle osservazioni trovate
        """
        print(f"\nCercando osservazioni per: {target_name}")
        print(f"Strumento: {instrument}")

        # Prima prova con ricerca wildcard
        search_term = f"*{target_name.replace(' ', '*')}*"

        try:
            obs = Observations.query_criteria(
                obs_collection="JWST",
                instrument_name=instrument,
                target_name=search_term,
                dataproduct_type="image"
            )
        except:
            obs = []

        if len(obs) == 0:
            # Prova ricerca per proposal_id per target noti
            proposal_map = {
                'NGC 3132': '2733',
                'SMACS 0723': '2736',
                'NGC 7319': '2732',
                'Carina': '2731',
                'M16': '2739',
            }

            for key, prop_id in proposal_map.items():
                if key.lower() in target_name.lower():
                    print(f"Cercando con proposal_id: {prop_id}")
                    try:
                        obs = Observations.query_criteria(
                            obs_collection="JWST",
                            instrument_name=instrument,
                            proposal_id=prop_id,
                            dataproduct_type="image"
                        )
                        if len(obs) > 0:
                            break
                    except:
                        pass

        if len(obs) == 0:
            # Ultima risorsa: cerca tutte le osservazioni JWST e filtra
            print("Ricerca estesa in corso...")
            try:
                obs = Observations.query_criteria(
                    obs_collection="JWST",
                    instrument_name=instrument,
                    dataproduct_type="image",
                    intentType="science"
                )
                # Filtra per nome simile
                search_lower = target_name.lower().replace(' ', '')
                mask = [search_lower in str(row['target_name']).lower().replace(' ', '') or
                        search_lower in str(row['obs_title']).lower().replace(' ', '')
                        for row in obs]
                obs = obs[mask]
            except Exception as e:
                print(f"Errore nella ricerca: {e}")
                obs = []

        if len(obs) == 0:
            print("Nessuna osservazione trovata.")
            return None

        print(f"Trovate {len(obs)} osservazioni")

        # Mostra risultati
        unique_targets = list(set(obs['target_name']))
        print("\nTarget disponibili:")
        for i, t in enumerate(unique_targets[:20]):
            print(f"  {i+1}. {t}")

        return obs[:max_results]

    def list_popular_targets(self):
        """Mostra una lista di target popolari del JWST"""
        targets = [
            ("Carina Nebula", "Nebulosa stellare spettacolare"),
            ("NGC 3132", "Nebulosa Anello del Sud"),
            ("SMACS 0723", "Campo profondo - galassie lontane"),
            ("NGC 7319", "Quintetto di Stephan"),
            ("NGC 1365", "Galassia a spirale barrata"),
            ("M16", "Pilastri della Creazione"),
            ("NGC 346", "Regione di formazione stellare"),
            ("WR 140", "Sistema stellare Wolf-Rayet"),
            ("Jupiter", "Giove e le sue lune"),
            ("Saturn", "Saturno e i suoi anelli"),
        ]

        print("\n" + "="*50)
        print("TARGET POPOLARI DEL JAMES WEBB")
        print("="*50)
        for i, (name, desc) in enumerate(targets, 1):
            print(f"{i:2}. {name:20} - {desc}")
        print("="*50)

        return [t[0] for t in targets]

    def get_data_products(self, observations):
        """
        Ottiene i prodotti dati per le osservazioni selezionate

        Returns:
            Lista dei prodotti dati disponibili
        """
        print("\nRecuperando prodotti dati...")

        # Ottieni i prodotti
        products = Observations.get_product_list(observations)

        # Filtra per file immagine calibrati
        filtered = Observations.filter_products(
            products,
            productType=["SCIENCE"],
            extension="fits",
            calib_level=[2, 3]  # Calibrati
        )

        # Preferisci i file _i2d.fits (immagini combinate)
        i2d_mask = ['i2d' in str(p['productFilename']).lower() for p in filtered]
        if any(i2d_mask):
            filtered = filtered[i2d_mask]

        print(f"Trovati {len(filtered)} prodotti immagine")

        return filtered

    def download_images(self, products, filters=None):
        """
        Scarica le immagini FITS

        Args:
            products: Prodotti da scaricare
            filters: Lista di filtri da scaricare (es. ['F090W', 'F200W', 'F444W'])

        Returns:
            Lista dei file scaricati
        """
        print("\nScaricamento immagini...")

        # Filtra per filtri specifici se richiesto
        if filters:
            mask = []
            for p in products:
                filename = str(p['productFilename']).lower()
                match = any(f.lower() in filename for f in filters)
                mask.append(match)
            products = products[mask]

        if len(products) == 0:
            print("Nessun prodotto da scaricare con i filtri specificati")
            return []

        # Scarica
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
        """
        Carica un'immagine FITS

        Returns:
            Array numpy con i dati dell'immagine
        """
        with fits.open(filepath) as hdul:
            # Cerca l'estensione con i dati scientifici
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

            # Fallback: prima estensione con dati 2D
            for hdu in hdul:
                if hdu.data is not None and len(hdu.data.shape) == 2:
                    return hdu.data.astype(np.float64)

        raise ValueError(f"Impossibile trovare dati immagine in {filepath}")

    def select_rgb_filters(self, available_filters):
        """
        Seleziona i migliori filtri per R, G, B basandosi sulla lunghezza d'onda

        Args:
            available_filters: Lista di filtri disponibili

        Returns:
            Dizionario con filtri selezionati per R, G, B
        """
        # Ordina per lunghezza d'onda
        sorted_filters = sorted(
            [(f, NIRCAM_FILTERS.get(f, {'wavelength': 0})['wavelength'])
             for f in available_filters if f in NIRCAM_FILTERS],
            key=lambda x: x[1]
        )

        if len(sorted_filters) < 3:
            print("ATTENZIONE: meno di 3 filtri disponibili")
            return None

        # Seleziona filtri distribuiti per lo spettro
        n = len(sorted_filters)

        # Blu: filtro con lunghezza d'onda più corta
        blue_filter = sorted_filters[0][0]
        # Rosso: filtro con lunghezza d'onda più lunga
        red_filter = sorted_filters[-1][0]
        # Verde: filtro centrale
        green_idx = n // 2
        green_filter = sorted_filters[green_idx][0]

        selection = {
            'R': red_filter,
            'G': green_filter,
            'B': blue_filter
        }

        print("\nFiltri selezionati per composizione RGB:")
        print(f"  Rosso (R): {red_filter} ({NIRCAM_FILTERS[red_filter]['wavelength']} μm)")
        print(f"  Verde (G): {green_filter} ({NIRCAM_FILTERS[green_filter]['wavelength']} μm)")
        print(f"  Blu (B):   {blue_filter} ({NIRCAM_FILTERS[blue_filter]['wavelength']} μm)")

        return selection

    def normalize_channel(self, data, stretch='asinh', clip_percentile=(0.5, 99.5)):
        """
        Normalizza un canale per la visualizzazione

        Args:
            data: Array dei dati
            stretch: Tipo di stretch ('asinh', 'log', 'linear')
            clip_percentile: Percentili per il clipping

        Returns:
            Array normalizzato [0, 1]
        """
        # Rimuovi NaN e infiniti
        data = np.nan_to_num(data, nan=0, posinf=0, neginf=0)

        # Clipping basato su percentili
        vmin, vmax = np.percentile(data, clip_percentile)
        data = np.clip(data, vmin, vmax)

        # Normalizza
        if stretch == 'asinh':
            # Stretch arcsinh per aumentare il range dinamico
            norm = ImageNormalize(data, stretch=AsinhStretch())
            normalized = norm(data)
        elif stretch == 'log':
            # Stretch logaritmico
            data = data - vmin + 1
            normalized = np.log10(data) / np.log10(data.max())
        else:
            # Lineare
            normalized = (data - vmin) / (vmax - vmin)

        return np.clip(normalized, 0, 1)

    def align_images(self, images):
        """
        Allinea le immagini alla stessa dimensione (semplificato)

        Returns:
            Immagini ridimensionate alla stessa forma
        """
        # Trova la dimensione minima comune
        min_shape = min(img.shape for img in images.values())

        aligned = {}
        for name, img in images.items():
            if img.shape != min_shape:
                # Ritaglia al centro
                y_start = (img.shape[0] - min_shape[0]) // 2
                x_start = (img.shape[1] - min_shape[1]) // 2
                aligned[name] = img[y_start:y_start+min_shape[0],
                                   x_start:x_start+min_shape[1]]
            else:
                aligned[name] = img

        return aligned

    def create_rgb_image(self, red_data, green_data, blue_data,
                         stretch='asinh', clip_percentile=(0.5, 99.5)):
        """
        Crea un'immagine RGB composita

        Args:
            red_data, green_data, blue_data: Array dei canali
            stretch: Tipo di normalizzazione
            clip_percentile: Percentili per il clipping

        Returns:
            Array RGB (H, W, 3)
        """
        # Normalizza ogni canale
        r = self.normalize_channel(red_data, stretch, clip_percentile)
        g = self.normalize_channel(green_data, stretch, clip_percentile)
        b = self.normalize_channel(blue_data, stretch, clip_percentile)

        # Combina in RGB
        rgb = np.stack([r, g, b], axis=-1)

        return rgb

    def visualize_interactive(self, images, rgb_selection):
        """
        Visualizza l'immagine RGB con controlli interattivi

        Args:
            images: Dizionario filtro -> dati
            rgb_selection: Dizionario R/G/B -> filtro
        """
        # Allinea le immagini
        images = self.align_images(images)

        # Crea l'immagine RGB iniziale
        rgb = self.create_rgb_image(
            images[rgb_selection['R']],
            images[rgb_selection['G']],
            images[rgb_selection['B']]
        )

        # Setup della figura
        fig = plt.figure(figsize=(14, 10))
        fig.suptitle('JWST Image Viewer - Composizione RGB', fontsize=14)

        # Pannello principale per l'immagine
        ax_img = plt.axes([0.1, 0.25, 0.8, 0.65])
        img_display = ax_img.imshow(rgb, origin='lower')
        ax_img.set_title(f"R: {rgb_selection['R']} | G: {rgb_selection['G']} | B: {rgb_selection['B']}")
        ax_img.axis('off')

        # Slider per i parametri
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

        # Pulsante per salvare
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

    def visualize_channels(self, images):
        """Mostra tutti i canali disponibili"""
        n = len(images)
        cols = min(3, n)
        rows = (n + cols - 1) // cols

        fig, axes = plt.subplots(rows, cols, figsize=(5*cols, 5*rows))
        if n == 1:
            axes = [axes]
        else:
            axes = axes.flatten()

        for i, (filt, data) in enumerate(sorted(images.items())):
            norm_data = self.normalize_channel(data)
            axes[i].imshow(norm_data, cmap='gray', origin='lower')
            wl = NIRCAM_FILTERS.get(filt, {}).get('wavelength', '?')
            axes[i].set_title(f"{filt} ({wl} μm)")
            axes[i].axis('off')

        # Nascondi assi vuoti
        for i in range(n, len(axes)):
            axes[i].axis('off')

        plt.tight_layout()
        plt.show()

    def run_interactive(self):
        """Esegue il viewer in modalità interattiva"""
        print("\n" + "="*50)
        print("  JAMES WEBB SPACE TELESCOPE IMAGE VIEWER")
        print("="*50)

        # Mostra target popolari
        popular = self.list_popular_targets()

        # Input utente
        print("\nInserisci il numero di un target popolare o digita un nome:")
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
            print("Nessuna osservazione trovata. Prova un altro target.")
            return

        # Ottieni prodotti dati
        products = self.get_data_products(obs[:5])  # Limita per velocità

        if len(products) == 0:
            print("Nessun prodotto immagine disponibile.")
            return

        # Mostra filtri disponibili
        available_filters = set()
        for p in products:
            filename = str(p['productFilename'])
            filt = self.identify_filter(filename)
            if filt:
                available_filters.add(filt)

        print(f"\nFiltri disponibili: {', '.join(sorted(available_filters))}")

        # Seleziona filtri per RGB
        rgb_selection = self.select_rgb_filters(list(available_filters))

        if rgb_selection is None:
            print("Impossibile creare composizione RGB")
            return

        # Scarica i dati
        filters_to_download = [rgb_selection['R'], rgb_selection['G'], rgb_selection['B']]
        downloaded = self.download_images(products, filters_to_download)

        if len(downloaded) < 3:
            print("Scaricati meno di 3 file, impossibile creare RGB")
            return

        # Carica le immagini
        images = {}
        for filepath in downloaded:
            filt = self.identify_filter(filepath)
            if filt and filt in filters_to_download:
                try:
                    images[filt] = self.load_fits_image(filepath)
                    print(f"Caricato: {filt} - {images[filt].shape}")
                except Exception as e:
                    print(f"Errore caricamento {filepath}: {e}")

        if len(images) < 3:
            print("Impossibile caricare tutti i canali necessari")
            return

        # Visualizza
        print("\nCreazione immagine RGB...")
        self.visualize_interactive(images, rgb_selection)


def main():
    """Funzione principale"""
    viewer = JWSTImageViewer()

    # Modalità interattiva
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
