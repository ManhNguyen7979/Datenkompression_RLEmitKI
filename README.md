# Datenkompression-Demokit

Streamlit-Demokit zum Seminar „Run-Length-Codierung mit und ohne KI“. Die Anwendung vergleicht Kodak-Bilder vor und nach der Verarbeitung mit Restormer bzw. einem CNN-Autoencoder und visualisiert RLE, TIFF-PackBits, PSNR, SSIM und RLE-Heatmaps.

## Lokal ausführen

Voraussetzung ist Python 3.10 oder neuer.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
streamlit run demokit/app.py
```

## Streamlit Community Cloud

1. Repository auf GitHub veröffentlichen.
2. In Streamlit Community Cloud **New app** wählen.
3. Repository und Branch auswählen.
4. Als Main file path `demokit/app.py` eintragen.
5. Deploy starten.

Die Anwendung verwendet ausschließlich die im Repository enthaltenen Ergebnisdaten und benötigt keine pretrained models, Trainingsdaten oder das ursprüngliche `Resformer`-Projekt.
