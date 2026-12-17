import hashlib
from pathlib import Path
from io import BytesIO
import re
import sys

import altair as alt
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

CURRENT_DIR = Path(__file__).resolve().parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))

from rle_engine import compressed_size_from_runs, extract_run_lengths, find_optimal_rle_config


# ============================================================
# 1. Configuration and helpers
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent
RESTORMER_DIR = PROJECT_DIR / "restormer_kodak_results"
AUTOENCODER_DIR = PROJECT_DIR / "autoencoder_results" / "kodak_rgb_images"
SOURCE_KODAK_DIR = PROJECT_DIR / "source_images" / "kodak"
SOURCE_IMAGES_DIR = PROJECT_DIR / "source_images"
SOURCE_LABELS = {
    "kodak": "Foto (Kodak – Clean & Noisy)",
    "rvl-cdip": "Scanned Docs (RVL-CDIP)",
    "noisyoffice": "Scanned Docs (NoisyOffice)",
    "sidd": "Dark Smartphone Foto (SIDD)",
    "nih_xray": "X-Ray (NIH ChestX-ray)",
    "lena": "Lena (256 Farben)",
}
BMP_KODAK_MODELS = {
    "DnCNN": (PROJECT_DIR / "dncnn_results" / "kodak", "dncnn"),
    "MPRNet": (PROJECT_DIR / "mprnet_results" / "kodak", "mprnet"),
    "SwinIR": (PROJECT_DIR / "swinir_results" / "kodak", "swinir"),
}
MODEL_NAMES = sorted(["Restormer", "CNN Autoencoder", *BMP_KODAK_MODELS])

IMAGE_ORDER = ["Originalbild", "Verrauschtes Bild", "Nach KI-Verarbeitung"]
IMAGE_COLORS = ["#4293D0", "#E06B65", "#35A879"]
CHANNELS = {"Rot": 0, "Grün": 1, "Blau": 2}

st.set_page_config(
    page_title="RLE mit und ohne KI",
    page_icon="📊",
    layout="wide",
)


@st.cache_data(show_spinner=False)
def load_rgb(path_str, modification_time):
    # The modification time invalidates the cache when a file changes.
    with Image.open(path_str) as image:
        return np.array(image.convert("RGB"), dtype=np.uint8)


@st.cache_data(show_spinner=False)
def calculate_packbits_sizes(path_str, modification_time):
    rgb = load_rgb(path_str, modification_time)

    def tiff_size(array):
        buffer = BytesIO()
        Image.fromarray(array).save(buffer, format="TIFF", compression="packbits")
        return len(buffer.getvalue())

    standard_size = tiff_size(rgb)
    channel_size = sum(tiff_size(rgb[:, :, ch]) for ch in range(3))
    return standard_size, channel_size


def quantile_sort_key(image_name):
    match = re.search(r"_q(\d+)_(\d+)(?:_(clean|noisy))?$", image_name)
    if match:
        suffix = match.group(3)
        suffix_order = 0 if suffix == "clean" else (1 if suffix == "noisy" else 0)
        return (-int(match.group(1)), int(match.group(2)), suffix_order, image_name)
    return (1, 0, 0, image_name)


@st.cache_data(show_spinner=False)
def cached_extract_runs(data: bytes, word_bits: int, stride: int) -> np.ndarray:
    return extract_run_lengths(data, word_bits, stride)


@st.cache_data(show_spinner="Berechne optimale RLE-Konfiguration...")
def cached_find_optimal_rle(data: bytes) -> dict:
    return find_optimal_rle_config(data)


def run_lengths(values):
    # A run is a maximal group of identical adjacent pixel values.
    changes = np.flatnonzero(values[1:] != values[:-1]) + 1
    boundaries = np.concatenate(([0], changes, [len(values)]))
    return np.diff(boundaries)


@st.cache_data(show_spinner=False)
def calculate_heatmap(path_str, modification_time, channel, block_size):
    pixels = load_rgb(path_str, modification_time)[:, :, channel]
    height, width = pixels.shape
    rows = (height + block_size - 1) // block_size
    cols = (width + block_size - 1) // block_size
    heatmap = np.zeros((rows, cols), dtype=np.float32)

    for row in range(rows):
        for col in range(cols):
            block = pixels[
                row * block_size : (row + 1) * block_size,
                col * block_size : (col + 1) * block_size,
            ]
            # Count equality only between horizontal neighbors inside this block.
            equal_pairs = np.count_nonzero(block[:, 1:] == block[:, :-1])
            total_pairs = block.shape[0] * max(block.shape[1] - 1, 0)
            heatmap[row, col] = equal_pairs / total_pairs if total_pairs else 0

    return heatmap


def ordered_chart(frame, value_column, y_label, title):
    return (
        alt.Chart(frame)
        .mark_bar(size=75)
        .encode(
            x=alt.X(
                "Bild:N",
                sort=IMAGE_ORDER,
                title="Bildversion",
                axis=alt.Axis(labelAngle=0, labelLimit=250),
            ),
            y=alt.Y(
                f"{value_column}:Q",
                title=y_label,
                scale=alt.Scale(zero=True),
            ),
            color=alt.Color(
                "Bild:N",
                scale=alt.Scale(domain=IMAGE_ORDER, range=IMAGE_COLORS),
                legend=None,
            ),
            tooltip=["Bild", alt.Tooltip(f"{value_column}:Q", format=".3f")],
        )
        .properties(title=title, height=350)
    )


# ============================================================
# 2. Select a model and an image
# ============================================================

st.title("Run-Length-Codierung mit und ohne KI")
st.caption("Demonstrationskit – Seminar Datenkompression")

tab_ai, tab_rle = st.tabs(["KI-Vergleich", "RLE-Labor"])

with tab_ai:
    st.header("Versuchsauswahl")
    col_model, col_image = st.columns(2)

    with col_model:
        model_name = st.selectbox("KI-Modell", MODEL_NAMES)

    if model_name == "Restormer":
        image_names = [
            f"kodim{i:02d}"
            for i in range(1, 25)
            if all(
                (RESTORMER_DIR / f"kodim{i:02d}_{suffix}.tiff").is_file()
                for suffix in ("clean", "noisy", "restormer")
            )
        ]
    elif model_name in BMP_KODAK_MODELS:
        result_dir, model_suffix = BMP_KODAK_MODELS[model_name]
        image_names = sorted(
            (
                path.name.removesuffix("_clean.bmp")
                for path in SOURCE_KODAK_DIR.glob("*_clean.bmp")
                if (SOURCE_KODAK_DIR / path.name.replace("_clean.bmp", "_noisy.bmp")).is_file()
                and (result_dir / path.name.replace("_clean.bmp", f"_{model_suffix}.bmp")).is_file()
            ),
            key=quantile_sort_key,
        )
    else:
        image_names = [
            path.name.removesuffix("_clean.png")
            for path in sorted(AUTOENCODER_DIR.glob("kodim*_clean.png"))
            if (AUTOENCODER_DIR / path.name.replace("_clean.png", "_noisy.png")).is_file()
            and (AUTOENCODER_DIR / path.name.replace("_clean.png", "_autoencoder.png")).is_file()
        ]

    if not image_names:
        st.error("Keine vollständigen Bilddaten für das gewählte Modell gefunden.")
        st.stop()

    with col_image:
        image_name = st.selectbox("Kodak-Bild", image_names)

    if model_name == "Restormer":
        image_paths = {
            "Originalbild": RESTORMER_DIR / f"{image_name}_clean.tiff",
            "Verrauschtes Bild": RESTORMER_DIR / f"{image_name}_noisy.tiff",
            "Nach KI-Verarbeitung": RESTORMER_DIR / f"{image_name}_restormer.tiff",
        }
    elif model_name in BMP_KODAK_MODELS:
        result_dir, model_suffix = BMP_KODAK_MODELS[model_name]
        image_paths = {
            "Originalbild": SOURCE_KODAK_DIR / f"{image_name}_clean.bmp",
            "Verrauschtes Bild": SOURCE_KODAK_DIR / f"{image_name}_noisy.bmp",
            "Nach KI-Verarbeitung": result_dir / f"{image_name}_{model_suffix}.bmp",
        }
    else:
        image_paths = {
            "Originalbild": AUTOENCODER_DIR / f"{image_name}_clean.png",
            "Verrauschtes Bild": AUTOENCODER_DIR / f"{image_name}_noisy.png",
            "Nach KI-Verarbeitung": AUTOENCODER_DIR / f"{image_name}_autoencoder.png",
        }

    images = {
        title: load_rgb(str(path), path.stat().st_mtime_ns)
        for title, path in image_paths.items()
    }
    clean, noisy, restored = (images[title] for title in IMAGE_ORDER)


    # ============================================================
    # 3. Image comparison and image quality
    # ============================================================

    st.header("Bildvergleich")
    for column, title in zip(st.columns(3), IMAGE_ORDER):
        with column:
            st.subheader(title)
            st.image(images[title], use_container_width=True)

    psnr_noisy = peak_signal_noise_ratio(clean, noisy, data_range=255)
    psnr_restored = peak_signal_noise_ratio(clean, restored, data_range=255)
    ssim_noisy = structural_similarity(clean, noisy, data_range=255, channel_axis=-1)
    ssim_restored = structural_similarity(clean, restored, data_range=255, channel_axis=-1)

    st.header("Bildqualität")
    quality_1, quality_2 = st.columns(2)
    quality_1.metric("PSNR nach KI", f"{psnr_restored:.2f} dB", f"{psnr_restored - psnr_noisy:+.2f} dB")
    quality_2.metric("SSIM nach KI", f"{ssim_restored:.4f}", f"{ssim_restored - ssim_noisy:+.4f}")
    st.caption(
        f"Verrauschtes Bild: PSNR {psnr_noisy:.2f} dB, SSIM {ssim_noisy:.4f}. "
        "PSNR und SSIM werden gegen das Originalbild berechnet."
    )


    # ============================================================
    # 4. Interactive row-by-row run analysis
    # ============================================================

    st.header("RLE-Visualisierung")
    st.write("Ein Run ist eine Folge unmittelbar aufeinanderfolgender Pixel mit identischem Wert.")

    col_channel, col_row = st.columns(2)
    with col_channel:
        channel_name = st.selectbox("Farbkanal", list(CHANNELS))
    with col_row:
        height = min(image.shape[0] for image in images.values())
        row_index = st.slider("Bildzeile", 0, height - 1, height // 2)

    run_rows = []
    for title in IMAGE_ORDER:
        pixels = images[title][row_index, :, CHANNELS[channel_name]]
        lengths = run_lengths(pixels)
        run_rows.append({
            "Bild": title,
            "Pixel": len(pixels),
            "Anzahl Runs": len(lengths),
            "Mittlere Runlänge": round(float(lengths.mean()), 3),
            "Maximale Runlänge": int(lengths.max()),
        })

    run_df = pd.DataFrame(run_rows)
    st.dataframe(run_df, hide_index=True, use_container_width=True)
    st.altair_chart(
        ordered_chart(run_df, "Anzahl Runs", "Anzahl der Runs", "RLE: Anzahl der Runs"),
        use_container_width=True,
    )
    st.caption(
        "Weniger Runs können günstig für RLE sein. Die Balken beginnen bei Null. "
        "Die Run-Zählung bezieht sich nur auf die gewählte Bildzeile und den Farbkanal."
    )


    # ============================================================
    # 5. Real TIFF PackBits sizes
    # ============================================================

    st.header("Tatsächliche RLE-Dateigröße")
    compression_method = st.radio(
        "Kompressionsverfahren",
        ["Standard PackBits", "Channel-wise PackBits"],
        horizontal=True,
    )

    all_sizes = {
        title: calculate_packbits_sizes(str(path), path.stat().st_mtime_ns)
        for title, path in image_paths.items()
    }
    size_index = 0 if compression_method == "Standard PackBits" else 1
    sizes = [all_sizes[title][size_index] for title in IMAGE_ORDER]
    size_df = pd.DataFrame({
        "Bild": IMAGE_ORDER,
        "Größe (MB)": [size / 1e6 for size in sizes],
        "Größe (Bytes)": sizes,
    })

    st.altair_chart(
        ordered_chart(size_df, "Größe (MB)", "RLE-Dateigröße (MB)", "TIFF PackBits"),
        use_container_width=True,
    )
    reduction = (sizes[1] - sizes[2]) / sizes[1] * 100
    st.metric("Größenreduktion gegenüber verrauschtem Bild", f"{reduction:+.2f} %")
    st.dataframe(size_df, hide_index=True, use_container_width=True)
    st.caption(
        "Die TIFF-PackBits-Größen werden aus den ausgewählten RGB-Bildern neu berechnet. "
        "Standard: ein RGB-TIFF; Channel-wise: Summe von drei Graustufen-TIFFs. "
        "Dateiheader sind enthalten."
    )


    # ============================================================
    # 6. Heatmaps for the selected channel and block size
    # ============================================================

    st.header("RLE-Komprimierbarkeit – Heatmap")
    st.write("Die Heatmaps zeigen die Häufigkeit identischer horizontal benachbarter Pixel pro Bildblock.")

    heatmap_col_1, heatmap_col_2 = st.columns(2)
    with heatmap_col_1:
        block_size = st.select_slider("Blockgröße", options=[8, 16, 32, 64], value=32)
    with heatmap_col_2:
        heatmap_channel = st.selectbox("Farbkanal für die Heatmap", list(CHANNELS), key="heatmap_channel")

    heatmaps = {
        title: calculate_heatmap(
            str(image_paths[title]),
            image_paths[title].stat().st_mtime_ns,
            CHANNELS[heatmap_channel],
            block_size,
        )
        for title in IMAGE_ORDER
    }

    # Use one color scale for all three heatmaps to preserve comparability.
    # The upper bound is adapted to the selected images to reveal low repetition rates.
    color_max = max(0.10, max(float(hm.max()) for hm in heatmaps.values()))
    heatmap_cmap = LinearSegmentedColormap.from_list(
        "rle_repetition", ["#D9534F", "#F0C75E", "#35A879"]
    )

    repetition_values = {}
    for column, title in zip(st.columns(3), IMAGE_ORDER):
        heatmap = heatmaps[title]
        repetition_values[title] = float(heatmap.mean() * 100)
        with column:
            st.subheader(title)
            fig, ax = plt.subplots(figsize=(6, 4))
            ax.imshow(heatmap, cmap=heatmap_cmap, vmin=0, vmax=color_max, interpolation="nearest")
            ax.axis("off")
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)
            st.caption(f"Mittlerer Wiederholungsanteil: {repetition_values[title]:.2f} %")

    st.caption(
        f"Gemeinsame Farbskala für alle drei Heatmaps: 0 bis {color_max * 100:.1f} % "
        "identischer horizontaler Pixelpaare pro Block. "
        "Die Farbskala passt sich dem ausgewählten Bild und den Einstellungen an."
    )


    # ============================================================
    # 7. Dynamic interpretation for the current model and image
    # ============================================================

    original_pct = repetition_values["Originalbild"]
    noisy_pct = repetition_values["Verrauschtes Bild"]
    restored_pct = repetition_values["Nach KI-Verarbeitung"]

    def change_text(before, after, phase):
        change = after - before
        if change > 0.005:
            return f"{phase}: Der Wiederholungsanteil steigt um {change:.2f} Prozentpunkte."
        if change < -0.005:
            return f"{phase}: Der Wiederholungsanteil sinkt um {abs(change):.2f} Prozentpunkte."
        return f"{phase}: Der Wiederholungsanteil bleibt nahezu unverändert."

    st.info(
        f"**Interpretation – {image_name} / {model_name} / {heatmap_channel} / "
        f"{block_size} × {block_size} Pixel:**\n\n"
        f"Originalbild: **{original_pct:.2f} %** · "
        f"Verrauschtes Bild: **{noisy_pct:.2f} %** · "
        f"Nach KI-Verarbeitung: **{restored_pct:.2f} %**.\n\n"
        f"{change_text(original_pct, noisy_pct, 'Durch Rauschen')} "
        f"{change_text(noisy_pct, restored_pct, 'Durch KI-Verarbeitung')}\n\n"
        "Mehr identische Pixelpaare können längere Runs begünstigen. "
        "Ob die TIFF-Datei wirklich kleiner wird, zeigt der PackBits-Vergleich; "
        "die Bildqualität zeigen PSNR und SSIM."
    )

    st.markdown("""
**So liest man die Heatmap:**

- 🟢 **Grün:** Hoher Wiederholungsanteil innerhalb der gemeinsamen Farbskala.
- 🟡 **Gelb:** Mittlerer Wiederholungsanteil.
- 🔴 **Rot:** Niedriger Wiederholungsanteil.

**Berechnung:** Ein Bild wird in Blöcke (z. B. 32 × 32 Pixel) unterteilt.
Für jeden Block wird der Anteil identischer horizontal benachbarter Pixelwerte
im ausgewählten Farbkanal gemessen.

**Beispiel:** [120, 120, 120, 87, 87, 45] → 3 von 5 benachbarten
Pixelpaaren sind identisch = **60 %**.

*Hinweis: Der Blockmittelwert ist ein RLE-Indikator, keine tatsächliche
TIFF-PackBits-Kompressionsrate. Die Heatmap-Farbskala wird zur besseren
Erkennbarkeit angepasst und gilt innerhalb eines Vergleichs für alle drei Bilder.*
""")


# ============================================================
# 8. RLE-Labor tab (interactive RLE parameters on BMP bytes)
# ============================================================

with tab_rle:
    st.header("RLE-Labor")
    st.caption(
        "Interaktive RLE-Komprimierung auf dem BMP-Bytestrom (analog zu rletest, inkl. 16-Byte-Header)."
    )

    source_mode = st.radio(
        "Bildquelle",
        ["Originalbild aus Demokit", "Eigene BMP-Datei hochladen"],
        horizontal=True,
        key="rle_source_mode",
    )

    raw_bytes = None
    display_name = ""

    if source_mode == "Originalbild aus Demokit":
        available_sources = [
            folder.name
            for folder in sorted(SOURCE_IMAGES_DIR.iterdir())
            if folder.is_dir() and any(folder.glob("*.bmp"))
        ]
        if available_sources:
            ordered_sources = [s for s in SOURCE_LABELS if s in available_sources] + [
                s for s in available_sources if s not in SOURCE_LABELS
            ]
            col_src, col_file = st.columns(2)
            with col_src:
                selected_source = st.selectbox(
                    "Datensatz",
                    ordered_sources,
                    format_func=lambda key: SOURCE_LABELS.get(key, key),
                    key="rle_dataset",
                )
            source_dir = SOURCE_IMAGES_DIR / selected_source
            bmp_files = sorted(
                source_dir.glob("*.bmp"),
                key=lambda path: quantile_sort_key(path.stem),
            )
            with col_file:
                selected_path = st.selectbox(
                    "BMP-Datei",
                    bmp_files,
                    format_func=lambda path: path.name,
                    key="rle_bmp_file",
                )
            raw_bytes = selected_path.read_bytes()
            display_name = f"{selected_source}/{selected_path.name}"
        else:
            st.warning("Keine Originalbilder unter source_images/ gefunden.")
    else:
        uploaded_file = st.file_uploader(
            "Lokale BMP-Datei hochladen",
            type=["bmp"],
            key="rle_bmp_uploader",
        )
        if uploaded_file is not None:
            raw_bytes = uploaded_file.getvalue()
            display_name = uploaded_file.name
        else:
            st.info("Bitte eine lokale BMP-Datei auswählen.")

    if raw_bytes is not None:
        opt = cached_find_optimal_rle(raw_bytes)
        image_id = f"{source_mode}:{display_name}:{hashlib.md5(raw_bytes).hexdigest()}"
        if st.session_state.get("rle_last_image_id") != image_id:
            st.session_state["rle_last_image_id"] = image_id
            st.session_state["rle_word_bits"] = opt["word_bits"]
            st.session_state["rle_stride"] = opt["stride"]
            st.session_state["rle_count_bits"] = opt["count_bits"]
            st.session_state["rle_packbits"] = opt["packbits"]

        opt_mode = "PackBits" if opt["packbits"] else "Classic"
        opt_pct = (opt["compressed_bytes"] / len(raw_bytes) * 100.0) if raw_bytes else 100.0
        st.info(
            f"**Optimale RLE-Konfiguration:** Wortgröße **{opt['word_bits']} Bit** · "
            f"Stride **{opt['stride']}** · Countsize **{opt['count_bits']} Bit** · "
            f"Modus **{opt_mode}** → **{opt_pct:.2f} %** "
            f"({opt['compressed_bytes']:,} Bytes / {len(raw_bytes):,} Bytes)"
        )

        col_preview, col_params = st.columns([1, 1.2])

        with col_preview:
            try:
                with Image.open(BytesIO(raw_bytes)) as img:
                    preview_img = img.copy()
                    img_info = f"{preview_img.width} × {preview_img.height} px · Modus {preview_img.mode}"
                st.image(preview_img, width="stretch")
                st.caption(f"{display_name} · {img_info} · {len(raw_bytes):,} Bytes")
            except Exception as exc:
                st.warning(f"Vorschau konnte nicht geladen werden ({exc}).")
                st.caption(f"{display_name} · {len(raw_bytes):,} Bytes")

        with col_params:
            word_bits = st.select_slider(
                "Wortgröße (Bit)",
                options=[1, 2, 4, 8],
                key="rle_word_bits",
            )
            stride = st.slider(
                "Stride",
                min_value=1,
                max_value=8,
                step=1,
                key="rle_stride",
            )
            count_bits = st.slider(
                "Countsize (Bit)",
                min_value=4,
                max_value=12,
                step=1,
                key="rle_count_bits",
            )
            use_packbits = st.toggle(
                "PackBits verwenden",
                key="rle_packbits",
            )

            runs = cached_extract_runs(raw_bytes, word_bits, stride)
            compressed_bytes = compressed_size_from_runs(runs, word_bits, count_bits, use_packbits)
            orig_bytes = len(raw_bytes)
            relative_pct = (compressed_bytes / orig_bytes * 100.0) if orig_bytes else 100.0

            m1, m2, m3 = st.columns(3)
            m1.metric("Originalgröße", f"{orig_bytes / 1024:.1f} KB")
            m2.metric("RLE-Größe", f"{compressed_bytes / 1024:.1f} KB")
            m3.metric(
                "Relative Größe",
                f"{relative_pct:.2f} %",
                delta=f"{relative_pct - 100.0:+.2f} %",
                delta_color="inverse",
            )

            mode_label = "PackBits" if use_packbits else "Classic"
            st.caption(
                f"Exakt: {compressed_bytes:,} Bytes / {orig_bytes:,} Bytes · "
                f"Konfiguration: Wortgröße={word_bits} Bit, Stride={stride}, "
                f"Countsize={count_bits} Bit, Modus={mode_label}"
            )
