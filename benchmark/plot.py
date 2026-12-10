"""Plot canonical 12-lead ECGs on fixed-size ECG grid paper."""

from functools import lru_cache
import io

import numpy as np
from PIL import Image, ImageDraw

from toolbox.leads import LEADS, select_leads

# Standard surface ECG calibration (25 mm/s, 10 mm/mV) over 10 seconds at 500 Hz.
SAMPLE_RATE = 500
SECONDS = 10
SAMPLES = SAMPLE_RATE * SECONDS
MM_PER_SECOND, MM_PER_MV = 25, 10
PANEL_WIDTH_MM, PANEL_HEIGHT_MM = 256, 48
LEFT_MM = 4
COLUMNS, ROWS = 2, 6
PIXELS_PER_MM = 2
GRID_MAJOR, GRID_MINOR = "#e7a5a5", "#f9e6e6"


@lru_cache(maxsize=2)
def ecg_paper(pixels_per_mm: int = PIXELS_PER_MM) -> tuple[Image.Image, np.ndarray]:
    """Build one blank ECG grid panel and its per-sample x coordinates."""
    width = PANEL_WIDTH_MM * pixels_per_mm
    height = PANEL_HEIGHT_MM * pixels_per_mm
    left = LEFT_MM * pixels_per_mm
    midline = height // 2
    duration_mm = SECONDS * MM_PER_SECOND
    right = left + duration_mm * pixels_per_mm

    paper = Image.new("RGB", (width, height), "white")
    pen = ImageDraw.Draw(paper)
    for mm in range(duration_mm + 1):
        x = left + mm * pixels_per_mm
        pen.line((x, 0, x, height - 1), fill=GRID_MAJOR if mm % 5 == 0 else GRID_MINOR)
    for mm in range(PANEL_HEIGHT_MM):
        y = mm * pixels_per_mm
        color = GRID_MAJOR if (y - midline) % (5 * pixels_per_mm) == 0 else GRID_MINOR
        pen.line((left, y, right, y), fill=color)

    sample_x = left + np.rint(np.arange(SAMPLES) * MM_PER_SECOND * pixels_per_mm / SAMPLE_RATE)
    return paper, sample_x


def plot_ecg(signal: np.ndarray, leads=None, *,
             pixels_per_mm: int = PIXELS_PER_MM) -> Image.Image:
    """Render selected leads on a fixed 2x6 12-lead grid; unselected panels stay blank."""
    if pixels_per_mm <= 0:
        raise ValueError("pixels_per_mm must be positive")
    visible = set(select_leads(leads))
    ecg = np.asarray(signal, dtype=np.float32)
    if ecg.shape != (len(LEADS), SAMPLES):
        raise ValueError(f"Expected a ({len(LEADS)}, {SAMPLES}) ECG in mV, got {ecg.shape}")

    paper, sample_x = ecg_paper(pixels_per_mm)
    width, height = paper.size
    midline = height // 2
    trace_width = max(1, round(pixels_per_mm / 4))
    label_padding = round(1.5 * pixels_per_mm)
    label_position = (LEFT_MM * pixels_per_mm + label_padding, label_padding)

    image = Image.new("RGB", (COLUMNS * width, ROWS * height))
    points = np.empty((SAMPLES, 2), dtype=np.int32)
    points[:, 0] = sample_x
    for i, lead in enumerate(LEADS):
        panel = paper.copy()
        if lead in visible:
            if not np.isfinite(ecg[i]).all():
                raise ValueError(f"Lead {lead} contains nonfinite values")
            pen = ImageDraw.Draw(panel)
            centered = ecg[i] - np.median(ecg[i])
            points[:, 1] = np.rint(midline - MM_PER_MV * pixels_per_mm * centered)
            pen.line(points.ravel().tolist(), fill="black", width=trace_width)
            pen.text(label_position, lead, fill="black", font_size=5 * pixels_per_mm)
        image.paste(panel, (i // ROWS * width, i % ROWS * height))
    return image


def ecg_png(signal: np.ndarray, leads=None, *,
            pixels_per_mm: int = PIXELS_PER_MM) -> bytes:
    """Render selected ECG leads as PNG bytes."""
    buffer = io.BytesIO()
    plot_ecg(signal, leads, pixels_per_mm=pixels_per_mm).save(buffer, format="PNG")
    return buffer.getvalue()
