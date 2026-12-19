"""
Visual Similarity Model
Detects logo spoofing, UI cloning, and fake login pages using
perceptual hashing, histogram comparison, and structural similarity.
Works without deep learning — uses PIL + scipy.
"""

import os, io, base64, math
from pathlib import Path
from typing import List, Tuple, Dict, Optional
from dataclasses import dataclass, field

import numpy as np

try:
    from PIL import Image, ImageStat, ImageFilter, ImageOps
    PIL_OK = True
except ImportError:
    PIL_OK = False

try:
    from scipy.spatial.distance import cosine as cosine_dist
    SCIPY_OK = True
except ImportError:
    SCIPY_OK = False


ROOT   = Path(__file__).resolve().parents[2]
SS_DIR = ROOT / "data" / "screenshots"


@dataclass
class VisualSimilarityResult:
    phash_similarity:   float = 0.0   # perceptual hash similarity 0-1
    histogram_sim:      float = 0.0   # color histogram similarity 0-1
    structural_sim:     float = 0.0   # structural (edge pattern) similarity
    layout_score:       float = 0.0   # login form layout detection score
    logo_detected:      bool  = False
    warning_colors:     bool  = False
    is_login_page:      bool  = False
    ui_clone_score:     float = 0.0   # overall UI cloning risk
    visual_indicators:  List[str] = field(default_factory=list)
    verdict:            str   = "UNKNOWN"  # CLONE | SUSPICIOUS | ORIGINAL


# ── Perceptual Hash ────────────────────────────────────────────────────────────

def phash(img: "Image.Image", hash_size: int = 16) -> np.ndarray:
    """
    Perceptual hash: resize → grayscale → DCT-like average hash.
    Returns binary hash vector of length hash_size^2.
    """
    small = img.convert("L").resize((hash_size, hash_size), Image.LANCZOS)
    pixels = np.array(small, dtype=np.float32)
    mean   = pixels.mean()
    return (pixels > mean).astype(np.uint8).flatten()


def phash_similarity(h1: np.ndarray, h2: np.ndarray) -> float:
    """Hamming similarity: 1 = identical, 0 = completely different."""
    if len(h1) != len(h2):
        return 0.0
    matches = np.sum(h1 == h2)
    return float(matches) / len(h1)


# ── Color Histogram ────────────────────────────────────────────────────────────

def color_histogram(img: "Image.Image", bins: int = 32) -> np.ndarray:
    """
    Compute normalized RGB histogram.
    Returns flat array of length bins*3.
    """
    img_small = img.resize((128, 128)).convert("RGB")
    r, g, b   = img_small.split()
    hist = []
    for channel in [r, g, b]:
        h = channel.histogram()
        # Bin down from 256 to `bins`
        step = 256 // bins
        binned = [sum(h[i:i+step]) for i in range(0, 256, step)]
        total  = max(sum(binned), 1)
        hist.extend([v / total for v in binned])
    return np.array(hist, dtype=np.float32)


def histogram_similarity(h1: np.ndarray, h2: np.ndarray) -> float:
    """Cosine similarity between two histograms."""
    if SCIPY_OK:
        return max(0.0, float(1.0 - cosine_dist(h1, h2)))
    # Fallback: dot product
    dot = float(np.dot(h1, h2))
    norm = float(np.linalg.norm(h1) * np.linalg.norm(h2))
    return dot / max(norm, 1e-9)


# ── Structural / Edge Similarity ───────────────────────────────────────────────

def edge_map(img: "Image.Image", size=(64, 64)) -> np.ndarray:
    """Extract edge density map for layout comparison."""
    gray  = img.convert("L").resize(size, Image.LANCZOS)
    edges = gray.filter(ImageFilter.FIND_EDGES)
    return np.array(edges, dtype=np.float32).flatten() / 255.0


def structural_similarity(e1: np.ndarray, e2: np.ndarray) -> float:
    """Structural similarity via normalized cross-correlation."""
    if len(e1) != len(e2):
        return 0.0
    norm1 = np.linalg.norm(e1)
    norm2 = np.linalg.norm(e2)
    if norm1 < 1e-9 or norm2 < 1e-9:
        return 0.0
    return float(np.dot(e1 / norm1, e2 / norm2))


# ── Layout Detection ───────────────────────────────────────────────────────────

def detect_login_layout(img: "Image.Image") -> Tuple[float, List[str]]:
    """
    Detect login page layout patterns:
    - Centered white form box on colored background
    - Input field bands (horizontal light strips)
    - Logo region at top
    - Warning color bands
    Returns (score 0-1, list of indicators)
    """
    indicators = []
    scores = []

    w, h = img.size
    rgb   = img.convert("RGB")
    stat  = ImageStat.Stat(rgb)
    brightness = sum(stat.mean[:3]) / 3

    # ── Centered form detection ────────────────────────────────────────
    center = rgb.crop((w // 4, h // 4, 3 * w // 4, 3 * h // 4))
    border = rgb.crop((0, 0, w // 4, h))
    bc_stat = ImageStat.Stat(center)
    bb_stat = ImageStat.Stat(border)
    center_brightness = sum(bc_stat.mean[:3]) / 3
    border_brightness = sum(bb_stat.mean[:3]) / 3
    form_score = min(max(center_brightness - border_brightness, 0) / 80, 1.0)
    if form_score > 0.4:
        indicators.append("centered_white_form")
        scores.append(form_score)

    # ── Input field detection (horizontal light bands) ─────────────────
    gray      = rgb.convert("L").resize((200, 200))
    gray_arr  = np.array(gray)
    row_means = gray_arr.mean(axis=1)
    light_bands = sum(1 for v in row_means if v > 230)
    band_score  = min(light_bands / 200, 1.0)
    if band_score > 0.25:
        indicators.append("input_field_bands")
        scores.append(band_score)

    # ── Logo region (top-center high contrast) ─────────────────────────
    logo_region  = rgb.crop((w // 4, 0, 3 * w // 4, h // 6))
    logo_stat    = ImageStat.Stat(logo_region)
    logo_contrast = sum(logo_stat.stddev[:3]) / 3 / 128
    if logo_contrast > 0.3:
        indicators.append("logo_region_detected")
        scores.append(min(logo_contrast, 1.0))

    # ── Warning color detection (red/orange bands) ─────────────────────
    small = rgb.resize((100, 100))
    pixels = list(small.getdata())
    red_pixels = sum(1 for r, g, b in pixels
                     if r > 160 and r > g * 1.4 and r > b * 1.4)
    red_ratio  = red_pixels / len(pixels)
    if red_ratio > 0.10:
        indicators.append(f"warning_color_ratio:{red_ratio:.2f}")
        scores.append(min(red_ratio * 3, 1.0))

    # ── Button region (colored rectangle in lower center) ─────────────
    btn_region = rgb.crop((w // 4, 2 * h // 3, 3 * w // 4, 5 * h // 6))
    btn_stat   = ImageStat.Stat(btn_region)
    btn_sat    = sum(btn_stat.stddev[:3]) / 3
    if btn_sat > 40:
        indicators.append("button_region")
        scores.append(min(btn_sat / 128, 1.0))

    final_score = sum(scores) / max(len(scores) * 2, 1) if scores else 0.0
    return min(1.0, final_score), indicators


# ── Main Visual Similarity Engine ─────────────────────────────────────────────

class VisualSimilarityEngine:
    """
    Compares a query screenshot against a reference database of
    legitimate brand pages to detect visual cloning/spoofing.

    Usage:
        engine = VisualSimilarityEngine()
        engine.add_reference("paypal", paypal_img)
        result = engine.analyze(query_img)
    """

    CLONE_THRESHOLD    = 0.75
    SUSPICIOUS_THRESHOLD = 0.50

    def __init__(self):
        self.references: Dict[str, Dict] = {}

    def add_reference(self, name: str, img: "Image.Image"):
        """Add a legitimate brand reference image to the database."""
        self.references[name] = {
            "phash":     phash(img),
            "histogram": color_histogram(img),
            "edges":     edge_map(img),
        }

    def add_reference_path(self, name: str, path: str):
        if not PIL_OK:
            return
        with Image.open(path) as img:
            self.add_reference(name, img.convert("RGB"))

    def add_reference_b64(self, name: str, b64: str):
        if not PIL_OK:
            return
        if "," in b64:
            b64 = b64.split(",", 1)[1]
        data = base64.b64decode(b64)
        with Image.open(io.BytesIO(data)) as img:
            self.add_reference(name, img.convert("RGB"))

    def analyze(self, img: "Image.Image") -> VisualSimilarityResult:
        """Full visual analysis of a query screenshot."""
        result = VisualSimilarityResult()

        if not PIL_OK:
            result.verdict = "UNKNOWN"
            return result

        # ── Query fingerprints ─────────────────────────────────────────
        q_phash = phash(img)
        q_hist  = color_histogram(img)
        q_edges = edge_map(img)

        # ── Layout analysis ────────────────────────────────────────────
        result.layout_score, result.visual_indicators = detect_login_layout(img)
        result.is_login_page  = result.layout_score > 0.4
        result.logo_detected  = "logo_region_detected" in result.visual_indicators
        result.warning_colors = any("warning_color" in ind
                                    for ind in result.visual_indicators)

        # ── Compare against references ─────────────────────────────────
        best_phash = 0.0
        best_hist  = 0.0
        best_struct = 0.0
        best_match  = None

        for name, ref in self.references.items():
            ph  = phash_similarity(q_phash, ref["phash"])
            hi  = histogram_similarity(q_hist, ref["histogram"])
            st  = structural_similarity(q_edges, ref["edges"])
            avg = (ph + hi + st) / 3

            if ph > best_phash:
                best_phash, best_match = ph, name
            if hi > best_hist:
                best_hist = hi
            if st > best_struct:
                best_struct = st

        result.phash_similarity  = best_phash
        result.histogram_sim     = best_hist
        result.structural_sim    = best_struct

        if best_match:
            result.visual_indicators.append(f"matches_reference:{best_match}")

        # ── UI clone score ─────────────────────────────────────────────
        if self.references:
            clone_signal = (best_phash * 0.40 +
                            best_hist  * 0.30 +
                            best_struct* 0.30)
            result.ui_clone_score = clone_signal
        else:
            # No references — use layout alone
            result.ui_clone_score = result.layout_score * 0.5

        # ── Verdict ────────────────────────────────────────────────────
        combined = (result.ui_clone_score * 0.60 + result.layout_score * 0.40)
        if combined >= self.CLONE_THRESHOLD:
            result.verdict = "CLONE"
        elif combined >= self.SUSPICIOUS_THRESHOLD:
            result.verdict = "SUSPICIOUS"
        else:
            result.verdict = "ORIGINAL"

        return result

    def analyze_path(self, path: str) -> VisualSimilarityResult:
        if not PIL_OK or not Path(path).exists():
            return VisualSimilarityResult(verdict="UNKNOWN")
        with Image.open(path) as img:
            return self.analyze(img.convert("RGB"))

    def analyze_b64(self, b64: str) -> VisualSimilarityResult:
        if not PIL_OK:
            return VisualSimilarityResult(verdict="UNKNOWN")
        try:
            if "," in b64:
                b64 = b64.split(",", 1)[1]
            data = base64.b64decode(b64)
            with Image.open(io.BytesIO(data)) as img:
                return self.analyze(img.convert("RGB"))
        except Exception:
            return VisualSimilarityResult(verdict="UNKNOWN")

    def generate_synthetic_references(self):
        """
        Generate synthetic PIL reference images for major brands.
        Used when real screenshots are unavailable.
        """
        if not PIL_OK:
            return

        brands = {
            "paypal":    ((0, 112, 184), "PayPal"),
            "google":    ((66, 133, 244), "Google"),
            "microsoft": ((0, 120, 212),  "Microsoft"),
            "amazon":    ((255, 153, 0),  "Amazon"),
            "apple":     ((100, 100, 100),"Apple"),
            "facebook":  ((24, 119, 242), "Facebook"),
        }

        from PIL import ImageDraw
        for brand, (color, label) in brands.items():
            img = Image.new("RGB", (800, 600), color=(245, 245, 248))
            draw = ImageDraw.Draw(img)

            # Header
            draw.rectangle([0, 0, 800, 70], fill=color)
            draw.text((30, 22), label, fill="white")

            # Login form box
            draw.rectangle([230, 120, 570, 480],
                           fill="white", outline=(200, 200, 200), width=1)

            # Title
            draw.text((300, 145), f"Sign in to {label}", fill=(30, 30, 30))

            # Input fields
            for ypos in [210, 280]:
                draw.rectangle([250, ypos, 550, ypos + 40],
                               fill=(248, 248, 248), outline=(180, 180, 180))

            # Button
            draw.rectangle([250, 350, 550, 395], fill=color)
            draw.text((350, 362), "Sign In", fill="white")

            self.add_reference(brand, img)

        print(f"  [VisualSim] {len(brands)} synthetic brand references added")
