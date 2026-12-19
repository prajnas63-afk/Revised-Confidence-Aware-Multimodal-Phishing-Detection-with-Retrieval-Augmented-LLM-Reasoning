"""
Multimodal Feature Extraction Pipeline
Extracts URL, Text, and Image features from the unified dataset.
"""
import re, math, base64, io, os, sys
from pathlib import Path
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from tqdm import tqdm

try:
    from PIL import Image, ImageStat, ImageFilter
    PIL_OK = True
except ImportError:
    PIL_OK = False


# ── URL Features ──────────────────────────────────────────────────────────────

SUSPICIOUS_TLDS = {".xyz",".tk",".ml",".ga",".cf",".gq",".pw",".top",
                   ".click",".download",".link",".bid",".win",".loan",".info"}
TRUSTED_DOMAINS = {"google.com","microsoft.com","apple.com","amazon.com",
                   "paypal.com","facebook.com","github.com","linkedin.com",
                   "stackoverflow.com","wikipedia.org","youtube.com","twitter.com"}
PHISH_KW = ["login","signin","verify","secure","account","update","confirm",
            "banking","password","suspended","alert","validate","authenticate",
            "webscr","ebayisapi"]
SHORTENERS = {"bit.ly","tinyurl.com","t.co","goo.gl","ow.ly","buff.ly"}
IP_RE = re.compile(r"(?:(?:25[0-5]|2[0-4]\d|[01]?\d\d?)\.){3}(?:25[0-5]|2[0-4]\d|[01]?\d\d?)")


def extract_url_features(url: str) -> np.ndarray:
    if not url or not isinstance(url, str):
        return np.zeros(17, dtype=np.float32)
    import urllib.parse
    raw = url.strip()
    if not raw.startswith(("http://","https://")):
        raw = "http://" + raw
    try:
        p = urllib.parse.urlparse(raw)
    except Exception:
        return np.zeros(17, dtype=np.float32)
    netloc = p.netloc or ""
    path   = p.path   or ""
    parts  = netloc.split(".")
    domain = ".".join(parts[-2:]) if len(parts) >= 2 else netloc
    tld    = "."+parts[-1] if parts else ""
    sub_count = max(0, len(parts)-2)
    lower = raw.lower()
    kw_matches = sum(1 for k in PHISH_KW if k in lower)

    def entropy(s):
        if not s: return 0.0
        freq = {}
        for c in s: freq[c] = freq.get(c,0)+1
        n = len(s)
        return -sum((v/n)*math.log2(v/n) for v in freq.values())

    trusted = 1.0 if domain.lower() in TRUSTED_DOMAINS else 0.0
    brand_spoof = 0.0
    for td in TRUSTED_DOMAINS:
        brand = td.split(".")[0]
        if brand in netloc.lower() and not netloc.lower().endswith(td):
            brand_spoof = 1.0; break

    feats = np.array([
        min(len(url)/512, 1.0),
        min(raw.count(".")/20, 1.0),
        min(raw.count("-")/10, 1.0),
        float(raw.count("@") > 0),
        min(sum(c.isdigit() for c in raw)/50, 1.0),
        float(IP_RE.search(netloc) is not None),
        float(tld.lower() in SUSPICIOUS_TLDS),
        float(p.scheme == "https"),
        min(sub_count/5, 1.0),
        min(len([x for x in path.split("/") if x])/10, 1.0),
        min(kw_matches/5, 1.0),
        min(entropy(netloc)/6, 1.0),
        trusted,
        brand_spoof,
        float(domain.lower() in SHORTENERS),
        float("login" in lower or "signin" in lower),
        float("verify" in lower or "secure" in lower),
    ], dtype=np.float32)
    return feats


# ── Text Features ──────────────────────────────────────────────────────────────

URGENCY_W = ["urgent","immediately","suspended","verify now","click here",
             "limited time","account locked","unauthorized","confirm",
             "expire","security alert","act now","warning","breach",
             "unusual activity","24 hours","48 hours","your account"]
CRED_W    = ["password","username","credit card","ssn","social security",
             "bank account","cvv","pin","date of birth"]
BRANDS    = ["paypal","amazon","google","microsoft","apple","facebook",
             "netflix","ebay","instagram","bank","hdfc","sbi","irs","fedex","ups"]
SALUT     = ["dear customer","dear user","dear account holder","dear valued member",
             "dear client","valued subscriber"]
SUSPICIOUS_P = ["account will be","suspicious activity","unauthorized access",
                "verify your identity","confirm your details","enter your",
                "failure to comply","security breach","click the link",
                "you have won","you have been selected","lottery winner",
                "act immediately","kindly provide"]


def extract_text_features(text: str) -> np.ndarray:
    if not text or not isinstance(text, str):
        return np.zeros(15, dtype=np.float32)
    lower = text.lower()
    words = text.split()
    alpha = [c for c in text if c.isalpha()]
    uc_ratio = sum(1 for c in alpha if c.isupper()) / max(len(alpha),1)
    urgency  = min(sum(1 for w in URGENCY_W if w in lower)/5, 1.0)
    cred     = float(any(w in lower for w in CRED_W))
    brand    = min(sum(1 for b in BRANDS if b in lower)/3, 1.0)
    salut    = float(any(s in lower for s in SALUT))
    susp_p   = min(sum(1 for p in SUSPICIOUS_P if p in lower)/5, 1.0)
    links    = len(re.findall(r"https?://\S+", text))
    excl     = min(text.count("!")/10, 1.0)
    digits   = sum(c.isdigit() for c in text)
    has_ip   = float(bool(IP_RE.search(text)))
    gram     = _grammar_score(text)
    sent_len = len(words)/max(len(re.split(r"[.!?]+",text)),1)

    feats = np.array([
        urgency, cred, brand, salut, susp_p,
        min(uc_ratio, 1.0), excl,
        float(links > 0), min(links/10, 1.0),
        min(digits/100, 1.0), has_ip,
        gram, min(len(words)/500, 1.0),
        min(sent_len/30, 1.0),
        float(len(text) > 500),
    ], dtype=np.float32)
    return feats


def _grammar_score(text: str) -> float:
    patterns = [r"\b(we has|i has|they has)\b",
                r"\b(costumer|recieve|occured|definitly)\b",
                r"\s{2,}", r"\b(\w+)\s+\1\b"]
    count = sum(len(re.findall(p, text, re.I)) for p in patterns)
    return min(count/5, 1.0)


# ── Image Features ──────────────────────────────────────────────────────────────

def extract_image_features(image_path: str) -> np.ndarray:
    if not PIL_OK or not image_path or not Path(image_path).exists():
        return np.zeros(10, dtype=np.float32)
    try:
        with Image.open(image_path) as img:
            if img.mode not in ("RGB","RGBA"):
                img = img.convert("RGB")
            if img.mode == "RGBA":
                bg = Image.new("RGB", img.size, (255,255,255))
                bg.paste(img, mask=img.split()[3])
                img = bg

            w, h = img.size
            ar = w / max(h, 1)
            stat = ImageStat.Stat(img)
            brightness = sum(stat.mean[:3]) / 3 / 255
            contrast   = sum(stat.stddev[:3]) / 3 / 128

            small = img.resize((100,100))
            px = list(small.getdata())
            red_px = sum(1 for r,g,b in px if r>150 and r>g*1.5 and r>b*1.5)
            red_ratio = red_px / len(px)

            # Form detection
            gray = img.convert("L").resize((200,200))
            gpx  = list(gray.getdata())
            light_rows = sum(
                1 for row in range(200)
                if sum(gpx[row*200:(row+1)*200])/200 > 220
            )
            form_score = light_rows / 200

            # Logo region
            top = img.crop((w//4, 0, 3*w//4, h//6))
            logo_score = sum(ImageStat.Stat(top).stddev[:3]) / 3 / 128

            # Suspicious layout (center brighter than border)
            center = img.crop((w//4, h//4, 3*w//4, 3*h//4))
            border = img.crop((0, 0, w//4, h))
            bc = sum(ImageStat.Stat(center).mean[:3]) / 3
            bb = sum(ImageStat.Stat(border).mean[:3]) / 3
            layout_score = min(max(bc - bb, 0) / 100, 1.0)

            # Text density via edges
            edges = gray.filter(ImageFilter.FIND_EDGES)
            epx = list(edges.getdata())
            edge_density = sum(1 for p in epx if p > 50) / len(epx)

            return np.array([
                min(ar/3, 1.0), brightness, contrast,
                red_ratio, form_score, min(logo_score, 1.0),
                layout_score, min(edge_density*3, 1.0),
                float(brightness < 0.35),   # dark theme
                float(red_ratio > 0.15),    # warning colors
            ], dtype=np.float32)
    except Exception:
        return np.zeros(10, dtype=np.float32)


# ── Combined Feature Matrix ────────────────────────────────────────────────────

URL_DIM  = 17
TEXT_DIM = 15
IMG_DIM  = 10
TOTAL_DIM = URL_DIM + TEXT_DIM + IMG_DIM  # = 42


def build_feature_matrix(df: pd.DataFrame,
                          verbose: bool = True) -> Tuple[np.ndarray, np.ndarray]:
    """
    Build (X, y) from a combined dataset DataFrame.
    X shape: (N, 42)   y shape: (N,)
    """
    n = len(df)
    X = np.zeros((n, TOTAL_DIM), dtype=np.float32)
    y = df["label"].values.astype(int)

    url_col   = df["url"].fillna("").tolist()
    text_col  = df["text"].fillna("").tolist()
    image_col = df["image_path"].fillna("").tolist()

    for i in tqdm(range(n), desc="Extracting features", disable=not verbose):
        u = extract_url_features(url_col[i])
        t = extract_text_features(text_col[i])
        m = extract_image_features(image_col[i])
        X[i] = np.concatenate([u, t, m])

    return X, y


def feature_names() -> List[str]:
    url_names  = [f"url_{i}"  for i in range(URL_DIM)]
    text_names = [f"text_{i}" for i in range(TEXT_DIM)]
    img_names  = [f"img_{i}"  for i in range(IMG_DIM)]
    return url_names + text_names + img_names
