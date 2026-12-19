"""
Dataset Loaders — Multimodal Phishing Detection
Supports: PhishTank, OpenPhish, UCI Phishing Websites,
          Enron Email, Phishpedia (screenshots), SpamAssassin
Each loader returns a unified DataFrame with columns:
  [id, label, url, text, image_path, source, split]
label: 1 = phishing, 0 = legitimate
"""

import os, io, re, time, json, zipfile, tarfile, csv, random
import urllib.request, urllib.parse
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import requests
from tqdm import tqdm

# ── Paths ─────────────────────────────────────────────────────────────────────
ROOT       = Path(__file__).resolve().parents[2]
RAW_DIR    = ROOT / "data" / "raw"
PROC_DIR   = ROOT / "data" / "processed"
SS_DIR     = ROOT / "data" / "screenshots"
for d in [RAW_DIR, PROC_DIR, SS_DIR]:
    d.mkdir(parents=True, exist_ok=True)


# ─────────────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def _download(url: str, dest: Path, chunk=65536) -> bool:
    if dest.exists():
        print(f"  [cache] {dest.name}")
        return True
    print(f"  [download] {url[:70]}...")
    try:
        headers = {"User-Agent": "Mozilla/5.0 (research-project)"}
        r = requests.get(url, headers=headers, stream=True, timeout=30)
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        with open(dest, "wb") as f, tqdm(total=total, unit="B",
                unit_scale=True, desc=dest.name, leave=False) as bar:
            for chunk_data in r.iter_content(chunk_size=chunk):
                f.write(chunk_data)
                bar.update(len(chunk_data))
        return True
    except Exception as e:
        print(f"  [error] {e}")
        if dest.exists():
            dest.unlink()
        return False


def _split(df: pd.DataFrame, test_size=0.2, seed=42) -> pd.DataFrame:
    """Add a 'split' column: train/test."""
    rng = np.random.RandomState(seed)
    mask = rng.rand(len(df)) < test_size
    df = df.copy()
    df["split"] = np.where(mask, "test", "train")
    return df


# ─────────────────────────────────────────────────────────────────────────────
# 1. PhishTank  (real-time verified phishing URLs)
# ─────────────────────────────────────────────────────────────────────────────

class PhishTankLoader:
    """
    Downloads the public PhishTank verified feed (JSON, no API key needed).
    URL: http://data.phishtank.com/data/online-valid.json
    Columns produced: id, label=1, url, text='', image_path='', source
    """
    FEED_URL = "http://data.phishtank.com/data/online-valid.json"
    FALLBACK  = "https://raw.githubusercontent.com/mitchellkrogza/Phishing.Database/master/phishing-links-ACTIVE.txt"

    def load(self, max_samples: int = 2000) -> pd.DataFrame:
        dest = RAW_DIR / "phishtank.json"
        rows = []

        # --- try primary feed ---
        ok = _download(self.FEED_URL, dest)
        if ok and dest.exists():
            try:
                with open(dest) as f:
                    data = json.load(f)
                for i, entry in enumerate(data[:max_samples]):
                    rows.append({
                        "id":         f"pt_{entry.get('phish_id', i)}",
                        "label":      1,
                        "url":        entry.get("url", ""),
                        "text":       "",
                        "image_path": "",
                        "source":     "phishtank",
                        "target":     entry.get("target", ""),
                    })
                print(f"  [PhishTank] Loaded {len(rows)} phishing URLs")
            except Exception as e:
                print(f"  [PhishTank] JSON parse error: {e}")

        # --- fallback: plain-text list ---
        if not rows:
            dest2 = RAW_DIR / "phishing_active.txt"
            ok2 = _download(self.FALLBACK, dest2)
            if ok2 and dest2.exists():
                with open(dest2) as f:
                    urls = [l.strip() for l in f if l.strip() and l.startswith("http")]
                for i, url in enumerate(urls[:max_samples]):
                    rows.append({
                        "id": f"pt_fb_{i}", "label": 1,
                        "url": url, "text": "",
                        "image_path": "", "source": "phishtank_fallback", "target": "",
                    })
                print(f"  [PhishTank fallback] {len(rows)} URLs")

        # --- last resort: built-in synthetic PhishTank-style sample ---
        if not rows:
            print("  [PhishTank] Using built-in synthetic sample")
            synthetic = [
                "http://paypa1-secure.xyz/login",
                "http://amazon-verify.tk/account",
                "http://microsoft365-login.ml/signin",
                "http://apple-id-verify.ga/confirm",
                "http://facebook-secure.cf/recover",
                "http://wells-fargo-alert.pw/banking",
                "http://185.234.119.23/paypal/login",
                "http://hdfc-netbanking-verify.top/update",
                "http://google-security-alert.click/check",
                "http://netflix-billing-update.bid/payment",
            ]
            for i, url in enumerate(synthetic):
                rows.append({
                    "id": f"pt_syn_{i}", "label": 1,
                    "url": url, "text": "",
                    "image_path": "", "source": "phishtank_synthetic", "target": "",
                })

        df = pd.DataFrame(rows)
        df = _split(df)
        out = PROC_DIR / "phishtank.parquet"
        df.to_parquet(out, index=False)
        return df


# ─────────────────────────────────────────────────────────────────────────────
# 2. OpenPhish  (continuously updated feed)
# ─────────────────────────────────────────────────────────────────────────────

class OpenPhishLoader:
    """
    Downloads the OpenPhish community feed (plain-text URL list).
    https://openphish.com/feed.txt
    """
    FEED_URL = "https://openphish.com/feed.txt"
    FALLBACK  = "https://raw.githubusercontent.com/openphish/public_feed/main/feed.txt"

    def load(self, max_samples: int = 1000) -> pd.DataFrame:
        dest = RAW_DIR / "openphish.txt"
        rows = []

        for url in [self.FEED_URL, self.FALLBACK]:
            ok = _download(url, dest)
            if ok and dest.exists():
                try:
                    with open(dest) as f:
                        urls = [l.strip() for l in f
                                if l.strip() and l.startswith("http")]
                    for i, u in enumerate(urls[:max_samples]):
                        rows.append({
                            "id": f"op_{i}", "label": 1,
                            "url": u, "text": "",
                            "image_path": "", "source": "openphish", "target": "",
                        })
                    if rows:
                        break
                except Exception as e:
                    print(f"  [OpenPhish] error: {e}")
                    dest.unlink(missing_ok=True)

        if not rows:
            print("  [OpenPhish] Using synthetic fallback")
            synthetic = [
                "http://secure-paypal-update.xyz/verify",
                "http://bankofamerica-alert.tk/login",
                "http://irs-gov-refund.ml/claim",
                "http://fedex-delivery-update.click/track",
                "http://amazon-prime-renew.win/billing",
            ]
            for i, url in enumerate(synthetic):
                rows.append({
                    "id": f"op_syn_{i}", "label": 1,
                    "url": url, "text": "",
                    "image_path": "", "source": "openphish_synthetic", "target": "",
                })

        df = pd.DataFrame(rows)
        df = _split(df)
        out = PROC_DIR / "openphish.parquet"
        df.to_parquet(out, index=False)
        print(f"  [OpenPhish] {len(df)} URLs")
        return df


# ─────────────────────────────────────────────────────────────────────────────
# 3. UCI Phishing Websites Dataset
# ─────────────────────────────────────────────────────────────────────────────

class UCIPhishingLoader:
    """
    UCI ML Repository — Phishing Websites dataset (11055 instances, 30 features).
    https://archive.ics.uci.edu/ml/machine-learning-databases/00327/
    If unavailable, uses the mirror on GitHub.
    """
    PRIMARY = "https://archive.ics.uci.edu/ml/machine-learning-databases/00327/Training%20Dataset.arff"
    MIRROR  = "https://raw.githubusercontent.com/GregaVrbancic/Phishing-Dataset/master/dataset_full.csv"
    MIRROR2 = "https://raw.githubusercontent.com/storieswithsiva/Phishing-URL-Detection/master/phishing.csv"

    # 30 UCI feature names
    FEATURE_NAMES = [
        "having_IP_Address", "URL_Length", "Shortining_Service",
        "having_At_Symbol", "double_slash_redirecting", "Prefix_Suffix",
        "having_Sub_Domain", "SSLfinal_State", "Domain_registeration_length",
        "Favicon", "port", "HTTPS_token", "Request_URL", "URL_of_Anchor",
        "Links_in_tags", "SFH", "Submitting_to_email", "Abnormal_URL",
        "Redirect", "on_mouseover", "RightClick", "popUpWidnow", "Iframe",
        "age_of_domain", "DNSRecord", "web_traffic", "Page_Rank",
        "Google_Index", "Links_pointing_to_page", "Statistical_report",
        "Result"
    ]

    def load(self) -> pd.DataFrame:
        # Try CSV mirror first (simpler)
        for mirror_url in [self.MIRROR, self.MIRROR2]:
            dest = RAW_DIR / Path(mirror_url).name
            ok = _download(mirror_url, dest)
            if ok and dest.exists():
                try:
                    df = pd.read_csv(dest)
                    df = self._normalize(df)
                    if len(df) > 0:
                        print(f"  [UCI] Loaded {len(df)} rows from {dest.name}")
                        out = PROC_DIR / "uci_phishing.parquet"
                        df.to_parquet(out, index=False)
                        return df
                except Exception as e:
                    print(f"  [UCI] CSV parse error: {e}")

        # Try ARFF
        dest_arff = RAW_DIR / "uci_phishing.arff"
        ok = _download(self.PRIMARY, dest_arff)
        if ok and dest_arff.exists():
            try:
                df = self._parse_arff(dest_arff)
                df = self._normalize(df)
                print(f"  [UCI] Loaded {len(df)} rows from ARFF")
                out = PROC_DIR / "uci_phishing.parquet"
                df.to_parquet(out, index=False)
                return df
            except Exception as e:
                print(f"  [UCI] ARFF parse error: {e}")

        # Synthetic fallback preserving all 30 feature columns
        print("  [UCI] Using synthetic UCI-style dataset")
        return self._synthetic()

    def _normalize(self, df: pd.DataFrame) -> pd.DataFrame:
        # Find label column (UCI uses -1/1 or 0/1)
        label_cols = [c for c in df.columns
                      if c.lower() in ("result", "label", "class", "phishing")]
        if not label_cols:
            label_cols = [df.columns[-1]]
        label_col = label_cols[0]
        df = df.copy()
        # Map -1 → 1 (phishing), 1 → 0 (legitimate) per UCI convention
        if df[label_col].isin([-1, 1]).all():
            df["label"] = (df[label_col] == -1).astype(int)
        else:
            df["label"] = df[label_col].astype(int)
        df["id"]         = [f"uci_{i}" for i in range(len(df))]
        df["url"]        = ""
        df["text"]       = ""
        df["image_path"] = ""
        df["source"]     = "uci"
        df["target"]     = ""
        df = _split(df)
        return df

    def _parse_arff(self, path: Path) -> pd.DataFrame:
        rows, in_data = [], False
        with open(path) as f:
            for line in f:
                line = line.strip()
                if line.upper() == "@DATA":
                    in_data = True
                    continue
                if in_data and line and not line.startswith("%"):
                    rows.append([int(x) for x in line.split(",")])
        return pd.DataFrame(rows, columns=self.FEATURE_NAMES)

    def _synthetic(self) -> pd.DataFrame:
        rng = np.random.RandomState(42)
        n = 200
        rows = []
        for i in range(n):
            is_phish = rng.rand() > 0.5
            feats = {f: rng.choice([-1, 0, 1]) for f in self.FEATURE_NAMES[:-1]}
            feats["Result"] = -1 if is_phish else 1
            feats["id"] = f"uci_syn_{i}"
            feats["label"] = 1 if is_phish else 0
            feats["url"] = feats["text"] = feats["image_path"] = ""
            feats["source"] = "uci_synthetic"
            feats["target"] = ""
            rows.append(feats)
        df = pd.DataFrame(rows)
        df = _split(df)
        out = PROC_DIR / "uci_phishing.parquet"
        df.to_parquet(out, index=False)
        return df


# ─────────────────────────────────────────────────────────────────────────────
# 4. Enron Email Dataset  (ham + phishing-like spam)
# ─────────────────────────────────────────────────────────────────────────────

class EnronLoader:
    """
    Loads emails from the Enron dataset.
    Primary: Carnegie Mellon subset (enron1 tar.gz ~3 MB)
    Fallback: SpamAssassin public corpus
    """
    CMU_URL  = "https://spamassassin.apache.org/old/publiccorpus/20050311_spam_2.tar.bz2"
    CMU_HAM  = "https://spamassassin.apache.org/old/publiccorpus/20030228_easy_ham.tar.bz2"
    # Lightweight Enron subset on Kaggle (via direct GitHub mirror)
    ENRON_GH = "https://raw.githubusercontent.com/MWiechmann/enron_spam_data/main/enron_spam_data.csv"

    def load(self, max_per_class: int = 500) -> pd.DataFrame:
        # Try GitHub CSV mirror
        dest = RAW_DIR / "enron_spam_data.csv"
        ok = _download(self.ENRON_GH, dest)
        if ok and dest.exists():
            try:
                df = pd.read_csv(dest)
                return self._from_csv(df, max_per_class)
            except Exception as e:
                print(f"  [Enron CSV] error: {e}")

        # SpamAssassin tar.bz2 approach
        return self._from_spamassassin(max_per_class)

    def _from_csv(self, df: pd.DataFrame, max_per_class: int) -> pd.DataFrame:
        # Columns: Message-ID, Subject, Message, Spam/Ham
        spam_col = next((c for c in df.columns
                         if "spam" in c.lower() or "label" in c.lower()), df.columns[-1])
        text_col = next((c for c in df.columns
                         if "message" in c.lower() or "body" in c.lower()
                         or "text" in c.lower()), df.columns[2])
        df = df.copy()
        df["label"] = df[spam_col].str.strip().str.lower().map(
            {"spam": 1, "ham": 0, "1": 1, "0": 0}).fillna(0).astype(int)
        df["text"]  = df[text_col].fillna("").astype(str)

        phish = df[df["label"] == 1].head(max_per_class)
        legit = df[df["label"] == 0].head(max_per_class)
        combined = pd.concat([phish, legit], ignore_index=True)

        out = pd.DataFrame({
            "id":         [f"enron_{i}" for i in range(len(combined))],
            "label":      combined["label"].values,
            "url":        "",
            "text":       combined["text"].values,
            "image_path": "",
            "source":     "enron",
            "target":     "",
        })
        out = _split(out)
        out.to_parquet(PROC_DIR / "enron.parquet", index=False)
        print(f"  [Enron] {len(out)} emails ({len(phish)} spam, {len(legit)} ham)")
        return out

    def _from_spamassassin(self, max_per_class: int) -> pd.DataFrame:
        """Download SpamAssassin spam+ham tarballs and parse emails."""
        rows = []
        sources = [
            (self.CMU_URL, 1, "spam"),
            (self.CMU_HAM, 0, "ham"),
        ]
        for url, label, kind in sources:
            fname = RAW_DIR / Path(url).name
            ok = _download(url, fname)
            if not ok or not fname.exists():
                continue
            try:
                with tarfile.open(fname, "r:bz2") as tar:
                    members = [m for m in tar.getmembers() if m.isfile()][:max_per_class]
                    for i, m in enumerate(members):
                        f = tar.extractfile(m)
                        if f:
                            raw = f.read().decode("latin-1", errors="replace")
                            rows.append({
                                "id": f"sa_{kind}_{i}", "label": label,
                                "url": "", "text": raw[:2000],
                                "image_path": "", "source": "spamassassin", "target": "",
                            })
            except Exception as e:
                print(f"  [SpamAssassin {kind}] error: {e}")

        if not rows:
            print("  [Enron] Using built-in synthetic email sample")
            rows = _synthetic_emails()

        df = pd.DataFrame(rows)
        df = _split(df)
        df.to_parquet(PROC_DIR / "enron.parquet", index=False)
        print(f"  [Enron/SpamAssassin] {len(df)} emails")
        return df


# ─────────────────────────────────────────────────────────────────────────────
# 5. Phishpedia / PhishZoo  (screenshot-based visual dataset)
# ─────────────────────────────────────────────────────────────────────────────

class PhishpediaLoader:
    """
    Loads Phishpedia or PhishZoo screenshot datasets.
    Primary: Phishpedia GitHub release
    Fallback: generates synthetic PIL screenshots in-memory
    """
    PHISHPEDIA_URL = (
        "https://github.com/lindsey98/Phishpedia/releases/download/"
        "v0.0.1/phishpedia_dataset.zip"
    )

    def load(self, max_samples: int = 200) -> pd.DataFrame:
        dest = RAW_DIR / "phishpedia_dataset.zip"
        rows = []

        ok = _download(self.PHISHPEDIA_URL, dest)
        if ok and dest.exists():
            try:
                rows = self._extract_zip(dest, max_samples)
            except Exception as e:
                print(f"  [Phishpedia] zip error: {e}")

        if not rows:
            print("  [Phishpedia] Generating synthetic screenshots")
            rows = self._synthetic_screenshots(max_samples)

        df = pd.DataFrame(rows)
        df = _split(df)
        df.to_parquet(PROC_DIR / "phishpedia.parquet", index=False)
        print(f"  [Phishpedia] {len(df)} screenshot records")
        return df

    def _extract_zip(self, zip_path: Path, max_samples: int) -> list:
        rows = []
        with zipfile.ZipFile(zip_path) as zf:
            img_files = [n for n in zf.namelist()
                         if n.lower().endswith((".png", ".jpg", ".jpeg"))][:max_samples]
            for i, name in enumerate(img_files):
                out_path = SS_DIR / f"phishpedia_{i}{Path(name).suffix}"
                if not out_path.exists():
                    data = zf.read(name)
                    out_path.write_bytes(data)
                label = 1 if "phish" in name.lower() else 0
                rows.append({
                    "id": f"pp_{i}", "label": label,
                    "url": "", "text": "",
                    "image_path": str(out_path),
                    "source": "phishpedia", "target": "",
                })
        return rows

    def _synthetic_screenshots(self, n: int) -> list:
        """Create synthetic PIL images resembling phishing/legit pages."""
        try:
            from PIL import Image, ImageDraw, ImageFont
        except ImportError:
            return []

        rows = []
        for i in range(min(n, 30)):
            is_phish = i % 2 == 0
            img = Image.new("RGB", (800, 600),
                            color=(240, 240, 245) if not is_phish else (255, 250, 245))
            draw = ImageDraw.Draw(img)

            if is_phish:
                # Header bar (brand color)
                draw.rectangle([0, 0, 800, 60], fill=(0, 112, 192))
                draw.text((20, 15), "PayPal", fill="white")
                # Warning banner
                draw.rectangle([0, 70, 800, 120], fill=(220, 50, 50))
                draw.text((20, 85), "⚠ URGENT: Verify your account NOW", fill="white")
                # Fake login form
                draw.rectangle([200, 150, 600, 500], fill="white", outline=(200, 200, 200))
                draw.text((250, 170), "Sign in to your account", fill=(30, 30, 30))
                draw.rectangle([220, 220, 580, 260], fill=(245, 245, 245), outline="gray")
                draw.text((230, 232), "Email address", fill="gray")
                draw.rectangle([220, 280, 580, 320], fill=(245, 245, 245), outline="gray")
                draw.text((230, 292), "Password", fill="gray")
                draw.rectangle([220, 350, 580, 390], fill=(0, 112, 192))
                draw.text((340, 362), "Sign In", fill="white")
            else:
                # Legitimate-looking page
                draw.rectangle([0, 0, 800, 60], fill=(255, 255, 255))
                draw.text((20, 15), "GitHub", fill=(0, 0, 0))
                draw.line([0, 60, 800, 60], fill=(220, 220, 220), width=1)
                draw.text((50, 100), "Welcome back!", fill=(30, 30, 30))
                draw.text((50, 140), "Your repositories   ·   Pull requests   ·   Issues",
                          fill=(80, 80, 80))
                # Cards
                for j in range(3):
                    y = 200 + j * 110
                    draw.rectangle([50, y, 750, y + 90],
                                   fill="white", outline=(220, 220, 220))
                    draw.text((70, y + 15), f"project-{j+1}", fill=(0, 100, 200))
                    draw.text((70, y + 45), "Python · Updated 2 days ago",
                              fill=(100, 100, 100))

            path = SS_DIR / f"synthetic_{i}.png"
            img.save(path)
            rows.append({
                "id": f"pp_syn_{i}", "label": int(is_phish),
                "url": "",
                "text": "phishing login page" if is_phish else "legitimate dashboard",
                "image_path": str(path),
                "source": "phishpedia_synthetic", "target": "",
            })
        return rows


# ─────────────────────────────────────────────────────────────────────────────
# 6. Nazario Phishing Corpus  (classic labeled phishing emails)
# ─────────────────────────────────────────────────────────────────────────────

class NazarioLoader:
    """
    Loads the Nazario phishing email corpus.
    Mirror: https://monkey.org/~jose/phishing/ or GitHub mirrors
    """
    MIRRORS = [
        "https://raw.githubusercontent.com/rf-peixoto/phishing_pot/main/email.json",
        "https://raw.githubusercontent.com/criggs626/PhishingEmails/main/phishing_emails.csv",
    ]

    def load(self, max_samples: int = 500) -> pd.DataFrame:
        rows = []

        for url in self.MIRRORS:
            dest = RAW_DIR / Path(url).name
            ok = _download(url, dest)
            if not ok or not dest.exists():
                continue
            try:
                if dest.suffix == ".json":
                    rows = self._parse_json(dest, max_samples)
                else:
                    rows = self._parse_csv(dest, max_samples)
                if rows:
                    break
            except Exception as e:
                print(f"  [Nazario] error with {dest.name}: {e}")

        if not rows:
            print("  [Nazario] Using synthetic phishing emails")
            rows = _synthetic_emails(max_samples)

        df = pd.DataFrame(rows)
        df = _split(df)
        df.to_parquet(PROC_DIR / "nazario.parquet", index=False)
        print(f"  [Nazario] {len(df)} phishing emails")
        return df

    def _parse_json(self, path: Path, n: int) -> list:
        with open(path) as f:
            data = json.load(f) if path.stat().st_size < 50_000_000 else []
        if isinstance(data, list):
            rows = []
            for i, item in enumerate(data[:n]):
                text = item.get("body", item.get("text", str(item)))[:2000]
                rows.append({
                    "id": f"naz_{i}", "label": 1,
                    "url": item.get("url", ""), "text": text,
                    "image_path": "", "source": "nazario", "target": "",
                })
            return rows
        return []

    def _parse_csv(self, path: Path, n: int) -> list:
        df = pd.read_csv(path, nrows=n)
        rows = []
        text_col = next((c for c in df.columns
                         if "text" in c.lower() or "body" in c.lower()
                         or "email" in c.lower()), df.columns[0])
        for i, row in df.iterrows():
            rows.append({
                "id": f"naz_{i}", "label": 1,
                "url": str(row.get("url", "")), "text": str(row[text_col])[:2000],
                "image_path": "", "source": "nazario", "target": "",
            })
        return rows


# ─────────────────────────────────────────────────────────────────────────────
# SYNTHETIC HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def _synthetic_emails(n: int = 50) -> list:
    PHISHING = [
        ("p_pay", "http://paypa1-secure.xyz/login",
         "Dear Customer,\nYour PayPal account is SUSPENDED. Verify immediately at the link or lose access in 24 hours.\nProvide: password, credit card, SSN.\nPayPal Security Team"),
        ("p_ms",  "http://microsoft365-verify.ml/signin",
         "URGENT: Microsoft detected unauthorized access to your account from Russia.\nClick immediately to secure: http://microsoft365-verify.ml/signin\nEnter your credentials to restore access!!!"),
        ("p_amz", "http://amaz0n-gift.win/claim",
         "Congratulations! You WON a $500 Amazon Gift Card!!!\nClaim NOW before expiry: http://amaz0n-gift.win/claim\nLimited time — only 3 hours remaining!"),
        ("p_hdf", "http://185.23.45.67/hdfc/login",
         "Dear HDFC Bank Customer,\nYour account is blocked due to suspicious activity.\nVerify at: http://185.23.45.67/hdfc/login\nRequired: NetBanking password, OTP, Date of Birth."),
        ("p_goo", "http://google-alert.verify-now.tk/check",
         "Google Security Alert\nWe has detected your password was exposed in a data breach.\nYour informations may be at risk. Verify account immediately:\nEnter your username and password to secure."),
        ("p_net", "http://netflix-billing.secure-pay.cf/update",
         "Dear Valued Subscriber,\nYour Netflix payment has failed. Update billing info in 48 hours or subscription cancelled.\nProvide credit card number, expiry, CVV."),
        ("p_irs", "http://irs-refund-2024.xyz/claim",
         "IRS TAX REFUND NOTICE\nYou are owed a refund of $2,847.00.\nClick here to claim your refund immediately.\nProvide SSN and bank account number for direct deposit."),
        ("p_ups", "http://ups-delivery-failed.click/reschedule",
         "Dear Customer,\nYour UPS package could not be delivered. Pay $1.99 customs fee to release.\nAct now or package returned. Click: http://ups-delivery-failed.click"),
    ]
    HAM = [
        ("h_gh",  "https://github.com/notifications",
         "Hi developer,\n@alice merged your pull request #78: Fix FAISS index bug.\nView: https://github.com/repo/pull/78\nGitHub"),
        ("h_pp",  "https://www.paypal.com/activity",
         "Hi John,\nYou received a payment of $45.00 from Sarah.\nLog in at paypal.com to view details.\nThanks,\nPayPal"),
        ("h_goo", "https://accounts.google.com/",
         "Hi there,\nYour Google account was signed in from Chrome on Windows in Bangalore.\nIf this was you, ignore this email.\nGoogle Accounts"),
        ("h_amz", "https://www.amazon.com/orders",
         "Hello,\nYour order #112-3456789 has shipped.\nEstimated delivery: Tuesday.\nTrack: https://www.amazon.com/track\nAmazon"),
        ("h_ln",  "https://www.linkedin.com/notifications",
         "Hi Priya,\nJohn Smith viewed your profile. He is a Senior ML Engineer at Anthropic.\nLinkedIn"),
        ("h_so",  "https://stackoverflow.com",
         "Hi,\nSomeone answered your question: How to use FAISS for similarity search?\nView: https://stackoverflow.com/questions/12345\nStack Overflow"),
        ("h_gm",  "https://mail.google.com",
         "Meeting reminder: Weekly ML Sync at 3pm today.\nJoin: https://meet.google.com/abc-defg\nGoogle Calendar"),
        ("h_ms",  "https://microsoft.com",
         "Hi,\nYour Microsoft 365 subscription renews on April 15, 2026.\nManage subscriptions at account.microsoft.com.\nMicrosoft"),
    ]
    rows = []
    all_samples = PHISHING[:n//2] + HAM[:n//2]
    for i, (sid, url, text) in enumerate(all_samples):
        rows.append({
            "id": f"syn_{sid}_{i}", "label": 1 if sid.startswith("p") else 0,
            "url": url, "text": text,
            "image_path": "", "source": "synthetic", "target": "",
        })
    return rows


# ─────────────────────────────────────────────────────────────────────────────
# MASTER LOADER — combines all datasets
# ─────────────────────────────────────────────────────────────────────────────

class MasterDatasetLoader:
    """
    Combines all dataset loaders into one unified DataFrame.
    Usage:
        loader = MasterDatasetLoader()
        df = loader.load_all()
    """

    def load_all(
        self,
        include_phishtank: bool = True,
        include_openphish: bool = True,
        include_uci: bool = True,
        include_enron: bool = True,
        include_phishpedia: bool = True,
        include_nazario: bool = True,
        max_url_samples: int = 1000,
        max_email_samples: int = 400,
        max_image_samples: int = 100,
    ) -> pd.DataFrame:

        dfs = []
        print("\n" + "═"*55)
        print("  LOADING ALL DATASETS")
        print("═"*55)

        if include_phishtank:
            print("\n[1/6] PhishTank — verified phishing URLs")
            dfs.append(PhishTankLoader().load(max_url_samples))

        if include_openphish:
            print("\n[2/6] OpenPhish — live phishing feed")
            dfs.append(OpenPhishLoader().load(max_url_samples // 2))

        if include_uci:
            print("\n[3/6] UCI Phishing Websites Dataset")
            dfs.append(UCIPhishingLoader().load())

        if include_enron:
            print("\n[4/6] Enron / SpamAssassin Email Dataset")
            dfs.append(EnronLoader().load(max_email_samples))

        if include_phishpedia:
            print("\n[5/6] Phishpedia Screenshot Dataset")
            dfs.append(PhishpediaLoader().load(max_image_samples))

        if include_nazario:
            print("\n[6/6] Nazario Phishing Email Corpus")
            dfs.append(NazarioLoader().load(max_email_samples))

        # ── Merge ──
        all_cols = ["id", "label", "url", "text", "image_path", "source", "target", "split"]
        combined = pd.concat(
            [df.reindex(columns=all_cols, fill_value="") for df in dfs if df is not None],
            ignore_index=True
        )
        combined = combined.drop_duplicates(subset=["url", "text"], keep="first")
        combined["label"] = combined["label"].astype(int)

        out = PROC_DIR / "combined_dataset.parquet"
        combined.to_parquet(out, index=False)
        combined.to_csv(PROC_DIR / "combined_dataset.csv", index=False)

        print("\n" + "═"*55)
        print(f"  COMBINED DATASET")
        print(f"  Total samples  : {len(combined)}")
        print(f"  Phishing (1)   : {(combined.label==1).sum()}")
        print(f"  Legitimate (0) : {(combined.label==0).sum()}")
        print(f"  With URL       : {(combined.url!='').sum()}")
        print(f"  With Text      : {(combined.text!='').sum()}")
        print(f"  With Image     : {(combined.image_path!='').sum()}")
        print(f"  Saved to       : {out}")
        print("═"*55)
        return combined

    def load_cached(self) -> Optional[pd.DataFrame]:
        path = PROC_DIR / "combined_dataset.parquet"
        if path.exists():
            print(f"[Cache] Loading {path}")
            return pd.read_parquet(path)
        return None
