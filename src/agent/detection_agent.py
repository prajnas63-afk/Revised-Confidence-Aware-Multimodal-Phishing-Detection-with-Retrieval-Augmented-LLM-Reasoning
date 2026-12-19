"""
Agent-Based Reasoning Engine
6-step investigation pipeline with OpenAI GPT-4o-mini reasoning.
Works without API key via heuristic fallback.
"""
import os, sys, time
from dataclasses import dataclass, field
from typing import List, Dict

from pathlib import Path
import numpy as np
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.features.feature_pipeline import (
    extract_url_features, extract_text_features,
    extract_image_features, URL_DIM, TEXT_DIM, IMG_DIM
)
from src.rag.rag_retriever import PhishingRAG, RAGResult

OPENAI_API_KEY  = os.getenv("OPENAI_API_KEY", "")
OPENAI_MODEL    = "gpt-4o-mini"

PHISHING_THRESH   = 0.62
SUSPICIOUS_THRESH = 0.38
AMBIGUOUS_LOW     = 0.15   # below → clearly LEGITIMATE, skip LLM
AMBIGUOUS_HIGH    = 0.85   # above → clearly PHISHING,   skip LLM
BATCH_SIZE        = 5      # samples per API call

WEIGHTS = {"url": 0.30, "text": 0.30, "image": 0.20, "rag": 0.20}

SYSTEM_PROMPT = "Phishing detector. Reply exactly: VERDICT(PHISHING/SUSPICIOUS/LEGITIMATE) | Confidence% | Reason(2 sentences max)."


@dataclass
class AgentStep:
    number:     int
    name:       str
    summary:    str
    score:      float
    indicators: List[str] = field(default_factory=list)


@dataclass
class DetectionResult:
    verdict:         str         = "UNKNOWN"
    confidence:      float       = 0.0
    final_score:     float       = 0.0
    url_score:       float       = 0.0
    text_score:      float       = 0.0
    image_score:     float       = 0.0
    rag_score:       float       = 0.0
    steps:           List[AgentStep] = field(default_factory=list)
    explanation:     str         = ""
    rag_matches:     List[str]   = field(default_factory=list)
    recommendations: List[str]   = field(default_factory=list)
    indicators:      List[str]   = field(default_factory=list)
    elapsed_s:       float       = 0.0
    model_prob:      float       = 0.0


class PhishingAgent:

    def __init__(self, api_key: str = None, rag: PhishingRAG = None,
                 sklearn_model=None):
        self.api_key       = api_key or OPENAI_API_KEY
        self.rag           = rag or PhishingRAG()
        self.sklearn_model = sklearn_model

    # ── Public: single detection ──────────────────────────────────────────────
    def detect(self, url: str = "", text: str = "",
               image_path: str = "", image_b64: str = "") -> DetectionResult:
        t0  = time.time()
        res = self._run_heuristics(url, text, image_path, image_b64)

        # Confidence gate: only call LLM for ambiguous scores
        if self.api_key and AMBIGUOUS_LOW <= res.final_score <= AMBIGUOUS_HIGH:
            res.steps.append(self._openai_reasoning(url, text, image_b64, res))

        res.verdict         = self._classify(res.final_score)
        res.explanation     = self._build_explanation(res)
        res.recommendations = self._recommendations(res.verdict)
        res.elapsed_s       = time.time() - t0
        res.steps.append(AgentStep(
            len(res.steps) + 1, "Final Verdict",
            f"{res.verdict} (confidence={res.confidence:.0%}, score={res.final_score:.3f})",
            res.final_score
        ))
        return res

    # ── Public: batch detection (minimises API calls) ─────────────────────────
    def detect_batch(self, samples: List[Dict]) -> List[DetectionResult]:
        """
        samples : list of dicts — keys: url, text, image_path, image_b64
        Strategy:
          1. Run heuristics for ALL samples (zero API calls).
          2. Gate: skip LLM for score < AMBIGUOUS_LOW or > AMBIGUOUS_HIGH.
          3. Batch remaining ambiguous samples — BATCH_SIZE per API call.
        """
        t0 = time.time()

        # Step 1 — heuristics only, no API calls
        partial = [
            self._run_heuristics(
                s.get("url", ""), s.get("text", ""),
                s.get("image_path", ""), s.get("image_b64", "")
            )
            for s in samples
        ]

        # Step 2 — collect only ambiguous cases for LLM
        if self.api_key:
            ambiguous = [
                (i, samples[i], partial[i])
                for i in range(len(partial))
                if AMBIGUOUS_LOW <= partial[i].final_score <= AMBIGUOUS_HIGH
            ]

            # Step 3 — one API call per batch of BATCH_SIZE
            for start in range(0, len(ambiguous), BATCH_SIZE):
                batch = ambiguous[start : start + BATCH_SIZE]
                steps = self._openai_batch_reasoning(batch)
                for (i, _s, res), step in zip(batch, steps):
                    partial[i].steps.append(step)
                    # update verdict if LLM found one
                    for v in ("PHISHING", "SUSPICIOUS", "LEGITIMATE"):
                        if v in step.summary.upper():
                            partial[i].verdict = v
                            break

        # Step 4 — finalise all results
        elapsed = time.time() - t0
        for res in partial:
            if res.verdict == "UNKNOWN":
                res.verdict = self._classify(res.final_score)
            res.explanation     = self._build_explanation(res)
            res.recommendations = self._recommendations(res.verdict)
            res.elapsed_s       = elapsed / len(partial)
            res.steps.append(AgentStep(
                len(res.steps) + 1, "Final Verdict",
                f"{res.verdict} (score={res.final_score:.3f})",
                res.final_score
            ))
        return partial

    # ── Heuristics (no API calls) ─────────────────────────────────────────────
    def _run_heuristics(self, url, text, image_path, image_b64) -> DetectionResult:
        res = DetectionResult()

        url_feats  = extract_url_features(url)
        url_score  = self._url_heuristic_score(url_feats, url)
        inds_url   = self._url_indicators(url)
        res.url_score = url_score
        res.steps.append(AgentStep(1, "URL Analysis",
            f"{url[:60] or '—'} → score={url_score:.2f}", url_score, inds_url))
        res.indicators.extend(inds_url)

        text_feats = extract_text_features(text)
        text_score = self._text_heuristic_score(text_feats, text)
        inds_text  = self._text_indicators(text)
        res.text_score = text_score
        res.steps.append(AgentStep(2, "Text Analysis",
            f"{text[:60].strip() or '—'} → score={text_score:.2f}", text_score, inds_text))
        res.indicators.extend(inds_text)

        img_feats  = extract_image_features(image_path)
        img_score  = float(np.sum(img_feats * np.array(
            [0.05, 0.05, 0.05, 0.15, 0.15, 0.10, 0.20, 0.10, 0.05, 0.10])))
        inds_img   = []
        if img_feats[6] > 0.5: inds_img.append("suspicious_layout")
        if img_feats[9] > 0.5: inds_img.append("warning_colors")
        if img_feats[4] > 0.5: inds_img.append("form_structure")
        res.image_score = min(img_score, 1.0)
        res.steps.append(AgentStep(3, "Image Analysis",
            f"{'image provided' if (image_path or image_b64) else 'no image'} → score={img_score:.2f}",
            img_score, inds_img))
        res.indicators.extend(inds_img)

        rag_score, rag_results = self.rag.rag_score(url=url, text=text)
        res.rag_score   = rag_score
        res.rag_matches = [
            f"[{'PHISHING' if r.label == 1 else 'LEGIT'}] {(r.url or r.text)[:80]}"
            for r in rag_results[:3]
        ]
        res.steps.append(AgentStep(4, "RAG Pattern Retrieval",
            f"{len(rag_results)} matches, top_sim="
            f"{rag_results[0].similarity if rag_results else 0:.3f} → score={rag_score:.2f}",
            rag_score, [f"rag_match:{r.source}" for r in rag_results[:2]]))

        if self.sklearn_model is not None:
            all_feats = np.concatenate([url_feats, text_feats, img_feats]).reshape(1, -1)
            try:
                res.model_prob = float(self.sklearn_model.predict_proba(all_feats)[0][1])
            except Exception:
                res.model_prob = 0.0
        res.steps.append(AgentStep(5, "ML Model Score",
            f"sklearn probability = {res.model_prob:.3f}", res.model_prob))

        w = (res.url_score   * WEIGHTS["url"]   +
             res.text_score  * WEIGHTS["text"]  +
             res.image_score * WEIGHTS["image"] +
             res.rag_score   * WEIGHTS["rag"])
        if res.model_prob > 0:
            w = 0.6 * w + 0.4 * res.model_prob

        res.final_score = min(1.0, max(0.0, w))
        res.confidence  = res.final_score
        return res

    # ── OpenAI: single call (used by detect()) ────────────────────────────────
    def _openai_reasoning(self, url, text, image_b64,
                          partial: DetectionResult) -> AgentStep:
        rag_phish = sum(1 for m in partial.rag_matches if "PHISHING" in m)
        rag_legit = len(partial.rag_matches) - rag_phish
        prompt = (
            f"URL: {url or '—'}\n"
            f"Text: {text[:200] if text else '—'}\n"
            f"Scores: URL={partial.url_score:.2f} Text={partial.text_score:.2f} "
            f"RAG={partial.rag_score:.2f} ML={partial.model_prob:.2f}\n"
            f"Indicators: {', '.join(partial.indicators[:6]) or 'none'}\n"
            f"RAG: {rag_phish} phishing / {rag_legit} legit matches"
        )
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",   "content": prompt},
        ]
        if image_b64:
            messages[-1]["content"] = [
                {"type": "image_url",
                 "image_url": {"url": f"data:image/png;base64,{image_b64}"}},
                {"type": "text", "text": prompt},
            ]
        try:
            r = requests.post(
                "https://api.openai.com/v1/chat/completions",
                headers={"Authorization": f"Bearer {self.api_key}",
                         "Content-Type": "application/json"},
                json={"model": OPENAI_MODEL, "max_tokens": 80, "messages": messages},
                timeout=20,
            )
            reply = r.json().get("choices", [{}])[0].get("message", {}).get("content", "")
            for v in ("PHISHING", "SUSPICIOUS", "LEGITIMATE"):
                if v in reply.upper():
                    partial.verdict = v
                    break
        except Exception as e:
            reply = f"OpenAI API error: {e}"
        return AgentStep(len(partial.steps) + 1, "GPT-4o-mini Reasoning",
                         reply[:300], partial.final_score)

    # ── OpenAI: batch call (used by detect_batch()) ───────────────────────────
    def _openai_batch_reasoning(self, batch) -> List[AgentStep]:
        """One API call for up to BATCH_SIZE samples.
           batch = [(idx, sample_dict, DetectionResult), ...]
        """
        entries = []
        for n, (i, s, res) in enumerate(batch, 1):
            rag_phish = sum(1 for m in res.rag_matches if "PHISHING" in m)
            rag_legit = len(res.rag_matches) - rag_phish
            url  = (s.get("url",  "") or "—")
            text = (s.get("text", "") or "")[:200] or "—"
            entries.append(
                f"{n}. URL: {url}\n"
                f"   Text: {text}\n"
                f"   Scores: URL={res.url_score:.2f} Text={res.text_score:.2f} "
                f"RAG={res.rag_score:.2f} ML={res.model_prob:.2f}\n"
                f"   Indicators: {', '.join(res.indicators[:6]) or 'none'}\n"
                f"   RAG: {rag_phish} phishing / {rag_legit} legit matches"
            )

        prompt = (
            "Analyze each sample. One line per sample:\n"
            "N. VERDICT | Confidence% | Reason(1 sentence)\n\n"
            + "\n\n".join(entries)
        )
        try:
            r = requests.post(
                "https://api.openai.com/v1/chat/completions",
                headers={"Authorization": f"Bearer {self.api_key}",
                         "Content-Type": "application/json"},
                json={
                    "model":      OPENAI_MODEL,
                    "max_tokens": 60 * len(batch),
                    "messages": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user",   "content": prompt},
                    ],
                },
                timeout=30,
            )
            reply       = r.json().get("choices", [{}])[0].get("message", {}).get("content", "")
            reply_lines = [l.strip() for l in reply.strip().splitlines() if l.strip()]
        except Exception as e:
            reply_lines = []

        steps = []
        for n, (i, _s, res) in enumerate(batch, 1):
            line = next((l for l in reply_lines if l.startswith(f"{n}.")),
                        f"{n}. parse error — no response")
            steps.append(AgentStep(
                len(res.steps) + 1, "GPT-4o-mini Reasoning (batch)",
                line[:200], res.final_score
            ))
        return steps

    # ── Heuristic scorers ─────────────────────────────────────────────────────
    def _url_heuristic_score(self, feats: np.ndarray, url: str) -> float:
        score = 0.0
        if feats[5]  > 0.5: score += 0.35   # IP as host
        if feats[6]  > 0.5: score += 0.25   # suspicious TLD
        if feats[3]  > 0.5: score += 0.25   # @ sign
        if feats[7]  < 0.5: score += 0.08   # no https
        if feats[10] > 0.4: score += 0.20   # keywords
        if feats[13] > 0.5: score += 0.30   # brand in subdomain
        if feats[12] > 0.5: score -= 0.35   # trusted domain
        if feats[1]  > 0.3: score += 0.10   # many dots
        if feats[11] > 0.7: score += 0.10   # high entropy
        return min(1.0, max(0.0, score))

    def _url_indicators(self, url: str) -> List[str]:
        if not url: return []
        import urllib.parse
        inds = []
        try:
            p      = urllib.parse.urlparse(url if url.startswith("http") else "http://" + url)
            netloc = p.netloc
            parts  = netloc.split(".")
            tld    = "." + parts[-1] if parts else ""
        except Exception:
            return []
        from src.features.feature_pipeline import SUSPICIOUS_TLDS, TRUSTED_DOMAINS, IP_RE, PHISH_KW
        if IP_RE.search(netloc):   inds.append("ip_as_hostname")
        if tld in SUSPICIOUS_TLDS: inds.append(f"suspicious_tld:{tld}")
        if "@" in url:             inds.append("at_sign_in_url")
        if p.scheme != "https":    inds.append("no_https")
        for td in TRUSTED_DOMAINS:
            brand = td.split(".")[0]
            if brand in netloc.lower() and not netloc.lower().endswith(td):
                inds.append(f"brand_spoof:{brand}")
        kws = [k for k in PHISH_KW if k in url.lower()]
        if kws: inds.append(f"phish_keywords:{','.join(kws[:3])}")
        return inds

    def _text_heuristic_score(self, feats: np.ndarray, text: str) -> float:
        score = (feats[0] * 0.30 + feats[1] * 0.35 + feats[2] * 0.15 +
                 feats[3] * 0.10 + feats[4] * 0.15 + feats[5] * 0.05)
        return min(1.0, max(0.0, score))

    def _text_indicators(self, text: str) -> List[str]:
        if not text: return []
        lower = text.lower()
        from src.features.feature_pipeline import URGENCY_W, CRED_W, BRANDS, SALUT
        inds = []
        uw = [w for w in URGENCY_W if w in lower]
        if uw: inds.append(f"urgency:{','.join(uw[:2])}")
        cw = [w for w in CRED_W if w in lower]
        if cw: inds.append(f"cred_request:{','.join(cw[:2])}")
        bw = [b for b in BRANDS if b in lower]
        if bw: inds.append(f"brand_impersonation:{','.join(bw[:2])}")
        if any(s in lower for s in SALUT):
            inds.append("generic_salutation")
        return inds

    # ── Helpers ───────────────────────────────────────────────────────────────
    def _classify(self, score: float) -> str:
        if score >= PHISHING_THRESH:   return "PHISHING"
        if score >= SUSPICIOUS_THRESH: return "SUSPICIOUS"
        return "LEGITIMATE"

    def _build_explanation(self, res: DetectionResult) -> str:
        lines = [
            f"Verdict: {res.verdict} (confidence {res.confidence:.0%})",
            f"Overall score: {res.final_score:.3f}", "",
            f"  URL score:   {res.url_score:.3f}  (weight {WEIGHTS['url']:.0%})",
            f"  Text score:  {res.text_score:.3f}  (weight {WEIGHTS['text']:.0%})",
            f"  Image score: {res.image_score:.3f}  (weight {WEIGHTS['image']:.0%})",
            f"  RAG score:   {res.rag_score:.3f}  (weight {WEIGHTS['rag']:.0%})",
        ]
        if res.model_prob > 0:
            lines.append(f"  ML prob:     {res.model_prob:.3f}")
        if res.indicators:
            lines += ["", "Key indicators:"]
            for ind in list(set(res.indicators))[:8]:
                lines.append(f"  ⚠ {ind}")
        if res.rag_matches:
            lines += ["", "Similar known patterns:"]
            for m in res.rag_matches[:2]:
                lines.append(f"  → {m}")
        return "\n".join(lines)

    def _recommendations(self, verdict: str) -> List[str]:
        if verdict == "PHISHING":
            return ["Do NOT click any links.",
                    "Do NOT enter credentials on this page.",
                    "Report to your IT security team.",
                    "Block the sender domain in email gateway.",
                    "Run antivirus scan on your device."]
        if verdict == "SUSPICIOUS":
            return ["Verify sender through official channel.",
                    "Hover over links before clicking.",
                    "Contact organization using official contact info.",
                    "Enable MFA on related accounts."]
        return ["Content appears legitimate.",
                "Stay vigilant — never share passwords."]
