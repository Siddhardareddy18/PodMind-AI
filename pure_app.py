"""
PodMind-AI Production Studio (Zero C-Extension DLLs, Multi-User Scalable).
Features:
- ThreadingHTTPServer + Per-User Stateless JSON API (safe for 1000+ concurrent users)
- Thread-safe Video/Meaning/Translation Caches + ThreadPoolExecutor parallel lookups
- Multi-strategy YouTube Transcript Fetcher (youtube_transcript_api + InnerTube + HTML/XML/JSON3)
- BM25 + Bigram Vector RAG Q&A for accurate timestamped answers
- Character N-Gram ML Tough-Word Classifier + Meanings
- Independent Meaning Language & Speaking Language selectors + Mic/TTS
Run locally: python pure_app.py
"""

from __future__ import annotations

import html
import json
import math
import os
import re
import threading
import urllib.parse
import urllib.request
import webbrowser
import xml.etree.ElementTree as ET
from collections import Counter, OrderedDict, defaultdict
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Dict, List, Optional, Tuple

EASY_SAMPLES = [
    "about", "after", "again", "always", "animal", "another", "answer", "around",
    "because", "before", "between", "brother", "building", "business", "called",
    "cannot", "change", "children", "coming", "company", "country", "different",
    "during", "everyone", "example", "family", "feeling", "friend", "getting",
    "giving", "going", "having", "helpful", "important", "include", "inside",
    "internet", "knowing", "learning", "listening", "little", "looking", "making",
    "meaning", "minute", "morning", "mother", "moving", "needed", "nothing",
    "number", "outside", "people", "person", "picture", "playing", "possible",
    "problem", "question", "reading", "really", "reason", "remember", "running",
    "saying", "school", "second", "should", "showing", "simple", "something",
    "speaking", "started", "student", "talking", "teacher", "telling", "thinking",
    "together", "tomorrow", "trying", "understand", "usually", "video", "watching",
    "weather", "weekend", "welcome", "without", "working", "writing", "yesterday",
]

TOUGH_SAMPLES = [
    "epistemology", "ontology", "phenomenology", "heuristic", "paradigm",
    "asymmetric", "stochastic", "counterfactual", "tautology", "zeitgeist",
    "hegemony", "solipsism", "determinism", "falsifiability", "empiricism",
    "utilitarianism", "nihilism", "existentialism", "dialectic", "dichotomy",
    "juxtaposition", "ubiquitous", "ephemeral", "esoteric", "pragmatic",
    "polemic", "neuroplasticity", "homeostasis", "circadian", "autophagy",
    "epigenetic", "longitudinal", "thermodynamics", "catalysis", "backpropagation",
    "anthropomorphism", "singularity", "decentralization", "arbitrage",
    "endogenous", "exogenous", "fiduciary", "stagflation", "oligopoly",
    "jurisprudence", "gerrymandering", "sovereignty", "geopolitical", "sublimation",
    "narcissism", "altruism", "infrastructure", "trajectory", "unprecedented",
    "vulnerability", "methodology", "ramification", "complacent", "proliferate",
    "bureaucracy", "ideology", "polarization", "multimodal", "consolidate",
    "monopolize", "propaganda", "unilateral", "bilateral", "cognitive",
    "algorithmic", "exponential", "equilibrium", "externalities", "deflationary",
    "amortization", "idiosyncratic", "metacognition", "anthropogenic", "biodiversity",
]

LANG_OPTIONS = [
    ("en", "English", "en-IN"),
    ("te", "తెలుగు (Telugu)", "te-IN"),
    ("hi", "हिन्दी (Hindi)", "hi-IN"),
    ("ta", "தமிழ் (Tamil)", "ta-IN"),
    ("kn", "ಕನ್ನಡ (Kannada)", "kn-IN"),
    ("ml", "മലയാളം (Malayalam)", "ml-IN"),
    ("mr", "मराठी (Marathi)", "mr-IN"),
    ("bn", "বাংলা (Bengali)", "bn-IN"),
    ("gu", "ગુજરાતી (Gujarati)", "gu-IN"),
    ("pa", "ਪੰਜਾਬੀ (Punjabi)", "pa-IN"),
]

CHROME_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
)

# Thread-safe bounded caches for 1000+ concurrent users
CACHE_LOCK = threading.Lock()
VIDEO_CACHE: "OrderedDict[str, Dict[str, object]]" = OrderedDict()
TRANS_CACHE: "OrderedDict[Tuple[str, str], str]" = OrderedDict()
MEANING_CACHE: "OrderedDict[Tuple[str, str], str]" = OrderedDict()
MAX_VIDEO_CACHE = 200
MAX_TEXT_CACHE = 4000


def _cache_get(cache: OrderedDict, key):
    with CACHE_LOCK:
        val = cache.get(key)
        if val is not None:
            cache.move_to_end(key)
        return val


def _cache_set(cache: OrderedDict, key, val, max_size: int):
    with CACHE_LOCK:
        cache[key] = val
        cache.move_to_end(key)
        while len(cache) > max_size:
            cache.popitem(last=False)


def translate_text(text: str, target_lang: str = "en", source_lang: str = "auto") -> str:
    clean = (text or "").strip()
    if not clean:
        return ""
    cached = _cache_get(TRANS_CACHE, (clean, target_lang))
    if cached is not None:
        return cached
    try:
        url = (
            "https://translate.googleapis.com/translate_a/single?client=gtx"
            f"&sl={urllib.parse.quote(source_lang)}&tl={urllib.parse.quote(target_lang)}"
            f"&dt=t&q={urllib.parse.quote(clean[:1200])}"
        )
        req = urllib.request.Request(url, headers={"User-Agent": CHROME_UA})
        data = json.loads(urllib.request.urlopen(req, timeout=8).read().decode("utf-8"))
        if isinstance(data, list) and isinstance(data[0], list):
            out = "".join(seg[0] for seg in data[0] if isinstance(seg, list) and seg[0]).strip()
            if out:
                _cache_set(TRANS_CACHE, (clean, target_lang), out, MAX_TEXT_CACHE)
                return out
    except Exception:
        pass
    return clean


def fetch_word_meaning(word: str, target_lang: str = "en") -> str:
    clean = word.strip().lower()
    if not clean:
        return ""
    cached = _cache_get(MEANING_CACHE, (clean, target_lang))
    if cached is not None:
        return cached

    english_def = ""
    if clean.isascii():
        candidates = [clean]
        if clean.endswith("ies") and len(clean) > 4:
            candidates.append(clean[:-3] + "y")
        elif clean.endswith("es") and len(clean) > 4:
            candidates.append(clean[:-2])
        elif clean.endswith("s") and len(clean) > 3:
            candidates.append(clean[:-1])
        if clean.endswith("ing") and len(clean) > 5:
            candidates.extend([clean[:-3], clean[:-3] + "e"])
        if clean.endswith("ed") and len(clean) > 4:
            candidates.extend([clean[:-2], clean[:-1]])

        for cand in candidates:
            try:
                url = f"https://api.dictionaryapi.dev/api/v2/entries/en/{urllib.parse.quote(cand)}"
                req = urllib.request.Request(url, headers={"User-Agent": CHROME_UA})
                data = json.loads(urllib.request.urlopen(req, timeout=5).read().decode("utf-8"))
                if isinstance(data, list) and data and data[0].get("meanings"):
                    defs = data[0]["meanings"][0].get("definitions", [])
                    if defs and defs[0].get("definition"):
                        english_def = defs[0]["definition"]
                        break
            except Exception:
                continue

    if not english_def:
        translated = translate_text(clean, target_lang, "auto")
        res = translated if translated.lower() != clean else "Technical / advanced podcast term."
    elif target_lang != "en":
        res = translate_text(english_def, target_lang, "en")
    else:
        res = english_def

    _cache_set(MEANING_CACHE, (clean, target_lang), res, MAX_TEXT_CACHE)
    return res


class PureToughWordClassifier:
    """Pure-Python character n-gram Naive Bayes tough-word scorer."""

    def __init__(self) -> None:
        self.easy_set = set(EASY_SAMPLES)
        self.ngram_counts = {0: Counter(), 1: Counter()}
        self.total_ngrams = {0: 0, 1: 0}
        self.vocab = set()

        for w in EASY_SAMPLES:
            for ng in self._ngrams(w):
                self.ngram_counts[0][ng] += 1
                self.total_ngrams[0] += 1
                self.vocab.add(ng)
        for w in TOUGH_SAMPLES:
            for ng in self._ngrams(w):
                self.ngram_counts[1][ng] += 1
                self.total_ngrams[1] += 1
                self.vocab.add(ng)

    @staticmethod
    def _ngrams(word: str) -> List[str]:
        padded = f"^{word.lower()}$"
        return [padded[i : i + n] for n in (2, 3, 4) for i in range(len(padded) - n + 1)]

    def score_word(self, word: str) -> float:
        clean = word.lower().strip()
        if clean in self.easy_set or len(clean) < 6:
            return 0.05
        v = max(1, len(self.vocab))
        log_p0 = sum(math.log((self.ngram_counts[0][ng] + 1) / (self.total_ngrams[0] + v)) for ng in self._ngrams(clean))
        log_p1 = sum(math.log((self.ngram_counts[1][ng] + 1) / (self.total_ngrams[1] + v)) for ng in self._ngrams(clean))
        diff = max(-20.0, min(20.0, log_p1 - log_p0))
        return round(1.0 / (1.0 + math.exp(-diff)), 3)

    def extract_tough_words(
        self, text: str, target_lang: str = "en", threshold: float = 0.50, top_k: int = 12
    ) -> List[Dict[str, object]]:
        en_tokens = set(re.findall(r"\b[a-zA-Z]{6,}\b", text))
        scored = [
            {"word": tok.lower(), "difficulty_score": self.score_word(tok.lower())}
            for tok in en_tokens
            if tok.lower() not in self.easy_set
        ]

        indic_tokens = set(w for w in re.findall(r"[^\W\d_]{4,}", text, flags=re.UNICODE) if not w.isascii())
        for tok in list(indic_tokens)[:15]:
            scored.append({"word": tok, "difficulty_score": round(min(0.95, 0.55 + len(tok) * 0.03), 3)})

        scored.sort(key=lambda x: (x["difficulty_score"], len(str(x["word"]))), reverse=True)
        filtered = [x for x in scored if float(x["difficulty_score"]) >= threshold]
        top_items = (filtered if len(filtered) >= 5 else scored)[:top_k]

        def enrich(item: Dict[str, object]) -> Dict[str, object]:
            w_str = str(item["word"])
            meaning = fetch_word_meaning(w_str, target_lang=target_lang)
            if target_lang != "en" and w_str.isascii():
                tr_w = translate_text(w_str, target_lang, "en")
                display = f"{w_str} ({tr_w})" if tr_w and tr_w.lower() != w_str.lower() else w_str
            else:
                display = w_str
            return {**item, "meaning": meaning, "display_word": display}

        with ThreadPoolExecutor(max_workers=8) as pool:
            return list(pool.map(enrich, top_items))


def format_timestamp(seconds: float) -> str:
    total = max(0, int(seconds))
    hrs, rem = divmod(total, 3600)
    mins, secs = divmod(rem, 60)
    return f"{hrs}:{mins:02d}:{secs:02d}" if hrs > 0 else f"{mins}:{secs:02d}"


def extract_video_id(url_or_id: str) -> str:
    text = url_or_id.strip()
    patterns = [
        r"(?:v=|youtu\.be\/|\/shorts\/|\/live\/|\/embed\/)([0-9A-Za-z_-]{11})",
        r"^([0-9A-Za-z_-]{11})$",
    ]
    for pat in patterns:
        m = re.search(pat, text)
        if m:
            return m.group(1)
    raise ValueError("Invalid YouTube link. Please paste a valid YouTube video, Shorts, Live, or youtu.be URL.")


def _parse_timedtext_url(raw_url: str) -> List[Dict[str, object]]:
    clean_url = raw_url.replace("\\u0026", "&")
    segments: List[Dict[str, object]] = []
    try:
        json_url = clean_url + ("&fmt=json3" if "fmt=" not in clean_url else "")
        req = urllib.request.Request(json_url, headers={"User-Agent": CHROME_UA})
        body = urllib.request.urlopen(req, timeout=10).read().decode("utf-8", errors="ignore").strip()
        if body.startswith("{"):
            data = json.loads(body)
            for ev in data.get("events", []):
                segs = ev.get("segs")
                if not segs:
                    continue
                txt = "".join(s.get("utf8", "") for s in segs).replace("\n", " ").strip()
                if txt:
                    segments.append({"text": txt, "start": ev.get("tStartMs", 0) / 1000.0})
    except Exception:
        pass

    if not segments:
        try:
            req = urllib.request.Request(clean_url, headers={"User-Agent": CHROME_UA})
            xml_body = urllib.request.urlopen(req, timeout=10).read().decode("utf-8", errors="ignore").strip()
            if xml_body.startswith("<"):
                root = ET.fromstring(xml_body)
                for node in root.findall(".//text"):
                    txt = html.unescape("".join(node.itertext())).replace("\n", " ").strip()
                    if txt:
                        segments.append({"text": txt, "start": float(node.attrib.get("start", "0"))})
        except Exception:
            pass
    return segments


def _extract_metadata_segments(video_id: str, player_data: Optional[Dict[str, object]] = None, page_html: str = "") -> List[Dict[str, object]]:
    """Extracts Title, Author, Keywords, Chapters & Description when a video has no captions."""
    title = ""
    author = ""
    desc = ""
    keywords: List[str] = []

    if isinstance(player_data, dict):
        vd = player_data.get("videoDetails") or {}
        if isinstance(vd, dict):
            title = str(vd.get("title") or "")
            author = str(vd.get("author") or "")
            desc = str(vd.get("shortDescription") or "")
            kw = vd.get("keywords") or []
            if isinstance(kw, list):
                keywords = [str(k) for k in kw]

    if not desc and page_html:
        m_desc = re.search(r'"shortDescription":"((?:\\.|[^"\\])*)"', page_html)
        if m_desc:
            try:
                desc = json.loads(f'"{m_desc.group(1)}"')
            except Exception:
                desc = m_desc.group(1)
        m_title = re.search(r'<title>(.*?)</title>', page_html, re.IGNORECASE | re.DOTALL)
        if m_title and not title:
            title = html.unescape(m_title.group(1)).replace(" - YouTube", "").strip()

    if not title:
        try:
            oe = json.loads(
                urllib.request.urlopen(
                    urllib.request.Request(
                        f"https://www.youtube.com/oembed?url=https://www.youtube.com/watch?v={video_id}&format=json",
                        headers={"User-Agent": CHROME_UA},
                    ),
                    timeout=8,
                ).read().decode("utf-8")
            )
            title = str(oe.get("title") or "")
            author = author or str(oe.get("author_name") or "")
        except Exception:
            pass

    segments: List[Dict[str, object]] = []
    if title:
        header = f"Video Title: {title}." + (f" Channel: {author}." if author else "")
        segments.append({"text": header, "start": 0.0})

    if desc:
        for line in desc.splitlines():
            clean_line = line.strip()
            if not clean_line or clean_line.startswith("http"):
                continue
            ts_m = re.match(r"^(?:(\d{1,2}):)?(\d{1,2}):(\d{2})\s*[-–|:]?\s*(.+)$", clean_line)
            if ts_m:
                h = int(ts_m.group(1) or 0)
                mins = int(ts_m.group(2))
                secs = int(ts_m.group(3))
                segments.append({"text": ts_m.group(4).strip(), "start": float(h * 3600 + mins * 60 + secs)})
            else:
                segments.append({"text": clean_line, "start": 0.0})

    if keywords:
        segments.append({"text": "Topics & Keywords: " + ", ".join(keywords[:20]), "start": 0.0})

    if not segments:
        segments.append({"text": f"YouTube Video {video_id} (no captions or description provided).", "start": 0.0})
    return segments


def fetch_youtube_transcript_robust(video_id: str) -> Tuple[List[Dict[str, object]], str]:
    """Multi-strategy YouTube transcript fetcher with guaranteed metadata fallback."""
    # Strategy 1: youtube_transcript_api (any available language)
    try:
        from youtube_transcript_api import YouTubeTranscriptApi
        if hasattr(YouTubeTranscriptApi, "list_transcripts"):
            tlist = YouTubeTranscriptApi.list_transcripts(video_id)
            try:
                t = tlist.find_transcript(["en", "en-IN", "te", "hi", "ta", "kn", "ml"])
            except Exception:
                t = next(iter(tlist))
            return t.fetch(), "captions"
        api = YouTubeTranscriptApi()
        if hasattr(api, "list"):
            tlist = api.list(video_id)
            t = next(iter(tlist))
            fetched = t.fetch()
            return [{"text": s.text, "start": s.start} for s in fetched], "captions"
        fetched = api.fetch(video_id)
        return [{"text": s.text, "start": s.start} for s in fetched], "captions"
    except Exception:
        pass

    # Strategy 2: YouTube InnerTube IOS & ANDROID player APIs
    player_data: Optional[Dict[str, object]] = None
    for client_name, client_ver, ua in (
        ("IOS", "19.29.1", "com.google.ios.youtube/19.29.1 (iPhone16,2; U; CPU iOS 17_5_1 like Mac OS X;)"),
        ("ANDROID", "19.09.37", "com.google.android.youtube/19.09.37"),
    ):
        try:
            payload = json.dumps({
                "context": {"client": {"clientName": client_name, "clientVersion": client_ver, "hl": "en"}},
                "videoId": video_id,
            }).encode("utf-8")
            req = urllib.request.Request(
                "https://www.youtube.com/youtubei/v1/player?prettyPrint=false",
                data=payload,
                headers={"Content-Type": "application/json", "User-Agent": ua},
            )
            data = json.loads(urllib.request.urlopen(req, timeout=10).read().decode("utf-8"))
            if player_data is None:
                player_data = data
            tracks = data.get("captions", {}).get("playerCaptionsTracklistRenderer", {}).get("captionTracks", [])
            if tracks:
                chosen = next((t for t in tracks if str(t.get("languageCode", "")).startswith("en")), tracks[0])
                segs = _parse_timedtext_url(chosen["baseUrl"])
                if segs:
                    return segs, "captions"
        except Exception:
            continue

    # Strategy 3: Watch page HTML captionTracks
    page = ""
    try:
        req = urllib.request.Request(
            f"https://www.youtube.com/watch?v={video_id}",
            headers={"User-Agent": CHROME_UA, "Accept-Language": "en-US,en;q=0.9"},
        )
        page = urllib.request.urlopen(req, timeout=12).read().decode("utf-8", errors="ignore")
        m = re.search(r'"captionTracks":(\[.*?\])', page)
        if m:
            tracks = json.loads(m.group(1))
            if tracks:
                chosen = next((t for t in tracks if str(t.get("languageCode", "")).startswith("en")), tracks[0])
                segs = _parse_timedtext_url(chosen["baseUrl"])
                if segs:
                    return segs, "captions"
    except Exception:
        pass

    # Strategy 4: Guaranteed Metadata & Chapters Fallback (works on ANY YouTube video even without CC)
    return _extract_metadata_segments(video_id, player_data=player_data, page_html=page), "metadata"


class BM25PodcastIndex:
    """Accurate BM25 + Bigram RAG Index (stateless per cached video)."""

    def __init__(self, chunks: List[Dict[str, object]]) -> None:
        self.chunks = chunks
        self.doc_tokens = [self._tokenize_with_bigrams(str(c["text"])) for c in chunks]
        self.doc_lens = [len(toks) for toks in self.doc_tokens]
        self.avgdl = (sum(self.doc_lens) / len(self.doc_lens)) if self.doc_lens else 1.0
        self.tfs = [Counter(toks) for toks in self.doc_tokens]

        df: Dict[str, int] = defaultdict(int)
        for toks in self.doc_tokens:
            for t in set(toks):
                df[t] += 1
        n = len(chunks)
        self.idf = {t: math.log((n - freq + 0.5) / (freq + 0.5) + 1.0) for t, freq in df.items()}

    @staticmethod
    def _tokenize_with_bigrams(text: str) -> List[str]:
        words = re.findall(r"[\w]+", text.lower())
        bigrams = [f"{words[i]}_{words[i+1]}" for i in range(len(words) - 1)]
        return words + bigrams

    def retrieve(self, query: str, top_k: int = 4) -> List[Dict[str, object]]:
        search_q = query
        if not re.match(r"^[a-zA-Z0-9\s\?\.,'-]+$", query):
            search_q = translate_text(query, "en", "auto")
        q_tokens = self._tokenize_with_bigrams(search_q)
        if not q_tokens:
            return []

        k1, b = 1.5, 0.75
        scored = []
        for idx, tf in enumerate(self.tfs):
            dl = self.doc_lens[idx] or 1
            score = 0.0
            for qt in q_tokens:
                if qt not in tf:
                    continue
                f = tf[qt]
                idf = self.idf.get(qt, 0.5)
                score += idf * ((f * (k1 + 1)) / (f + k1 * (1 - b + b * (dl / self.avgdl))))
            if score > 0:
                c = self.chunks[idx]
                scored.append({"idx": idx, "timestamp": c["timestamp"], "text": c["text"], "score": round(score, 3)})

        scored.sort(key=lambda x: x["score"], reverse=True)
        return scored[:top_k]

    def summarize(self, max_points: int = 5, target_lang: str = "en") -> List[str]:
        if not self.chunks:
            return []
        step = max(1, len(self.chunks) // max_points)
        picks = [self.chunks[i] for i in range(0, len(self.chunks), step)][:max_points]

        def fmt(p: Dict[str, object]) -> str:
            txt = str(p["text"])
            if target_lang != "en":
                txt = translate_text(txt, target_lang, "auto")
            return f"[{p['timestamp']}] {txt}"

        with ThreadPoolExecutor(max_workers=5) as pool:
            return list(pool.map(fmt, picks))


CLASSIFIER = PureToughWordClassifier()


def get_or_build_video(url_or_id: str) -> Dict[str, object]:
    vid = extract_video_id(url_or_id)
    cached = _cache_get(VIDEO_CACHE, vid)
    if cached is not None:
        return cached

    raw, source_type = fetch_youtube_transcript_robust(vid)
    chunks = []
    window_size = 5 if source_type == "captions" else 2
    for i in range(0, len(raw), window_size):
        grp = raw[i : i + window_size]
        text = " ".join(str(s["text"]).replace("\n", " ") for s in grp).strip()
        if text:
            start = float(grp[0]["start"])
            chunks.append({"text": text, "start": start, "timestamp": format_timestamp(start)})
    if not chunks:
        raise ValueError("Transcript was empty for this video.")

    index = BM25PodcastIndex(chunks)
    full_text = " ".join(str(c["text"]) for c in chunks)
    entry = {
        "video_id": vid,
        "index": index,
        "full_text": full_text,
        "num_chunks": len(chunks),
        "source_type": source_type,
    }
    _cache_set(VIDEO_CACHE, vid, entry, MAX_VIDEO_CACHE)
    return entry


def build_rag_answer(index: BM25PodcastIndex, question: str, target_lang: str) -> Tuple[str, List[Dict[str, object]]]:
    sources = index.retrieve(question, top_k=4)
    if not sources:
        msg = "No matching section found in this podcast for your question."
        return (translate_text(msg, target_lang, "en") if target_lang != "en" else msg), []

    # Build rich context from top 2 chunks for accurate answer
    top_snippets = [str(s["text"]) for s in sources[:2]]
    context_block = "\n".join(f"[{s['timestamp']}] {s['text']}" for s in sources)

    gemini_key = os.getenv("GEMINI_API_KEY")
    if gemini_key:
        try:
            import google.generativeai as genai
            genai.configure(api_key=gemini_key)
            model = genai.GenerativeModel("gemini-1.5-flash")
            lang_name = next((n for c, n, _ in LANG_OPTIONS if c == target_lang), "English")
            prompt = (
                f"Answer the question accurately in {lang_name} using ONLY these podcast excerpts. "
                f"Include timestamps like [12:34].\n\n{context_block}\n\nQuestion: {question}"
            )
            resp = model.generate_content(prompt)
            return resp.text.strip(), sources
        except Exception:
            pass

    combined = " ".join(top_snippets)
    if target_lang != "en":
        combined = translate_text(combined, target_lang, "auto")
    return f"[{sources[0]['timestamp']}] {combined}", sources


def render_shell_html() -> str:
    lang_opts = "".join(
        f'<option value="{code}" data-voice="{voice}">{html.escape(label)}</option>'
        for code, label, voice in LANG_OPTIONS
    )
    return f"""<!DOCTYPE html>
<html>
<head>
  <meta charset="utf-8"/>
  <meta name="viewport" content="width=device-width, initial-scale=1"/>
  <title>PodMind-AI Studio — Multilanguage Podcast Intelligence</title>
  <style>
    :root {{
      --bg: #070b14; --card: rgba(17, 24, 39, 0.8); --border: rgba(148, 163, 184, 0.16);
      --accent: #6366f1; --emerald: #10b981; --text: #f8fafc; --muted: #94a3b8;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      font-family: "Inter", "Segoe UI", system-ui, sans-serif;
      background:
        radial-gradient(900px 500px at 10% -10%, rgba(99, 102, 241, 0.22), transparent 60%),
        radial-gradient(800px 500px at 95% 0%, rgba(16, 185, 129, 0.16), transparent 55%),
        var(--bg);
      color: var(--text); margin: 0; padding: 24px 18px 48px; min-height: 100vh;
    }}
    .wrap {{ max-width: 1200px; margin: auto; }}
    .topbar {{ display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 12px; margin-bottom: 18px; }}
    .brand {{ display: flex; align-items: center; gap: 12px; }}
    .logo {{
      width: 44px; height: 44px; border-radius: 12px;
      background: linear-gradient(135deg, #6366f1, #10b981);
      display: flex; align-items: center; justify-content: center; font-weight: 800; font-size: 20px;
      box-shadow: 0 8px 24px rgba(99, 102, 241, 0.35);
    }}
    h1 {{ margin: 0; font-size: 22px; font-weight: 700; color: #f8fafc; }}
    .sub {{ color: var(--muted); font-size: 13px; margin-top: 2px; }}
    .card {{
      background: var(--card); backdrop-filter: blur(16px); border: 1px solid var(--border);
      border-radius: 16px; padding: 18px; margin-bottom: 18px;
      box-shadow: 0 12px 32px rgba(0, 0, 0, 0.32);
    }}
    .card h3 {{ margin: 0 0 12px; font-size: 15px; font-weight: 700; color: #e2e8f0; }}
    .row {{ display: flex; gap: 10px; align-items: center; flex-wrap: wrap; }}
    .lang-group {{ display: flex; align-items: center; gap: 6px; font-size: 12px; color: var(--muted); }}
    input[type=text], select {{
      padding: 10px 12px; border-radius: 10px; border: 1px solid rgba(148,163,184,0.25);
      background: rgba(15, 23, 42, 0.92); color: #fff; font-size: 13.5px; outline: none;
    }}
    input[type=text]:focus, select:focus {{ border-color: var(--accent); }}
    input[type=text] {{ flex: 1; min-width: 220px; }}
    button {{
      padding: 10px 16px; border-radius: 10px; border: none;
      background: linear-gradient(135deg, #6366f1, #4f46e5); color: #fff;
      font-weight: 600; font-size: 13.5px; cursor: pointer;
    }}
    button:hover {{ filter: brightness(1.1); }}
    button.mic-btn {{ background: linear-gradient(135deg, #10b981, #059669); }}
    button.mic-btn.active {{ background: linear-gradient(135deg, #ef4444, #dc2626); }}
    .mini-btn {{ padding: 4px 10px; font-size: 11.5px; border-radius: 7px; background: rgba(51,65,85,0.85); }}
    .ts-btn {{
      padding: 3px 8px; font-size: 11.5px; border-radius: 6px; flex-shrink: 0;
      background: rgba(16,185,129,0.18); color: #6ee7b7; border: 1px solid rgba(16,185,129,0.35);
    }}
    .grid {{ display: grid; grid-template-columns: 1.3fr 1fr; gap: 18px; align-items: start; }}
    @media (max-width: 900px) {{ .grid {{ grid-template-columns: 1fr; }} }}
    .player-card {{ padding: 10px; display: none; }}
    .player-card iframe {{ width: 100%; aspect-ratio: 16/9; border: none; border-radius: 10px; display: block; }}
    .err {{
      background: rgba(127, 29, 29, 0.78); border: 1px solid rgba(248, 113, 113, 0.45);
      padding: 12px 14px; border-radius: 10px; margin-bottom: 16px; font-size: 13.5px; display: none;
    }}
    .ans {{
      background: rgba(15, 23, 42, 0.92); border: 1px solid rgba(16, 185, 129, 0.35);
      border-left: 4px solid var(--emerald); padding: 14px; border-radius: 12px; margin-top: 14px;
      line-height: 1.55; font-size: 14.5px; display: none;
    }}
    .ans-label {{ font-size: 11px; text-transform: uppercase; letter-spacing: 0.7px; color: #6ee7b7; font-weight: 700; margin-bottom: 6px; }}
    ul {{ list-style: none; padding: 0; margin: 0; display: flex; flex-direction: column; gap: 10px; }}
    .hl-item, .src-item {{
      display: flex; align-items: flex-start; gap: 10px; padding: 10px 12px;
      background: rgba(15, 23, 42, 0.65); border: 1px solid rgba(148,163,184,0.12);
      border-radius: 10px; font-size: 13.5px; line-height: 1.5; color: #e2e8f0;
    }}
    .word-item {{
      background: rgba(15, 23, 42, 0.72); border: 1px solid rgba(148,163,184,0.14);
      border-left: 3px solid var(--accent); padding: 12px; border-radius: 12px;
    }}
    .word-top {{ display: flex; justify-content: space-between; align-items: center; gap: 8px; margin-bottom: 6px; }}
    .word-title {{ font-size: 15px; font-weight: 700; text-transform: capitalize; color: #fff; }}
    .badge {{ background: rgba(99,102,241,0.2); color: #c7d2fe; border: 1px solid rgba(99,102,241,0.35); padding: 3px 8px; border-radius: 999px; font-size: 11px; font-weight: 600; }}
    .diff-bar {{ height: 4px; background: rgba(148,163,184,0.16); border-radius: 999px; overflow: hidden; margin-bottom: 8px; }}
    .diff-fill {{ height: 100%; background: linear-gradient(90deg, #6366f1, #10b981); border-radius: 999px; }}
    .meaning {{ color: #cbd5e1; font-size: 13.5px; line-height: 1.45; }}
    .w-click {{ cursor: pointer; border-radius: 4px; padding: 0 2px; }}
    .w-click:hover {{ background: rgba(99,102,241,0.35); color: #fff; }}
    .lookup-box {{ background: rgba(16,185,129,0.1); border: 1px solid rgba(16,185,129,0.35); border-radius: 12px; padding: 12px; margin-bottom: 14px; display: none; }}
    .empty {{ color: var(--muted); font-size: 13.5px; padding: 8px 2px; }}
  </style>
</head>
<body>
<div class="wrap">
  <div class="topbar">
    <div class="brand">
      <div class="logo">🎧</div>
      <div>
        <h1>PodMind-AI</h1>
        <div class="sub">✨ Podcast Tough Words Detector &amp; Multilanguage Audio Assistant</div>
      </div>
    </div>
  </div>

  <div id="err-box" class="err"></div>

  <div class="card">
    <div class="row">
      <input type="text" id="yt-url" placeholder="🔗 Paste any YouTube Podcast, Shorts, or Live URL..." onkeydown="if(event.key==='Enter'){{event.preventDefault();ingestVideo();}}" />
      <label class="lang-group">🌐 Meaning: <select id="meaning-lang">{lang_opts}</select></label>
      <label class="lang-group">🎤 Mic: <select id="speak-lang">{lang_opts}</select></label>
      <button type="button" id="ingest-btn" onclick="ingestVideo()">🚀 Analyze &amp; Index</button>
    </div>
  </div>

  <div class="grid">
    <div>
      <div id="player-card" class="card player-card">
        <iframe id="yt-player" allowfullscreen></iframe>
      </div>
      <div class="card">
        <h3>💬 Ask Anything About This Podcast</h3>
        <div class="row">
          <input type="text" id="question-input" placeholder="Ask in English, Telugu, Hindi, Tamil..." onkeydown="if(event.key==='Enter'){{event.preventDefault();askQuestion();}}" />
          <button type="button" id="mic-btn" class="mic-btn" onclick="startVoiceAsk()">🎤 Mic</button>
          <button type="button" onclick="askQuestion()">Ask</button>
        </div>
        <div id="ans-box" class="ans">
          <div class="ans-label">AI RAG Response</div>
          <div id="rag-answer-text"></div>
          <button type="button" id="ans-speak-btn" class="mini-btn" style="margin-top:10px" onclick="speakText(document.getElementById('rag-answer-text').innerText, this)">🔊 Speak Answer</button>
        </div>
        <ul id="sources-list" style="margin-top:12px"></ul>
      </div>
      <div class="card">
        <h3>📝 Key Podcast Highlights</h3>
        <ul id="summary-list"><li class="empty">Paste a YouTube URL above and click Analyze &amp; Index.</li></ul>
      </div>
    </div>
    <div class="card">
      <h3>🧠 Detected Tough Words &amp; Meanings</h3>
      <div class="row" style="margin-bottom:12px">
        <input type="text" id="quick-define-input" placeholder="Type any word/sentence..." style="min-width:120px; padding:8px 10px; font-size:13px" onkeydown="if(event.key==='Enter'){{event.preventDefault();lookupAndSpeak(this.value);}}" />
        <button type="button" onclick="lookupAndSpeak(document.getElementById('quick-define-input').value)">Explain &amp; 🔊</button>
      </div>
      <div id="live-lookup-box" class="lookup-box">
        <div class="word-top">
          <span class="word-title" id="live-lookup-word"></span>
          <button type="button" id="lookup-speak-btn" class="mini-btn" onclick="speakText(document.getElementById('live-lookup-meaning').innerText, this)">🔊 Speak</button>
        </div>
        <div class="meaning" id="live-lookup-meaning"></div>
      </div>
      <ul id="tough-list"><li class="empty">ML-scored tough words and meanings will appear here.</li></ul>
    </div>
  </div>
</div>
<script>
  let CURRENT_VIDEO_ID = "";
  let activeAudio = null;
  let activeSpeakBtn = null;
  let speakGeneration = 0;

  function getMeaningLang() {{ return document.getElementById("meaning-lang").value; }}
  function getSpeakLang() {{ return document.getElementById("speak-lang").value; }}
  function getSpeakVoiceCode() {{
    const sel = document.getElementById("speak-lang");
    return sel.options[sel.selectedIndex].dataset.voice || "en-IN";
  }}

  function showError(msg) {{
    const el = document.getElementById("err-box");
    if (!msg) {{ el.style.display = "none"; el.textContent = ""; }}
    else {{ el.style.display = "block"; el.textContent = msg; }}
  }}

  function setStatus(text, active) {{
    const btn = document.getElementById("ingest-btn");
    if (btn && text && text.includes("Indexing")) {{
      btn.textContent = "⏳ Indexing...";
    }} else if (btn) {{
      btn.textContent = "🚀 Analyze & Index";
    }}
  }}

  function tsToSec(ts) {{
    const parts = String(ts).split(":").map(Number);
    if (parts.length === 3) return parts[0]*3600 + parts[1]*60 + parts[2];
    if (parts.length === 2) return parts[0]*60 + parts[1];
    return 0;
  }}

  function seekVideo(sec) {{
    if (!CURRENT_VIDEO_ID) return;
    const iframe = document.getElementById("yt-player");
    iframe.src = "https://www.youtube.com/embed/" + encodeURIComponent(CURRENT_VIDEO_ID) + "?start=" + Math.max(0, Math.floor(sec)) + "&autoplay=1";
  }}

  function resetSpeakBtn(btn) {{
    if (!btn) return;
    if (btn.dataset.origText) {{
      btn.textContent = btn.dataset.origText;
    }}
  }}

  function stopAllSpeech() {{
    speakGeneration++;
    if (activeAudio) {{
      try {{
        activeAudio.onended = null;
        activeAudio.onerror = null;
        activeAudio.pause();
        activeAudio.src = "";
      }} catch {{}}
      activeAudio = null;
    }}
    if ("speechSynthesis" in window) {{
      window.speechSynthesis.cancel();
    }}
    if (activeSpeakBtn) {{
      resetSpeakBtn(activeSpeakBtn);
      activeSpeakBtn = null;
    }}
  }}

  function pickNaturalVoice(speakLang, fallbackCode) {{
    const voices = window.speechSynthesis.getVoices() || [];
    const base = speakLang.toLowerCase();
    const langVoices = voices.filter((v) => v.lang.toLowerCase().startsWith(base));
    if (langVoices.length === 0) return null;
    // Prefer human-sounding Natural / Online / Neural / Google voices
    return (
      langVoices.find((v) => /natural|neural|online|google/i.test(v.name)) ||
      langVoices.find((v) => v.lang.toLowerCase() === fallbackCode.toLowerCase()) ||
      langVoices[0]
    );
  }}

  function splitIntoSpeechChunks(text, maxLen = 170) {{
    const clean = String(text || "").replace(/\\s+/g, " ").trim();
    if (!clean) return [];
    const sentences = clean.split(/(?<=[.!?।॥\\n])\\s+/);
    const chunks = [];
    for (const s of sentences) {{
      if (s.length <= maxLen) {{
        chunks.push(s);
      }} else {{
        const words = s.split(" ");
        let cur = "";
        for (const w of words) {{
          if ((cur + " " + w).trim().length > maxLen) {{
            if (cur) chunks.push(cur.trim());
            cur = w;
          }} else {{
            cur = (cur + " " + w).trim();
          }}
        }}
        if (cur) chunks.push(cur.trim());
      }}
    }}
    return chunks;
  }}

  function fallbackWebSpeech(text, myGen, btnEl) {{
    if (myGen !== speakGeneration) return;
    if (!("speechSynthesis" in window)) {{
      if (btnEl) resetSpeakBtn(btnEl);
      if (activeSpeakBtn === btnEl) activeSpeakBtn = null;
      return;
    }}
    window.speechSynthesis.cancel();
    window.speechSynthesis.resume();
    const u = new SpeechSynthesisUtterance(text);
    const match = pickNaturalVoice(getSpeakLang(), getSpeakVoiceCode());
    if (match) {{ u.voice = match; u.lang = match.lang; }}
    else {{ u.lang = getSpeakVoiceCode(); }}
    u.rate = 0.96;
    u.pitch = 1.02;
    u.onend = () => {{
      if (myGen === speakGeneration) {{
        resetSpeakBtn(btnEl);
        if (activeSpeakBtn === btnEl) activeSpeakBtn = null;
      }}
    }};
    u.onerror = () => {{
      if (myGen === speakGeneration) {{
        resetSpeakBtn(btnEl);
        if (activeSpeakBtn === btnEl) activeSpeakBtn = null;
      }}
    }};
    window.speechSynthesis.speak(u);
  }}

  function speakText(text, btnEl = null) {{
    if (!text) return;
    // Toggle: if clicking the same button that is currently speaking, stop it
    if (btnEl && activeSpeakBtn === btnEl) {{
      stopAllSpeech();
      return;
    }}
    // Always stop any previous speaker so only ONE speaks at a time
    stopAllSpeech();
    const myGen = speakGeneration;

    if (btnEl) {{
      if (!btnEl.dataset.origText) btnEl.dataset.origText = btnEl.textContent;
      btnEl.textContent = "⏹ Stop";
      activeSpeakBtn = btnEl;
    }}

    // If browser has a built-in Natural/Google/Neural voice for this language, use it for expressive human speech
    const naturalVoice = "speechSynthesis" in window ? pickNaturalVoice(getSpeakLang(), getSpeakVoiceCode()) : null;
    if (naturalVoice && /natural|neural|online|google/i.test(naturalVoice.name)) {{
      fallbackWebSpeech(text, myGen, btnEl);
      return;
    }}

    // Otherwise stream natural sentence-by-sentence TTS chunks so nothing gets cut off mid-word
    const chunks = splitIntoSpeechChunks(text, 170);
    let idx = 0;

    function playNextChunk() {{
      if (myGen !== speakGeneration) return;
      if (idx >= chunks.length) {{
        activeAudio = null;
        resetSpeakBtn(btnEl);
        if (activeSpeakBtn === btnEl) activeSpeakBtn = null;
        return;
      }}
      const chunkText = chunks[idx++];
      const ttsUrl = "/tts?lang=" + encodeURIComponent(getSpeakLang()) + "&text=" + encodeURIComponent(chunkText);
      const audio = new Audio(ttsUrl);
      audio.playbackRate = 1.0;
      activeAudio = audio;
      audio.onended = () => playNextChunk();
      audio.onerror = () => fallbackWebSpeech(chunks.slice(idx - 1).join(" "), myGen, btnEl);
      audio.play().catch(() => fallbackWebSpeech(chunks.slice(idx - 1).join(" "), myGen, btnEl));
    }}

    playNextChunk();
  }}

  function makeClickable(el) {{
    const raw = el.textContent || "";
    const parts = raw.split(/(\\s+)/);
    el.textContent = "";
    parts.forEach((p) => {{
      if (/^\\s+$/.test(p)) {{ el.appendChild(document.createTextNode(p)); return; }}
      const span = document.createElement("span");
      span.className = "w-click";
      span.textContent = p;
      span.title = "Click for meaning & voice";
      span.onclick = () => {{
        const clean = p.replace(/^[^\\p{{L}}\\p{{M}}0-9'-]+|[^\\p{{L}}\\p{{M}}0-9'-]+$/gu, "");
        if (clean) lookupAndSpeak(clean);
      }};
      el.appendChild(span);
    }});
  }}

  async function ingestVideo() {{
    const url = document.getElementById("yt-url").value.trim();
    if (!url) {{ showError("Please paste a YouTube URL."); return; }}
    showError("");
    setStatus("⏳ Indexing podcast...", false);
    document.getElementById("ingest-btn").disabled = true;
    try {{
      const res = await fetch("/api/ingest", {{
        method: "POST",
        headers: {{ "Content-Type": "application/json" }},
        body: JSON.stringify({{ url, target_lang: getMeaningLang() }})
      }});
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "Failed to index video.");

      CURRENT_VIDEO_ID = data.video_id;
      const modeLabel = data.source_type === "captions" ? "Captions" : "Title & Description (No CC)";
      setStatus("● Indexed: " + CURRENT_VIDEO_ID + " (" + modeLabel + ")", true);
      document.getElementById("player-card").style.display = "block";
      document.getElementById("yt-player").src = "https://www.youtube.com/embed/" + encodeURIComponent(CURRENT_VIDEO_ID);

      // Render Summary
      const sumList = document.getElementById("summary-list");
      sumList.innerHTML = "";
      (data.summary || []).forEach((s) => {{
        const m = s.match(/^\\[([0-9:]+)\\]\\s*(.*)$/);
        const li = document.createElement("li");
        li.className = "hl-item";
        if (m) {{
          const tsBtn = document.createElement("button");
          tsBtn.className = "ts-btn";
          tsBtn.textContent = m[1];
          tsBtn.onclick = () => seekVideo(tsToSec(m[1]));
          const span = document.createElement("span");
          span.textContent = m[2];
          makeClickable(span);
          const spk = document.createElement("button");
          spk.className = "mini-btn";
          spk.textContent = "🔊";
          spk.onclick = () => speakText(m[2], spk);
          li.append(tsBtn, span, spk);
        }} else {{
          li.textContent = s;
        }}
        sumList.appendChild(li);
      }});

      // Render Tough Words
      const toughList = document.getElementById("tough-list");
      toughList.innerHTML = "";
      (data.tough_words || []).forEach((w) => {{
        const li = document.createElement("li");
        li.className = "word-item";
        const pct = Math.round((w.difficulty_score || 0.5) * 100);
        li.innerHTML = `
          <div class="word-top">
            <span class="word-title"></span>
            <span><span class="badge">ML ${{pct}}%</span> <button type="button" class="mini-btn">🔊 Speak</button></span>
          </div>
          <div class="diff-bar"><div class="diff-fill" style="width:${{pct}}%"></div></div>
          <div class="meaning"></div>`;
        li.querySelector(".word-title").textContent = w.display_word || w.word;
        li.querySelector(".meaning").textContent = w.meaning || "";
        const spkBtn = li.querySelector(".mini-btn");
        spkBtn.onclick = () => speakText(w.meaning || w.word, spkBtn);
        toughList.appendChild(li);
      }});
    }} catch (err) {{
      showError(err.message);
      setStatus("○ Error", false);
    }} finally {{
      document.getElementById("ingest-btn").disabled = false;
    }}
  }}

  async function askQuestion() {{
    const q = document.getElementById("question-input").value.trim();
    if (!q) return;
    if (!CURRENT_VIDEO_ID) {{ showError("Please index a YouTube video first."); return; }}
    showError("");
    const ansBox = document.getElementById("ans-box");
    const ansText = document.getElementById("rag-answer-text");
    ansBox.style.display = "block";
    ansText.textContent = "Searching podcast with BM25 RAG...";
    try {{
      const res = await fetch("/api/ask", {{
        method: "POST",
        headers: {{ "Content-Type": "application/json" }},
        body: JSON.stringify({{ video_id: CURRENT_VIDEO_ID, question: q, target_lang: getMeaningLang() }})
      }});
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "Failed to answer question.");
      ansText.textContent = data.answer;
      makeClickable(ansText);
      speakText(data.answer, document.getElementById("ans-speak-btn"));

      const srcList = document.getElementById("sources-list");
      srcList.innerHTML = "";
      (data.sources || []).forEach((s) => {{
        const li = document.createElement("li");
        li.className = "src-item";
        const tsBtn = document.createElement("button");
        tsBtn.className = "ts-btn";
        tsBtn.textContent = s.timestamp;
        tsBtn.onclick = () => seekVideo(tsToSec(s.timestamp));
        const span = document.createElement("span");
        span.textContent = s.text;
        makeClickable(span);
        const spk = document.createElement("button");
        spk.className = "mini-btn";
        spk.textContent = "🔊";
        spk.onclick = () => speakText(s.text, spk);
        li.append(tsBtn, span, spk);
        srcList.appendChild(li);
      }});
    }} catch (err) {{
      showError(err.message);
    }}
  }}

  async function lookupAndSpeak(wordOrSentence) {{
    const q = (wordOrSentence || "").trim();
    if (!q) return;
    const box = document.getElementById("live-lookup-box");
    const wEl = document.getElementById("live-lookup-word");
    const mEl = document.getElementById("live-lookup-meaning");
    box.style.display = "block";
    wEl.textContent = q;
    mEl.textContent = "Looking up meaning...";
    try {{
      const res = await fetch("/define?word=" + encodeURIComponent(q) + "&lang=" + encodeURIComponent(getMeaningLang()));
      const data = await res.json();
      mEl.textContent = data.meaning || "No definition found.";
      speakText(mEl.textContent, document.getElementById("lookup-speak-btn"));
    }} catch {{
      mEl.textContent = "Could not fetch meaning.";
    }}
  }}

  function startVoiceAsk() {{
    const SpeechRec = window.SpeechRecognition || window.webkitSpeechRecognition;
    if (!SpeechRec) {{ alert("SpeechRecognition not supported in this browser. Use Chrome."); return; }}
    const btn = document.getElementById("mic-btn");
    const input = document.getElementById("question-input");
    const rec = new SpeechRec();
    rec.lang = getSpeakVoiceCode();
    rec.interimResults = false;
    btn.classList.add("active");
    btn.textContent = "🎤 Listening...";
    rec.onresult = (e) => {{
      input.value = e.results[0][0].transcript;
      btn.classList.remove("active");
      btn.textContent = "🎤 Mic";
      askQuestion();
    }};
    rec.onerror = () => {{ btn.classList.remove("active"); btn.textContent = "🎤 Mic"; }};
    rec.onend = () => {{ btn.classList.remove("active"); btn.textContent = "🎤 Mic"; }};
    rec.start();
  }}

  document.getElementById("meaning-lang").addEventListener("change", () => {{
    stopAllSpeech();
    if (CURRENT_VIDEO_ID) ingestVideo();
  }});
  document.getElementById("speak-lang").addEventListener("change", () => {{
    stopAllSpeech();
  }});
</script>
</body>
</html>"""


SHELL_HTML = render_shell_html()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args) -> None:
        return  # quiet fast logging

    def _send_json(self, status: int, payload: Dict[str, object]) -> None:
        raw = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:
        if self.path.startswith("/health"):
            self._send_json(200, {"status": "ok", "cached_videos": len(VIDEO_CACHE)})
            return

        if self.path.startswith("/define?"):
            qs = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
            word = qs.get("word", [""])[0].strip()
            lang = qs.get("lang", ["en"])[0]
            meaning = fetch_word_meaning(word, target_lang=lang) if " " not in word else translate_text(word, lang, "auto")
            self._send_json(200, {"word": word, "meaning": meaning})
            return

        if self.path.startswith("/tts?"):
            qs = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
            lang = qs.get("lang", ["en"])[0]
            text = qs.get("text", [""])[0][:190]
            headers = {"User-Agent": CHROME_UA, "Referer": "https://translate.google.com/"}
            for client in ("tw-ob", "gtx"):
                try:
                    tts_url = (
                        f"https://translate.google.com/translate_tts?ie=UTF-8&client={client}"
                        f"&tl={urllib.parse.quote(lang)}&q={urllib.parse.quote(text)}"
                    )
                    req = urllib.request.Request(tts_url, headers=headers)
                    audio_bytes = urllib.request.urlopen(req, timeout=8).read()
                    if audio_bytes:
                        self.send_response(200)
                        self.send_header("Content-Type", "audio/mpeg")
                        self.send_header("Content-Length", str(len(audio_bytes)))
                        self.end_headers()
                        self.wfile.write(audio_bytes)
                        return
                except Exception:
                    continue
            self.send_response(404)
            self.end_headers()
            return

        raw = SHELL_HTML.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length).decode("utf-8", errors="ignore")
        try:
            payload = json.loads(body) if body else {}
        except Exception:
            self._send_json(400, {"error": "Invalid JSON body."})
            return

        if self.path == "/api/ingest":
            url = str(payload.get("url", "")).strip()
            target_lang = str(payload.get("target_lang", "en"))
            try:
                entry = get_or_build_video(url)
                index: BM25PodcastIndex = entry["index"]  # type: ignore
                with ThreadPoolExecutor(max_workers=2) as pool:
                    fut_tough = pool.submit(CLASSIFIER.extract_tough_words, str(entry["full_text"]), target_lang)
                    fut_sum = pool.submit(index.summarize, 5, target_lang)
                    tough_words = fut_tough.result()
                    summary = fut_sum.result()
                self._send_json(200, {
                    "video_id": entry["video_id"],
                    "num_chunks": entry["num_chunks"],
                    "source_type": entry.get("source_type", "captions"),
                    "tough_words": tough_words,
                    "summary": summary,
                })
            except Exception as exc:
                self._send_json(400, {"error": str(exc)})
            return

        if self.path == "/api/ask":
            vid = str(payload.get("video_id", "")).strip()
            q = str(payload.get("question", "")).strip()
            target_lang = str(payload.get("target_lang", "en"))
            entry = _cache_get(VIDEO_CACHE, vid)
            if entry is None:
                self._send_json(400, {"error": "Video session expired or not indexed. Please click Analyze & Index again."})
                return
            try:
                index: BM25PodcastIndex = entry["index"]  # type: ignore
                answer, sources = build_rag_answer(index, q, target_lang)
                self._send_json(200, {"answer": answer, "sources": sources})
            except Exception as exc:
                self._send_json(400, {"error": str(exc)})
            return

        self._send_json(404, {"error": "Not found"})


if __name__ == "__main__":
    host = os.getenv("HOST", "0.0.0.0" if os.getenv("PORT") else "127.0.0.1")
    port = int(os.getenv("PORT", "8501"))
    server = ThreadingHTTPServer((host, port), Handler)
    print(f"PodMind-AI Production Studio running at http://{host}:{port}")
    if host == "127.0.0.1":
        webbrowser.open(f"http://127.0.0.1:{port}")
    server.serve_forever()
