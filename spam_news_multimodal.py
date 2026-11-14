"""
Multimodal Spam News Detection
==============================
Accepts: text, link (URL), image, video  ->  returns Spam-like / Non-spam-like / Needs human review

Idea: every input type is converted to TEXT (+ a few numeric features),
then ONE trained TF-IDF + Logistic Regression pipeline classifies it.

    text   -> used directly
    URL    -> download page, extract title + paragraphs, add URL features
    image  -> OCR (pytesseract)
    video  -> sample frames -> OCR each frame (+ optional speech transcript)

Install:
    pip install pandas scikit-learn joblib requests beautifulsoup4 pillow \
                pytesseract opencv-python streamlit
    (also install the Tesseract OCR engine on your OS)
    Optional audio transcript: pip install openai-whisper  (needs ffmpeg)

Usage:
    python spam_news_multimodal.py train data.csv        # columns: headline, body, label (1=spam, 0=not)
    python spam_news_multimodal.py predict "FREE!!! click now http://bit.ly/x"
    python spam_news_multimodal.py predict https://example.com/news-article
    python spam_news_multimodal.py predict poster.jpg
    python spam_news_multimodal.py predict clip.mp4
    streamlit run spam_news_multimodal.py                # web interface
"""

import ipaddress
import os
import re
import socket
import sys
import tempfile
from urllib.parse import urlparse

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

MODEL_PATH = "spam_news_model.joblib"
MODEL_VERSION = "1.0"
REVIEW_BAND = (0.40, 0.60)          # probability range -> "Needs human review"
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff"}
VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
SHORTENERS = {"bit.ly", "tinyurl.com", "t.co", "goo.gl", "ow.ly", "is.gd", "cutt.ly"}
NUM_COLS = ["n_urls", "n_chars", "upper_ratio", "punct_ratio", "repeat_ratio", "has_shortener"]


# ------------------------------------------------------------------ #
# 1. TEXT CLEANING + NUMERIC FEATURES
# ------------------------------------------------------------------ #
def clean_text(text: str) -> str:
    text = re.sub(r"<[^>]+>", " ", str(text))          # strip HTML tags
    text = re.sub(r"\s+", " ", text)                   # normalise whitespace
    return text.strip().lower()


def numeric_features(raw: str) -> dict:
    """Spam indicators from the report (Sec. 5.4 / 7.3): URLs, punctuation, repetition."""
    raw = str(raw)
    n = max(len(raw), 1)
    urls = re.findall(r"https?://\S+|www\.\S+", raw)
    tokens = re.findall(r"\w+", raw.lower())
    repeat = 1 - len(set(tokens)) / len(tokens) if tokens else 0.0
    return {
        "n_urls": len(urls),
        "n_chars": len(raw),
        "upper_ratio": sum(c.isupper() for c in raw) / n,
        "punct_ratio": len(re.findall(r"[!?$%*]", raw)) / n,
        "repeat_ratio": repeat,
        "has_shortener": int(any(urlparse(u if u.startswith("http") else "http://" + u).netloc in SHORTENERS
                                 for u in urls)),
    }


def to_frame(raw_texts) -> pd.DataFrame:
    rows = [{"text": clean_text(t), **numeric_features(t)} for t in raw_texts]
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ #
# 2. INPUT EXTRACTORS  (image / video / link  ->  text)
# ------------------------------------------------------------------ #
def _is_public_url(url: str) -> bool:
    """Basic SSRF guard: only http(s) and no private/loopback addresses."""
    p = urlparse(url)
    if p.scheme not in ("http", "https") or not p.hostname:
        return False
    try:
        ip = ipaddress.ip_address(socket.gethostbyname(p.hostname))
    except OSError:
        return False
    return not (ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved)


def extract_from_url(url: str, max_chars: int = 20000) -> str:
    import requests
    from bs4 import BeautifulSoup

    if not _is_public_url(url):
        raise ValueError("URL is invalid or not publicly reachable.")
    resp = requests.get(url, timeout=10, headers={"User-Agent": "SpamNewsBot/1.0"})
    resp.raise_for_status()
    soup = BeautifulSoup(resp.text, "html.parser")
    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()
    title = soup.title.get_text(strip=True) if soup.title else ""
    paras = " ".join(p.get_text(" ", strip=True) for p in soup.find_all("p"))
    # keep the URL itself in the text so URL-based features are counted
    return f"{title}. {paras} {url}"[:max_chars]


def extract_from_image(path: str) -> str:
    import pytesseract
    from PIL import Image

    with Image.open(path) as img:
        return pytesseract.image_to_string(img.convert("L"))


def extract_from_video(path: str, every_n_sec: float = 2.0, max_frames: int = 30,
                       use_audio: bool = False) -> str:
    import cv2
    import pytesseract

    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise ValueError("Cannot open video file.")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    step = max(int(fps * every_n_sec), 1)
    seen, texts, idx, taken = set(), [], 0, 0
    while taken < max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % step == 0:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            t = pytesseract.image_to_string(gray).strip()
            if t and t not in seen:                      # skip repeated on-screen text
                seen.add(t)
                texts.append(t)
            taken += 1
        idx += 1
    cap.release()

    if use_audio:                                        # optional speech transcript
        try:
            import whisper
            texts.append(whisper.load_model("base").transcribe(path)["text"])
        except Exception as e:                           # whisper/ffmpeg not installed
            print(f"[warn] audio transcription skipped: {e}", file=sys.stderr)
    return " ".join(texts)


def detect_type(item: str) -> str:
    s = str(item).strip()
    if re.match(r"^https?://\S+$", s):
        return "url"
    ext = os.path.splitext(s)[1].lower()
    if os.path.isfile(s) and ext in IMAGE_EXT:
        return "image"
    if os.path.isfile(s) and ext in VIDEO_EXT:
        return "video"
    return "text"


def extract_text(item: str, use_audio: bool = False) -> tuple[str, str]:
    kind = detect_type(item)
    if kind == "url":
        return kind, extract_from_url(item.strip())
    if kind == "image":
        return kind, extract_from_image(item)
    if kind == "video":
        return kind, extract_from_video(item, use_audio=use_audio)
    return kind, str(item)


# ------------------------------------------------------------------ #
# 3. MODEL  (TF-IDF + numeric features -> Logistic Regression)
# ------------------------------------------------------------------ #
def build_model() -> Pipeline:
    pre = ColumnTransformer([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=50000, sublinear_tf=True), "text"),
        ("num", StandardScaler(), NUM_COLS),
    ])
    return Pipeline([
        ("pre", pre),
        ("clf", LogisticRegression(class_weight="balanced", max_iter=1000)),
    ])


def train(csv_path: str):
    df = pd.read_csv(csv_path).dropna(subset=["label"])
    df["raw"] = df.get("headline", "").fillna("").astype(str) + ". " + df.get("body", "").fillna("").astype(str)
    df = df.drop_duplicates(subset="raw")                              # Sec. 7.2: remove duplicates
    X, y = to_frame(df["raw"]), df["label"].astype(int).values
    # 60/20/20 stratified split; validation set is for threshold tuning
    X_tr, X_tmp, y_tr, y_tmp = train_test_split(X, y, test_size=0.4, stratify=y, random_state=42)
    X_val, X_te, y_val, y_te = train_test_split(X_tmp, y_tmp, test_size=0.5, stratify=y_tmp, random_state=42)

    model = build_model().fit(X_tr, y_tr)
    print("VALIDATION\n", classification_report(y_val, model.predict(X_val), digits=3))
    pred = model.predict(X_te)                                         # test set used once
    print("TEST\n", classification_report(y_te, pred, digits=3))
    print("Confusion matrix [[TN FP],[FN TP]]:\n", confusion_matrix(y_te, pred))
    joblib.dump({"model": model, "version": MODEL_VERSION}, MODEL_PATH)
    print(f"Saved -> {MODEL_PATH}")


# ------------------------------------------------------------------ #
# 4. PREDICTION  (any input -> result dict)
# ------------------------------------------------------------------ #
_cache = {}


def predict(item: str, use_audio: bool = False) -> dict:
    if "bundle" not in _cache:
        _cache["bundle"] = joblib.load(MODEL_PATH)
    bundle = _cache["bundle"]

    kind, text = extract_text(item, use_audio=use_audio)
    if len(text.strip()) < 10:
        return {"input_type": kind, "label": "Needs human review",
                "reason": "Too little text could be extracted.", "spam_probability": None}

    p_spam = float(bundle["model"].predict_proba(to_frame([text]))[0, 1])
    if REVIEW_BAND[0] <= p_spam <= REVIEW_BAND[1]:
        label = "Needs human review"
    else:
        label = "Spam-like" if p_spam > REVIEW_BAND[1] else "Non-spam-like"
    return {
        "input_type": kind,
        "label": label,
        "spam_probability": round(p_spam, 3),
        "extracted_text_preview": text[:300],
        "model_version": bundle["version"],
        "note": "Automated estimate - not a judgement of truth.",
    }


# ------------------------------------------------------------------ #
# 5. STREAMLIT INTERFACE  (streamlit run spam_news_multimodal.py)
# ------------------------------------------------------------------ #
def run_app():
    import streamlit as st

    st.title("Spam News Detection")
    mode = st.radio("Input type", ["Text", "Link", "Image", "Video"], horizontal=True)
    item = None
    if mode == "Text":
        item = st.text_area("Headline + article text")
    elif mode == "Link":
        item = st.text_input("News URL")
    else:
        exts = [e.strip(".") for e in (IMAGE_EXT if mode == "Image" else VIDEO_EXT)]
        up = st.file_uploader(f"Upload {mode.lower()}", type=exts)
        if up:
            suffix = os.path.splitext(up.name)[1]
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as f:
                f.write(up.read())
                item = f.name
    audio = st.checkbox("Transcribe video audio (slower)") if mode == "Video" else False

    if st.button("Predict") and item:
        try:
            res = predict(item, use_audio=audio)
            st.subheader(res["label"])
            st.json(res)
        except Exception as e:
            st.error(f"Could not process input: {e}")


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "train":
        train(sys.argv[2])
    elif len(sys.argv) >= 3 and sys.argv[1] == "predict":
        import json
        print(json.dumps(predict(" ".join(sys.argv[2:])), indent=2))
    elif "streamlit" in sys.modules or any("streamlit" in a for a in sys.argv[:1]):
        run_app()
    else:
        print(__doc__)
else:
    # executed by `streamlit run`
    if "streamlit" in sys.modules:
        run_app()