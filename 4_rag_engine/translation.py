"""
Offline-first DE -> EN translation for job descriptions.

Primary path: a local Hugging Face MarianMT model (Helsinki-NLP/opus-mt-de-en).
Its weights are downloaded once (like the sentence-transformer embedding model
this project already uses) and cached under ~/.cache/huggingface. Every
translation after that first download runs entirely on-device with zero
per-request network calls or API costs -- keeping the whole app cloud-free.

Fallback path: deep_translator's GoogleTranslator. This DOES call out to
Google over the network, so it only kicks in if `transformers`/`sentencepiece`
aren't installed or the local model fails to load. Install
`pip install sentencepiece` in the project venv to make sure the fully
offline path is always used.

Every translation is cached on disk (SQLite, keyed by a hash of the source
text) so the same job description is never translated twice, even across
separate app runs or `streamlit` restarts.
"""
import os
import re
import sqlite3
import hashlib
import threading

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
CACHE_PATH = os.path.join(SCRIPT_DIR, "..", "data", "translation_cache.sqlite3")

_local_model = None
_local_tokenizer = None
_local_model_load_attempted = False

_cache_conn = None
_cache_lock = threading.Lock()

_deep_translator_instance = None


def _get_cache_conn():
    global _cache_conn
    if _cache_conn is None:
        os.makedirs(os.path.dirname(CACHE_PATH), exist_ok=True)
        _cache_conn = sqlite3.connect(CACHE_PATH, check_same_thread=False)
        _cache_conn.execute(
            "CREATE TABLE IF NOT EXISTS translations ("
            "hash TEXT PRIMARY KEY, translated TEXT NOT NULL)"
        )
        _cache_conn.commit()
    return _cache_conn


def _hash_text(text):
    return hashlib.sha256(text.encode("utf-8", errors="ignore")).hexdigest()


def _cache_get(key):
    with _cache_lock:
        conn = _get_cache_conn()
        row = conn.execute(
            "SELECT translated FROM translations WHERE hash = ?", (key,)
        ).fetchone()
        return row[0] if row else None


def _cache_set(key, value):
    with _cache_lock:
        conn = _get_cache_conn()
        conn.execute(
            "INSERT OR REPLACE INTO translations (hash, translated) VALUES (?, ?)",
            (key, value),
        )
        conn.commit()


def _load_local_model():
    """Lazily load the local MarianMT model. Cached at module level so it's
    only loaded once per process, no matter how many texts get translated."""
    global _local_model, _local_tokenizer, _local_model_load_attempted
    if _local_model_load_attempted:
        return _local_model, _local_tokenizer

    _local_model_load_attempted = True
    try:
        from transformers import MarianMTModel, MarianTokenizer

        model_name = "Helsinki-NLP/opus-mt-de-en"
        _local_tokenizer = MarianTokenizer.from_pretrained(model_name)
        _local_model = MarianMTModel.from_pretrained(model_name)
        print("INFO: Loaded local offline DE->EN translation model (opus-mt-de-en).")
    except Exception as e:
        print(
            f"WARN: Local translation model unavailable ({e}); "
            "falling back to deep_translator (requires internet). "
            "Run 'pip install sentencepiece' to enable fully offline translation."
        )
        _local_model, _local_tokenizer = None, None
    return _local_model, _local_tokenizer


def _translate_local(text, model, tokenizer, max_chars=4500):
    """Translate with the local MarianMT model, batching sentences so long
    job descriptions don't blow past the model's token limit."""
    text = text[:max_chars]
    sentences = [s for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
    if not sentences:
        return ""

    translated_parts = []
    batch, batch_chars = [], 0

    def flush():
        if not batch:
            return
        inputs = tokenizer(batch, return_tensors="pt", padding=True, truncation=True, max_length=512)
        output = model.generate(**inputs, max_length=512)
        for o in output:
            translated_parts.append(tokenizer.decode(o, skip_special_tokens=True))

    for sentence in sentences:
        batch.append(sentence)
        batch_chars += len(sentence)
        if len(batch) >= 8 or batch_chars > 2000:
            flush()
            batch, batch_chars = [], 0
    flush()

    return " ".join(translated_parts)


def _translate_cloud_fallback(text):
    global _deep_translator_instance
    try:
        from deep_translator import GoogleTranslator

        if _deep_translator_instance is None:
            _deep_translator_instance = GoogleTranslator(source="de", target="en")
        return _deep_translator_instance.translate(text[:4500])
    except Exception:
        return text


def translate_to_english(text, translator=None, source_lang="de", target_lang="en"):
    """Translate German text to English, offline-first, with on-disk caching.

    The `translator`/`source_lang`/`target_lang` arguments are kept only for
    backwards compatibility with older call sites -- translation is now fully
    self-managed (model + cache) inside this function.
    """
    if not text or not text.strip():
        return text

    key = _hash_text(text)
    cached = _cache_get(key)
    if cached is not None:
        return cached

    model, tokenizer = _load_local_model()
    if model is not None:
        try:
            result = _translate_local(text, model, tokenizer)
        except Exception as e:
            print(f"WARN: local translation failed ({e}); using cloud fallback.")
            result = _translate_cloud_fallback(text)
    else:
        result = _translate_cloud_fallback(text)

    _cache_set(key, result)
    return result


def build_translator():
    """Kept for backwards compatibility with older call sites that built a
    translator object up front. Translation state now lives inside this
    module, so this is a no-op placeholder."""
    return None
