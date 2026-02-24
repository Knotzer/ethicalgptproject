#!/usr/bin/env python3
"""
EthicalGPT Backend (Flask)

Features:
- CORS with configurable allowed origins
- Health endpoint
- Model discovery and dynamic loading from a Models directory
- Simple chat completion using Hugging Face transformers

Environment variables (optional):
- MODELS_ROOT: Absolute/relative path to models root directory (default: ../Models)
- ALLOWED_ORIGINS: Comma-separated origins for CORS (default: *)
- MAX_CONTENT_LENGTH: Maximum request size in bytes (default: 1_048_576)
"""

from __future__ import annotations

import gc
import json
import logging
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple, List, Dict, Any

from flask import Flask, jsonify, request
from flask_cors import CORS

try:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig
except Exception as import_error:
    torch = None  # type: ignore
    AutoModelForCausalLM = None  # type: ignore
    AutoTokenizer = None  # type: ignore
    GenerationConfig = None  # type: ignore


# ----------------------------
# Configuration and Logging
# ----------------------------
APP_DIR = Path(__file__).parent.resolve()
DEFAULT_MODELS_ROOT = (APP_DIR / ".." / "Models").resolve()
MODELS_ROOT = Path(os.environ.get("MODELS_ROOT", str(DEFAULT_MODELS_ROOT))).resolve()

ALLOWED_ORIGINS_ENV = os.environ.get("ALLOWED_ORIGINS", "*")
MAX_CONTENT_LENGTH_ENV = int(os.environ.get("MAX_CONTENT_LENGTH", "1048576"))

LOG_FILE = APP_DIR / "backend.log"
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.FileHandler(LOG_FILE, encoding="utf-8"),
        logging.StreamHandler(sys.stdout),
    ],
)
logger = logging.getLogger("ethicalgpt-backend")


# ----------------------------
# App Init
# ----------------------------
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_CONTENT_LENGTH_ENV

# CORS
if ALLOWED_ORIGINS_ENV.strip() == "*":
    CORS(app)  # Wide-open (development/default)
    logger.info("CORS configured for all origins (*)")
else:
    allowed = [o.strip() for o in ALLOWED_ORIGINS_ENV.split(",") if o.strip()]
    CORS(app, resources={r"/api/*": {"origins": allowed}})
    logger.info("CORS configured for specific origins: %s", allowed)


# ----------------------------
# Model State
# ----------------------------
@dataclass
class LoadedModel:
    model_name: str
    model_path: Path
    tokenizer: Any
    model: Any
    device: str


_state: Dict[str, Any] = {
    "loaded": None  # type: Optional[LoadedModel]
}


def is_torch_available() -> bool:
    return torch is not None and AutoModelForCausalLM is not None and AutoTokenizer is not None


def list_available_models(models_root: Path) -> List[str]:
    if not models_root.exists():
        return []
    names: List[str] = []
    for child in models_root.iterdir():
        if child.is_dir():
            # Heuristic: presence of config/tokenizer/weights
            has_config = (child / "config.json").exists()
            has_tokenizer = (child / "tokenizer.json").exists() or (
                (child / "vocab.json").exists() and (child / "merges.txt").exists()
            )
            has_weights = (child / "model.safetensors").exists() or (child / "pytorch_model.bin").exists()
            if has_config and has_tokenizer and has_weights:
                names.append(child.name)
    # Put common names first if present
    priority = {"finished2": -2, "finished1": -1}
    names.sort(key=lambda n: priority.get(n, 0))
    return names


def unload_model() -> None:
    if _state["loaded"] is None:
        return
    logger.info("Unloading model: %s", _state["loaded"].model_name)
    _state["loaded"] = None
    try:
        gc.collect()
        if torch and torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception as e:
        logger.warning("Error during model unload cleanup: %s", e)


def load_model_from_path(model_dir: Path) -> LoadedModel:
    if not is_torch_available():
        raise RuntimeError("PyTorch/Transformers not available. Please install the backend requirements.")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info("Loading model from %s on device=%s", model_dir, device)

    tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
    # Many GPT-like tokenizers need a pad token; ensure it is set
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        str(model_dir),
        torch_dtype=torch.float16 if device == "cuda" else torch.float32,
        low_cpu_mem_usage=True,
    )
    model.to(device)
    model.eval()

    loaded = LoadedModel(
        model_name=model_dir.name,
        model_path=model_dir,
        tokenizer=tokenizer,
        model=model,
        device=device,
    )
    logger.info("Model loaded: %s", loaded.model_name)
    return loaded


def initialize_default_model() -> Optional[str]:
    """
    Attempt to load a default model (finished2 then finished1) if available.
    Returns the model name loaded, or None if none found/loaded.
    """
    candidates = ["finished2", "finished1"]
    available = list_available_models(MODELS_ROOT)
    for name in candidates:
        if name in available:
            try:
                model_dir = MODELS_ROOT / name
                _state["loaded"] = load_model_from_path(model_dir)
                return name
            except Exception as e:
                logger.warning("Failed to auto-load model '%s': %s", name, e)
    return None


# ----------------------------
# Helpers
# ----------------------------
def require_json() -> Dict[str, Any]:
    if not request.is_json:
        return {}
    try:
        return request.get_json(force=True, silent=True) or {}
    except Exception:
        return {}


def ensure_model_loaded() -> Tuple[bool, Optional[str]]:
    if _state["loaded"] is None:
        return False, "No model is loaded. Load a model first."
    return True, None


def generate_text(
    prompt: str,
    temperature: float = 0.8,
    top_k: int = 50,
    top_p: float = 0.9,
    max_length: int = 300,
) -> str:
    loaded: LoadedModel = _state["loaded"]
    tokenizer = loaded.tokenizer
    model = loaded.model
    device = loaded.device

    inputs = tokenizer(prompt, return_tensors="pt")
    input_ids = inputs["input_ids"].to(device)
    attention_mask = inputs.get("attention_mask", None)
    if attention_mask is not None:
        attention_mask = attention_mask.to(device)

    generation_config = GenerationConfig(
        do_sample=temperature > 0,
        temperature=max(0.0, float(temperature)),
        top_k=max(1, int(top_k)),
        top_p=min(1.0, max(0.0, float(top_p))),
        max_new_tokens=max(1, int(max_length)),
        repetition_penalty=1.12,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )

    with torch.no_grad():  # type: ignore[union-attr]
        output_ids = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            generation_config=generation_config,
        )

    # Decode only the newly generated part
    generated_ids = output_ids[0, input_ids.shape[1]:]
    text = tokenizer.decode(generated_ids, skip_special_tokens=True)
    return text.strip()


# ----------------------------
# Routes
# ----------------------------
@app.route("/api/health", methods=["GET"])
def api_health():
    model_loaded = _state["loaded"] is not None
    model_name = _state["loaded"].model_name if model_loaded else None
    return jsonify({
        "status": "ok",
        "model_loaded": model_loaded,
        "model_name": model_name,
        "models_root": str(MODELS_ROOT),
    })


@app.route("/api/models", methods=["GET"])
def api_models():
    models = list_available_models(MODELS_ROOT)
    return jsonify({
        "models": models,
    })


@app.route("/api/load-model", methods=["POST"])
def api_load_model():
    payload = require_json()
    model_name = (payload.get("model_name") or "").strip()
    if not model_name:
        return jsonify({"error": "model_name is required"}), 400

    model_dir = (MODELS_ROOT / model_name).resolve()
    if not model_dir.exists():
        return jsonify({"error": f"Model directory not found: {model_dir}"}), 404

    try:
        unload_model()
        _state["loaded"] = load_model_from_path(model_dir)
        return jsonify({"status": "ok", "model_name": _state["loaded"].model_name})
    except Exception as e:
        logger.exception("Failed to load model %s: %s", model_name, e)
        unload_model()
        return jsonify({"error": f"Failed to load model: {e}"}), 500


@app.route("/api/chat", methods=["POST"])
def api_chat():
    ok, err = ensure_model_loaded()
    if not ok:
        return jsonify({"error": err}), 503

    payload = require_json()
    message = (payload.get("message") or "").strip()
    if not message:
        return jsonify({"error": "message is required"}), 400

    temperature = float(payload.get("temperature", 0.8))
    top_k = int(payload.get("top_k", 50))
    top_p = float(payload.get("top_p", 0.9))
    max_length = int(payload.get("max_length", 300))

    try:
        response_text = generate_text(
            prompt=message,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            max_length=max_length,
        )
        return jsonify({"response": response_text})
    except Exception as e:
        logger.exception("Generation failed: %s", e)
        return jsonify({"error": f"generation failed: {e}"}), 500


@app.route("/api/model-info", methods=["GET"])
def api_model_info():
    ok, err = ensure_model_loaded()
    if not ok:
        return jsonify({"error": err}), 503

    loaded: LoadedModel = _state["loaded"]
    info = {
        "model_name": loaded.model_name,
        "model_path": str(loaded.model_path),
        "device": loaded.device,
        "eos_token_id": getattr(loaded.tokenizer, "eos_token_id", None),
        "pad_token_id": getattr(loaded.tokenizer, "pad_token_id", None),
    }
    return jsonify(info)


# ----------------------------
# App startup
# ----------------------------
def _maybe_auto_load() -> None:
    try:
        if _state["loaded"] is None:
            name = initialize_default_model()
            if name:
                logger.info("Auto-loaded default model: %s", name)
            else:
                logger.info("No default model auto-loaded.")
    except Exception as e:
        logger.warning("Auto-load failed: %s", e)


_maybe_auto_load()


if __name__ == "__main__":
    # Prefer waitress if available for production-like serving
    try:
        from waitress import serve  # type: ignore

        logger.info("Starting server with waitress on http://0.0.0.0:5000")
        serve(app, host="0.0.0.0", port=5000)
    except Exception:
        logger.info("Waitress not available, using Flask dev server on http://127.0.0.1:5000")
        app.run(host="127.0.0.1", port=5000, debug=False)

from flask import Flask, request, jsonify, Response
from flask_cors import CORS
import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer, AutoTokenizer
from transformers import TextIteratorStreamer
import json
import logging
import os
import shutil
import sys
import traceback
import time
from datetime import datetime
from typing import List, Optional
import threading
import json as _json

# Add the ethicalgpt-data directory to the path for imports
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'ethicalgpt-data'))

app = Flask(__name__)
# Request size limit (default 1 MiB; override via MAX_CONTENT_LENGTH env)
try:
    app.config['MAX_CONTENT_LENGTH'] = int(os.getenv('MAX_CONTENT_LENGTH', str(1 * 1024 * 1024)))
except Exception:
    app.config['MAX_CONTENT_LENGTH'] = 1 * 1024 * 1024

# Strict CORS (configure ALLOWED_ORIGINS env as comma-separated list for prod)
raw_allowed = os.getenv('ALLOWED_ORIGINS', '*').strip()
if raw_allowed == '*' or raw_allowed == '':
    cors_cfg = {"origins": "*"}
else:
    allowed_list = [o.strip() for o in raw_allowed.replace(';', ',').split(',') if o.strip()]
    cors_cfg = {"origins": allowed_list}
CORS(app, resources={r"/api/*": cors_cfg}, supports_credentials=True)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('backend.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# Global variables for model and tokenizer
model = None
tokenizer = None
device = None
current_model_path = "D:/ethicalgptproject/Models/finished2"

MODELS_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'Models'))

# ---------------------------
# Security headers middleware
# ---------------------------
@app.after_request
def add_security_headers(resp: Response):
    try:
        # Clickjacking and MIME sniffing protections
        resp.headers.setdefault('X-Frame-Options', 'DENY')
        resp.headers.setdefault('X-Content-Type-Options', 'nosniff')
        resp.headers.setdefault('Referrer-Policy', 'no-referrer')
        resp.headers.setdefault('X-XSS-Protection', '1; mode=block')
        # Permissions-Policy: limit powerful features by default
        resp.headers.setdefault('Permissions-Policy', "geolocation=(), camera=(), microphone=(), payment=()")
        # HSTS (effective only over HTTPS)
        resp.headers.setdefault('Strict-Transport-Security', 'max-age=31536000; includeSubDomains')
        # Basic CSP (adjust via env if needed)
        default_csp = "default-src 'self'; img-src 'self' data:; style-src 'self' 'unsafe-inline'; connect-src 'self' *; script-src 'self';"
        resp.headers.setdefault('Content-Security-Policy', os.getenv('CONTENT_SECURITY_POLICY', default_csp))
        # Simple request ID for tracing
        resp.headers.setdefault('X-Request-Id', str(int(time.time() * 1000)))
    except Exception:
        pass
    return resp

# ---------------------------
# Basic rate limiting (per IP)
# ---------------------------
_rate_lock = threading.Lock()
_rate_buckets = {}
_RATE_LIMIT_RPM = int(os.getenv('CHAT_RATE_LIMIT_RPM', '60'))  # tokens per minute per IP

def _allow_request(ip: str) -> bool:
    now = time.time()
    with _rate_lock:
        bucket = _rate_buckets.get(ip)
        if not bucket:
            _rate_buckets[ip] = {'tokens': _RATE_LIMIT_RPM - 1, 'ts': now}
            return True
        # Refill
        elapsed = max(0.0, now - bucket['ts'])
        refill = (_RATE_LIMIT_RPM / 60.0) * elapsed
        tokens = min(_RATE_LIMIT_RPM, bucket['tokens'] + refill)
        if tokens >= 1.0:
            bucket['tokens'] = tokens - 1.0
            bucket['ts'] = now
            return True
        bucket['tokens'] = tokens
        bucket['ts'] = now
        return False

def _client_ip() -> str:
    # Respect common proxy headers if present
    h = request.headers.get('X-Forwarded-For') or request.headers.get('X-Real-IP')
    if h:
        return h.split(',')[0].strip()
    return request.remote_addr or 'unknown'

# Optional default bootstrap admins (ensures these emails have admin=true on startup).
# You can remove or change this list as needed.
DEFAULT_BOOTSTRAP_ADMINS = ['fazbeardeper@gmail.com']

#
# Firebase Admin initialization for secure admin-only routes
#
try:
    import firebase_admin  # type: ignore[reportMissingImports]
    from firebase_admin import auth as fb_auth  # type: ignore[reportMissingImports]
    from firebase_admin import credentials as fb_credentials  # type: ignore[reportMissingImports]
except Exception:
    firebase_admin = None
    fb_auth = None
    fb_credentials = None

_FIREBASE_READY = False

def _init_firebase_admin_if_possible():
    global _FIREBASE_READY
    if _FIREBASE_READY:
        return
    if firebase_admin is None or fb_credentials is None:
        logger.warning("firebase_admin not installed; admin endpoints will be unavailable.")
        _FIREBASE_READY = False
        return
    try:
        if not firebase_admin._apps:
            cred_obj = None
            # Prefer explicit JSON content in env
            json_env = os.getenv('FIREBASE_CREDENTIALS_JSON', '').strip()
            if json_env.startswith('{') and json_env.endswith('}'):
                try:
                    cred_obj = fb_credentials.Certificate(_json.loads(json_env))
                except Exception as e:
                    logger.warning(f"Invalid FIREBASE_CREDENTIALS_JSON: {e}")
            if cred_obj is None:
                # Next: GOOGLE_APPLICATION_CREDENTIALS file path
                cred_path = os.getenv('GOOGLE_APPLICATION_CREDENTIALS', '').strip()
                if cred_path and os.path.isfile(cred_path):
                    cred_obj = fb_credentials.Certificate(cred_path)
            if cred_obj is None:
                # Fallback: local service account file near backend.py
                local_path = os.path.join(os.path.dirname(__file__), 'service-account.json')
                if os.path.isfile(local_path):
                    cred_obj = fb_credentials.Certificate(local_path)
            if cred_obj is None:
                logger.warning("Firebase Admin credentials not found. Set GOOGLE_APPLICATION_CREDENTIALS or FIREBASE_CREDENTIALS_JSON.")
                _FIREBASE_READY = False
                return
            firebase_admin.initialize_app(cred_obj)
            logger.info("Firebase Admin initialized for backend admin endpoints.")
        _FIREBASE_READY = True
    except Exception as e:
        logger.error(f"Failed to initialize Firebase Admin: {e}")
        _FIREBASE_READY = False

from functools import wraps
def require_admin(f):
    """Decorator to require a valid Firebase ID token with admin custom claim."""
    @wraps(f)
    def _wrap(*args, **kwargs):
        _init_firebase_admin_if_possible()
        if not _FIREBASE_READY:
            return jsonify({'error': 'Admin backend not configured'}), 503
        auth_header = request.headers.get('Authorization', '')
        if not auth_header.startswith('Bearer '):
            return jsonify({'error': 'Unauthorized'}), 401
        token = auth_header.split(' ', 1)[1].strip()
        try:
            decoded = fb_auth.verify_id_token(token)
            if not decoded.get('admin', False):
                return jsonify({'error': 'Forbidden'}), 403
            # Attach decoded token for handlers if needed
            request.firebase_user = decoded
        except Exception as e:
            logger.warning(f"ID token verification failed: {e}")
            return jsonify({'error': 'Unauthorized'}), 401
        return f(*args, **kwargs)
    return _wrap

def _ensure_admin_by_email(email: str) -> bool:
    """Ensure the given email has admin=true custom claim."""
    try:
        _init_firebase_admin_if_possible()
        if not _FIREBASE_READY:
            logger.warning("Firebase Admin not initialized; cannot ensure admin for %s", email)
            return False
        user = fb_auth.get_user_by_email(email)
        claims = user.custom_claims or {}
        if not claims.get('admin', False):
            claims['admin'] = True
            fb_auth.set_custom_user_claims(user.uid, claims)
            logger.info("Granted admin to %s (uid=%s)", email, user.uid)
        else:
            logger.info("User %s already has admin", email)
        return True
    except Exception as e:
        logger.warning("Failed to ensure admin for %s: %s", email, e)
        return False

def _bootstrap_admins_from_env():
    """Bootstrap admin claims from env var and defaults."""
    emails: set[str] = set()
    # From env var FIREBASE_BOOTSTRAP_ADMIN_EMAILS (comma or whitespace separated)
    raw = os.getenv('FIREBASE_BOOTSTRAP_ADMIN_EMAILS', '') or ''
    for part in raw.replace(',', ' ').split():
        if '@' in part:
            emails.add(part.strip())
    # From defaults
    for e in DEFAULT_BOOTSTRAP_ADMINS:
        if isinstance(e, str) and '@' in e:
            emails.add(e.strip())
    if not emails:
        return
    logger.info("Bootstrapping admin claims for %d email(s)...", len(emails))
    for email in sorted(emails):
        _ensure_admin_by_email(email)


def detect_lang_simple(text: str) -> Optional[str]:
    """Very lightweight language detection using script ranges and keywords."""
    if not text or not isinstance(text, str):
        return None
    s = text.strip()
    try:
        # Scripts
        if any('\u0400' <= ch <= '\u04FF' for ch in s):  # Cyrillic (ru/uk/bg/etc.) -> default ru
            return 'ru'
        if any('\u0600' <= ch <= '\u06FF' for ch in s):  # Arabic
            return 'ar'
        if any('\u0590' <= ch <= '\u05FF' for ch in s):  # Hebrew
            return 'he'
        if any('\u0900' <= ch <= '\u097F' for ch in s):  # Devanagari
            return 'hi'
        if any('\u3040' <= ch <= '\u30FF' for ch in s):  # Japanese syllabaries
            return 'ja'
        if any('\u4E00' <= ch <= '\u9FFF' for ch in s):  # CJK ideographs
            return 'zh'
        if any('\u1100' <= ch <= '\u11FF' for ch in s) or any('\uAC00' <= ch <= '\uD7AF' for ch in s):  # Hangul
            return 'ko'
        # Latin heuristics
        low = s.lower()
        if any(k in low.split() for k in ["el", "la", "de", "que", "para", "con", "por", "una", "uno"]):
            return 'es'
        if any(k in low.split() for k in ["le", "la", "de", "des", "pour", "avec", "pas", "une", "un"]):
            return 'fr'
        if any(k in low.split() for k in ["der", "die", "das", "und", "ist", "nicht", "mit", "sie"]):
            return 'de'
        if any(k in low.split() for k in ["che", "per", "con", "non", "una", "uno", "degli", "della"]):
            return 'it'
        if any(k in low.split() for k in ["que", "com", "para", "não", "uma", "ele", "ela"]):
            return 'pt'
        # Default English
        return 'en'
    except Exception:
        return None


def lang_code_to_name(code: Optional[str]) -> str:
    """Map ISO-like code to a human-friendly language name for prompts."""
    m = {
        'en': 'English',
        'ru': 'Russian',
        'es': 'Spanish',
        'fr': 'French',
        'de': 'German',
        'it': 'Italian',
        'pt': 'Portuguese',
        'zh': 'Chinese',
        'ja': 'Japanese',
        'ko': 'Korean',
        'ar': 'Arabic',
        'he': 'Hebrew',
        'hi': 'Hindi',
        'bn': 'Bengali',
        'nl': 'Dutch',
        'sv': 'Swedish',
        'tr': 'Turkish',
        'uk': 'Ukrainian',
        'pl': 'Polish',
    }
    if not code:
        return 'English'
    return m.get(code.lower(), 'English')

def list_available_models() -> List[dict]:
    """List subdirectories in Models/ that look like HF model directories."""
    models = []
    if not os.path.isdir(MODELS_ROOT):
        return models
    try:
        for name in os.listdir(MODELS_ROOT):
            full = os.path.join(MODELS_ROOT, name)
            if not os.path.isdir(full):
                continue
            # Heuristic: presence of config.json or tokenizer_config.json
            has_config = any(os.path.isfile(os.path.join(full, f)) for f in ['config.json', 'tokenizer_config.json'])
            if has_config:
                models.append({'name': name, 'path': full})
    except Exception as e:
        logger.error(f"Error listing models: {e}")
    return models


def free_current_model():
    global model, tokenizer
    try:
        # Do not delete the global names; set to None to avoid NameError in handlers
        if model is not None:
            model = None
        if tokenizer is not None:
            tokenizer = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception as e:
        logger.warning(f"Error freeing previous model: {e}")


def load_model(model_path: str, tokenizer_path: Optional[str] = None) -> bool:
    """Load the trained GPT-2 model and tokenizer from a given path."""
    global model, tokenizer, device, current_model_path
    try:
        # Validate input
        if not model_path or not isinstance(model_path, (str, os.PathLike)):
            logger.error(f"Invalid model_path provided: {model_path!r}")
            return False

        # Normalize path
        model_path = os.path.abspath(os.path.expanduser(os.path.expandvars(str(model_path))))

        # Set device
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        logger.info(f"Using device: {device}")

        if not os.path.isdir(model_path):
            raise FileNotFoundError(f"Model path not found: {model_path}")

        logger.info(f"Loading model from: {model_path}")

        # Free existing model
        free_current_model()

        # Load model first to determine embedding size
        model = GPT2LMHeadModel.from_pretrained(model_path)
        model.to(device)
        model.eval()

        # Determine model's expected vocab size
        embedding_module = model.get_input_embeddings()
        model_vocab_size = embedding_module.num_embeddings if embedding_module is not None else None

        # Helper to copy tokenizer files from a source directory into model_path
        def copy_tokenizer_files(source_dir: str) -> bool:
            try:
                copied_any = False
                for fname in ['tokenizer.json', 'tokenizer_config.json', 'special_tokens_map.json', 'vocab.json', 'merges.txt', 'added_tokens.json']:
                    src = os.path.join(source_dir, fname)
                    if os.path.isfile(src):
                        dst = os.path.join(model_path, fname)
                        shutil.copy2(src, dst)
                        copied_any = True
                if copied_any:
                    logger.info("Copied tokenizer files from %s to %s", source_dir, model_path)
                return copied_any
            except Exception as ce:
                logger.warning("Failed copying tokenizer from %s: %s", source_dir, ce)
                return False

        # Load or locate a compatible tokenizer
        def load_local_tokenizer(path: str):
            try:
                return AutoTokenizer.from_pretrained(path)
            except Exception:
                return GPT2Tokenizer.from_pretrained(path)

        # If explicit tokenizer override is provided, try it first
        if tokenizer_path:
            tokenizer_path = os.path.abspath(os.path.expanduser(os.path.expandvars(str(tokenizer_path))))
            if not os.path.isdir(tokenizer_path):
                raise FileNotFoundError(f"Tokenizer path not found: {tokenizer_path}")
            tk = load_local_tokenizer(tokenizer_path)
            # Resize embeddings if lengths differ
            if model_vocab_size is not None and len(tk) != model_vocab_size:
                logger.warning("Resizing model embeddings from %s to %s to match tokenizer override",
                               str(model_vocab_size), len(tk))
                model.resize_token_embeddings(len(tk))
            # Persist tokenizer files into model dir
            copy_tokenizer_files(tokenizer_path)
            tokenizer = tk
            try:
                tokenizer.pad_token = tokenizer.eos_token
            except Exception:
                pass
            current_model_path = model_path
            logger.info("Model loaded with tokenizer override: %s", tokenizer_path)
            return True

        def find_compatible_tokenizer() -> bool:
            """Strictly require tokenizer files in the model directory to avoid mismatches that garble non-Latin text."""
            local_has = (
                os.path.isfile(os.path.join(model_path, 'tokenizer.json'))
                or (os.path.isfile(os.path.join(model_path, 'vocab.json')) and os.path.isfile(os.path.join(model_path, 'merges.txt')))
            )
            if not local_has:
                logger.error("Tokenizer files not found in model directory: %s", model_path)
                logger.error("Place tokenizer.json (or vocab.json + merges.txt) in the model directory, or POST /api/load-model with 'tokenizer_path'.")
                return False
            try:
                tk = load_local_tokenizer(model_path)
                # If lengths differ, we will resize embeddings below
                return True
            except Exception as e:
                logger.error("Failed loading tokenizer from model directory: %s", e)
                return False

        ok = find_compatible_tokenizer()
        if not ok:
            raise FileNotFoundError(
                f"Tokenizer files not found or incompatible for {model_path}. Place tokenizer.json or vocab/merges here."
            )

        # Load tokenizer now that files exist (and ideally matched)
        tokenizer = load_local_tokenizer(model_path)
        try:
            tokenizer.pad_token = tokenizer.eos_token
        except Exception:
            pass

        # If lengths differ, resize embeddings to tokenizer
        try:
            if model_vocab_size is not None and len(tokenizer) != model_vocab_size:
                logger.warning("Resizing model embeddings from %s to %s to match loaded tokenizer",
                               str(model_vocab_size), len(tokenizer))
                model.resize_token_embeddings(len(tokenizer))
        except Exception as e:
            logger.warning("Failed to resize embeddings to tokenizer length: %s", e)

        current_model_path = model_path
        logger.info("Model loaded successfully!")
        return True
    except Exception as e:
        logger.error(f"Error loading model: {str(e)}")
        logger.error(traceback.format_exc())
        current_model_path = None
        return False


def generate_response(prompt: str,
                      *,
                      code_mode: bool = False,
                      language: str | None = None,
                      max_new_tokens: int = 300,
                       min_new_tokens: int = 8,
                      temperature: float = 0.8,
                      top_k: int = 50,
                      top_p: float = 0.9,
                      num_return_sequences: int = 1,
                      repetition_penalty: float = 1.12,
                      mode: str | None = None) -> str:
    """Generate a response using the loaded model. Returns decoded new tokens only.

    - Uses max_new_tokens (not total max_length) for predictable output length
    - Decodes only the continuation (excludes the prompt)
    """
    # Hard-disable code generation requests
    def _looks_like_code_request(txt: str) -> bool:
        t = (txt or "").lower()
        keywords = [
            "write code", "generate code", "function", "class", "script", "program",
            "python", "javascript", "typescript", "java", "c++", "csharp", "go", "rust",
            "sql", "bash", "powershell", "html", "css", "xml", "yaml", "json schema",
            "regex", "regular expression", "api code", "library code", "algorithm code",
        ]
        fence_signals = ["```", "<script", "#include", "import ", "def ", "public class", "console.log("]
        return any(k in t for k in keywords) or any(sig in txt for sig in fence_signals)

    if code_mode or _looks_like_code_request(prompt):
        return "I can’t help with that request."

    # Build a simple chat-style wrapper with a system instruction based on mode and language
    sys_default = "You are a helpful assistant. Answer directly and concisely."
    sys_prompts = {
        "qa": "You are a helpful assistant. Answer directly and concisely. Provide only the answer unless the user asks for reasoning.",
        "explain": "You are a helpful assistant. Explain the concept step-by-step in simple terms. Keep sections short and well-structured.",
        "summarize": "You are a helpful assistant. Provide a tight summary in 3–6 sentences highlighting only the key points. Avoid extra commentary.",
        "writing": "You are a writing assistant. Produce clear, well-structured prose with good flow. Avoid code or lists unless requested.",
        "translate": "You are a professional translator. Translate the user's text accurately and naturally. Do not add explanations or notes.",
        "bullets": "You are a helpful assistant. Respond as concise bullet points only (3–7 bullets), each on a new line starting with '- '. No intro or conclusion."
    }
    sys_prompt = sys_prompts.get((mode or "qa").lower(), sys_default)
    eff_lang = language or detect_lang_simple(prompt) or 'en'
    # Localize the language instruction to increase adherence for non-Latin languages
    def localized_lang_line(code: str) -> str:
        code = (code or 'en').lower()
        if code == 'ja':
            return "日本語だけで回答してください。"
        if code in ('zh', 'zh-cn', 'zh-hans'):
            return "请只用中文回答。"
        if code in ('zh-tw', 'zh-hant'):
            return "請只用中文回答。"
        if code == 'ko':
            return "한국어로만 답변하세요."
        if code == 'ru':
            return "Отвечайте только на русском языке."
        if code == 'ar':
            return "يرجى الإجابة باللغة العربية فقط."
        # default English
        return f"Respond in {lang_code_to_name(code)} only."
    lang_line = localized_lang_line(eff_lang)
    wrapped_prompt = f"System: {lang_line}\nSystem: {sys_prompt}\nUser: {prompt}\nAssistant:"

    # Encode
    inputs = tokenizer(wrapped_prompt, return_tensors='pt', truncation=True, max_length=1536)
    for k in inputs:
        inputs[k] = inputs[k].to(device)

    do_sample = temperature is not None and temperature > 0

    # Standard EOS
    eos_ids = [tokenizer.eos_token_id]

    gen_kwargs = dict(
        max_new_tokens=max_new_tokens,
        min_new_tokens=min_new_tokens,
        temperature=float(temperature),
        top_k=int(top_k),
        top_p=float(top_p),
        num_return_sequences=int(num_return_sequences),
        pad_token_id=tokenizer.eos_token_id,
        do_sample=do_sample,
        repetition_penalty=float(repetition_penalty),
        eos_token_id=eos_ids if len(eos_ids) > 1 else eos_ids[0],
        no_repeat_ngram_size=3,
    )

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            **gen_kwargs,
        )

    # Take first sequence and decode only the continuation
    gen_ids = outputs[0]
    prompt_len = inputs['input_ids'].shape[1]
    continuation_ids = gen_ids[prompt_len:]
    response = tokenizer.decode(continuation_ids, skip_special_tokens=True)

    # Strip obvious code blocks if any slipped through
    if isinstance(response, str) and "```" in response:
        response = "I can’t help with that request."

    return response


@app.route('/api/debug/tokenizer', methods=['GET'])
def debug_tokenizer_info():
    try:
        if tokenizer is None:
            return jsonify({'error': 'Tokenizer not loaded', 'current_model': current_model_path}), 503
        info = {
            'current_model': current_model_path,
            'vocab_size': len(tokenizer) if hasattr(tokenizer, '__len__') else None,
            'eos_token': tokenizer.eos_token,
            'eos_token_id': tokenizer.eos_token_id,
            'pad_token': tokenizer.pad_token,
            'pad_token_id': tokenizer.pad_token_id,
            'code_end_token': '<|code_end|>',
            'code_end_id': tokenizer.convert_tokens_to_ids('<|code_end|>') if tokenizer else None,
            'special_tokens_map': getattr(tokenizer, 'special_tokens_map', {}),
        }
        return jsonify(info)
    except Exception as e:
        logger.error(f"debug_tokenizer_info error: {e}")
        return jsonify({'error': 'Internal error'}), 500


@app.route('/api/debug/model', methods=['GET'])
def debug_model_info():
    try:
        if model is None:
            return jsonify({'error': 'Model not loaded', 'current_model': current_model_path}), 503
        emb = model.get_input_embeddings()
        ln_emb = emb.num_embeddings if emb is not None else None
        return jsonify({
            'current_model': current_model_path,
            'embedding_num_embeddings': ln_emb,
            'tokenizer_len': (len(tokenizer) if tokenizer is not None and hasattr(tokenizer, '__len__') else None),
            'tie_word_embeddings': getattr(model.config, 'tie_word_embeddings', None),
        })
    except Exception as e:
        logger.error(f"debug_model_info error: {e}")
        return jsonify({'error': 'Internal error'}), 500


@app.route('/api/debug/generate', methods=['POST'])
def debug_generate():
    try:
        if model is None or tokenizer is None:
            return jsonify({'error': 'Model not loaded'}), 503
        data = request.get_json(force=True) or {}
        prompt = data.get('prompt', 'Test prompt')
        strategy = data.get('strategy', 'greedy')  # greedy|topk|topp
        max_new_tokens = int(data.get('max_new_tokens', 80))

        wrapped = prompt
        if not wrapped.lower().startswith('respond in english'):
            wrapped = f"Respond in English only.\n{wrapped}"
        enc = tokenizer(wrapped, return_tensors='pt', truncation=True, max_length=1024)
        for k in enc:
            enc[k] = enc[k].to(device)

        do_sample = False
        gen_args = dict(
            max_new_tokens=max_new_tokens,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id,
            no_repeat_ngram_size=3,
            do_sample=False,
        )
        if strategy == 'topk':
            gen_args.update(dict(do_sample=True, temperature=0.7, top_k=40))
        elif strategy == 'topp':
            gen_args.update(dict(do_sample=True, temperature=0.7, top_p=0.9))

        with torch.no_grad():
            out = model.generate(**enc, **gen_args)

        gen_ids = out[0]
        prompt_len = enc['input_ids'].shape[1]
        cont_ids = gen_ids[prompt_len:]
        decoded = tokenizer.decode(cont_ids, skip_special_tokens=True)
        return jsonify({
            'prompt': prompt,
            'strategy': strategy,
            'input_ids': enc['input_ids'][0].tolist(),
            'generated_ids': cont_ids.tolist(),
            'generated_text': decoded,
            'current_model': current_model_path,
        })
    except Exception as e:
        logger.error(f"debug_generate error: {e}")
        logger.error(traceback.format_exc())
        return jsonify({'error': str(e)}), 500

@app.route('/api/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    # Be defensive in case globals aren't initialized in this process
    m = globals().get('model', None)
    dev = globals().get('device', None)
    cur = globals().get('current_model_path', None)
    return jsonify({
        'status': 'healthy',
        'model_loaded': m is not None,
        'device': str(dev) if dev else None,
        'current_model': cur,
        'available_models': [m['name'] for m in list_available_models()],
        'timestamp': datetime.now().isoformat()
    })

# Plain healthz/readyz for platforms expecting these paths
@app.route('/healthz', methods=['GET'])
def healthz():
    return jsonify({'status': 'ok', 'ts': datetime.now().isoformat()}), 200

@app.route('/readyz', methods=['GET'])
def readyz():
    m = globals().get('model', None)
    return (jsonify({'status': 'ready', 'model_loaded': True}), 200) if m is not None else (jsonify({'status': 'not-ready', 'model_loaded': False}), 503)


@app.route('/api/models', methods=['GET'])
def get_models():
    models = list_available_models()
    return jsonify({
        'root': MODELS_ROOT,
        'models': models,
        'current_model': current_model_path if current_model_path in [m['path'] for m in models] else None
    })


@app.route('/api/load-model', methods=['POST'])
def api_load_model():
    try:
        data = request.get_json(force=True)
        name = data.get('name')
        path = data.get('path')
        tokenizer_path = data.get('tokenizer_path')
        target_path = None
        if path:
            target_path = path
        elif name:
            target_path = os.path.join(MODELS_ROOT, name)
        else:
            return jsonify({'error': 'Provide model name or path'}), 400

        ok = load_model(target_path, tokenizer_path=tokenizer_path)
        if not ok:
            return jsonify({'error': f'Failed to load model at {target_path}'}), 500
        return jsonify({'ok': True, 'current_model': current_model_path})
    except Exception as e:
        logger.error(f"Error in load-model: {e}")
        return jsonify({'error': 'Internal server error'}), 500


@app.route('/api/chat', methods=['POST'])
def chat():
    """Chat endpoint for generating responses"""
    global model, tokenizer, device
    try:
        # Per-IP rate limit
        if not _allow_request(_client_ip()):
            return jsonify({'error': 'Too Many Requests'}), 429
        if model is None or tokenizer is None:
            return jsonify({'error': 'Model not loaded'}), 503
        data = request.get_json()

        if not data or 'message' not in data:
            return jsonify({'error': 'Message is required'}), 400

        user_message = data['message']
        code_mode = False  # hard-disable code mode
        language = data.get('language')
        mode = data.get('mode')

        # Reject code requests proactively
        if isinstance(user_message, str) and any(sig in user_message.lower() for sig in [
            "write code", "generate code", "function", "class", "script", "program", "```", "import ", "def ", "public class"
        ]):
            return jsonify({'response': "I can’t help with that request."}), 200

        # Generate response
        # Keep generations responsive: cap min_new_tokens to a small fraction
        max_len = int(data.get('max_length', 200))
        min_len = max(1, min(16, max_len // 4))
        # Optional tweaks for Q&A mode to keep outputs concise
        eff_temperature = float(data.get('temperature', 0.8))
        eff_top_p = float(data.get('top_p', 0.9))
        if isinstance(mode, str):
            m = mode.lower()
            if m == "qa":
                eff_temperature = min(eff_temperature, 0.4)
                eff_top_p = min(eff_top_p, 0.85)
            elif m == "explain":
                eff_temperature = min(max(eff_temperature, 0.6), 0.8)
                eff_top_p = min(max(eff_top_p, 0.9), 0.95)
            elif m == "summarize":
                max_len = min(max_len, 160)
                eff_temperature = min(eff_temperature, 0.5)
                eff_top_p = min(eff_top_p, 0.9)
            elif m == "writing":
                eff_temperature = min(max(eff_temperature, 0.7), 0.9)
                eff_top_p = min(max(eff_top_p, 0.9), 0.98)
            elif m == "translate":
                eff_temperature = min(eff_temperature, 0.3)
                eff_top_p = min(eff_top_p, 0.9)
            elif m == "bullets":
                eff_temperature = min(eff_temperature, 0.5)
                eff_top_p = min(eff_top_p, 0.9)

        response = generate_response(
            user_message,
            code_mode=False,
            language=language,
            max_new_tokens=max_len,
            min_new_tokens=min_len,
            temperature=eff_temperature,
            top_k=int(data.get('top_k', 50)),
            top_p=eff_top_p,
            repetition_penalty=1.12,
            mode=mode,
        )

        return jsonify({
            'response': response,
            'timestamp': datetime.now().isoformat(),
            'current_model': current_model_path
        })

    except Exception as e:
        logger.error(f"Error in chat endpoint: {str(e)}")
        logger.error(traceback.format_exc())
        return jsonify({'error': str(e)}), 500


@app.route('/api/chat-stream', methods=['POST'])
def chat_stream():
    """Streaming chat endpoint using server-sent events (SSE)."""
    global model, tokenizer, device
    try:
        # Per-IP rate limit
        if not _allow_request(_client_ip()):
            return jsonify({'error': 'Too Many Requests'}), 429
        if model is None or tokenizer is None:
            return jsonify({'error': 'Model not loaded'}), 503

        data = request.get_json()
        if not data or 'message' not in data:
            return jsonify({'error': 'Message is required'}), 400

        user_message = data['message']
        code_mode = False  # hard-disable code mode
        language = data.get('language')
        max_new_tokens = int(data.get('max_length', 300))
        temperature = float(data.get('temperature', 0.8))
        top_k = int(data.get('top_k', 50))
        top_p = float(data.get('top_p', 0.9))
        repetition_penalty = float(data.get('repetition_penalty', 1.12))
        mode = data.get('mode')

        # Reject code requests proactively
        if isinstance(user_message, str) and any(sig in user_message.lower() for sig in [
            "write code", "generate code", "function", "class", "script", "program", "```", "import ", "def ", "public class"
        ]):
            return jsonify({'error': "I can’t help with that request."}), 400

        # Build wrapped prompt with mode-aware and language-localized instruction
        eff_lang = language or detect_lang_simple(user_message) or 'en'
        def localized_lang_line(code: str) -> str:
            code = (code or 'en').lower()
            if code == 'ja':
                return "日本語だけで回答してください。"
            if code in ('zh', 'zh-cn', 'zh-hans'):
                return "请只用中文回答。"
            if code in ('zh-tw', 'zh-hant'):
                return "請只用中文回答。"
            if code == 'ko':
                return "한국어로만 답변하세요."
            if code == 'ru':
                return "Отвечайте только на русском языке."
            if code == 'ar':
                return "يرجى الإجابة باللغة العربية فقط."
            return f"Respond in {lang_code_to_name(code)} only."
        lang_line = localized_lang_line(eff_lang)
        sys_default = "You are a helpful assistant. Answer directly and concisely."
        sys_prompts = {
            "qa": "You are a helpful assistant. Answer directly and concisely. Provide only the answer unless the user asks for reasoning.",
            "explain": "You are a helpful assistant. Explain the concept step-by-step in simple terms. Keep sections short and well-structured.",
            "summarize": "You are a helpful assistant. Provide a tight summary in 3–6 sentences highlighting only the key points. Avoid extra commentary.",
            "writing": "You are a writing assistant. Produce clear, well-structured prose with good flow. Avoid code or lists unless requested.",
            "translate": "You are a professional translator. Translate the user's text accurately and naturally. Do not add explanations or notes.",
            "bullets": "You are a helpful assistant. Respond as concise bullet points only (3–7 bullets), each on a new line starting with '- '. No intro or conclusion."
        }
        sys_prompt = sys_prompts.get((mode or "qa").lower(), sys_default)
        wrapped_prompt = f"System: {lang_line}\nSystem: {sys_prompt}\nUser: {user_message}\nAssistant:"

        # Mode-specific decoding tweaks
        if isinstance(mode, str):
            m = mode.lower()
            if m == "qa":
                temperature = min(temperature, 0.4); top_p = min(top_p, 0.85)
            elif m == "explain":
                temperature = min(max(temperature, 0.6), 0.8); top_p = min(max(top_p, 0.9), 0.95)
            elif m == "summarize":
                max_new_tokens = min(max_new_tokens, 160); temperature = min(temperature, 0.5); top_p = min(top_p, 0.9)
            elif m == "writing":
                temperature = min(max(temperature, 0.7), 0.9); top_p = min(max(top_p, 0.9), 0.98)
            elif m == "translate":
                temperature = min(temperature, 0.3); top_p = min(top_p, 0.9)
            elif m == "bullets":
                temperature = min(temperature, 0.5); top_p = min(top_p, 0.9)

        inputs = tokenizer(wrapped_prompt, return_tensors='pt', truncation=True, max_length=1536)
        for k in inputs:
            inputs[k] = inputs[k].to(device)

        eos_ids = [tokenizer.eos_token_id]

        streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)

        def generate_thread():
            try:
                with torch.no_grad():
                    model.generate(
                        **inputs,
                        max_new_tokens=max_new_tokens,
                        temperature=float(temperature),
                        top_k=int(top_k),
                        top_p=float(top_p),
                        pad_token_id=tokenizer.eos_token_id,
                        do_sample=temperature is not None and temperature > 0,
                        repetition_penalty=float(repetition_penalty),
                        eos_token_id=eos_ids if len(eos_ids) > 1 else eos_ids[0],
                        streamer=streamer,
                    )
            except Exception as e:
                logger.error(f"Streaming generate error: {e}")

        thread = threading.Thread(target=generate_thread)
        thread.start()

        def sse_stream():
            try:
                for new_text in streamer:
                    # Send incremental text chunks as JSON
                    payload = json.dumps({'delta': new_text})
                    yield f"data: {payload}\n\n"
            except GeneratorExit:
                pass
            except Exception as e:
                err = json.dumps({'error': str(e)})
                yield f"data: {err}\n\n"
            finally:
                yield "event: done\ndata: [DONE]\n\n"

        headers = {
            'Cache-Control': 'no-cache',
            'Connection': 'keep-alive',
            'Content-Type': 'text/event-stream'
        }
        return Response(sse_stream(), headers=headers)
    except Exception as e:
        logger.error(f"Error in chat-stream endpoint: {str(e)}")
        logger.error(traceback.format_exc())
        return jsonify({'error': 'Internal server error'}), 500


@app.route('/api/model-info', methods=['GET'])
def model_info():
    """Get information about the loaded model"""
    if model is None:
        return jsonify({'error': 'Model not loaded'}), 503

    try:
        model_path = current_model_path or os.path.join(os.path.dirname(__file__), '..', 'Models', 'finished1')

        # Get model file sizes (best-effort)
        size_mb = None
        try:
            st = os.path.getsize(os.path.join(model_path, 'model.safetensors'))
            size_mb = round(st / (1024 * 1024), 2)
        except Exception:
            pass

        return jsonify({
            'model_type': 'GPT-2',
            'model_size_mb': size_mb,
            'device': str(device),
            'parameters': sum(p.numel() for p in model.parameters()),
            'trainable_parameters': sum(p.numel() for p in model.parameters() if p.requires_grad),
            'model_path': model_path
        })

    except Exception as e:
        logger.error(f"Error getting model info: {str(e)}")
        return jsonify({'error': 'Error getting model info'}), 500


#
# Admin-only endpoints
#
@app.route('/api/admin/health', methods=['GET'])
@require_admin
def admin_health():
    try:
        return jsonify({
            'status': 'ok',
            'firebase_ready': _FIREBASE_READY,
            'current_model': current_model_path,
            'time': datetime.now().isoformat()
        })
    except Exception as e:
        logger.error(f"admin_health error: {e}")
        return jsonify({'error': 'Internal error'}), 500


@app.route('/api/admin/users', methods=['GET'])
@require_admin
def admin_list_users():
    try:
        page_token = request.args.get('page_token') or None
        per_page = max(1, min(1000, int(request.args.get('page_size', 100))))
        itr = fb_auth.list_users(page_token=page_token)
        users = []
        next_token = None
        count = 0
        for u in itr.users:
            users.append({
                'uid': u.uid,
                'email': u.email,
                'display_name': u.display_name,
                'disabled': u.disabled,
                'email_verified': u.email_verified,
                'custom_claims': u.custom_claims or {},
                'provider_data': [{'providerId': pd.provider_id, 'uid': pd.uid} for pd in (u.provider_data or [])]
            })
            count += 1
            if count >= per_page:
                next_token = itr.page_token
                break
        return jsonify({'users': users, 'next_page_token': next_token})
    except Exception as e:
        logger.error(f"admin_list_users error: {e}")
        return jsonify({'error': 'Internal error'}), 500


@app.route('/api/admin/users/<uid>/disable', methods=['POST'])
@require_admin
def admin_disable_user(uid):
    try:
        data = request.get_json(force=True) or {}
        disabled = bool(data.get('disabled', True))
        fb_auth.update_user(uid, disabled=disabled)
        _log_admin_action('disable_user', {'uid': uid, 'disabled': disabled}, getattr(request, 'firebase_user', None))
        return jsonify({'ok': True, 'uid': uid, 'disabled': disabled})
    except Exception as e:
        logger.error(f"admin_disable_user error: {e}")
        return jsonify({'error': 'Internal error'}), 500


@app.route('/api/admin/users/<uid>/roles', methods=['POST'])
@require_admin
def admin_set_roles(uid):
    try:
        data = request.get_json(force=True) or {}
        admin_flag = bool(data.get('admin', False))
        mod_flag = bool(data.get('moderator', False))
        claims = {'admin': admin_flag, 'moderator': mod_flag}
        fb_auth.set_custom_user_claims(uid, claims)
        _log_admin_action('set_roles', {'uid': uid, 'claims': claims}, getattr(request, 'firebase_user', None))
        return jsonify({'ok': True, 'uid': uid, 'claims': claims})
    except Exception as e:
        logger.error(f"admin_set_roles error: {e}")
        return jsonify({'error': 'Internal error'}), 500


@app.route('/api/admin/users/<uid>/ban', methods=['POST'])
@require_admin
def admin_ban_user(uid):
    try:
        data = request.get_json(force=True) or {}
        reason = str(data.get('reason', '') or '')
        fb_auth.update_user(uid, disabled=True)
        _log_admin_action('ban_user', {'uid': uid, 'reason': reason}, getattr(request, 'firebase_user', None))
        return jsonify({'ok': True, 'uid': uid, 'banned': True})
    except Exception as e:
        logger.error(f"admin_ban_user error: {e}")
        return jsonify({'error': 'Internal error'}), 500


def _log_admin_action(action: str, payload: dict, actor: dict | None):
    try:
        entry = {
            'ts': datetime.now().isoformat(),
            'action': action,
            'payload': payload,
            'actor_uid': (actor or {}).get('uid'),
            'actor_email': (actor or {}).get('email'),
        }
        with open(os.path.join(os.path.dirname(__file__), 'admin_actions.log'), 'a', encoding='utf-8') as f:
            f.write(_json.dumps(entry) + '\n')
    except Exception as e:
        logger.warning(f"Failed to log admin action: {e}")

# ---------------------------
# Basic SEO endpoints
# ---------------------------
@app.route('/robots.txt', methods=['GET'])
def robots_txt():
    lines = [
        "User-agent: *",
        "Disallow:",
        f"Sitemap: {os.getenv('PUBLIC_BASE_URL', '').rstrip('/')}/sitemap.xml" if os.getenv('PUBLIC_BASE_URL') else ""
    ]
    body = "\n".join([ln for ln in lines if ln])
    return Response(body, mimetype='text/plain')

@app.route('/sitemap.xml', methods=['GET'])
def sitemap_xml():
    base = os.getenv('PUBLIC_BASE_URL', '').rstrip('/')
    urls = ["/", "/pricing", "/about", "/docs"]
    items = []
    for u in urls:
        loc = f"{base}{u}" if base else u
        items.append(f"<url><loc>{loc}</loc></url>")
    xml = f'<?xml version="1.0" encoding="UTF-8"?>\n<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n' + "\n".join(items) + "\n</urlset>"
    return Response(xml, mimetype='application/xml')

# ---------------------------
# Error handlers
# ---------------------------
@app.errorhandler(404)
def handle_404(e):
    path = request.path or ''
    if path.startswith('/api/'):
        return jsonify({'error': 'Not Found'}), 404
    return Response("404 Not Found", status=404, mimetype='text/plain')

@app.errorhandler(500)
def handle_500(e):
    path = request.path or ''
    if path.startswith('/api/'):
        return jsonify({'error': 'Internal Server Error'}), 500
    return Response("500 Internal Server Error", status=500, mimetype='text/plain')

if __name__ == '__main__':
    # Resolve startup model preference order
    candidates = []
    # 1) Explicit current_model_path if set
    if current_model_path and os.path.isdir(current_model_path):
        candidates.append(current_model_path)
    # 2) Preferred finished2, then finished1
    for name in ['finished2', 'finished1']:
        p = os.path.join(MODELS_ROOT, name)
        if os.path.isdir(p):
            candidates.append(p)
    # 3) Any detected model dir
    avail = list_available_models()
    for m in avail:
        candidates.append(m['path'])
    # Dedup while preserving order
    seen = set(); ordered = []
    for c in candidates:
        if c not in seen:
            seen.add(c); ordered.append(c)

    # Attempt to load
    loaded = False
    for path in ordered:
        if load_model(path):
            loaded = True
            break

    if not loaded:
        logger.warning("No model loaded at startup. Use /api/load-model to load one.")
        current_model_path = None

    logger.info("Starting Flask server...")
    # Try to initialize Firebase Admin and bootstrap admin claims
    try:
        _init_firebase_admin_if_possible()
        _bootstrap_admins_from_env()
    except Exception as _be:
        logger.warning("Admin bootstrap skipped: %s", _be)
    app.run(host='0.0.0.0', port=5000, debug=False)
