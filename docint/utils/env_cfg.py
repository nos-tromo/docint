"""Centralized environment-variable loaders and configuration dataclasses."""

import math
import os
import tempfile
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path
from typing import Literal, cast

from dotenv import load_dotenv
from loguru import logger

from docint.utils.audit_event import ACTIONS as AUDIT_ACTIONS
from docint.utils.audit_runtime import parse_required_actions, purpose_from_env

load_dotenv()


def _apply_offline_env() -> bool:
    """Apply the Hugging Face offline env vars without logging.

    Split out from :func:`set_offline_env` so module import can apply the
    settings silently. Importing this module is what runs it, and that
    happens long before ``init_logger()`` installs the configured sink — a
    log call here would escape on loguru's *default* handler and print in a
    different format from every other line in the run.

    Returns:
        bool: ``True`` when offline mode is active, ``False`` otherwise.
    """
    offline = str(os.getenv("DOCINT_OFFLINE", "1")).lower() in {"1", "true", "yes"}
    if offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
        os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
        os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
    return offline


def set_offline_env() -> None:
    """Re-apply the offline env vars and log the resulting mode.

    The vars themselves are already set at module import (see
    :func:`_apply_offline_env`) so they land before ``huggingface_hub`` /
    ``transformers`` cache their values. Re-applying is idempotent; the
    reason to call this explicitly is the log line, so call it *after*
    ``init_logger()``.
    """
    if _apply_offline_env():
        logger.info("Set Hugging Face libraries to offline mode.")
    else:
        logger.info("Hugging Face libraries are in online mode.")


_apply_offline_env()  # Apply offline settings at module load time, silently.


def resolve_hf_cache_path(cache_dir: Path, repo_id: str, filename: str | None = None) -> Path | None:
    """Resolve a HuggingFace model or file path from the local HF cache.

    HF hub stores downloads under:
        {cache_dir}/models--{org}--{repo}/snapshots/{commit_hash}/

    Args:
        cache_dir (Path): The HF hub cache directory (e.g. ~/.cache/huggingface/hub).
        repo_id (str): The HuggingFace repository ID (e.g. "BAAI/bge-m3").
        filename (str | None): Optional file name within the snapshot directory. If provided,
                  return the path to that specific file; otherwise return the
                  snapshot directory itself.

    Returns:
        Path | None: The resolved Path if found, otherwise None.
    """
    model_dir_name = f"models--{repo_id.replace('/', '--')}"
    model_cache_dir = cache_dir / model_dir_name

    if not model_cache_dir.exists():
        return None

    ref_path = model_cache_dir / "refs" / "main"
    if not ref_path.exists():
        return None

    commit_hash = ref_path.read_text().strip()
    snapshot_path = model_cache_dir / "snapshots" / commit_hash

    if filename:
        file_path = snapshot_path / filename
        return file_path if file_path.exists() else None

    return snapshot_path if snapshot_path.exists() else None


@dataclass(frozen=True)
class EmbeddingConfig:
    """Dataclass for embedding-pipeline context limits and HTTP envelope.

    Separate from :class:`OpenAIConfig` so the chat LLM context window
    (``OPENAI_CTX_WINDOW``) and the embedding context window
    (``EMBED_CTX_TOKENS``) can vary independently — they almost always
    do, since embedding models rarely share a context window with the
    chat LLM served from the same provider. The HTTP envelope
    (``timeout_seconds``, ``batch_size``, ``max_retries``) is also
    carved out here because CPU-served embedding providers (ollama) can
    legitimately take minutes per batch, which would starve the
    lower-latency chat client if both shared the same timeout.
    """

    ctx_tokens: int
    char_token_ratio: float
    ctx_safety_margin: float
    timeout_seconds: float
    batch_size: int
    max_retries: int


def load_embedding_env(
    default_ctx_tokens: int = 8192,
    default_char_token_ratio: float = 3.5,
    default_ctx_safety_margin: float = 0.95,
) -> EmbeddingConfig:
    """Load embedding-pipeline configuration from environment variables.

    Provider-aware defaults:

    - ``openai`` + ``EMBED_MODEL`` starting with ``text-embedding-3-``:
      defaults ``ctx_tokens`` to ``8191`` (OpenAI's documented limit).
    - ``vllm`` with ``CHAT_MAX_MODEL_LEN`` set: uses that value as the
      default (operators keep the vLLM chat and embed servers in sync
      via the same env var).
    - Ollama and everything else: defaults to ``8192``.

    Operators always win — any explicit ``EMBED_CTX_TOKENS`` value
    overrides the provider default.

    Args:
        default_ctx_tokens: Base default when no provider-specific
            hint applies.
        default_char_token_ratio: Characters per token estimator for
            budget checks (see
            :func:`docint.utils.embed_chunking.estimate_tokens`).
        default_ctx_safety_margin: Fraction of ``ctx_tokens`` that
            remains for the user payload after the provider reserves
            BOS/EOS slots. Must lie in ``(0, 1]``.

    Returns:
        EmbeddingConfig: Parsed embedding configuration.
        - ctx_tokens (int): Embedding context window in tokens.
        - char_token_ratio (float): Characters per token estimator.
        - ctx_safety_margin (float): Safety margin fraction.
        - timeout_seconds (float): Per-request HTTP timeout for the
          embed client.
        - batch_size (int): Inputs per embed request.
        - max_retries (int): Retries on transient embed-client
          failures.

    Raises:
        ValueError: When ``EMBED_CTX_TOKENS`` falls outside
            ``[256, 32768]``, ``EMBED_CHAR_TOKEN_RATIO`` is
            non-positive, ``EMBED_CTX_SAFETY_MARGIN`` is outside
            ``(0, 1]``, ``EMBED_TIMEOUT_SECONDS`` is not a finite
            positive float, ``EMBED_BATCH_SIZE`` falls outside
            ``[1, 1024]``, or ``EMBED_MAX_RETRIES`` falls outside
            ``[0, 10]``.
    """
    inference_provider = os.getenv("INFERENCE_PROVIDER", "ollama").strip().lower()
    embed_model = os.getenv("EMBED_MODEL", "").strip()

    provider_default_ctx = default_ctx_tokens
    if inference_provider == "ollama":
        # This provider serves 2048 tokens by default, whatever the model's capacity;
        # raising the served window means setting EMBED_CTX_TOKENS to match (docs/deployment.md).
        provider_default_ctx = 2048
    elif inference_provider == "openai" and embed_model.startswith("text-embedding-3-"):
        provider_default_ctx = 8191
    elif inference_provider == "vllm":
        raw_chat_max_model_len = os.getenv("CHAT_MAX_MODEL_LEN")
        if raw_chat_max_model_len is not None and raw_chat_max_model_len.strip():
            try:
                provider_default_ctx = int(raw_chat_max_model_len)
            except ValueError as exc:
                raise ValueError(f"CHAT_MAX_MODEL_LEN must be an integer, got {raw_chat_max_model_len!r}") from exc

    raw_ctx_tokens = os.getenv("EMBED_CTX_TOKENS")
    if raw_ctx_tokens is not None and raw_ctx_tokens.strip():
        try:
            ctx_tokens = int(raw_ctx_tokens)
        except ValueError as exc:
            raise ValueError(f"EMBED_CTX_TOKENS must be an integer, got {raw_ctx_tokens!r}") from exc
    else:
        ctx_tokens = provider_default_ctx
    if not (256 <= ctx_tokens <= 32768):
        raise ValueError(f"EMBED_CTX_TOKENS={ctx_tokens!r} is out of range — must be between 256 and 32768 tokens.")

    raw_char_token_ratio = os.getenv("EMBED_CHAR_TOKEN_RATIO")
    if raw_char_token_ratio is not None and raw_char_token_ratio.strip():
        try:
            char_token_ratio = float(raw_char_token_ratio)
        except ValueError as exc:
            raise ValueError(f"EMBED_CHAR_TOKEN_RATIO must be a float, got {raw_char_token_ratio!r}") from exc
    else:
        char_token_ratio = float(default_char_token_ratio)
    if char_token_ratio <= 0:
        raise ValueError(f"EMBED_CHAR_TOKEN_RATIO={char_token_ratio!r} is out of range — must be positive.")

    raw_ctx_safety_margin = os.getenv("EMBED_CTX_SAFETY_MARGIN")
    if raw_ctx_safety_margin is not None and raw_ctx_safety_margin.strip():
        try:
            ctx_safety_margin = float(raw_ctx_safety_margin)
        except ValueError as exc:
            raise ValueError(f"EMBED_CTX_SAFETY_MARGIN must be a float, got {raw_ctx_safety_margin!r}") from exc
    else:
        ctx_safety_margin = float(default_ctx_safety_margin)
    if not (0.0 < ctx_safety_margin <= 1.0):
        raise ValueError(f"EMBED_CTX_SAFETY_MARGIN={ctx_safety_margin!r} is out of range — must be within (0, 1].")

    provider_timeout_default, provider_batch_default, provider_retries_default = _embed_envelope_defaults(
        inference_provider
    )

    raw_timeout_seconds = os.getenv("EMBED_TIMEOUT_SECONDS")
    if raw_timeout_seconds is not None and raw_timeout_seconds.strip():
        try:
            timeout_seconds = float(raw_timeout_seconds)
        except ValueError as exc:
            raise ValueError(f"EMBED_TIMEOUT_SECONDS must be a float, got {raw_timeout_seconds!r}") from exc
    else:
        timeout_seconds = float(provider_timeout_default)
    # Guard against NaN and ±inf up front: NaN comparisons are always False, so
    # a ``<= 0`` check would silently admit ``float('nan')`` and ``float('inf')``
    # would disable the HTTP timeout entirely (ingest hangs on a silent provider
    # with the ``worst_case_wait > 3600`` operator warning also skipped).
    if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
        raise ValueError(
            f"EMBED_TIMEOUT_SECONDS={timeout_seconds!r} is out of range — must be a finite positive float."
        )

    raw_batch_size = os.getenv("EMBED_BATCH_SIZE")
    if raw_batch_size is not None and raw_batch_size.strip():
        try:
            batch_size = int(raw_batch_size)
        except ValueError as exc:
            raise ValueError(f"EMBED_BATCH_SIZE must be an integer, got {raw_batch_size!r}") from exc
    else:
        batch_size = provider_batch_default
    if not (1 <= batch_size <= 1024):
        raise ValueError(f"EMBED_BATCH_SIZE={batch_size!r} is out of range — must be between 1 and 1024.")

    raw_max_retries = os.getenv("EMBED_MAX_RETRIES")
    if raw_max_retries is not None and raw_max_retries.strip():
        try:
            max_retries = int(raw_max_retries)
        except ValueError as exc:
            raise ValueError(f"EMBED_MAX_RETRIES must be an integer, got {raw_max_retries!r}") from exc
    else:
        max_retries = provider_retries_default
    if not (0 <= max_retries <= 10):
        raise ValueError(f"EMBED_MAX_RETRIES={max_retries!r} is out of range — must be between 0 and 10.")

    return EmbeddingConfig(
        ctx_tokens=ctx_tokens,
        char_token_ratio=char_token_ratio,
        ctx_safety_margin=ctx_safety_margin,
        timeout_seconds=timeout_seconds,
        batch_size=batch_size,
        max_retries=max_retries,
    )


def _embed_envelope_defaults(inference_provider: str) -> tuple[float, int, int]:
    """Return the provider-aware ``(timeout_s, batch_size, max_retries)`` defaults.

    The embedding client runs against a provider whose throughput and
    latency profile differ sharply from the chat client. Defaults are
    tuned so the first batch completes well within the HTTP envelope:

    - ``ollama``: CPU-bound, minutes-per-batch on large corpora →
      long timeout, small batch, minimal retries.
    - ``vllm``: GPU-served on a shared box → moderate timeout, larger
      batch, minimal retries.
    - ``openai`` (and every other remote API): network-latency-bound →
      short timeout, full batch, more retries to absorb transient
      failures.

    Args:
        inference_provider: Value of the ``INFERENCE_PROVIDER`` env var,
            already lower-cased and stripped.

    Returns:
        tuple[float, int, int]: ``(timeout_seconds, batch_size,
        max_retries)`` for the provider.
    """
    if inference_provider == "vllm":
        return 600.0, 64, 1
    if inference_provider == "openai":
        return 60.0, 100, 2
    # Ollama is the default, along with any unknown provider.
    return 1800.0, 16, 1


def parse_nginx_size(value: str | None, default_bytes: int) -> int:
    """Parse an nginx ``size`` string (e.g. ``"1g"``, ``"512m"``) into bytes.

    nginx size suffixes are binary: ``k`` = 1024, ``m`` = 1024**2, ``g`` =
    1024**3; a bare number is a byte count. Case and surrounding whitespace are
    tolerated. Any unparseable value falls back to ``default_bytes`` so a
    malformed operator override of ``DOCINT_CLIENT_MAX_BODY_SIZE`` can never
    crash the SPA's ``/config`` fetch (it just reports the default budget).

    This mirrors the ``client_max_body_size`` directive the frontend nginx
    enforces so the backend can advertise the *same* per-request ceiling to the
    SPA, which sizes its upload batches from it.

    Args:
        value (str | None): The raw size string (typically the value of the
            ``DOCINT_CLIENT_MAX_BODY_SIZE`` env var).
        default_bytes (int): Fallback byte count for missing/invalid input.

    Returns:
        int: The parsed size in bytes (never negative).
    """
    if value is None:
        return default_bytes
    text = str(value).strip().lower()
    if not text:
        return default_bytes
    units = {"k": 1024, "m": 1024**2, "g": 1024**3}
    suffix = text[-1]
    try:
        if suffix in units:
            magnitude = float(text[:-1].strip())
            return max(0, int(magnitude * units[suffix]))
        return max(0, int(text))
    except (ValueError, TypeError):
        return default_bytes


@dataclass(frozen=True)
class FrontendConfig:
    """Dataclass for frontend configuration."""

    collection_timeout: int
    graph_top_k: int
    graph_max_top_k: int
    max_upload_bytes: int
    report_batch_max_items: int


def load_frontend_env(
    default_collection_timeout: int = 120,
    default_graph_top_k: int = 80,
    default_graph_max_top_k: int = 500,
    default_max_upload_size: str = "1g",
    default_report_batch_max_items: int = 2000,
) -> FrontendConfig:
    """Loads frontend configuration from environment variables or defaults.

    Args:
        default_collection_timeout (int): Default seconds the UI waits for the
            collections list before falling back.
        default_graph_top_k (int): Default number of highest-mention nodes the
            Analysis graph view requests.
        default_graph_max_top_k (int): Ceiling for the graph node count, used
            for both the API clamp and the UI control's upper bound.
        default_max_upload_size (str): Default per-request upload ceiling in
            nginx ``size`` notation. Must mirror the frontend image's
            ``DOCINT_CLIENT_MAX_BODY_SIZE`` default so the value the SPA reads
            matches what nginx actually enforces.
        default_report_batch_max_items (int): Default ceiling on the items one
            ``POST /reports/{id}/items/batch`` may carry.

    Returns:
        FrontendConfig: Parsed frontend configuration.
        - collection_timeout (int): Collection-fetch timeout in seconds.
        - graph_top_k (int): Default graph node count (clamped to >= 1).
        - graph_max_top_k (int): Graph node ceiling (clamped to >= graph_top_k).
        - max_upload_bytes (int): Per-request upload ceiling in bytes, parsed
          from ``DOCINT_CLIENT_MAX_BODY_SIZE`` (the same var nginx reads). The
          SPA splits large selections into batches that each stay under this.
        - report_batch_max_items (int): Most items one report batch add may
          carry, from ``REPORT_BATCH_MAX_ITEMS`` (clamped to >= 1).
    """
    graph_top_k = max(1, int(os.getenv("NER_GRAPH_TOP_K", default_graph_top_k)))
    graph_max_top_k = max(graph_top_k, int(os.getenv("NER_GRAPH_MAX_TOP_K", default_graph_max_top_k)))
    default_upload_bytes = parse_nginx_size(default_max_upload_size, 1024**3)
    max_upload_bytes = parse_nginx_size(
        os.getenv("DOCINT_CLIENT_MAX_BODY_SIZE", default_max_upload_size),
        default_upload_bytes,
    )
    return FrontendConfig(
        collection_timeout=int(os.getenv("FRONTEND_COLLECTION_TIMEOUT", default_collection_timeout)),
        graph_top_k=graph_top_k,
        graph_max_top_k=graph_max_top_k,
        max_upload_bytes=max_upload_bytes,
        report_batch_max_items=max(1, int(os.getenv("REPORT_BATCH_MAX_ITEMS", default_report_batch_max_items))),
    )


@dataclass(frozen=True)
class HateSpeechConfig:
    """Dataclass for hate-speech detection configuration.

    Attributes:
        enabled: Whether hate-speech detection runs during ingestion.
        max_chars: Maximum characters of one document chunk sent to the detector.
        max_workers: Maximum concurrent detector requests.
        window_tokens: Estimated tokens of Nextext transcript segments labelled
            per request (the core of a context window).
        context_tokens: Estimated tokens of read-only neighbouring segments shown
            on each side of the core; ``0`` disables the margins.
    """

    enabled: bool
    max_chars: int
    max_workers: int
    window_tokens: int
    context_tokens: int


def load_hate_speech_env(
    default_enabled: bool = False,
    default_max_chars: int = 8192,
    default_max_workers: int = 1,
    default_window_tokens: int = 1000,
    default_context_tokens: int = 300,
) -> HateSpeechConfig:
    """Load hate-speech detection settings from environment variables.

    Args:
        default_enabled (bool): Whether hate-speech detection runs during ingestion.
        default_max_chars (int): Maximum characters from each chunk sent to the
            detector. The default covers a whole ``FINE_CHUNK_SIZE`` chunk.
        default_max_workers (int): Maximum worker threads for parallel hate-speech detection.
        default_window_tokens (int): Transcript tokens labelled per request.
        default_context_tokens (int): Transcript context tokens per side.

    Returns:
        HateSpeechConfig: Parsed hate-speech detection configuration.
    """
    return HateSpeechConfig(
        enabled=str(os.getenv("ENABLE_HATE_SPEECH_DETECTION", default_enabled)).lower() in {"true", "1", "yes"},
        max_chars=max(256, int(os.getenv("HATE_SPEECH_MAX_CHARS", default_max_chars))),
        max_workers=max(1, int(os.getenv("HATE_SPEECH_MAX_WORKERS", default_max_workers))),
        window_tokens=max(1, int(os.getenv("HATE_SPEECH_WINDOW_TOKENS", default_window_tokens))),
        context_tokens=max(0, int(os.getenv("HATE_SPEECH_CONTEXT_TOKENS", default_context_tokens))),
    )


SUPPORTED_LANGUAGES: tuple[str, ...] = ("en", "de")

# Endonym (native name) per supported language code, for human-facing labels
# (e.g. the report export's "Machine translation (→ Deutsch)" heading) that
# should not show a raw locale code. Covers exactly SUPPORTED_LANGUAGES.
LANGUAGE_ENDONYMS: dict[str, str] = {"en": "English", "de": "Deutsch"}


def language_endonym(code: str) -> str:
    """Return a language's endonym (its name in its own language).

    Args:
        code (str): A language code, e.g. ``"de"``.

    Returns:
        str: The endonym (e.g. ``"Deutsch"`` for ``"de"``) when ``code`` is
        one of :data:`SUPPORTED_LANGUAGES`; otherwise ``code`` unchanged.
    """
    return LANGUAGE_ENDONYMS.get(code, code)


@dataclass(frozen=True)
class LanguageConfig:
    """Dataclass for response-language configuration."""

    code: Literal["en", "de"]


def load_language_env(default: str = "en") -> LanguageConfig:
    """Load the response-language setting from the ``RESPONSE_LANGUAGE`` env var.

    Controls which locale subdirectory of the prompts tree is used and which
    set of user-facing UI strings is selected. Unknown values fall back
    silently to ``default`` so a typo cannot break the bring-up of the app.

    Args:
        default (str): Language code used when ``RESPONSE_LANGUAGE`` is unset
            or unrecognised. Defaults to ``"en"``.

    Returns:
        LanguageConfig: Parsed language configuration.
    """
    raw = os.getenv("RESPONSE_LANGUAGE")
    candidate = (raw if raw is not None else default).strip().lower()
    if candidate not in SUPPORTED_LANGUAGES:
        candidate = default.strip().lower()
        if candidate not in SUPPORTED_LANGUAGES:
            candidate = "en"
    code: Literal["en", "de"] = "de" if candidate == "de" else "en"
    return LanguageConfig(code=code)


@dataclass(frozen=True)
class HostConfig:
    """Dataclass for host configuration."""

    backend_host: str
    backend_public_host: str
    qdrant_host: str
    qdrant_api_key: str | None = field(repr=False)
    cors_allowed_origins: str


def load_host_env(
    default_backend_host: str = "http://localhost:8000",
    default_qdrant_host: str = "http://localhost:6333",
    default_cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173",
) -> HostConfig:
    """Loads host configuration from environment variables or defaults.

    Args:
        default_backend_host (str): Default backend host URL.
        default_qdrant_host (str): Default Qdrant host URL.
        default_cors_origins (str): Default CORS allowed origins.

    Returns:
        HostConfig: Dataclass containing host configuration.
        - backend_host (str): The backend host URL.
        - backend_public_host (str): The public backend host URL. Required to enable document preview features
            in the Docker environment.
        - qdrant_host (str): The Qdrant REST URL.
        - qdrant_api_key (str | None): Qdrant API key sent as the ``api-key`` header; ``None`` when
            ``QDRANT_API_KEY`` is unset or blank, i.e. the server runs without authentication.
        - cors_allowed_origins (str): Comma-separated list of allowed CORS origins.
    """
    qdrant_api_key = os.getenv("QDRANT_API_KEY", "").strip() or None
    return HostConfig(
        backend_host=os.getenv("BACKEND_HOST", default_backend_host),
        backend_public_host=os.getenv("BACKEND_PUBLIC_HOST", default_backend_host),
        qdrant_host=os.getenv("QDRANT_HOST", default_qdrant_host),
        qdrant_api_key=qdrant_api_key,
        cors_allowed_origins=os.getenv("CORS_ALLOWED_ORIGINS", default_cors_origins),
    )


@dataclass(frozen=True)
class LoggingConfig:
    """Dataclass for logging configuration.

    Attributes:
        level: Minimum level for the stderr sink (loguru level name).
        progress_interval_s: Seconds between heartbeat lines while a long
            job stage repeats the same progress message. ``0`` disables
            throttling and logs every progress message.
    """

    level: str
    progress_interval_s: float


def load_logging_env(
    default_level: str = "INFO",
    default_progress_interval_s: float = 30.0,
) -> LoggingConfig:
    """Loads logging configuration from environment variables or defaults.

    Args:
        default_level (str): Default minimum level for the stderr sink.
        default_progress_interval_s (float): Default seconds between
            heartbeat lines for a repeating job stage.

    Returns:
        LoggingConfig: Dataclass containing logging configuration.
        - level (str): Minimum level for the stderr sink.
        - progress_interval_s (float): Heartbeat interval; ``0`` disables
            throttling. A negative or unparseable value falls back to the
            default rather than raising — a typo in an operator's ``.env``
            must not stop the backend from booting.
    """
    raw_interval = os.getenv("LOG_PROGRESS_INTERVAL_S")
    try:
        interval = default_progress_interval_s if raw_interval is None else float(raw_interval)
    except ValueError:
        interval = default_progress_interval_s
    if interval < 0 or math.isnan(interval):
        interval = default_progress_interval_s
    return LoggingConfig(
        level=os.getenv("LOG_LEVEL", default_level),
        progress_interval_s=interval,
    )


@dataclass(frozen=True)
class MetricsConfig:
    """Dataclass for Prometheus metrics configuration."""

    enabled: bool


def load_metrics_env(default_enabled: bool = True) -> MetricsConfig:
    """Loads Prometheus metrics configuration from environment variables or defaults.

    Args:
        default_enabled (bool): Default value to enable the ``/metrics``
            endpoint. Set to True to enable by default.

    Returns:
        MetricsConfig: Dataclass containing metrics configuration.
        - enabled (bool): Whether to instrument the app and expose
            ``GET /metrics`` for scraping by the obs-plane member.
    """
    return MetricsConfig(
        enabled=str(os.getenv("METRICS_ENABLED", default_enabled)).lower() in {"true", "1", "yes"},
    )


_QUANTIZATION_MODES: frozenset[str] = frozenset({"turbo", "none"})
_TURBOQUANT_BITS: frozenset[str] = frozenset({"bits4", "bits2", "bits1_5", "bits1"})


@dataclass(frozen=True)
class QdrantQuantizationConfig:
    """Dataclass for Qdrant vector quantization configuration.

    Attributes:
        mode: Quantization mode; ``"turbo"`` (TurboQuant) or ``"none"``.
        bits: TurboQuant bit width (``bits4``/``bits2``/``bits1_5``/``bits1``).
        always_ram: Whether quantized vectors are pinned in RAM; ``None``
            leaves the decision to Qdrant.
    """

    mode: str
    bits: str
    always_ram: bool | None


def load_quantization_env() -> QdrantQuantizationConfig:
    """Loads Qdrant quantization configuration from environment variables.

    Unknown ``QDRANT_QUANTIZATION`` / ``QDRANT_TURBOQUANT_BITS`` values fall
    back to the defaults with a logged warning (same posture as
    ``RESPONSE_LANGUAGE``) rather than raising.

    Returns:
        QdrantQuantizationConfig: Dataclass containing quantization settings.
        - mode (str): ``"turbo"`` (default) or ``"none"``.
        - bits (str): TurboQuant bit width, default ``"bits4"``.
        - always_ram (bool | None): RAM-pinning override, default ``None``.
    """
    mode = os.getenv("QDRANT_QUANTIZATION", "turbo").strip().lower()
    if mode not in _QUANTIZATION_MODES:
        logger.warning("Unknown QDRANT_QUANTIZATION '{}'; falling back to 'turbo'.", mode)
        mode = "turbo"
    bits = os.getenv("QDRANT_TURBOQUANT_BITS", "bits4").strip().lower()
    if bits not in _TURBOQUANT_BITS:
        logger.warning("Unknown QDRANT_TURBOQUANT_BITS '{}'; falling back to 'bits4'.", bits)
        bits = "bits4"
    always_ram_raw = os.getenv("QDRANT_QUANTIZATION_ALWAYS_RAM")
    always_ram = None if always_ram_raw is None else always_ram_raw.strip().lower() in {"true", "1", "yes"}
    return QdrantQuantizationConfig(mode=mode, bits=bits, always_ram=always_ram)


#: Shortest ``DOCINT_EDGE_SECRET`` accepted. edge-plane's ``make secret`` mints 64.
EDGE_SECRET_MIN_LENGTH = 32


@dataclass(frozen=True)
class PrincipalConfig:
    """Dataclass for request-principal resolution configuration."""

    header_name: str
    default_identity: str | None
    groups_header: str
    admin_group: str
    default_groups: str | None
    # Kept out of the repr so logging the config can never print the secret.
    edge_secret: str | None = field(default=None, repr=False)


def load_principal_env(
    default_header_name: str = "X-Auth-User",
    default_identity: str | None = None,
    default_groups_header: str = "X-Auth-Groups",
    default_admin_group: str = "admins",
    default_groups: str | None = None,
) -> PrincipalConfig:
    """Loads request-principal configuration from environment variables.

    The same single ``default_identity`` value is used both as the
    resolver's dev fallback (when the trusted header is absent) and as
    the migration backfill owner for pre-existing conversation rows, so
    that legacy data and pre-auth requests share one identity.

    ``DOCINT_EDGE_SECRET`` is the shared secret the edge gateway sends in
    ``X-Edge-Secret``. Set, the identity headers are believed only from a
    request carrying it (see ``docint.core.auth.principal``); unset or
    blank, they are believed from any caller, as before the secret existed.

    Args:
        default_header_name (str): Default trusted header carrying the
            authenticated principal.
        default_identity (str | None): Default fallback identity when no
            ``DOCINT_DEFAULT_IDENTITY`` is configured.
        default_groups_header (str): Default header carrying the
            authenticated principal's groups.
        default_admin_group (str): Default group name for admin-level access.
        default_groups (str | None): Default fallback groups when no
            ``DOCINT_DEFAULT_GROUPS`` is configured.

    Returns:
        PrincipalConfig: Dataclass containing principal configuration.
        - header_name (str): The trusted header carrying the principal.
        - default_identity (str | None): Fallback / backfill identity, or
          ``None`` when unset (resolver then fails closed with 401).
        - groups_header (str): The trusted header carrying the principal's groups.
        - admin_group (str): The group name for admin-level access.
        - default_groups (str | None): Fallback groups, or ``None`` when unset.
        - edge_secret (str | None): The gateway's shared secret, or ``None``
          when unset or blank (identity headers then trusted from any caller).

    Raises:
        ValueError: If ``DOCINT_EDGE_SECRET`` is set but shorter than
            ``EDGE_SECRET_MIN_LENGTH`` characters. The message never
            contains the value.
    """
    raw_identity = os.getenv("DOCINT_DEFAULT_IDENTITY")
    if raw_identity is not None and raw_identity.strip():
        resolved_identity: str | None = raw_identity.strip()
    else:
        resolved_identity = default_identity

    raw_groups = os.getenv("DOCINT_DEFAULT_GROUPS")
    if raw_groups is not None and raw_groups.strip():
        resolved_groups: str | None = raw_groups.strip()
    else:
        resolved_groups = default_groups

    raw_secret = os.getenv("DOCINT_EDGE_SECRET")
    edge_secret = raw_secret.strip() if raw_secret and raw_secret.strip() else None
    if edge_secret is not None and len(edge_secret) < EDGE_SECRET_MIN_LENGTH:
        raise ValueError(
            f"DOCINT_EDGE_SECRET is shorter than {EDGE_SECRET_MIN_LENGTH} characters. Generate one with "
            "`make secret` in edge-plane and set the same value in edge-plane's .env."
        )

    return PrincipalConfig(
        header_name=os.getenv("DOCINT_AUTH_HEADER", default_header_name),
        default_identity=resolved_identity,
        groups_header=os.getenv("DOCINT_GROUPS_HEADER", default_groups_header),
        admin_group=os.getenv("DOCINT_ADMIN_GROUP", default_admin_group),
        default_groups=resolved_groups,
        edge_secret=edge_secret,
    )


@dataclass(frozen=True)
class AuditConfig:
    """Data-protection audit trail settings (``docs/audit.md``).

    Attributes:
        output (str | None): ``AUDIT_OUTPUT``: unset or ``stdout`` for the
            process's own stdout, ``container`` for the container's main
            stdout under the container-wide lock. Validated where the stream
            is opened, so a misspelt mode stops startup.
        require_purpose (frozenset[str]): ``AUDIT_REQUIRE_PURPOSE``, parsed:
            the audit actions that need a stated purpose. Empty by default.
    """

    output: str | None
    require_purpose: frozenset[str]


def load_audit_env() -> AuditConfig:
    """Load the audit trail settings from the environment.

    Returns:
        AuditConfig: The settings.

    Raises:
        ValueError: If ``AUDIT_REQUIRE_PURPOSE`` names an unknown action, so a
            misspelt action stops the service instead of switching a
            requirement off.
    """
    return AuditConfig(
        output=os.getenv("AUDIT_OUTPUT"),
        require_purpose=parse_required_actions(os.getenv("AUDIT_REQUIRE_PURPOSE"), known=AUDIT_ACTIONS - {"lifecycle"}),
    )


@dataclass(frozen=True)
class AuditCliConfig:
    """Who runs a command-line tool, and the purpose they state, for its audit events.

    Attributes:
        user (str | None): ``AUDIT_CLI_USER``: the operator's host account,
            which the make targets pass in. ``None`` when unset.
        case_ref (str | None): ``AUDIT_CASE_REF``.
        reason (str | None): ``AUDIT_REASON``.
    """

    user: str | None
    case_ref: str | None
    reason: str | None


def load_audit_cli_env() -> AuditCliConfig:
    """Load a command-line run's actor and purpose from the environment.

    Returns:
        AuditCliConfig: The run's user and stated purpose.

    Raises:
        PurposeError: If ``AUDIT_CASE_REF`` or ``AUDIT_REASON`` holds control
            characters or is too long.
    """
    case_ref, reason = purpose_from_env(os.environ)
    return AuditCliConfig(user=(os.getenv("AUDIT_CLI_USER") or "").strip() or None, case_ref=case_ref, reason=reason)


@dataclass(frozen=True)
class ServeConfig:
    """Bind address for the docint console script."""

    host: str
    port: int


def load_serve_config(
    *,
    default_host: str = "0.0.0.0",
    default_port: int = 8000,
) -> ServeConfig:
    """Read DOCINT_HOST / DOCINT_PORT for the uvicorn entry point.

    Args:
        default_host (str): Default bind host address.
        default_port (int): Default bind port.

    Returns:
        ServeConfig: Dataclass containing bind host and port.
    """
    return ServeConfig(
        host=os.getenv("DOCINT_HOST", default_host),
        port=int(os.getenv("DOCINT_PORT", str(default_port))),
    )


@dataclass(frozen=True)
class ImageIngestionConfig:
    """Configuration for image ingestion and image-vector indexing."""

    enabled: bool
    embedding_enabled: bool
    tagging_enabled: bool
    collection_name: str
    vector_name: str
    cache_by_hash: bool
    fail_on_embedding_error: bool
    fail_on_tagging_error: bool
    retrieve_top_k: int
    rerank_min_score: float = 0.05
    # A sub-floor image that would land inside the cut gets a second look,
    # reranked against a list of the visible cues the question needs.
    rescore_enabled: bool = True
    rescore_min_score: float = 0.02
    rescore_timeout: float = 10.0
    # The visual retrieval target draws deeper than the image lane: it is the
    # whole evidence set rather than a handful of candidates beside the text.
    visual_retrieve_top_k: int = 24
    visual_answer_max_images: int = 6
    tagging_max_image_dimension: int = 1024
    # Reading the text *inside* an image (a screenshot, a photographed letter,
    # a slide) — a different question from captioning it, answered by the OCR
    # engine. Defaults to on wherever a document OCR model is configured, so an
    # unchanged stack does not start paying a general vision call per image.
    ocr_enabled: bool = False
    keyframe_ocr_enabled: bool = False
    ocr_max_dimension: int = 1536


def load_image_ingestion_config(
    default_image_ingestion_enabled: bool = True,
    default_image_embedding_enabled: bool = True,
    default_image_tagging_enabled: bool = True,
    default_image_qdrant_collection: str = "{collection}_images",
    default_image_qdrant_vector_name: str = "image-dense",
    default_image_cache_by_hash: bool = True,
    default_fail_on_embedding_error: bool = False,
    default_fail_on_tagging_error: bool = False,
    default_retrieve_top_k: int = 5,
    default_rerank_min_score: float = 0.05,
    default_rescore_enabled: bool = True,
    default_rescore_min_score: float = 0.02,
    default_rescore_timeout: float = 10.0,
    default_visual_retrieve_top_k: int = 24,
    default_visual_answer_max_images: int = 6,
    default_tagging_max_image_dimension: int = 1024,
    default_image_ocr_enabled: bool | None = None,
    default_keyframe_ocr_enabled: bool = False,
    default_image_ocr_max_dimension: int = 1536,
) -> ImageIngestionConfig:
    """Load image ingestion settings from environment variables.

    Args:
        default_image_ingestion_enabled (bool): Whether image ingestion is enabled by default.
        default_image_embedding_enabled (bool): Whether to generate embeddings for images by default.
        default_image_tagging_enabled (bool): Whether to generate tags for images by default.
        default_image_qdrant_collection (str): Default Qdrant collection name for storing image vectors.
        default_image_qdrant_vector_name (str): Default name of the vector field in Qdrant for image vectors.
        default_image_cache_by_hash (bool): Cache image embeddings by hash to avoid redundant
            computation. Default True.
        default_fail_on_embedding_error (bool): Fail the entire ingestion if image embedding
            fails. Default False.
        default_fail_on_tagging_error (bool): Fail the entire ingestion if image tagging fails.
            Default False.
        default_retrieve_top_k (int): The number of top image matches to retrieve for a text query. Default is 5.
        default_visual_retrieve_top_k (int): Candidate depth for the visual retrieval target, where
            imagery is the whole evidence set rather than a lane beside the text. Default is 24.
        default_visual_answer_max_images (int): How many stored thumbnails a visual answer may
            attach to the generation call. Each costs roughly 600 prompt tokens. Default is 6.
        default_rerank_min_score (float): Minimum reranker relevance score an image caption must
            reach to surface as a source. Raw CLIP cosine similarity is not comparable across
            queries (unrelated images sit in the same 0.20-0.30 band as relevant ones), so the
            floor is applied to the reranker's score instead. Default is 0.05.
        default_rescore_enabled (bool): Whether a sub-floor image that would land inside the
            top-n cut is re-scored against a list of the visible cues the question needs, at the
            cost of one chat call per such turn. Default True.
        default_rescore_min_score (float): Description score that keeps such an image.
            Default is 0.02.
        default_rescore_timeout (float): Seconds the description call may take, in one
            attempt: it runs before the answer's first token. Default is 10.0.
        default_tagging_max_image_dimension (int): Maximum pixel dimension (width or height) for
            images sent to the vision tagging endpoint. Larger images are down-scaled. Default is 1024.
        default_image_ocr_enabled (bool | None): Whether to read the text inside an image.
            ``None`` follows whether a document OCR model is configured (``OCR_MODEL``).
        default_keyframe_ocr_enabled (bool): Whether video keyframes are read too. Off by
            default: a clip contributes many frames, and only slides tend to carry text.
        default_image_ocr_max_dimension (int): Longest side of an image sent to be read.

    Returns:
        ImageIngestionConfig: Dataclass containing image ingestion configuration.
        - enabled (bool): Whether image ingestion is enabled.
        - embedding_enabled (bool): Whether to generate embeddings for images.
        - tagging_enabled (bool): Whether to generate tags for images.
        - collection_name (str): The Qdrant collection name for storing image vectors.
        - vector_name (str): The name of the vector field in Qdrant.
        - cache_by_hash (bool): Whether to cache image embeddings by hash to avoid redundant computation.
        - fail_on_embedding_error (bool): Whether to fail the entire ingestion if image embedding fails.
        - fail_on_tagging_error (bool): Whether to fail the entire ingestion if image tagging fails.
        - retrieve_top_k (int): The number of top image matches to retrieve for a text query.
        - rerank_min_score (float): Minimum reranker relevance score for an image to surface.
        - rescore_enabled (bool): Whether sub-floor images inside the cut are re-scored.
        - rescore_min_score (float): Description score that keeps a re-scored image.
        - rescore_timeout (float): Seconds the description call may take.
        - tagging_max_image_dimension (int): Maximum pixel dimension (width or height) for
            images sent to the vision tagging endpoint. Larger images are down-scaled.
        - ocr_enabled (bool): Whether the text inside an image is read.
        - keyframe_ocr_enabled (bool): Whether video keyframes are read too.
        - ocr_max_dimension (int): Longest side of an image sent to be read.
    """
    if default_image_ocr_enabled is None:
        default_image_ocr_enabled = bool(os.getenv("OCR_MODEL", "").strip())
    return ImageIngestionConfig(
        enabled=str(os.getenv("IMAGE_INGESTION_ENABLED", default_image_ingestion_enabled)).lower()
        in {"1", "true", "yes"},
        embedding_enabled=str(os.getenv("IMAGE_EMBEDDING_ENABLED", default_image_embedding_enabled)).lower()
        in {"1", "true", "yes"},
        tagging_enabled=str(os.getenv("IMAGE_TAGGING_ENABLED", default_image_tagging_enabled)).lower()
        in {"1", "true", "yes"},
        collection_name=os.getenv("IMAGE_QDRANT_COLLECTION", default_image_qdrant_collection),
        vector_name=os.getenv("IMAGE_QDRANT_VECTOR_NAME", default_image_qdrant_vector_name),
        cache_by_hash=str(os.getenv("IMAGE_CACHE_BY_HASH", default_image_cache_by_hash)).lower()
        in {"1", "true", "yes"},
        fail_on_embedding_error=str(os.getenv("IMAGE_FAIL_ON_EMBED_ERROR", default_fail_on_embedding_error)).lower()
        in {"1", "true", "yes"},
        fail_on_tagging_error=str(os.getenv("IMAGE_FAIL_ON_TAG_ERROR", default_fail_on_tagging_error)).lower()
        in {"1", "true", "yes"},
        retrieve_top_k=int(os.getenv("IMAGE_RETRIEVE_TOP_K", default_retrieve_top_k)),
        rerank_min_score=float(os.getenv("IMAGE_RERANK_MIN_SCORE", default_rerank_min_score)),
        rescore_enabled=str(os.getenv("IMAGE_RESCORE_ENABLED", default_rescore_enabled)).lower()
        in {"1", "true", "yes"},
        rescore_min_score=float(os.getenv("IMAGE_RESCORE_MIN_SCORE", default_rescore_min_score)),
        rescore_timeout=_parse_image_rescore_timeout(default=default_rescore_timeout),
        visual_retrieve_top_k=int(os.getenv("VISUAL_RETRIEVE_TOP_K", default_visual_retrieve_top_k)),
        visual_answer_max_images=int(os.getenv("VISUAL_ANSWER_MAX_IMAGES", default_visual_answer_max_images)),
        tagging_max_image_dimension=int(os.getenv("IMAGE_TAGGING_MAX_IMAGE_DIM", default_tagging_max_image_dimension)),
        ocr_enabled=str(os.getenv("IMAGE_OCR_ENABLED", default_image_ocr_enabled)).lower() in {"1", "true", "yes"},
        keyframe_ocr_enabled=str(os.getenv("KEYFRAME_OCR_ENABLED", default_keyframe_ocr_enabled)).lower()
        in {"1", "true", "yes"},
        ocr_max_dimension=int(os.getenv("IMAGE_OCR_MAX_IMAGE_DIM", default_image_ocr_max_dimension)),
    )


def _parse_image_rescore_timeout(*, default: float) -> float:
    """Parse ``IMAGE_RESCORE_TIMEOUT``, the description call's deadline in seconds.

    The call runs before an answer's first token, so a typo must neither lift
    the deadline nor block startup: a value that is not a positive, finite
    number of seconds keeps ``default`` and logs a warning.

    Args:
        default (float): Seconds used when the variable is unset or unusable.

    Returns:
        float: A positive number of seconds.
    """
    raw = os.getenv("IMAGE_RESCORE_TIMEOUT")
    if raw is None or not raw.strip():
        return default
    try:
        parsed = float(raw)
    except ValueError:
        parsed = math.nan
    if not (math.isfinite(parsed) and parsed > 0):
        logger.warning(
            "IMAGE_RESCORE_TIMEOUT={!r} is not a positive number of seconds — using default {}",
            raw,
            default,
        )
        return default
    return parsed


@dataclass(frozen=True)
class IngestionConfig:
    """Dataclass for ingestion configuration."""

    coarse_chunk_size: int
    docling_accelerator_num_threads: int
    docstore_batch_size: int
    ingest_benchmark_enabled: bool
    ingest_fail_fast: bool
    ingest_manifest_enabled: bool
    ingest_pipeline_overlap_enabled: bool
    streaming_readers_enabled: bool
    ingest_queue_max_size: int
    ingest_preprocess_workers: int
    ingest_preprocess_on_upload: bool
    docstore_max_retries: int
    docstore_retry_backoff_max_seconds: float
    docstore_retry_backoff_seconds: float
    fine_chunk_overlap: int
    fine_chunk_size: int
    hierarchical_chunking_enabled: bool
    ingestion_batch_size: int
    sentence_splitter_chunk_overlap: int
    sentence_splitter_chunk_size: int
    supported_filetypes: list[str]
    media_filetypes: list[str]
    social_album_link_enabled: bool
    social_album_tolerance_s: float


DEFAULT_MEDIA_FILETYPES: list[str] = [
    ".mp4",
    ".mov",
    ".mkv",
    ".webm",
    ".avi",
    ".m4v",
    ".mpg",
    ".mpeg",
    ".mp3",
    ".m4a",
    ".wav",
    ".flac",
    ".aac",
    ".ogg",
    ".opus",
    ".wma",
]


def load_ingestion_env(
    default_coarse_chunk_size: int = 8192,
    default_docling_accelerator_num_threads: int = 4,
    default_docstore_batch_size: int = 100,
    default_ingest_benchmark_enabled: bool = False,
    default_ingest_fail_fast: bool = False,
    default_ingest_manifest_enabled: bool = True,
    default_ingest_pipeline_overlap_enabled: bool = True,
    default_streaming_readers_enabled: bool = True,
    default_ingest_queue_max_size: int = 4,
    default_ingest_preprocess_workers: int = 4,
    default_ingest_preprocess_on_upload: bool = True,
    default_docstore_max_retries: int = 3,
    default_docstore_retry_backoff_seconds: float = 0.25,
    default_docstore_retry_backoff_max_seconds: float = 2.0,
    default_fine_chunk_overlap: int = 0,
    default_fine_chunk_size: int = 1024,
    default_hierarchical_chunking_enabled: bool = True,
    default_ingestion_batch_size: int = 50,
    default_sentence_splitter_chunk_overlap: int = 64,
    default_sentence_splitter_chunk_size: int = 1024,
    default_supported_filetypes: list[str] | None = None,
    default_social_album_link_enabled: bool = True,
    default_social_album_tolerance_s: float = 5.0,
) -> IngestionConfig:
    """Loads ingestion configuration from environment variables or defaults.

    Returns:
        IngestionConfig: Dataclass containing ingestion configuration.
        - coarse_chunk_size (int): The coarse chunk size for hierarchical chunking.
        - docling_accelerator_num_threads (int): The default number of threads for Docling accelerator.
        - docstore_batch_size (int): The batch size for document store operations.
        - ingest_benchmark_enabled (bool): Emit ingestion benchmark summary logs
            for throughput and batch diagnostics.
        - ingest_fail_fast (bool): When true, abort ingestion on the first
            persistence failure (current behaviour for CI/strict tests).
            When false (default), the outer ingestion loop logs the
            failure, marks the in-flight file hashes failed in the
            manifest, and continues with the next batch — so one bad
            file does not invalidate the rest of the run.
        - ingest_manifest_enabled (bool): Track in-flight, completed, and
            failed file ingestions in a SQLite manifest for resume
            visibility. Set to ``false`` to disable the manifest writes
            (returns the no-op stub from :class:`NullIngestManifest`).
        - ingest_pipeline_overlap_enabled (bool): When true (the default),
            run the streaming pipeline producer on a background thread so
            enrichment overlaps with persistence; ``false`` runs it inline.
        - ingest_preprocess_workers (int): Worker threads in the per-file
            preprocessing pool (``core/ingest/preprocess.py``) that runs the
            heavy, hash-idempotent stages — PDF layout/OCR, image caption/OCR/
            CLIP, Nextext transcription — across files at once. Floored at 1.
        - ingest_preprocess_on_upload (bool): When true (the default), an
            uploaded file is submitted to that pool as soon as it is saved, so
            its heavy stage runs while the rest of the batch is still uploading
            and the finalize job finds the work done.
        - streaming_readers_enabled (bool): When true, dispatch to each
            reader's ``iter_documents()`` generator directly instead of
            routing through ``SimpleDirectoryReader.load_file()``. Reduces
            peak memory for large CSV/JSONL files. Default true; disable via
            ``STREAMING_READERS_ENABLED=false``.
        - ingest_queue_max_size (int): Maximum number of pre-enriched
            batches buffered between producer and consumer when
            overlap is enabled. Bounds memory under back-pressure.
        - docstore_max_retries (int): Maximum retries for transient docstore
            transport failures (Qdrant vector writes) and SQLite locked-DB
            errors in :class:`SQLiteKVStore`.
        - docstore_retry_backoff_seconds (float): Initial retry backoff in seconds
            for docstore operations.
        - docstore_retry_backoff_max_seconds (float): Maximum retry backoff in
            seconds for docstore/Qdrant operations.
        - fine_chunk_overlap (int): The fine chunk overlap size for hierarchical chunking.
        - fine_chunk_size (int): The fine chunk size for hierarchical chunking.
        - hierarchical_chunking_enabled (bool): Whether hierarchical chunking is enabled.
        - ingestion_batch_size (int): The batch size for ingestion.
        - sentence_splitter_chunk_overlap (int): The chunk overlap size for sentence splitting.
        - sentence_splitter_chunk_size (int): The chunk size for sentence splitting.
        - supported_filetypes (list[str]): List of supported file extensions for ingestion.
        - social_album_link_enabled (bool): Whether a dossier's media item that no posting
            links explicitly (a Telegram photo or album member) may be attached to one by
            album inference (see ``docint/core/ingest/social_linker.py``).
        - social_album_tolerance_s (float): Maximum timestamp disagreement, in seconds, allowed
            when accepting such an inferred link.
        - media_filetypes (list[str]): List of audio/video file extensions discovered by the
            standalone media ingestion pass (not parsed by the generic document readers).
    """
    if default_supported_filetypes is None:
        default_supported_filetypes = [
            ".csv",
            ".docx",
            ".gif",
            ".jpeg",
            ".jpg",
            ".json",
            ".jsonl",
            ".md",
            ".ndjson",
            ".parquet",
            ".pdf",
            ".png",
            ".rtf",
            ".tsv",
            ".txt",
            ".xls",
            ".xlsx",
        ]
    media_override = os.getenv("MEDIA_FILETYPES")
    if media_override:
        # Normalize each entry: strip + lowercase, drop empty segments, and ensure a
        # leading dot so a dotless operator entry (``mp4``) still matches ``Path.suffix``
        # (which always carries the dot) instead of silently skipping that media type.
        media_filetypes = [
            ext if ext.startswith(".") else f".{ext}"
            for ext in (raw.strip().lower() for raw in media_override.split(","))
            if ext
        ]
    else:
        media_filetypes = list(DEFAULT_MEDIA_FILETYPES)
    return IngestionConfig(
        coarse_chunk_size=int(os.getenv("COARSE_CHUNK_SIZE", default_coarse_chunk_size)),
        docling_accelerator_num_threads=int(
            os.getenv(
                "DOCLING_ACCELERATOR_NUM_THREADS",
                default_docling_accelerator_num_threads,
            )
        ),
        docstore_batch_size=int(os.getenv("DOCSTORE_BATCH_SIZE", default_docstore_batch_size)),
        ingest_benchmark_enabled=str(os.getenv("INGEST_BENCHMARK_ENABLED", default_ingest_benchmark_enabled)).lower()
        in {"true", "1", "yes"},
        ingest_fail_fast=str(os.getenv("INGEST_FAIL_FAST", default_ingest_fail_fast)).lower() in {"true", "1", "yes"},
        ingest_manifest_enabled=str(os.getenv("INGEST_MANIFEST_ENABLED", default_ingest_manifest_enabled)).lower()
        in {"true", "1", "yes"},
        ingest_pipeline_overlap_enabled=str(
            os.getenv(
                "INGEST_PIPELINE_OVERLAP_ENABLED",
                default_ingest_pipeline_overlap_enabled,
            )
        ).lower()
        in {"true", "1", "yes"},
        streaming_readers_enabled=str(os.getenv("STREAMING_READERS_ENABLED", default_streaming_readers_enabled)).lower()
        in {"true", "1", "yes"},
        ingest_queue_max_size=max(
            1,
            int(os.getenv("INGEST_QUEUE_MAX_SIZE", default_ingest_queue_max_size)),
        ),
        ingest_preprocess_workers=max(
            1,
            int(os.getenv("INGEST_PREPROCESS_WORKERS", default_ingest_preprocess_workers)),
        ),
        ingest_preprocess_on_upload=str(
            os.getenv("INGEST_PREPROCESS_ON_UPLOAD", default_ingest_preprocess_on_upload)
        ).lower()
        in {"true", "1", "yes"},
        docstore_max_retries=max(
            0,
            int(os.getenv("DOCSTORE_MAX_RETRIES", default_docstore_max_retries)),
        ),
        docstore_retry_backoff_seconds=max(
            0.0,
            float(
                os.getenv(
                    "DOCSTORE_RETRY_BACKOFF_SECONDS",
                    default_docstore_retry_backoff_seconds,
                )
            ),
        ),
        docstore_retry_backoff_max_seconds=max(
            0.0,
            float(
                os.getenv(
                    "DOCSTORE_RETRY_BACKOFF_MAX_SECONDS",
                    default_docstore_retry_backoff_max_seconds,
                )
            ),
        ),
        fine_chunk_overlap=int(os.getenv("FINE_CHUNK_OVERLAP", default_fine_chunk_overlap)),
        fine_chunk_size=int(os.getenv("FINE_CHUNK_SIZE", default_fine_chunk_size)),
        hierarchical_chunking_enabled=str(
            os.getenv("HIERARCHICAL_CHUNKING_ENABLED", default_hierarchical_chunking_enabled)
        ).lower()
        in {"true", "1", "yes"},
        ingestion_batch_size=int(os.getenv("INGESTION_BATCH_SIZE", default_ingestion_batch_size)),
        sentence_splitter_chunk_overlap=int(
            os.getenv(
                "SENTENCE_SPLITTER_CHUNK_OVERLAP",
                default_sentence_splitter_chunk_overlap,
            )
        ),
        sentence_splitter_chunk_size=int(
            os.getenv("SENTENCE_SPLITTER_CHUNK_SIZE", default_sentence_splitter_chunk_size)
        ),
        supported_filetypes=default_supported_filetypes,
        media_filetypes=media_filetypes,
        social_album_link_enabled=str(os.getenv("SOCIAL_ALBUM_LINK_ENABLED", default_social_album_link_enabled)).lower()
        in {"true", "1", "yes"},
        social_album_tolerance_s=max(
            0.0,
            float(os.getenv("SOCIAL_ALBUM_TOLERANCE_S", default_social_album_tolerance_s)),
        ),
    )


@dataclass(frozen=True)
class ModelConfig:
    """Dataclass for model configuration."""

    embed_model: str
    embed_tokenizer_repo: str
    rerank_model: str
    sparse_model: str
    text_model: str
    translate_model: str
    vision_model: str


def load_model_env(
    default_embed_model: str = "bge-m3",
    default_rerank_model: str = "BAAI/bge-reranker-v2-m3",
    default_sparse_model: str = "BAAI/bge-m3",
    default_text_model: str = "gpt-oss:20b",
    default_vision_model: str = "qwen3.5:9b",
) -> ModelConfig:
    """Loads model configuration from environment variables or defaults.

    Args:
        default_embed_model(str): Default embedding model identifier for
            Ollama-compatible embeddings.
        default_rerank_model (str): Default reranker model identifier.
        default_sparse_model (str): Default sparse model identifier.
        default_text_model (str): Default text model identifier.
        default_vision_model (str): Default vision model identifier.

    Returns:
        ModelConfig: Dataclass containing model configuration.
        - embed_model (str): The embedding model identifier.
        - embed_tokenizer_repo (str): HF repo id of the tokenizer used
          for offline token counting at ingestion time. Empty when
          tokenization happens on the provider side (e.g. ``openai``).
        - rerank_model (str): The reranker model identifier.
        - sparse_model (str): The sparse model identifier, served remotely.
          Always ``BAAI/bge-m3`` regardless of ``INFERENCE_PROVIDER`` — sparse
          encoding is never local, so there is no per-provider default to pick.
        - text_model (str): The text model identifier.
        - translate_model (str): The translation model identifier. Defaults
          to the resolved ``text_model`` so translation reuses the
          configured chat model unless an operator points it elsewhere.
        - vision_model (str): The vision model identifier.
    """
    inference_provider = os.getenv("INFERENCE_PROVIDER", "ollama").strip().lower()

    default_embed_tokenizer_repo = "BAAI/bge-m3"

    if inference_provider == "vllm":
        default_embed_model = "BAAI/bge-m3"
        default_text_model = "Qwen/Qwen3.8-27B-FP8"
        default_vision_model = "Qwen/Qwen3.8-27B-FP8"

    if inference_provider == "openai":
        default_embed_model = "text-embedding-3-small"
        default_text_model = "gpt-4o"
        default_vision_model = "gpt-4o"
        default_embed_tokenizer_repo = ""

    text_model = os.getenv("TEXT_MODEL", default_text_model)
    return ModelConfig(
        embed_model=os.getenv("EMBED_MODEL", default_embed_model),
        embed_tokenizer_repo=os.getenv("EMBED_TOKENIZER_REPO", default_embed_tokenizer_repo),
        rerank_model=os.getenv("RERANK_MODEL", default_rerank_model),
        sparse_model=os.getenv("SPARSE_MODEL", default_sparse_model),
        text_model=text_model,
        translate_model=os.getenv("TRANSLATE_MODEL", text_model),
        vision_model=os.getenv("VISION_MODEL", default_vision_model),
    )


def resolve_enable_hybrid() -> bool:
    """Decide whether hybrid (dense + sparse) retrieval is enabled.

    Sparse encoding is always remote, so hybrid is only safe where a
    sparse endpoint actually serves ``/pooling`` and ``/tokenize``. That
    cannot be inferred from ``SPARSE_API_BASE`` being non-empty, because
    it inherits ``OPENAI_API_BASE`` and is therefore never empty. Two
    signals stand in for it: the vLLM provider (whose router exposes both
    routes as pass-throughs) and an explicitly set ``SPARSE_API_BASE``
    (the embed-only deployment shape). An explicit ``ENABLE_HYBRID``
    overrides both.

    Returns:
        bool: True when hybrid retrieval should be enabled.
    """
    true_values = {"1", "true", "yes", "on"}
    false_values = {"0", "false", "no", "off"}

    explicit = os.getenv("ENABLE_HYBRID")
    if explicit is not None and explicit.strip():
        normalized = explicit.strip().lower()
        if normalized not in true_values and normalized not in false_values:
            logger.warning(
                "ENABLE_HYBRID={!r} is not a recognized boolean; treating as false.",
                explicit,
            )
        resolved = normalized in true_values
        logger.info("Hybrid retrieval resolved to {} (explicit ENABLE_HYBRID={!r}).", resolved, explicit)
        return resolved

    provider = os.getenv("INFERENCE_PROVIDER", "ollama").strip().lower()
    has_explicit_sparse_base = bool(os.getenv("SPARSE_API_BASE", "").strip())
    resolved = provider == "vllm" or has_explicit_sparse_base
    if resolved:
        signal = "INFERENCE_PROVIDER=vllm" if provider == "vllm" else "SPARSE_API_BASE is explicitly set"
    else:
        signal = "INFERENCE_PROVIDER != vllm and SPARSE_API_BASE is unset"
    logger.info("Hybrid retrieval resolved to {} ({}).", resolved, signal)
    return resolved


@dataclass(frozen=True)
class NERConfig:
    """Dataclass for information extraction configuration."""

    enabled: bool
    max_chars: int
    max_workers: int


def load_ner_env(
    default_enabled: bool = True,
    default_max_chars: int = 1024,
    default_max_workers: int = 4,
) -> NERConfig:
    """Loads information extraction configuration from environment variables or defaults.

    Args:
        default_enabled (bool): Default value to enable NER extraction. Set to True to enable by default.
        default_max_chars (int): Default maximum characters for a processed chunk for NER extraction.
        default_max_workers (int): Default maximum worker threads for NER extraction.

    Returns:
        NERConfig: Dataclass containing NER configuration.
        - enabled (bool): Whether to run entity/relation extraction during ingestion.
        - max_chars (int): Maximum characters from each node to send to the extractor.
        - max_workers (int): Maximum number of worker threads for NER extraction.

    Raises:
        ValueError: If an unsupported NER engine is specified.
    """
    return NERConfig(
        enabled=str(os.getenv("NER_ENABLED", default_enabled)).lower() in {"true", "1", "yes"},
        max_chars=int(os.getenv("NER_MAX_CHARS", default_max_chars)),
        max_workers=int(os.getenv("NER_MAX_WORKERS", default_max_workers)),
    )


@dataclass(frozen=True)
class NERClientConfig:
    """Dataclass for the remote NER service HTTP client."""

    api_base: str
    api_key: str | None
    threshold: float
    timeout: float
    labels: list[str] | None = None


def load_ner_client_env(
    default_api_base: str = "http://vllm-router:4000",
    default_threshold: float = 0.3,
    default_timeout: float = 30.0,
) -> NERClientConfig:
    """Load the remote NER client configuration from the environment.

    The client POSTs to ``{api_base}/gliner`` with the GLiNER-native body
    shape ``{text, labels, threshold}``. The default ``api_base`` matches
    the LiteLLM router alias used by the full vllm-service stack; for the
    gliner-only deployment shape, override with
    ``NER_API_BASE=http://gliner-only:8000``.

    Args:
        default_api_base (str): Default base URL of the NER service.
        default_threshold (float): Default GLiNER confidence threshold.
        default_timeout (float): Default per-request HTTP timeout (seconds).

    Returns:
        NERClientConfig: Resolved configuration.

        - ``api_base``: Base URL; the client appends ``/gliner`` itself.
        - ``api_key``: Bearer token sent as ``Authorization: Bearer ...``
          when set; omitted entirely when ``None``. The gliner-only shape
          requires no auth (trust ``inference-net``); the full vllm-service
          shape requires the router's ``OPENAI_API_KEY`` master key —
          operators set ``NER_API_KEY=$OPENAI_API_KEY`` explicitly in that
          case to avoid hidden coupling between the two env vars.
        - ``threshold``: GLiNER confidence cutoff passed per request.
        - ``timeout``: Per-request HTTP timeout in seconds.
        - ``labels``: Candidate entity labels from ``NER_LABELS``, a
          comma-separated list in the style of ``no_proxy``
          (``person,loc,date,group``). ``None`` when the operator set
          nothing, which is what makes the caller fall back to
          :data:`docint.utils.ner_client.DEFAULT_NER_LABELS`. An empty or
          whitespace-only value resolves to ``None`` too: an empty label
          list is a perfectly valid GLiNER request that extracts nothing,
          so it must never reach the wire — turning extraction off is
          ``NER_ENABLED=false``. Labels pass through verbatim apart from
          surrounding whitespace, since GLiNER is zero-shot and echoes the
          label back as the entity type docint stores and displays.
    """
    raw_key = os.getenv("NER_API_KEY")
    api_key = raw_key.strip() if raw_key and raw_key.strip() else None
    labels = [label for label in (raw.strip() for raw in os.getenv("NER_LABELS", "").split(",")) if label]
    return NERClientConfig(
        api_base=os.getenv("NER_API_BASE", default_api_base).rstrip("/"),
        api_key=api_key,
        threshold=float(os.getenv("NER_THRESHOLD", default_threshold)),
        timeout=float(os.getenv("NER_TIMEOUT", default_timeout)),
        labels=labels or None,
    )


@dataclass(frozen=True)
class NextextConfig:
    """Remote Nextext media-processing client + keyframe-sampling configuration."""

    api_base: str
    api_key: str | None
    timeout: float
    poll_interval: float
    poll_max_seconds: float
    enabled: bool
    keyframes_per_minute: int
    keyframes_max: int
    keyframe_dedup_cosine: float
    nextext_max_concurrency: int
    auth_header: str = "X-Auth-User"
    identity: str = "docint"


def load_nextext_env(
    default_api_base: str = "",
    default_timeout: float = 30.0,
    default_poll_interval: float = 2.0,
    default_poll_max_seconds: float = 1800.0,
    default_keyframes_per_minute: int = 4,
    default_keyframes_max: int = 20,
    default_keyframe_dedup_cosine: float = 0.95,
    default_nextext_max_concurrency: int = 4,
) -> NextextConfig:
    """Load Nextext client + keyframe settings from the environment.

    docint forwards video/audio to Nextext, which returns a ``docint.jsonl``
    transcript and a ``keyframes.zip`` artifact. The two sampling knobs ride
    along as Nextext job options; the cosine threshold is applied docint-side.
    The client is disabled unless ``NEXTEXT_API_BASE`` is set, so non-social
    dev hosts skip video/audio rows rather than erroring.

    docint calls Nextext's backend directly rather than through the edge
    gateway, so it cannot present the gateway's edge secret and
    authenticates as a service instead: ``NEXTEXT_API_KEY`` is sent as
    ``Authorization: Bearer <key>`` and must equal the token Nextext's
    ``NEXTEXT_SERVICE_TOKENS`` lists for docint (``docint=<token>``).
    Nextext then identifies the caller as ``service:<entry name>``. Without a
    valid token, Nextext reads its trusted header (``NEXTEXT_AUTH_HEADER``,
    default ``X-Auth-User``) only while its own ``NEXTEXT_EDGE_SECRET`` is
    unset, and otherwise falls back to its ``NEXTEXT_DEFAULT_IDENTITY``, else
    answers 401. For that case docint still sends ``{auth_header}: {identity}``
    on every request (``NEXTEXT_AUTH_HEADER`` / ``NEXTEXT_IDENTITY``, defaults
    ``X-Auth-User`` / ``docint``). Set ``NEXTEXT_IDENTITY`` to empty to
    suppress the header and rely on Nextext's server-side default identity
    instead.

    Args:
        default_api_base (str): Fallback base URL (empty ⇒ disabled).
        default_timeout (float): Per-request HTTP timeout (seconds).
        default_poll_interval (float): Delay between job status polls (seconds).
        default_poll_max_seconds (float): Max wall-clock to await a job (seconds).
        default_keyframes_per_minute (int): Frame sampling rate forwarded to Nextext.
        default_keyframes_max (int): Hard candidate-frame ceiling forwarded to Nextext.
        default_keyframe_dedup_cosine (float): Drop a frame whose cosine similarity
            to a kept frame is >= this value. Must be within [0, 1].
        default_nextext_max_concurrency (int): Default ceiling on how many
            video/audio clips are submitted to Nextext in parallel per ingest
            batch (floored at 1).

    Returns:
        NextextConfig: Resolved configuration.

    Raises:
        ValueError: If ``KEYFRAME_DEDUP_COSINE`` is not within [0, 1].
    """
    raw_base = os.getenv("NEXTEXT_API_BASE", default_api_base).strip()
    raw_key = os.getenv("NEXTEXT_API_KEY")
    api_key = raw_key.strip() if raw_key and raw_key.strip() else None
    cosine = float(os.getenv("KEYFRAME_DEDUP_COSINE", default_keyframe_dedup_cosine))
    if not (0.0 <= cosine <= 1.0):
        raise ValueError(f"KEYFRAME_DEDUP_COSINE={cosine!r} is out of range — must be within [0, 1].")
    return NextextConfig(
        api_base=raw_base.rstrip("/"),
        api_key=api_key,
        timeout=float(os.getenv("NEXTEXT_TIMEOUT", default_timeout)),
        poll_interval=float(os.getenv("NEXTEXT_POLL_INTERVAL", default_poll_interval)),
        poll_max_seconds=float(os.getenv("NEXTEXT_POLL_MAX_SECONDS", default_poll_max_seconds)),
        enabled=bool(raw_base),
        keyframes_per_minute=int(os.getenv("KEYFRAMES_PER_MINUTE", default_keyframes_per_minute)),
        keyframes_max=int(os.getenv("KEYFRAMES_MAX", default_keyframes_max)),
        keyframe_dedup_cosine=cosine,
        nextext_max_concurrency=max(1, int(os.getenv("NEXTEXT_MAX_CONCURRENCY", default_nextext_max_concurrency))),
        auth_header=os.getenv("NEXTEXT_AUTH_HEADER", "X-Auth-User").strip() or "X-Auth-User",
        identity=os.getenv("NEXTEXT_IDENTITY", "docint").strip(),
    )


#: Shortest ``WORKBENCH_API_KEY`` accepted. workbench refuses a shorter key too.
WORKBENCH_KEY_MIN_LENGTH = 32


@dataclass(frozen=True)
class WorkbenchClientConfig:
    """Client settings for workbench's MCP door (the chat agent's ``run_python`` tool)."""

    api_base: str
    timeout: float
    # Kept out of the repr so logging the config can never print the key.
    api_key: str | None = field(default=None, repr=False)

    @property
    def enabled(self) -> bool:
        """Whether the tool can be offered at all: both the key and the base are set."""
        return bool(self.api_key) and bool(self.api_base)


def load_workbench_env(
    default_api_base: str = "",
    default_timeout: float = 75.0,
) -> WorkbenchClientConfig:
    """Load the workbench client settings from the environment.

    The chat agent's ``run_python`` tool hands a turn's evidence to workbench's
    MCP door. docint calls workbench directly on ``workbench-net`` and
    authenticates as a service: ``WORKBENCH_API_KEY`` is sent as
    ``Authorization: Bearer <key>`` and is the same value as
    ``DOCINT_WORKBENCH_KEY`` in workbench's ``.env``. A blank variable counts as
    unset, and the key doubles as the off switch: without one the tool is never
    offered, and docint works as it did before workbench existed.

    Args:
        default_api_base (str): Base URL used while ``WORKBENCH_API_BASE`` is
            unset or blank (empty ⇒ the tool is off). docker/compose.yaml
            supplies ``http://workbench-api:8000``.
        default_timeout (float): Seconds one call may take, used while
            ``WORKBENCH_TIMEOUT`` is unset or blank.

    Returns:
        WorkbenchClientConfig: Resolved configuration.
        - api_base (str): The base URL without a trailing ``/``, or ``""``.
        - timeout (float): Seconds one call may take, positive and finite.
        - api_key (str | None): The shared key, or ``None`` when unset or blank.
        - enabled (bool): ``True`` when both the key and the base are set.

    Raises:
        ValueError: If ``WORKBENCH_API_KEY`` is set but shorter than
            ``WORKBENCH_KEY_MIN_LENGTH`` characters, or ``WORKBENCH_TIMEOUT`` is
            not a positive, finite number. The message names the variable and
            never its value.
    """
    raw_key = os.getenv("WORKBENCH_API_KEY")
    api_key = raw_key.strip() if raw_key and raw_key.strip() else None
    if api_key is not None and len(api_key) < WORKBENCH_KEY_MIN_LENGTH:
        raise ValueError(
            f"WORKBENCH_API_KEY is shorter than {WORKBENCH_KEY_MIN_LENGTH} characters. Use the same value as "
            "DOCINT_WORKBENCH_KEY in workbench's .env (`make env` fills it in), or leave it unset to switch "
            "the run_python tool off."
        )

    raw_base = os.getenv("WORKBENCH_API_BASE")
    api_base = (raw_base if raw_base and raw_base.strip() else default_api_base).strip().rstrip("/")

    raw_timeout = os.getenv("WORKBENCH_TIMEOUT")
    if raw_timeout is not None and raw_timeout.strip():
        try:
            timeout = float(raw_timeout)
        except ValueError:
            raise ValueError("WORKBENCH_TIMEOUT must be a number of seconds.") from None
    else:
        timeout = float(default_timeout)
    if not (math.isfinite(timeout) and timeout > 0):
        raise ValueError("WORKBENCH_TIMEOUT must be a positive, finite number of seconds.")

    return WorkbenchClientConfig(api_base=api_base, timeout=timeout, api_key=api_key)


@dataclass(frozen=True)
class ResolutionConfig:
    """Dataclass for entity-resolution clustering parameters.

    Tuned through the ``RES_*`` env vars. Consumed by the batch ``resolve`` step
    (see :mod:`docint.core.entities.resolution`) that merges
    semantically-equivalent named entities into durable canonical records
    before they surface in the NER analytics views.
    """

    embed_cluster_threshold: float
    llm_tiebreak_enabled: bool
    case_normalize: bool
    vector_k: int
    batch_size: int = 50
    auto_resolve: bool = True


def load_resolution_env(
    default_embed_cluster_threshold: float = 0.86,
    default_llm_tiebreak_enabled: bool = True,
    default_case_normalize: bool = True,
    default_vector_k: int = 5,
    default_batch_size: int = 50,
    default_auto_resolve: bool = True,
) -> ResolutionConfig:
    """Load entity-resolution configuration from environment variables.

    Args:
        default_embed_cluster_threshold (float): Minimum cosine similarity
            for a stored entity to count as a merge candidate.
        default_llm_tiebreak_enabled (bool): Whether to ask the chat LLM to
            disambiguate when more than one candidate clears the threshold.
        default_case_normalize (bool): Whether surface forms are casefolded
            before the in-run clustering cache key is built.
        default_vector_k (int): Number of nearest candidates fetched from the
            entity vector index per surface form.
        default_batch_size (int): Embed/resolve batch size used when neither
            ``RES_BATCH_SIZE`` nor ``INGESTION_BATCH_SIZE`` is set.
        default_auto_resolve (bool): Whether resolution runs as a stage inside
            the ingest job rather than only on demand.

    Returns:
        ResolutionConfig: Resolved configuration.

        - ``embed_cluster_threshold`` (float): Cosine cutoff in ``[0, 1]``.
        - ``llm_tiebreak_enabled`` (bool): LLM tie-break toggle.
        - ``case_normalize`` (bool): Casefold toggle for the in-run cache key.
        - ``vector_k`` (int): Candidate fan-out per surface form.

    Raises:
        ValueError: When ``RES_EMBED_THRESHOLD`` is not a float in ``[0, 1]``
            or ``RES_VECTOR_K`` is not an integer in ``[1, 100]``.
    """
    raw_threshold = os.getenv("RES_EMBED_THRESHOLD")
    if raw_threshold is not None and raw_threshold.strip():
        try:
            embed_cluster_threshold = float(raw_threshold)
        except ValueError as exc:
            raise ValueError(f"RES_EMBED_THRESHOLD must be a float, got {raw_threshold!r}") from exc
    else:
        embed_cluster_threshold = float(default_embed_cluster_threshold)
    if not (0.0 <= embed_cluster_threshold <= 1.0):
        raise ValueError(f"RES_EMBED_THRESHOLD={embed_cluster_threshold!r} is out of range — must be within [0, 1].")

    raw_vector_k = os.getenv("RES_VECTOR_K")
    if raw_vector_k is not None and raw_vector_k.strip():
        try:
            vector_k = int(raw_vector_k)
        except ValueError as exc:
            raise ValueError(f"RES_VECTOR_K must be an integer, got {raw_vector_k!r}") from exc
    else:
        vector_k = int(default_vector_k)
    if not (1 <= vector_k <= 100):
        raise ValueError(f"RES_VECTOR_K={vector_k!r} is out of range — must be between 1 and 100.")

    raw_batch = os.getenv("RES_BATCH_SIZE")
    if raw_batch is not None and raw_batch.strip():
        try:
            batch_size = int(raw_batch)
        except ValueError as exc:
            raise ValueError(f"RES_BATCH_SIZE must be an integer, got {raw_batch!r}") from exc
    else:
        # Resolution streams at the same cadence as streamed ingestion unless
        # explicitly overridden.
        batch_size = int(os.getenv("INGESTION_BATCH_SIZE", default_batch_size))
    if batch_size < 1:
        raise ValueError(f"RES_BATCH_SIZE={batch_size!r} is out of range — must be >= 1.")

    return ResolutionConfig(
        embed_cluster_threshold=embed_cluster_threshold,
        llm_tiebreak_enabled=str(os.getenv("RES_LLM_TIEBREAK", default_llm_tiebreak_enabled)).lower()
        in {"true", "1", "yes"},
        case_normalize=str(os.getenv("RES_CASE_NORMALIZE", default_case_normalize)).lower() in {"true", "1", "yes"},
        vector_k=vector_k,
        batch_size=batch_size,
        auto_resolve=str(os.getenv("RES_AUTO_RESOLVE", default_auto_resolve)).lower() in {"true", "1", "yes"},
    )


@dataclass(frozen=True)
class CLIPClientConfig:
    """Dataclass for the remote CLIP image+text embedding service HTTP client."""

    api_base: str
    api_key: str | None
    timeout: float


def load_clip_client_env(
    default_api_base: str = "http://vllm-router:4000",
    default_timeout: float = 30.0,
) -> "CLIPClientConfig":
    """Load the remote CLIP client configuration from the environment.

    docint reaches CLIP over HTTP. The client POSTs to
    ``{api_base}/clip/embed_image`` (multipart or JSON-base64) and
    ``{api_base}/clip/embed_text``, and GETs ``{api_base}/clip/dimension``
    at startup to probe the projection size. The default ``api_base``
    matches the LiteLLM router alias used by the full vllm-service
    stack; for the clip-only deployment shape, override with
    ``CLIP_API_BASE=http://clip-only:8000``.

    Args:
        default_api_base: Fallback base URL when ``CLIP_API_BASE`` is
            unset. Typically the full-stack vllm-router alias.
        default_timeout: Fallback request timeout in seconds.

    Returns:
        CLIPClientConfig: Resolved configuration.

        - ``api_base``: Base URL; the client appends ``/clip/*`` itself.
        - ``api_key``: Bearer token sent as ``Authorization: Bearer ...``
          when set; omitted when ``None``. The clip-only shape requires
          no auth (trust ``inference-net``); the full vllm-service shape
          requires the router's ``OPENAI_API_KEY`` master key —
          operators set ``CLIP_API_KEY=$OPENAI_API_KEY`` explicitly.
        - ``timeout``: Per-request HTTP timeout in seconds.
    """
    raw_key = os.getenv("CLIP_API_KEY")
    api_key = raw_key.strip() if raw_key and raw_key.strip() else None
    return CLIPClientConfig(
        api_base=os.getenv("CLIP_API_BASE", default_api_base).rstrip("/"),
        api_key=api_key,
        timeout=float(os.getenv("CLIP_TIMEOUT", default_timeout)),
    )


@dataclass(frozen=True)
class OcrClientConfig:
    """Dataclass for the remote document OCR / layout VLM (the ``ocr`` backend)."""

    api_base: str
    api_key: str | None
    model: str
    timeout: float

    @property
    def enabled(self) -> bool:
        """Whether a document OCR model is configured at all."""
        return bool(self.model.strip())


def load_ocr_client_env(
    default_api_base: str,
    default_api_key: str | None,
    default_timeout: float,
) -> "OcrClientConfig":
    """Load the document OCR / layout VLM endpoint settings.

    ``OCR_MODEL`` names the model served by vllm-service's ``ocr`` backend
    (default there: ``dots-studio/dots.mocr``); when it is unset the layout-OCR
    lane is off and scanned pages go through the general vision model as
    before. ``OCR_API_BASE`` / ``OCR_API_KEY`` / ``OCR_TIMEOUT`` inherit the
    shared OpenAI-compatible endpoint, like every other ``*_API_BASE`` knob.

    Args:
        default_api_base (str): Fallback endpoint (the shared OpenAI-compatible base).
        default_api_key (str | None): Fallback API key.
        default_timeout (float): Fallback per-request timeout in seconds.

    Returns:
        OcrClientConfig: The resolved client configuration.
    """
    raw_key = os.getenv("OCR_API_KEY")
    if raw_key is not None and raw_key.strip():
        api_key: str | None = raw_key.strip()
    elif default_api_key and default_api_key.strip():
        api_key = default_api_key.strip()
    else:
        api_key = None
    return OcrClientConfig(
        api_base=os.getenv("OCR_API_BASE", default_api_base).rstrip("/"),
        api_key=api_key,
        model=os.getenv("OCR_MODEL", "").strip(),
        timeout=float(os.getenv("OCR_TIMEOUT", default_timeout)),
    )


@dataclass(frozen=True)
class RerankClientConfig:
    """Dataclass for the remote rerank service HTTP client."""

    api_base: str
    api_key: str | None
    timeout: float


def load_rerank_client_env(
    default_api_base: str,
    default_api_key: str | None,
    default_timeout: float,
) -> "RerankClientConfig":
    """Load the remote rerank client configuration from the environment.

    docint always reaches rerank over HTTP. The client POSTs to
    ``{api_base}/rerank`` with a Jina-shape body
    ``{model, query, documents, top_n}``. Defaults mirror the OpenAI
    client settings — the full vllm-service router exposes
    ``/v1/rerank`` as a LiteLLM pass-through against the same base. For
    the rerank-only deployment shape (CPU container hosted by
    vllm-service), override with ``RERANK_API_BASE=http://rerank-cpu:8000``.

    Args:
        default_api_base (str): Fallback base URL when ``RERANK_API_BASE`` is
            unset. Typically the active ``OPENAI_API_BASE``.
        default_api_key (str | None): Fallback Bearer token when
            ``RERANK_API_KEY`` is unset. ``None`` (or empty) disables auth.
        default_timeout (float): Fallback request timeout in seconds.

    Returns:
        RerankClientConfig: Resolved configuration.

        - ``api_base``: Base URL; the postprocessor appends ``/rerank``
          itself.
        - ``api_key``: Bearer token sent as ``Authorization: Bearer ...``
          when set; omitted entirely when ``None``. The rerank-only shape
          requires no auth (trust ``inference-net``); the full vllm-service
          router requires the master key — operators leave the env unset
          to inherit ``default_api_key``, or set ``RERANK_API_KEY``
          explicitly.
        - ``timeout``: Per-request HTTP timeout in seconds.
    """
    raw_key = os.getenv("RERANK_API_KEY")
    if raw_key is not None and raw_key.strip():
        api_key: str | None = raw_key.strip()
    elif default_api_key and default_api_key.strip():
        api_key = default_api_key.strip()
    else:
        api_key = None
    return RerankClientConfig(
        api_base=os.getenv("RERANK_API_BASE", default_api_base).rstrip("/"),
        api_key=api_key,
        timeout=float(os.getenv("RERANK_TIMEOUT", default_timeout)),
    )


@dataclass(frozen=True)
class SparseClientConfig:
    """Dataclass for the remote sparse-encoder HTTP client."""

    api_base: str
    api_key: str | None
    timeout: float


def load_sparse_client_env(
    default_api_base: str,
    default_api_key: str | None,
    default_timeout: float,
) -> "SparseClientConfig":
    """Load the remote sparse-encoder client configuration.

    docint reaches sparse embedding over HTTP on every provider. The
    client POSTs to ``{api_base}/pooling`` (``task=token_classify``) and
    ``{api_base}/tokenize``. Defaults mirror the OpenAI client settings —
    the full vllm-service router exposes both as LiteLLM pass-throughs
    against the same base. For the embed-only deployment shape (CPU
    container hosted by vllm-service), override with
    ``SPARSE_API_BASE=http://embed-only:8000``.

    Args:
        default_api_base (str): Fallback base URL when ``SPARSE_API_BASE``
            is unset. Typically the active ``OPENAI_API_BASE``.
        default_api_key (str | None): Fallback Bearer token when
            ``SPARSE_API_KEY`` is unset. ``None`` (or empty) disables auth.
        default_timeout (float): Fallback request timeout in seconds.

    Returns:
        SparseClientConfig: Resolved configuration.

        - ``api_base``: Base URL; the encoder appends ``/pooling`` and
          ``/tokenize`` itself.
        - ``api_key``: Bearer token sent as ``Authorization: Bearer ...``
          when set; omitted entirely when ``None``. The embed-only shape
          requires no auth (trust ``inference-net``); the full router
          requires the master key.
        - ``timeout``: Per-request HTTP timeout in seconds.
    """
    raw_key = os.getenv("SPARSE_API_KEY")
    if raw_key is not None and raw_key.strip():
        api_key: str | None = raw_key.strip()
    elif default_api_key and default_api_key.strip():
        api_key = default_api_key.strip()
    else:
        api_key = None
    return SparseClientConfig(
        api_base=os.getenv("SPARSE_API_BASE", default_api_base).rstrip("/"),
        api_key=api_key,
        timeout=float(os.getenv("SPARSE_TIMEOUT", default_timeout)),
    )


@dataclass(frozen=True)
class EmbedClientConfig:
    """Dataclass for the remote dense-embedding HTTP client."""

    api_base: str
    api_key: str | None


def load_embed_client_env(
    default_api_base: str,
    default_api_key: str | None,
) -> "EmbedClientConfig":
    """Load the remote dense-embedding client configuration.

    Dense embeddings go through an OpenAI-compatible endpoint. Defaults
    mirror the OpenAI client settings, so the full vllm-service router
    needs no configuration. A CPU dev host points this at the
    ``embed-only`` container, which serves dense from the same bge-m3
    instance it uses for sparse — avoiding a second copy of the model
    alongside Ollama.

    The value is consumed by the OpenAI SDK, which appends
    ``/embeddings`` to it, so it is expected to end in ``/v1``; only a
    trailing slash is stripped.

    There is deliberately no ``timeout`` field here: the embedding
    request timeout is controlled by the pre-existing
    ``EMBED_TIMEOUT_SECONDS`` (see ``EmbeddingConfig.timeout_seconds``),
    not by this client config. Do not add a same-named timeout variable
    to this function — it would silently shadow the one already wired
    up.

    Args:
        default_api_base (str): Fallback base URL when ``EMBED_API_BASE``
            is unset. Typically the active ``OPENAI_API_BASE``.
        default_api_key (str | None): Fallback Bearer token when
            ``EMBED_API_KEY`` is unset. ``None`` (or empty) disables auth.

    Returns:
        EmbedClientConfig: Resolved configuration.
    """
    raw_key = os.getenv("EMBED_API_KEY")
    if raw_key is not None and raw_key.strip():
        api_key: str | None = raw_key.strip()
    elif default_api_key and default_api_key.strip():
        api_key = default_api_key.strip()
    else:
        api_key = None
    return EmbedClientConfig(
        api_base=os.getenv("EMBED_API_BASE", default_api_base).rstrip("/"),
        api_key=api_key,
    )


@dataclass(frozen=True)
class OpenAIConfig:
    """Dataclass for OpenAI-compatible API configuration."""

    api_base: str
    api_key: str
    ctx_window: int
    dimensions: int | None
    max_retries: int
    num_output: int
    inference_provider: str
    reuse_client: bool
    seed: int
    temperature: float
    thinking_effort: Literal["none", "minimal", "low", "medium", "high", "xhigh"]
    thinking_enabled: bool
    timeout: float
    top_p: float


def load_openai_env(
    default_api_base: str = "http://localhost:11434/v1",
    default_api_key: str = "sk-no-key-required",
    default_ctx_window: int = 4096,
    default_dimensions: int | None = None,
    default_max_retries: int = 2,
    default_num_output: int = 256,
    default_inference_provider: Literal["ollama", "openai", "vllm"] = "ollama",
    default_reuse_client: bool = False,
    default_seed: int = 42,
    default_temperature: float = 0.0,
    default_thinking_effort: Literal["none", "minimal", "low", "medium", "high", "xhigh"] = "medium",
    default_thinking_enabled: bool = False,
    default_timeout: float = 300.0,
    default_top_p: float = 0.1,
) -> OpenAIConfig:
    """Loads OpenAI configuration from environment variables or defaults.

    Args:
        default_api_base (str): Default OpenAI API base URL.
        default_api_key (str): Default OpenAI API key.
        default_ctx_window (int): Default context window size for models that support it.
        default_dimensions (int | None): Optional embedding dimensions override for
            models that support reduced-dimension output.
        default_max_retries (int): Default number of retries.
        default_num_output (int): Default number of tokens reserved for the
            model response by the prompt helper.  Matches the llama_index
            ``LLMMetadata`` default (256).
        default_inference_provider (Literal['ollama', 'openai', 'vllm']): Default inference
            server type. Default "ollama".
        default_reuse_client (bool): Reuse the OpenAI client across calls. Default False.
        default_seed (int): Default random seed for reproducibility.
        default_temperature (float): Default temperature for text generation.
        default_thinking_effort (Literal['none', 'minimal', 'low', 'medium', 'high', 'xhigh']):
            Default reasoning effort to request when thinking is enabled.
        default_thinking_enabled (bool): Whether OpenAI reasoning/thinking is enabled.
        default_timeout (float): Default timeout in seconds.
        default_top_p (float): Default top_p for nucleus sampling.

    Returns:
        OpenAIConfig: Dataclass containing OpenAI configuration.
        - api_base (str): The OpenAI API base URL.
        - api_key (str): The OpenAI API key.
        - ctx_window (int): The context window size for models that support it.
        - dimensions (int | None): Optional embedding dimensions override for
            embedding models.
        - max_retries (int): The number of retries for API calls.
        - num_output (int): Tokens reserved for the model response.
        - inference_provider (Literal["ollama", "openai", "vllm"]): The inference server type.
        - reuse_client (bool): Whether to reuse the OpenAI client across calls.
        - seed (int): Random seed for reproducibility.
        - temperature (float): Temperature for text generation.
        - thinking_effort (Literal["none", "minimal", "low", "medium", "high", "xhigh"]):
          Reasoning effort requested for OpenAI chat completions when thinking is enabled.
        - thinking_enabled (bool): Whether OpenAI reasoning/thinking is enabled.
        - timeout (float): Timeout in seconds for API calls.
        - top_p (float): Top_p for nucleus sampling.

    Raises:
        ValueError: If an unsupported inference server is specified.
    """
    inference_provider = os.getenv("INFERENCE_PROVIDER", default_inference_provider).lower()
    if inference_provider not in {
        "ollama",
        "openai",
        "vllm",
    }:
        raise ValueError(
            f"Unsupported inference server: {inference_provider}. Supported options are: 'ollama', 'openai', 'vllm'."
        )

    raw_dimensions = os.getenv("OPENAI_DIMENSIONS")
    dimensions = default_dimensions if raw_dimensions is None or not raw_dimensions.strip() else int(raw_dimensions)

    thinking_effort = os.getenv("OPENAI_THINKING_EFFORT", default_thinking_effort).lower()
    allowed_thinking_efforts = {
        "none",
        "minimal",
        "low",
        "medium",
        "high",
        "xhigh",
    }
    if thinking_effort not in allowed_thinking_efforts:
        thinking_effort = default_thinking_effort

    raw_ctx_window = os.getenv("OPENAI_CTX_WINDOW")
    ctx_window = default_ctx_window
    if raw_ctx_window is not None and raw_ctx_window.strip():
        ctx_window = int(raw_ctx_window)
    elif inference_provider == "vllm":
        raw_chat_max_model_len = os.getenv("CHAT_MAX_MODEL_LEN")
        if raw_chat_max_model_len is not None and raw_chat_max_model_len.strip():
            ctx_window = int(raw_chat_max_model_len)
        else:
            ctx_window = max(default_ctx_window, 8192)

    raw_num_output = os.getenv("OPENAI_NUM_OUTPUT")
    num_output = int(raw_num_output) if raw_num_output is not None and raw_num_output.strip() else default_num_output

    return OpenAIConfig(
        api_base=os.getenv("OPENAI_API_BASE", default_api_base),
        api_key=os.getenv("OPENAI_API_KEY", default_api_key),
        ctx_window=ctx_window,
        dimensions=dimensions,
        max_retries=int(os.getenv("OPENAI_MAX_RETRIES", default_max_retries)),
        num_output=num_output,
        inference_provider=inference_provider,
        reuse_client=str(os.getenv("OPENAI_REUSE_CLIENT", default_reuse_client)).lower() in {"true", "1", "yes"},
        seed=int(os.getenv("OPENAI_SEED", default_seed)),
        temperature=float(os.getenv("OPENAI_TEMPERATURE", default_temperature)),
        thinking_effort=cast(
            Literal["none", "minimal", "low", "medium", "high", "xhigh"],
            thinking_effort,
        ),
        thinking_enabled=str(os.getenv("OPENAI_ENABLE_THINKING", default_thinking_enabled)).lower()
        in {"true", "1", "yes"},
        timeout=float(os.getenv("OPENAI_TIMEOUT", default_timeout)),
        top_p=float(os.getenv("OPENAI_TOP_P", default_top_p)),
    )


@dataclass(frozen=True)
class PathConfig:
    """Dataclass for path configuration."""

    artifacts: Path
    data: Path
    docint_home_dir: Path
    queries: Path
    results: Path
    prompts: Path
    qdrant_sources: Path
    hf_hub_cache: Path
    extracts: Path
    report_pdfs: Path
    topics: Path


def load_path_env() -> PathConfig:
    """Loads path configuration from environment variables or defaults.

    Returns:
        PathConfig: Dataclass containing path configuration.
        - artifacts (Path): Root directory for pipeline processing artifacts.
        - docint_home_dir (Path): Root home directory for docint, used as the base for other
            default paths. Defaults to ~/docint.
        - data (Path): Path to the data directory.
        - queries (Path): Path to the queries file.
        - results (Path): Path to the results directory.
        - prompts (Path): Path to the prompts directory.
        - qdrant_sources (Path): Path to the Qdrant sources directory.
        - hf_hub_cache (Path): Path to the Hugging Face Hub cache directory.
        - extracts (Path): Directory holding rendered collection extracts.
        - report_pdfs (Path): Directory holding each report's newest rendered PDF.
            Scratch space by default: a PDF can always be rendered again.
        - topics (Path): Directory holding each collection's topic runs.

    Raises:
        ValueError: When ``TOPICS_DIR`` lies inside ``QDRANT_SRC_DIR`` or
            ``PIPELINE_ARTIFACTS_DIR``, both of which docint walks.
    """
    home_dir: Path = Path.home()
    docint_home_dir: Path = home_dir / "docint"
    default_data_dir: Path = docint_home_dir / "data"
    default_query_dir: Path = docint_home_dir / "queries.txt"
    default_results_dir: Path = docint_home_dir / "results"
    default_model_cache: Path = home_dir / ".cache"
    default_hf_hub_cache: Path = default_model_cache / "huggingface" / "hub"

    utils_dir: Path = Path(__file__).parent.resolve()
    default_prompts_dir: Path = utils_dir / "prompts"

    default_qdrant_sources: Path = docint_home_dir / "qdrant_sources"
    default_artifacts_dir: Path = docint_home_dir / "artifacts"
    default_extracts_dir: Path = docint_home_dir / "extracts"

    artifacts = Path(os.getenv("PIPELINE_ARTIFACTS_DIR", default_artifacts_dir)).expanduser()
    qdrant_sources = Path(os.getenv("QDRANT_SRC_DIR", default_qdrant_sources)).expanduser()
    topics = Path(os.getenv("TOPICS_DIR", docint_home_dir / "topics")).expanduser()
    for walked_name, walked in (("QDRANT_SRC_DIR", qdrant_sources), ("PIPELINE_ARTIFACTS_DIR", artifacts)):
        if Path(os.path.realpath(topics)).is_relative_to(os.path.realpath(walked)):
            raise ValueError(
                f"TOPICS_DIR={topics} lies inside {walked_name}={walked}, "
                "which docint walks; move TOPICS_DIR outside it."
            )

    return PathConfig(
        artifacts=artifacts,
        data=Path(os.getenv("DATA_PATH", default_data_dir)).expanduser(),
        docint_home_dir=docint_home_dir,
        queries=Path(os.getenv("QUERIES_PATH", default_query_dir)).expanduser(),
        results=Path(os.getenv("RESULTS_PATH", default_results_dir)).expanduser(),
        prompts=default_prompts_dir,
        qdrant_sources=qdrant_sources,
        hf_hub_cache=Path(os.getenv("HF_HUB_CACHE", default_hf_hub_cache)).expanduser(),
        extracts=Path(os.getenv("EXTRACT_DIR", default_extracts_dir)).expanduser(),
        report_pdfs=Path(os.getenv("REPORT_PDF_DIR", Path(tempfile.gettempdir()) / "docint-report-pdfs")).expanduser(),
        topics=topics,
    )


@dataclass(frozen=True)
class PipelineConfig:
    """Configuration for the document processing pipeline."""

    text_coverage_threshold: float
    pipeline_version: str
    artifacts_dir: str
    max_retries: int
    force_reprocess: bool
    # The OCR lane: pages with no text of their own are read by the OCR model
    # (docint/core/ocr). One engine serves both the pages and the table
    # regions below, so these are its settings, not a per-caller set.
    enable_ocr: bool
    ocr_timeout: float
    ocr_max_retries: int
    ocr_max_image_dimension: int
    ocr_max_tokens: int
    # Pixel budget for a page sent to the OCR model. Must not *exceed* the
    # server's own cap (vllm-service ``OCR_MM_PROCESSOR_KWARGS``): a layout
    # model that resizes the render itself reports coordinates against an
    # image the caller never saw. Below the cap is merely a smaller page, so
    # the shipped default is the cap — 28*28*2560, the vision tower's own.
    ocr_max_pixels: int = 2_007_040
    # Re-read tables whose structure geometry could not recover. Regions are
    # rendered larger than pages: a table's digits must stay legible.
    enable_table_ocr: bool = True
    table_ocr_max_image_dimension: int = 1536


# 2.0.0: PDF chunking unified onto the hierarchical SentenceSplitter
# (section-grouped coarse parents + sentence-clean fine children),
# replacing the bespoke char-overlap chunker. Bumped so cached PDF
# artifacts (chunks.jsonl) from the old chunker are regenerated.
# 3.0.0: PDF backbone moved from pypdf heuristics to docling-parse
# geometry (XY-cut reading order, font-based TITLE/HEADER blocks, per-column
# TEXT blocks, tight table/figure boxes). Bumped so cached artifacts from
# the pypdf backbone are regenerated.
# 3.1.0: table blocks carry a reconstructed cell grid and read row-major,
# page furniture (running head / footer / page number / margin stamp) is kept
# out of body text, and words split by a line-break hyphen are rejoined.
# 3.2.0: table blocks whose structure geometry could not recover are sent to
# the vision endpoint, which sees spanning headers that the cell positions
# cannot express.
# 3.3.0: the text inside plotted figures (token axes, word clouds) is
# FIGURE_TEXT and stays out of chunk text; on a real paper those bags of
# tokens out-ranked the correct passage in the sparse lane.
# 3.4.0: pages that need OCR go through the document OCR / layout model when
# one is configured (OCR_MODEL), yielding real layout blocks - headings,
# tables with cells, figures, furniture - instead of one plain-text blob.
PIPELINE_VERSION = "3.4.0"


def load_pipeline_config(
    default_text_coverage_threshold: float = 0.01,
    default_pipeline_version: str = PIPELINE_VERSION,
    default_artifacts_dir: str | None = None,
    default_max_retries: int = 2,
    default_force_reprocess: bool = False,
    default_enable_ocr: bool = True,
    default_ocr_timeout: float | None = None,
    default_ocr_max_retries: int = 1,
    default_ocr_max_image_dimension: int = 1024,
    default_ocr_max_tokens: int = 4096,
    default_ocr_max_pixels: int = 2_007_040,
    default_enable_table_ocr: bool = True,
    default_table_ocr_max_image_dimension: int = 1536,
) -> PipelineConfig:
    """Build a ``PipelineConfig`` from environment variables with sensible defaults.

    Args:
        default_text_coverage_threshold (float): Default characters-per-area threshold for OCR
            classification.
        default_pipeline_version (str): Default pipeline version string.
        default_artifacts_dir (str | None): Default root directory for artifacts. If None, uses
            the value from ``load_path_env().artifacts``.
        default_max_retries (int): Default maximum retry attempts per page stage.
        default_force_reprocess (bool): Default flag to force reprocessing of pages.
        default_enable_ocr (bool): Default flag for the OCR lane — pages that need OCR are
            read by the OCR model (``OCR_MODEL``, else the general vision model).
        default_ocr_timeout (float | None): Default per-request timeout in seconds. ``None``
            inherits ``OPENAI_TIMEOUT``: an OCR model is far slower than a chat one, and a
            text-sized budget reads as an endpoint fault when it is only a slow page.
        default_ocr_max_retries (int): Default SDK retries per call.
        default_ocr_max_image_dimension (int): Default longest side of an image sent to a model
            that reads text only.
        default_ocr_max_tokens (int): Default maximum tokens the model may generate per call.
        default_ocr_max_pixels (int): Default pixel budget of a page rendered for a layout model.
            Must not exceed the server's own cap (vllm-service ``OCR_MM_PROCESSOR_KWARGS``
            max_pixels): the model returns boxes in the frame of the image it actually saw.
            Defaults to that cap's own default, ``28*28*2560``.
        default_enable_table_ocr (bool): Default flag for re-reading tables whose structure the
            geometric pass could not recover.
        default_table_ocr_max_image_dimension (int): Default longest side of a rendered table
            region — larger than a page's, since a table's digits must stay legible.

    Returns:
        PipelineConfig: A fully-initialised ``PipelineConfig``.
        - text_coverage_threshold (float): Characters-per-area threshold for OCR classification.
        - pipeline_version (str): Semver string identifying the pipeline logic version.
        - artifacts_dir (str): Root directory for artifact output.
        - max_retries (int): Maximum retry attempts per stage on a given page.
        - force_reprocess (bool): When True, ignore existing artifacts and reprocess.
        - enable_ocr (bool): When True, pages with no text layer are read by the OCR model.
        - ocr_timeout (float): Per-request timeout in seconds for OCR calls. Defaults to the
            global ``OPENAI_TIMEOUT``; set ``PIPELINE_OCR_TIMEOUT`` to give OCR its own budget.
        - ocr_max_retries (int): SDK retries for a single OCR call.
        - ocr_max_image_dimension (int): Longest side of an image sent to a text-only OCR model.
        - ocr_max_tokens (int): Maximum tokens the model may generate per call.
        - ocr_max_pixels (int): Pixel budget of a page rendered for a layout model.
        - enable_table_ocr (bool): When True, weakly-structured tables are re-read.
        - table_ocr_max_image_dimension (int): Longest side of a rendered table region.
    """
    pipeline_version = os.getenv("PIPELINE_VERSION", default_pipeline_version).strip()
    if not pipeline_version:
        pipeline_version = default_pipeline_version

    # An unset budget follows OPENAI_TIMEOUT rather than a fixed value: an OCR
    # model takes a minute or two per page where a chat model takes seconds,
    # and a timeout mid-page is indistinguishable from a dead endpoint.
    raw_ocr_timeout = os.getenv("PIPELINE_OCR_TIMEOUT")
    if raw_ocr_timeout is not None and raw_ocr_timeout.strip():
        ocr_timeout = float(raw_ocr_timeout)
    elif default_ocr_timeout is not None:
        ocr_timeout = float(default_ocr_timeout)
    else:
        ocr_timeout = load_openai_env().timeout

    return PipelineConfig(
        text_coverage_threshold=float(os.getenv("PIPELINE_TEXT_COVERAGE_THRESHOLD", default_text_coverage_threshold)),
        pipeline_version=pipeline_version,
        artifacts_dir=str(load_path_env().artifacts),
        max_retries=int(os.getenv("PIPELINE_MAX_RETRIES", default_max_retries)),
        force_reprocess=str(os.getenv("PIPELINE_FORCE_REPROCESS", default_force_reprocess)).lower()
        in {"true", "1", "yes"},
        enable_ocr=os.getenv("PIPELINE_OCR_ENABLED", str(default_enable_ocr).lower()).lower() in {"true", "1", "yes"},
        ocr_timeout=ocr_timeout,
        ocr_max_retries=int(os.getenv("PIPELINE_OCR_MAX_RETRIES", default_ocr_max_retries)),
        ocr_max_image_dimension=int(os.getenv("PIPELINE_OCR_MAX_IMAGE_DIM", default_ocr_max_image_dimension)),
        ocr_max_tokens=int(os.getenv("PIPELINE_OCR_MAX_TOKENS", default_ocr_max_tokens)),
        ocr_max_pixels=int(os.getenv("PIPELINE_OCR_MAX_PIXELS", default_ocr_max_pixels)),
        enable_table_ocr=os.getenv("PIPELINE_TABLE_OCR", str(default_enable_table_ocr).lower()).lower()
        in {"true", "1", "yes"},
        table_ocr_max_image_dimension=int(
            os.getenv("PIPELINE_TABLE_OCR_MAX_IMAGE_DIM", default_table_ocr_max_image_dimension)
        ),
    )


@dataclass(frozen=True)
class ResponseValidationConfig:
    """Dataclass for response validation configuration."""

    enabled: bool
    source_char_budget: int


def load_response_validation_env(
    default_enabled: bool = True,
    default_source_char_budget: int = 48_000,
) -> ResponseValidationConfig:
    """Load response-validation configuration from environment variables.

    Args:
        default_enabled (bool): Whether response validation is enabled by default.
        default_source_char_budget (int): Total characters of source text the
            validator may be shown across all sources of one answer.

    Returns:
        ResponseValidationConfig: Parsed response-validation settings.
        - enabled (bool): Whether to run response validation on generated answers.
        - source_char_budget (int): Total source-text characters shown to the
          validator. Shared across the sources rather than applied per source,
          so a single long chunk is not cut off mid-evidence — the validator
          judging a truncated view reports grounded answers as hallucinated.
    """
    return ResponseValidationConfig(
        enabled=str(os.getenv("RESPONSE_VALIDATION_ENABLED", default_enabled)).lower() in {"true", "1", "yes"},
        source_char_budget=max(
            0,
            int(os.getenv("RESPONSE_VALIDATION_SOURCE_BUDGET_CHARS", default_source_char_budget)),
        ),
    )


@dataclass(frozen=True)
class CorrectiveRetryConfig:
    """Dataclass for corrective-retry configuration."""

    enabled: bool


def load_corrective_retry_env(default_enabled: bool = True) -> CorrectiveRetryConfig:
    """Load corrective-retry configuration from environment variables.

    Args:
        default_enabled (bool): Whether the corrective retry is enabled by default.

    Returns:
        CorrectiveRetryConfig: Parsed corrective-retry settings.
        - enabled (bool): Whether an answer flagged by response validation as
          mismatched *and* judged weak triggers one automatic re-retrieval with
          a reformulated query. Depends on response validation being enabled —
          without a mismatch verdict there is nothing to retry on.
    """
    return CorrectiveRetryConfig(
        enabled=str(os.getenv("CORRECTIVE_RETRY_ENABLED", default_enabled)).lower() in {"true", "1", "yes"},
    )


@dataclass(frozen=True)
class AssessmentConfig:
    """Dataclass for assessment configuration."""

    enabled: bool


def load_assessment_env(default_enabled: bool = True) -> AssessmentConfig:
    """Load assessment configuration from environment variables.

    ``ASSESSMENT_MAX_STEPS`` is no longer read here: it survives only as the
    fallback of ``AGENT_MAX_ROUNDS`` (see :func:`load_agent_env`).

    Args:
        default_enabled (bool): Whether assessments are enabled by default.

    Returns:
        AssessmentConfig: Parsed assessment settings.
        - enabled (bool): Whether an agent turn's system prompt carries the
          assessment rule, so a question asking for a judgement is answered in
          two labelled parts: what the sources say, then the model's own
          assessment. Off means every agent turn answers as a lookup.
    """
    return AssessmentConfig(
        enabled=str(os.getenv("ASSESSMENT_ENABLED", default_enabled)).lower() in {"true", "1", "yes"},
    )


@dataclass(frozen=True)
class AgentConfig:
    """Dataclass for agent-turn configuration."""

    enabled: bool
    max_rounds: int
    time_budget_s: float
    max_calls_per_round: int


@cache
def _warn_agent_setting(message: str, *args: object) -> None:
    """Warn once per distinct message and values about an agent setting that cannot be used as written.

    The settings are read at least twice a turn, so a typo would otherwise warn on every
    turn. The values name the variable and the value read, so a new unusable value warns again.

    Args:
        message (str): The warning, with loguru ``{}`` placeholders.
        *args (object): The values it is formatted with.
    """
    logger.warning(message, *args)


def _parse_agent_time_budget(*, default: float) -> float:
    """Parse ``AGENT_TIME_BUDGET_S``, which must be a positive, finite number of seconds.

    Zero or less would never let a turn start, and an infinite value would
    never end one. Like :func:`_parse_parent_context_safety_margin`, an unusable
    value is logged and replaced by ``default`` rather than raised, so a typo
    cannot fail a chat turn; each unusable value is logged once.

    Args:
        default (float): The value returned when the variable is unset, blank or unusable.

    Returns:
        float: Seconds, positive and finite.
    """
    raw = os.getenv("AGENT_TIME_BUDGET_S", "").strip()
    if not raw:
        return default
    try:
        parsed = float(raw)
    except ValueError:
        _warn_agent_setting("AGENT_TIME_BUDGET_S={!r} is not a number; using default {}.", raw, default)
        return default
    if not (math.isfinite(parsed) and parsed > 0):
        _warn_agent_setting(
            "AGENT_TIME_BUDGET_S={!r} must be a positive, finite number of seconds; using default {}.",
            raw,
            default,
        )
        return default
    return parsed


def load_agent_env(
    default_enabled: bool = True,
    default_max_rounds: int = 6,
    default_time_budget_s: float = 120.0,
    default_max_calls_per_round: int = 4,
) -> AgentConfig:
    """Load agent-turn configuration from environment variables.

    A blank value counts as unset for every variable, ``AGENT_TURNS_ENABLED``
    included, so an empty ``NAME=`` line in ``.env`` or compose keeps the
    default. A number that cannot be used falls back to its default with a
    warning rather than failing a chat turn. Each unusable value warns once per
    process, since every turn reads these settings at least twice.

    Args:
        default_enabled (bool): Whether agent turns are enabled by default.
        default_max_rounds (int): Tool-calling rounds a turn may run when neither
            ``AGENT_MAX_ROUNDS`` nor ``ASSESSMENT_MAX_STEPS`` is set.
        default_time_budget_s (float): Seconds a turn may spend before the model
            is made to answer.
        default_max_calls_per_round (int): Tool calls the model may make in one round.

    Returns:
        AgentConfig: Parsed agent settings.
        - enabled (bool): Whether every chat turn runs as one tool-calling agent
          loop; off means a plain retrieve-then-answer lookup. When set, it is
          true for ``true``, ``1`` or ``yes`` (any case) and false for any other
          value, without a warning, as for the other docint flags.
        - max_rounds (int): Upper bound on tool-calling rounds per turn; at
          least ``1``, so a turn may always search once. A lower value is raised
          to ``1`` with a warning naming the variable. When ``AGENT_MAX_ROUNDS``
          is unset or blank it follows ``ASSESSMENT_MAX_STEPS``, the older
          assessment setting, so a deployment that tuned that keeps its budget;
          that variable is not read otherwise.
        - time_budget_s (float): Wall-clock seconds a turn may spend before the
          model is made to answer; positive and finite.
        - max_calls_per_round (int): Most tool calls the model may make in one
          round; at least ``1``.
    """
    raw_enabled = os.getenv("AGENT_TURNS_ENABLED", "").strip().lower()
    rounds_var = "AGENT_MAX_ROUNDS" if os.getenv("AGENT_MAX_ROUNDS", "").strip() else "ASSESSMENT_MAX_STEPS"
    return AgentConfig(
        enabled=raw_enabled in {"true", "1", "yes"} if raw_enabled else default_enabled,
        max_rounds=_extract_int(rounds_var, default_max_rounds, minimum=1, warn=_warn_agent_setting),
        time_budget_s=_parse_agent_time_budget(default=default_time_budget_s),
        max_calls_per_round=_extract_int(
            "AGENT_MAX_CALLS_PER_ROUND", default_max_calls_per_round, minimum=1, warn=_warn_agent_setting
        ),
    )


@dataclass(frozen=True)
class RetrievalConfig:
    """Dataclass for RAG (Retrieval-Augmented Generation) configuration."""

    retrieve_top_k: int
    chat_response_mode: Literal["auto", "compact", "refine"]
    vector_store_query_mode: Literal["auto", "default", "sparse", "hybrid", "mmr"]
    hybrid_alpha: float
    sparse_top_k: int
    hybrid_top_k: int
    parent_context_enabled: bool
    parent_context_safety_margin: float
    social_diversity_limit: int


def load_retrieval_env(
    default_retrieve_top_k: int = 20,
    default_chat_response_mode: Literal["auto", "compact", "refine"] = "auto",
    default_vector_store_query_mode: Literal["auto", "default", "sparse", "hybrid", "mmr"] = "auto",
    default_hybrid_alpha: float = 0.5,
    default_sparse_top_k: int = 20,
    default_hybrid_top_k: int = 20,
    default_parent_context_enabled: bool = True,
    default_parent_context_safety_margin: float = 0.95,
    default_social_diversity_limit: int = 2,
) -> RetrievalConfig:
    """Loads retrieval configuration from environment variables or defaults.

    Args:
        default_retrieve_top_k (int): Default number of top documents to retrieve.
        default_chat_response_mode (Literal["auto", "compact", "refine"]): Default response
            synthesizer mode for chat/query answers. Default "auto".
        default_vector_store_query_mode (Literal["auto", "default", "sparse", "hybrid", "mmr"]):
            Default retrieval mode for vector store queries. Default "auto".
        default_hybrid_alpha (float): Dense-vs-sparse fusion weight for hybrid search; in
            [0.0, 1.0]. Default 0.5.
        default_sparse_top_k (int): Candidate depth for sparse retrieval in hybrid/sparse modes.
            Default 20.
        default_hybrid_top_k (int): Final candidate depth after dense/sparse fusion. Default 20.
        default_parent_context_enabled (bool): Enable hierarchical parent-context retrieval.
            Default True.
        default_parent_context_safety_margin (float): Default fraction of
            ``OPENAI_CTX_WINDOW`` the chat-budget packer may consume when
            deciding whether to emit a full parent or a windowed slice.
            Reserves headroom for the provider's own BOS/EOS and rough
            tokenizer-estimate drift. Must fall in ``(0, 1]``. Default 0.95.
        default_social_diversity_limit (int): Default cap on how many
            retrieved chunks may come from the same author/hour bucket on
            social/table collections, enforced by
            ``SocialSourceDiversityPostprocessor`` on the chat/query path.
            Clamped to a minimum of 1. Default 2.

    Returns:
        RetrievalConfig: Dataclass containing retrieval configuration.
        - retrieve_top_k (int): The number of top documents to retrieve for RAG
        - chat_response_mode (Literal["auto", "compact", "refine"]): The
          response synthesizer mode for chat/query answers.
                - vector_store_query_mode (Literal["auto", "default", "sparse", "hybrid", "mmr"]):
                    Retrieval mode to use for vector store queries.
                - hybrid_alpha (float): Dense-vs-sparse fusion weight for hybrid search.
                - sparse_top_k (int): Candidate depth for sparse retrieval in hybrid/sparse modes.
                - hybrid_top_k (int): Final candidate depth after dense/sparse fusion.
                - parent_context_enabled (bool): Whether fine-grained matches should expand
                    to their hierarchical parent context when available.
                - parent_context_safety_margin (float): Fraction of
                    ``OPENAI_CTX_WINDOW`` the parent-context packer may
                    consume before windowing oversize parents.
                - social_diversity_limit (int): Cap on retrieved chunks per
                    author/hour bucket on social/table collections.
    """
    raw_mode = str(os.getenv("CHAT_RESPONSE_MODE", default_chat_response_mode)).strip().lower()
    chat_response_mode: Literal["auto", "compact", "refine"] = "auto"
    if raw_mode in {"compact", "refine"}:
        chat_response_mode = cast(Literal["compact", "refine"], raw_mode)
    elif raw_mode == "auto":
        chat_response_mode = "auto"

    raw_query_mode = str(os.getenv("RETRIEVAL_VECTOR_QUERY_MODE", default_vector_store_query_mode)).strip().lower()
    vector_store_query_mode: Literal["auto", "default", "sparse", "hybrid", "mmr"] = "auto"
    if raw_query_mode in {"default", "sparse", "hybrid", "mmr"}:
        vector_store_query_mode = cast(
            Literal["default", "sparse", "hybrid", "mmr"],
            raw_query_mode,
        )
    elif raw_query_mode == "auto":
        vector_store_query_mode = "auto"

    return RetrievalConfig(
        retrieve_top_k=int(os.getenv("RETRIEVE_TOP_K", default_retrieve_top_k)),
        chat_response_mode=chat_response_mode,
        vector_store_query_mode=vector_store_query_mode,
        hybrid_alpha=min(
            1.0,
            max(
                0.0,
                float(os.getenv("RETRIEVAL_HYBRID_ALPHA", default_hybrid_alpha)),
            ),
        ),
        sparse_top_k=max(
            1,
            int(os.getenv("RETRIEVAL_SPARSE_TOP_K", default_sparse_top_k)),
        ),
        hybrid_top_k=max(
            1,
            int(os.getenv("RETRIEVAL_HYBRID_TOP_K", default_hybrid_top_k)),
        ),
        parent_context_enabled=str(
            os.getenv(
                "PARENT_CONTEXT_RETRIEVAL_ENABLED",
                default_parent_context_enabled,
            )
        ).lower()
        in {"true", "1", "yes"},
        # Warn-and-fallback (not raise) — query-time tuning knob. A stray
        # out-of-range value should keep the app running with the safe
        # default rather than blocking startup. See
        # :func:`_parse_parent_context_safety_margin`.
        parent_context_safety_margin=_parse_parent_context_safety_margin(
            default=default_parent_context_safety_margin,
        ),
        social_diversity_limit=max(
            1,
            int(os.getenv("SOCIAL_SOURCE_DIVERSITY_LIMIT", default_social_diversity_limit)),
        ),
    )


def _parse_parent_context_safety_margin(*, default: float) -> float:
    """Parse ``PARENT_CONTEXT_SAFETY_MARGIN`` and clamp it to ``(0, 1]``.

    The query-time parent-context packer reserves
    ``(1 - safety_margin)`` of the chat context window for provider-side
    BOS/EOS tokens and char/token-estimator drift. Values outside
    ``(0, 1]`` would either disable the guard (``>= 1`` leaves no
    headroom, defeating the purpose) or starve the prompt (``<= 0``
    yields zero usable tokens and blocks all queries). The fallback
    ``default`` is used when the env var is unset, malformed, or out of
    range — we log the override rather than raising so a stray operator
    typo doesn't brick ingest.

    Args:
        default: The value returned when the env var is absent,
            malformed, or out of range.

    Returns:
        A float in ``(0, 1]``.
    """
    raw = os.getenv("PARENT_CONTEXT_SAFETY_MARGIN")
    if raw is None or not raw.strip():
        return default
    try:
        parsed = float(raw)
    except ValueError:
        logger.warning(
            "PARENT_CONTEXT_SAFETY_MARGIN={!r} is not a float — using default {}",
            raw,
            default,
        )
        return default
    if not (0.0 < parsed <= 1.0):
        logger.warning(
            "PARENT_CONTEXT_SAFETY_MARGIN={!r} is out of range (0, 1] — using default {}",
            raw,
            default,
        )
        return default
    return parsed


@dataclass(frozen=True)
class SessionConfig:
    """Dataclass for session configuration."""

    session_store: str


def load_session_env(
    default_session_store: str | None = None,
) -> SessionConfig:
    """Loads session configuration from environment variables or defaults.

    Args:
        default_session_store (str): Default session store configuration (e.g. database URL or file path).
            Default is ``sqlite:///{Path.home() / "docint" / "sessions.sqlite3"}``.

    Returns:
        SessionConfig: Dataclass containing session configuration.
        - session_store (str): The session store configuration. Default is
          ``sqlite:///{Path.home() / "docint" / "sessions.sqlite3"}`` unless
          ``SESSION_STORE`` is explicitly configured.
    """
    session_store_override = os.getenv("SESSION_STORE")
    if session_store_override:
        return SessionConfig(session_store=session_store_override)

    if default_session_store is None:
        default_db_path = Path.home() / "docint" / "sessions.sqlite3"
        db_path = Path(os.getenv("SESSIONS_DB_PATH", default_db_path)).expanduser()
        default_session_store = f"sqlite:///{db_path}"

    return SessionConfig(session_store=default_session_store)


@dataclass(frozen=True)
class SummaryConfig:
    """Dataclass for collection summarization precision settings."""

    coverage_target: float
    final_source_cap: int
    on_ingest: bool
    map_window_tokens: int
    reduce_fanin: int
    max_llm_calls: int


def load_summary_env(
    default_coverage_target: float = 0.70,
    default_final_source_cap: int = 24,
    default_on_ingest: bool = True,
    default_map_window_tokens: int = 3000,
    default_reduce_fanin: int = 10,
    default_max_llm_calls: int = 500,
) -> SummaryConfig:
    """Load collection summary precision settings from environment variables.

    Args:
        default_coverage_target (float): Target minimum document coverage ratio.
        default_final_source_cap (int): Maximum number of merged summary sources.
        default_on_ingest (bool): Whether a collection summary rebuild is triggered
            automatically at the end of an ingest job.
        default_map_window_tokens (int): Target token budget per map-stage window when
            the tree summarizer batches source chunks for map calls.
        default_reduce_fanin (int): Maximum number of map-stage summaries merged per
            reduce-stage call.
        default_max_llm_calls (int): Upper bound on total LLM calls (map + reduce) a
            single tree-summary rebuild may issue, as a runaway-cost guard.

    Returns:
        SummaryConfig: Parsed summary precision settings.
        - coverage_target (float): Target minimum document coverage ratio; clamped to [0.0, 1.0].
        - final_source_cap (int): Maximum number of merged sources to include in the final
            summary answer, to keep it concise and focused.
        - on_ingest (bool): Whether a collection summary rebuild runs automatically
          at the end of an ingest job.
        - map_window_tokens (int): Target token budget per map-stage window; clamped
          to a minimum of 100.
        - reduce_fanin (int): Maximum number of map-stage summaries merged per
          reduce-stage call; clamped to a minimum of 2.
        - max_llm_calls (int): Upper bound on total LLM calls per tree-summary
          rebuild; clamped to a minimum of 1.
    """
    raw_target = float(os.getenv("SUMMARY_COVERAGE_TARGET", default_coverage_target))
    target = min(1.0, max(0.0, raw_target))
    return SummaryConfig(
        coverage_target=target,
        final_source_cap=max(1, int(os.getenv("SUMMARY_FINAL_SOURCE_CAP", default_final_source_cap))),
        on_ingest=str(os.getenv("SUMMARY_ON_INGEST", default_on_ingest)).lower() in {"true", "1", "yes"},
        map_window_tokens=max(100, int(os.getenv("SUMMARY_MAP_WINDOW_TOKENS", default_map_window_tokens))),
        reduce_fanin=max(2, int(os.getenv("SUMMARY_REDUCE_FANIN", default_reduce_fanin))),
        max_llm_calls=max(1, int(os.getenv("SUMMARY_MAX_LLM_CALLS", default_max_llm_calls))),
    )


def load_ingest_concurrency(default: int = 1) -> int:
    """Max ingest jobs the ``IngestJobManager`` runs concurrently.

    Read from ``DOCINT_INGEST_CONCURRENCY``. Defaults to 1 (serial), matching
    Nextext's ``NEXTEXT_JOB_CONCURRENCY``: ingestion is memory-hungry and
    shares the remote embedding/NER endpoints with every other tenant, so
    overlapping runs is opt-in. Unparseable values fall back to ``default``
    and values below 1 clamp to 1 (both with a warning), so a misconfigured
    environment can never produce a zero or negative semaphore.

    Args:
        default (int): Fallback when the variable is unset or unparseable.

    Returns:
        int: The configured concurrency, at least 1.
    """
    raw = os.getenv("DOCINT_INGEST_CONCURRENCY", "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError:
        logger.warning("Invalid DOCINT_INGEST_CONCURRENCY {!r}; using {}.", raw, default)
        return default
    if value < 1:
        logger.warning("DOCINT_INGEST_CONCURRENCY {} is < 1; clamping to 1.", value)
        return 1
    return value


def load_summary_concurrency(default: int = 1) -> int:
    """Max collection-summary rebuild jobs run concurrently.

    Read from ``DOCINT_SUMMARY_CONCURRENCY``. Defaults to 1 (serial), mirroring
    ``load_ingest_concurrency``: a tree-summary rebuild issues its own burst of
    map/reduce LLM calls, and bounding it separately from
    ``DOCINT_INGEST_CONCURRENCY`` keeps a rebuild from starving an ingest
    worker slot (or vice versa) on the shared remote inference endpoints.
    Unparseable values fall back to ``default`` and values below 1 clamp to 1
    (both with a warning), so a misconfigured environment can never produce a
    zero or negative semaphore.

    Args:
        default (int): Fallback when the variable is unset or unparseable.

    Returns:
        int: The configured concurrency, at least 1.
    """
    raw = os.getenv("DOCINT_SUMMARY_CONCURRENCY", "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError:
        logger.warning("Invalid DOCINT_SUMMARY_CONCURRENCY {!r}; using {}.", raw, default)
        return default
    if value < 1:
        logger.warning("DOCINT_SUMMARY_CONCURRENCY {} is < 1; clamping to 1.", value)
        return 1
    return value


def load_extract_concurrency(default: int = 1) -> int:
    """Max extract-bundle jobs run concurrently.

    Read from ``DOCINT_EXTRACT_CONCURRENCY``. Defaults to 1: a bundle render
    holds a whole collection's text and figures in memory, and the PDF pass
    holds a WeasyPrint document on top, so a second concurrent render is the
    one that runs the container out of memory.

    Args:
        default (int): Fallback when the variable is unset or unparseable.

    Returns:
        int: The configured concurrency, at least 1.
    """
    raw = os.getenv("DOCINT_EXTRACT_CONCURRENCY", "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError:
        logger.warning("Invalid DOCINT_EXTRACT_CONCURRENCY {!r}; using {}.", raw, default)
        return default
    if value < 1:
        logger.warning("DOCINT_EXTRACT_CONCURRENCY {} is < 1; clamping to 1.", value)
        return 1
    return value


def load_topics_concurrency(default: int = 1) -> int:
    """Max topic jobs run concurrently.

    Read from ``DOCINT_TOPICS_CONCURRENCY``. Defaults to 1: a build holds a
    collection's sample vectors in memory while the service fits them.

    Args:
        default (int): Fallback when the variable is unset or unparseable.

    Returns:
        int: The configured concurrency, at least 1.
    """
    raw = os.getenv("DOCINT_TOPICS_CONCURRENCY", "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError:
        logger.warning("Invalid DOCINT_TOPICS_CONCURRENCY {!r}; using {}.", raw, default)
        return default
    if value < 1:
        logger.warning("DOCINT_TOPICS_CONCURRENCY {} is < 1; clamping to 1.", value)
        return 1
    return value


def _positive_int_env(name: str, default: int) -> int:
    """Read a whole number of at least 1 from the environment.

    Args:
        name (str): The variable.
        default (int): Fallback when it is unset or unparseable.

    Returns:
        int: The value, clamped to at least 1.
    """
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError:
        logger.warning("Invalid {} {!r}; using {}.", name, raw, default)
        return default
    if value < 1:
        logger.warning("{} {} is < 1; clamping to 1.", name, value)
        return 1
    return value


def load_questions_concurrency(default: int = 2) -> int:
    """Max question-list runs answered concurrently, across all users.

    Read from ``DOCINT_QUESTIONS_CONCURRENCY``. Defaults to 2: a run answers
    its questions one after another, so this bounds the model slots batch work
    takes from interactive chat, while one long list cannot queue everyone
    else's.

    Args:
        default (int): Fallback when the variable is unset or unparseable.

    Returns:
        int: The configured concurrency, at least 1.
    """
    return _positive_int_env("DOCINT_QUESTIONS_CONCURRENCY", default)


@dataclass(frozen=True)
class QuestionListConfig:
    """Limits on a question-list run.

    Attributes:
        max_questions (int): Most questions one run may hold.
        max_chars (int): Most characters one question may hold.
    """

    max_questions: int
    max_chars: int


def load_question_list_env(default_max_questions: int = 100, default_max_chars: int = 2000) -> QuestionListConfig:
    """Load the limits a question-list run is held to.

    A list over either limit is refused, never cut.

    Args:
        default_max_questions (int): Fallback for ``QUESTION_LIST_MAX_QUESTIONS``.
        default_max_chars (int): Fallback for ``QUESTION_LIST_MAX_CHARS``.

    Returns:
        QuestionListConfig: The limits, each at least 1.
    """
    return QuestionListConfig(
        max_questions=_positive_int_env("QUESTION_LIST_MAX_QUESTIONS", default_max_questions),
        max_chars=_positive_int_env("QUESTION_LIST_MAX_CHARS", default_max_chars),
    )


@dataclass(frozen=True)
class ExtractConfig:
    """Configuration for rendered collection extracts.

    Attributes:
        retention_days (int): Days a stored extract is kept before pruning.
        max_per_collection (int): Stored extracts kept per collection.
        pdf_max_units (int): Units above which the combined PDF is skipped.
        pdf_max_figures (int): Figures above which the combined PDF is skipped.
        sync_max_units (int): Units a synchronous per-source extract may render
            before the caller is told to queue a job instead.
    """

    retention_days: int
    max_per_collection: int
    pdf_max_units: int
    pdf_max_figures: int
    sync_max_units: int


def _extract_int(name: str, default: int, *, minimum: int = 0, warn: Callable[..., None] = logger.warning) -> int:
    """Read one non-negative integer knob, warning on anything unusable.

    Args:
        name (str): Environment variable to read.
        default (int): Value used when unset or unparseable.
        minimum (int): Lower bound the value is clamped to.
        warn (Callable[..., None]): Logs a warning from a loguru message and its values.

    Returns:
        int: The configured value, at least ``minimum``.
    """
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError:
        warn("Invalid {} {!r}; using {}.", name, raw, default)
        return default
    if value < minimum:
        warn("{} {} is < {}; clamping.", name, value, minimum)
        return minimum
    return value


def load_extract_env() -> ExtractConfig:
    """Load extract configuration from the environment.

    Returns:
        ExtractConfig: Retention, store size, PDF caps and the synchronous
            per-source unit cap.
    """
    return ExtractConfig(
        retention_days=_extract_int("EXTRACT_RETENTION_DAYS", 7, minimum=1),
        max_per_collection=_extract_int("EXTRACT_MAX_PER_COLLECTION", 5, minimum=1),
        pdf_max_units=_extract_int("EXTRACT_PDF_MAX_UNITS", 200),
        pdf_max_figures=_extract_int("EXTRACT_PDF_MAX_FIGURES", 400),
        sync_max_units=_extract_int("EXTRACT_SYNC_MAX_UNITS", 50, minimum=1),
    )


@dataclass(frozen=True)
class TopicsConfig:
    """Configuration for scalable collection clustering (topics).

    Attributes:
        enabled (bool): Whether topics can be built at all.
        on_ingest (bool): Whether an ingest builds or extends the topics by default; the
            ingest screen's Topics toggle overrides it per run.
        align_on_ingest (bool): Whether ingest assigns new chunks to the active run.
        labels (bool): Whether topics get a short generated label.
        fit_max_points (int): Most chunks sampled into one fit.
        min_text_chars (int): Shortest chunk text that joins a fit.
        seed (int): Random seed handed to the service.
        min_topic_size (int): Smallest topic, or 0 to size it from the sample.
        max_topics (int): Topic-reduction target, or 0 for none.
        admit_percentile (float): Percentile of a topic's members that sets its admission floor.
        merge_min_similarity (float): Centre similarity at or above which a discovered topic merges.
    """

    enabled: bool
    on_ingest: bool
    align_on_ingest: bool
    labels: bool
    fit_max_points: int
    min_text_chars: int
    seed: int
    min_topic_size: int
    max_topics: int
    admit_percentile: float
    merge_min_similarity: float


def _topics_float(name: str, default: float, *, low: float, high: float, low_open: bool = False) -> float:
    """Read one float knob within a range, warning on anything unusable.

    Args:
        name (str): Environment variable to read.
        default (float): Value used when unset, unparseable or out of range.
        low (float): Lower bound.
        high (float): Upper bound, inclusive.
        low_open (bool): Whether ``low`` itself is excluded.

    Returns:
        float: The configured value, or ``default``.
    """
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError:
        logger.warning("Invalid {} {!r}; using {}.", name, raw, default)
        return default
    if math.isnan(value) or value > high or value < low or (low_open and value == low):
        logger.warning("{} {!r} is out of range; using {}.", name, raw, default)
        return default
    return value


def _topics_bounded_int(name: str, default: int, *, minimum: int, maximum: int | None = None) -> int:
    """Read one integer knob within a range, falling back with a warning.

    Args:
        name (str): Environment variable to read.
        default (int): Value used when unset, unparseable or out of range.
        minimum (int): Lowest accepted value.
        maximum (int | None): Highest accepted value, if bounded.

    Returns:
        int: The configured value, or ``default``.
    """
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError:
        logger.warning("Invalid {} {!r}; using {}.", name, raw, default)
        return default
    if value < minimum or (maximum is not None and value > maximum):
        logger.warning("{} {!r} is out of range; using {}.", name, raw, default)
        return default
    return value


def load_topics_env() -> TopicsConfig:
    """Load the topics configuration from the environment.

    Returns:
        TopicsConfig: Resolved configuration. A value that is unparseable or
            out of range falls back to its default with one warning.
    """

    def flag(name: str) -> bool:
        return os.getenv(name, "true").strip().lower() in {"true", "1", "yes"}

    min_topic_size = _extract_int("TOPICS_MIN_TOPIC_SIZE", 0)
    if min_topic_size == 1:
        logger.warning("TOPICS_MIN_TOPIC_SIZE 1 is below the service minimum; using 2.")
        min_topic_size = 2
    return TopicsConfig(
        enabled=flag("TOPICS_ENABLED"),
        on_ingest=flag("TOPICS_ON_INGEST"),
        align_on_ingest=flag("TOPICS_ALIGN_ON_INGEST"),
        labels=flag("TOPICS_LABELS"),
        fit_max_points=_topics_bounded_int("TOPICS_FIT_MAX_POINTS", 100_000, minimum=1),
        min_text_chars=_extract_int("TOPICS_MIN_TEXT_CHARS", 40),
        seed=_topics_bounded_int("TOPICS_SEED", 42, minimum=0, maximum=2**32 - 1),
        min_topic_size=min_topic_size,
        max_topics=_extract_int("TOPICS_MAX_TOPICS", 0),
        admit_percentile=_topics_float("TOPICS_ADMIT_PERCENTILE", 5.0, low=0.0, high=100.0),
        merge_min_similarity=_topics_float("TOPICS_MERGE_MIN_SIMILARITY", 0.7, low=0.0, high=1.0, low_open=True),
    )


@dataclass(frozen=True)
class TopicsClientConfig:
    """Dataclass for the remote topic-model fit service HTTP client."""

    api_base: str
    api_key: str | None
    timeout: float


def load_topics_client_env() -> TopicsClientConfig:
    """Load the topics fit client configuration from the environment.

    Like the NER and CLIP clients, this does not inherit ``OPENAI_*``. The
    default base is the router alias of the full vllm-service stack; the
    topics-only shape is ``TOPICS_API_BASE=http://topics-only:8000``.

    Returns:
        TopicsClientConfig: Base URL without a trailing slash, the Bearer key
            (``None`` when unset or blank) and the per-request timeout.
    """
    raw_key = os.getenv("TOPICS_API_KEY", "").strip()
    raw_base = os.getenv("TOPICS_API_BASE", "").strip() or "http://vllm-router:4000"
    raw_timeout = os.getenv("TOPICS_TIMEOUT", "").strip()
    timeout = 3600.0
    if raw_timeout:
        try:
            timeout = float(raw_timeout)
        except ValueError:
            logger.warning("Invalid TOPICS_TIMEOUT {!r}; using {}.", raw_timeout, timeout)
        else:
            if not 0 < timeout < math.inf:
                logger.warning("TOPICS_TIMEOUT {!r} is out of range; using 3600.", raw_timeout)
                timeout = 3600.0
    return TopicsClientConfig(api_base=raw_base.rstrip("/"), api_key=raw_key or None, timeout=timeout)


DEFAULT_DOCUMENT_RETENTION_DAYS = 365
#: Whether this process has warned that document retention is off (once is enough).
_RETENTION_OFF_WARNED = False
MAX_DOCUMENT_RETENTION_DAYS = 3650
DEFAULT_RETENTION_NOTICE_DAYS = 30
MAX_RETENTION_NOTICE_DAYS = 365


@dataclass(frozen=True)
class DocumentRetentionConfig:
    """Document retention: how long a document stays after its ingest.

    Attributes:
        days (int | None): Days from ingest to deletion; ``None`` is off
            (development only).
        notice_days (int): How long a new or changed period deletes nothing
            after it took effect; also the notice lead time.
    """

    days: int | None
    notice_days: int

    @property
    def enabled(self) -> bool:
        """Whether documents are deleted at all."""
        return self.days is not None


def _retention_days(name: str, default: int, maximum: int, *, allow_off: bool) -> int | None:
    """Read a period in whole days, fail-closed.

    Args:
        name (str): The environment variable.
        default (int): The value when unset or blank.
        maximum (int): The longest period accepted.
        allow_off (bool): Whether ``off`` is accepted.

    Returns:
        int | None: The days, or ``None`` for ``off``.

    Raises:
        ValueError: If the value is neither whole days from 1 to ``maximum``
            nor an allowed ``off``: a typo must never pick a period nobody chose.
    """
    raw = os.getenv(name, "").strip().lower()
    if not raw:
        return default
    if raw == "off" and allow_off:
        return None
    if raw.isascii() and raw.isdigit() and 1 <= int(raw) <= maximum:
        return int(raw)
    off = " or off" if allow_off else ""
    raise ValueError(f"{name} must be whole days from 1 to {maximum}{off}, not {raw!r}")


def load_document_retention_env() -> DocumentRetentionConfig:
    """Load ``DOCUMENT_RETENTION_DAYS`` and ``RETENTION_NOTICE_DAYS``.

    Returns:
        DocumentRetentionConfig: 365 and 30 days unless configured.

    Raises:
        ValueError: If either is not a valid period.
    """
    days = _retention_days(
        "DOCUMENT_RETENTION_DAYS", DEFAULT_DOCUMENT_RETENTION_DAYS, MAX_DOCUMENT_RETENTION_DAYS, allow_off=True
    )
    notice = _retention_days(
        "RETENTION_NOTICE_DAYS", DEFAULT_RETENTION_NOTICE_DAYS, MAX_RETENTION_NOTICE_DAYS, allow_off=False
    )
    global _RETENTION_OFF_WARNED
    if days is None and not _RETENTION_OFF_WARNED:
        _RETENTION_OFF_WARNED = True
        logger.warning("DOCUMENT_RETENTION_DAYS=off: no document is ever deleted (development only).")
    return DocumentRetentionConfig(days=days, notice_days=DEFAULT_RETENTION_NOTICE_DAYS if notice is None else notice)
