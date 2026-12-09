"""Core score-normalization, hybrid fusion, schema validation, and Precision@k utilities for Seeing Machines."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

CAPTION_SCHEMA_FIELDS: Tuple[str, ...] = (
    "literal_description",
    "perceived_subject",
    "resemblance_confidence",
    "composition",
    "color_palette",
    "texture",
    "mood",
    "notable_elements",
    "ambiguous_or_uncertain",
)

VALID_RESEMBLANCE_CONFIDENCE = {"abstract", "low", "medium", "high"}

GOLD_QUERIES: List[Dict[str, Any]] = [
    {"query": "a human figure", "correct_files": ["Screenshot 2026-07-05 200706.png", "Screenshot 2026-07-05 195612.png"]},
    {"query": "water or liquid motion", "correct_files": ["Screenshot 2026-07-05 200037.png", "TDMovieOut.34.jpg"]},
    {"query": "dense particle cloud", "correct_files": ["TDMovieOut.188.jpg", "TDMovieOut.36.jpg"]},
    {"query": "a grid or lattice structure", "correct_files": ["TDMovieOut.139.jpg", "TDMovieOut.142.jpg"]},
    {"query": "warm sunset colors", "correct_files": ["1 (12).mp4_20250415_012602.575.jpg", "TDMovieOut.28.jpg"]},
    {"query": "cool blue tones", "correct_files": ["Screenshot 2026-07-05 200037.png", "TDMovieOut.63.jpg", "TDMovieOut.64.jpg"]},
    {"query": "sharp jagged edges", "correct_files": ["TDMovieOut.105.jpg"]},
    {"query": "soft rounded forms", "correct_files": ["TDMovieOut.157.jpg", "TDMovieOut.103.jpg"]},
    {"query": "high motion blur", "correct_files": ["TDMovieOut.156.jpg", "TDMovieOut.67.jpg"]},
    {"query": "a single glowing point of light", "correct_files": ["TDMovieOut.131.jpg"]},
    {"query": "dark and shadowy composition", "correct_files": ["Screenshot 2026-07-05 195716.png", "TDMovieOut.31.jpg"]},
    {"query": "bright overexposed composition", "correct_files": ["TDMovieOut.113.jpg", "TDMovieOut.89.jpg"]},
    {"query": "a spiral or vortex shape", "correct_files": ["TDMovieOut.175.jpg"]},
    {"query": "scattered random noise", "correct_files": ["TDMovieOut.28 (2).jpg", "TDMovieOut.81.jpg"]},
    {"query": "a solid continuous surface", "correct_files": ["TDMovieOut.112.jpg", "TDMovieOut.174.jpg"]},
    {"query": "layered transparent shapes", "correct_files": ["TDMovieOut.17.jpg", "TDMovieOut.100.jpg"]},
    {
        "query": "a symmetrical mirrored pattern",
        "correct_files": [
            "TDMovieOut.21 (3).jpg",
            "TDMovieOut.23 (2).jpg",
            "TDMovieOut.24 (3).jpg",
            "Screenshot 2026-07-05 201244.png",
        ],
    },
    {"query": "an explosion or burst", "correct_files": ["TDMovieOut.1.jpg", "TDMovieOut.2.jpg", "TDMovieOut.8.jpg"]},
    {"query": "thin wispy strands", "correct_files": ["TDMovieOut.180.jpg", "TDMovieOut.59.jpg"]},
    {"query": "a dense solid mass", "correct_files": ["TDMovieOut.174.jpg", "TDMovieOut.188.jpg"]},
]

BENCHMARK_REPORTED_P_AT_5 = {
    "visual_only": 0.27,
    "caption_only": 0.20,
    "hybrid_alpha_0_5": 0.31,
    "theoretical_ceiling": 0.41,
}


@dataclass(frozen=True)
class CachedArchiveArtifacts:
    """Container for precomputed SigLIP 2 embeddings, MiniLM caption embeddings, and JSON metadata."""

    siglip2_embeddings: np.ndarray
    siglip2_paths: List[str]
    caption_embeddings: np.ndarray
    caption_paths: List[str]
    captions: Dict[str, Dict[str, Any]]
    retrieval_atlas: List[Dict[str, Any]]
    mis_seeing_dossier: List[Dict[str, Any]]


def minmax_normalize(scores: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Normalize a 1D similarity array across the corpus onto [0, 1]."""
    arr = np.asarray(scores, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError("scores must be a non-empty 1D array")
    s_min = float(arr.min())
    s_max = float(arr.max())
    return (arr - s_min) / (s_max - s_min + eps)


def fuse_hybrid_scores(
    visual_scores: np.ndarray,
    caption_scores: np.ndarray,
    alpha: float = 0.5,
) -> np.ndarray:
    """Min-max normalize visual and caption similarity vectors independently, then fuse linearly."""
    if not (0.0 <= alpha <= 1.0):
        raise ValueError(f"alpha must lie in [0.0, 1.0], got {alpha}")
    vis_n = minmax_normalize(visual_scores)
    cap_n = minmax_normalize(caption_scores)
    if vis_n.shape != cap_n.shape:
        raise ValueError(f"Score shape mismatch: {vis_n.shape} vs {cap_n.shape}")
    return alpha * vis_n + (1.0 - alpha) * cap_n


def rank_hybrid(
    paths: Sequence[str],
    visual_scores: np.ndarray,
    caption_scores: np.ndarray,
    alpha: float = 0.5,
    top_k: int = 5,
) -> List[Tuple[str, float]]:
    """Return top-k `(path, fused_score)` pairs sorted descending by fused hybrid score."""
    fused = fuse_hybrid_scores(visual_scores, caption_scores, alpha=alpha)
    if len(paths) != fused.shape[0]:
        raise ValueError("Length of paths must match score arrays")
    order = np.argsort(-fused)[:top_k]
    return [(paths[int(i)], float(fused[int(i)])) for i in order]


def precision_at_k(retrieved_paths: Sequence[str], correct_files: Sequence[str], k: int = 5) -> float:
    """Compute Precision@k by matching basenames against labeled positive filenames."""
    if k <= 0:
        raise ValueError("k must be positive")
    retrieved_names = [Path(p).name for p in retrieved_paths[:k]]
    correct_set = {Path(c).name for c in correct_files}
    hits = sum(1 for name in retrieved_names if name in correct_set)
    return hits / float(k)


def theoretical_precision_at_k_ceiling(gold_queries: Sequence[Dict[str, Any]] = GOLD_QUERIES, k: int = 5) -> float:
    """Compute the maximum achievable mean Precision@k when |positives| < k for sparse queries."""
    if not gold_queries:
        return 0.0
    per_query_max = [min(len(item["correct_files"]), k) / float(k) for item in gold_queries]
    return float(np.mean(per_query_max))


def validate_caption_schema(parsed_caption: Dict[str, Any]) -> Tuple[bool, List[str]]:
    """Validate a parsed VLM JSON caption against the 9-field pareidolia schema."""
    errors: List[str] = []
    if not isinstance(parsed_caption, dict):
        return False, ["parsed caption is not a dictionary"]
    missing = [f for f in CAPTION_SCHEMA_FIELDS if f not in parsed_caption]
    if missing:
        errors.append(f"missing fields: {missing}")
    conf = str(parsed_caption.get("resemblance_confidence", "")).strip().lower()
    if conf not in VALID_RESEMBLANCE_CONFIDENCE:
        errors.append(f"unexpected resemblance_confidence: {conf!r}")
    return len(errors) == 0, errors


def caption_to_index_text(entry: Dict[str, Any]) -> str:
    """Flatten a structured caption record into the string indexed by SentenceTransformer."""
    parsed = entry.get("parsed")
    if not isinstance(parsed, dict):
        return str(entry.get("raw", ""))
    return " ".join(str(parsed.get(field, "")) for field in CAPTION_SCHEMA_FIELDS if parsed.get(field))


def load_cached_artifacts(repo_root: Path | None = None) -> CachedArchiveArtifacts:
    """Load precomputed embeddings, index maps, captions, and audit JSONs from `cached artifacts/`."""
    root = Path(repo_root) if repo_root is not None else Path(__file__).resolve().parent
    cache_dir = root / "cached artifacts"

    siglip2_emb = np.load(cache_dir / "embeddings_siglip2.npy")
    siglip2_idx = json.loads((cache_dir / "embeddings_siglip2_index.json").read_text(encoding="utf-8"))
    caption_emb = np.load(cache_dir / "caption_embeddings.npy")
    caption_idx = json.loads((cache_dir / "caption_embeddings_index.json").read_text(encoding="utf-8"))
    captions = json.loads((cache_dir / "captions.json").read_text(encoding="utf-8"))
    atlas = json.loads((cache_dir / "retrieval_atlas.json").read_text(encoding="utf-8"))
    dossier = json.loads((cache_dir / "mis_seeing_dossier.json").read_text(encoding="utf-8"))

    return CachedArchiveArtifacts(
        siglip2_embeddings=siglip2_emb,
        siglip2_paths=list(siglip2_idx["paths"]),
        caption_embeddings=caption_emb,
        caption_paths=list(caption_idx["paths"]),
        captions=captions,
        retrieval_atlas=atlas,
        mis_seeing_dossier=dossier,
    )
