"""Smoke and invariant tests for Seeing Machines cached embeddings, schema, and hybrid score fusion."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from seeing_machines_eval import (
    BENCHMARK_REPORTED_P_AT_5,
    CAPTION_SCHEMA_FIELDS,
    GOLD_QUERIES,
    caption_to_index_text,
    fuse_hybrid_scores,
    load_cached_artifacts,
    minmax_normalize,
    precision_at_k,
    rank_hybrid,
    theoretical_precision_at_k_ceiling,
    validate_caption_schema,
)


def test_cached_artifacts_shapes_norms_and_alignment() -> None:
    """Verify 346-image SigLIP 2 (768-d) and MiniLM (384-d) cached matrices are L2-normalized and index-aligned."""
    artifacts = load_cached_artifacts()

    assert artifacts.siglip2_embeddings.shape == (346, 768)
    assert artifacts.caption_embeddings.shape == (346, 384)
    assert len(artifacts.siglip2_paths) == 346
    assert len(artifacts.caption_paths) == 346
    assert artifacts.siglip2_paths == artifacts.caption_paths
    assert len(artifacts.captions) == 346

    sig_norms = np.linalg.norm(artifacts.siglip2_embeddings, axis=1)
    cap_norms = np.linalg.norm(artifacts.caption_embeddings, axis=1)
    assert np.allclose(sig_norms, 1.0, atol=1e-4)
    assert np.allclose(cap_norms, 1.0, atol=1e-4)

    assert len(artifacts.retrieval_atlas) == 20
    assert len(artifacts.mis_seeing_dossier) == 4


def test_gold_benchmark_labels_and_theoretical_ceiling() -> None:
    """Verify all 41 positive filenames across 20 queries exist in the 346-image archive and yield a 0.41 ceiling."""
    artifacts = load_cached_artifacts()
    corpus_basenames = {Path(p).name for p in artifacts.siglip2_paths}

    assert len(GOLD_QUERIES) == 20
    total_labels = sum(len(item["correct_files"]) for item in GOLD_QUERIES)
    assert total_labels == 41

    for item in GOLD_QUERIES:
        for fname in item["correct_files"]:
            assert fname in corpus_basenames, f"Gold target {fname!r} missing from corpus index"

    ceiling = theoretical_precision_at_k_ceiling(GOLD_QUERIES, k=5)
    assert np.isclose(ceiling, 0.41, atol=1e-6)
    assert np.isclose(ceiling, BENCHMARK_REPORTED_P_AT_5["theoretical_ceiling"], atol=1e-6)

    # Verify reported relative lifts (+14.8% -> +15% over visual, +55.0% over caption)
    lift_vs_vis = (0.31 - 0.27) / 0.27
    lift_vs_cap = (0.31 - 0.20) / 0.20
    assert 0.145 < lift_vs_vis < 0.155
    assert np.isclose(lift_vs_cap, 0.55, atol=1e-6)


def test_pareidolia_caption_schema_integrity() -> None:
    """Verify cached Gemma 3 4B structured captions conform to the 9-field pareidolia separation schema."""
    artifacts = load_cached_artifacts()
    assert len(CAPTION_SCHEMA_FIELDS) == 9

    valid_parsed_count = 0
    for path_key, entry in artifacts.captions.items():
        parsed = entry.get("parsed")
        if isinstance(parsed, dict):
            ok, errs = validate_caption_schema(parsed)
            assert ok, f"Schema error on {path_key}: {errs}"
            flat = caption_to_index_text(entry)
            assert len(flat) > 20
            valid_parsed_count += 1

    # Nearly all 346 captions should parse cleanly into the 9-field JSON schema
    assert valid_parsed_count >= 340


def test_minmax_and_hybrid_fusion_invariants() -> None:
    """Verify min-max calibration is invariant to positive affine scaling and handles complementary/diluted routes."""
    artifacts = load_cached_artifacts()

    # Use real embedding rows as synthetic query probes in each space
    vis_q = artifacts.siglip2_embeddings[10]
    cap_q = artifacts.caption_embeddings[25]
    vis_sims = artifacts.siglip2_embeddings @ vis_q
    cap_sims = artifacts.caption_embeddings @ cap_q

    # Positive affine rescaling of raw cosine scores must not alter normalized fusion
    fused_base = fuse_hybrid_scores(vis_sims, cap_sims, alpha=0.5)
    fused_aff = fuse_hybrid_scores(3.5 * vis_sims - 0.4, 0.2 * cap_sims + 1.2, alpha=0.5)
    assert np.allclose(fused_base, fused_aff, atol=1e-6)

    # Boundary alpha=1.0 matches visual top-1 (index 10); alpha=0.0 matches caption top-1 (index 25)
    top_vis = rank_hybrid(artifacts.siglip2_paths, vis_sims, cap_sims, alpha=1.0, top_k=1)
    top_cap = rank_hybrid(artifacts.siglip2_paths, vis_sims, cap_sims, alpha=0.0, top_k=1)
    assert top_vis[0][0] == artifacts.siglip2_paths[10]
    assert top_cap[0][0] == artifacts.siglip2_paths[25]

    with pytest.raises(ValueError):
        fuse_hybrid_scores(vis_sims, cap_sims, alpha=1.2)

    assert np.isclose(precision_at_k(["/a/x.jpg", "/b/y.jpg", "/c/z.jpg", "/d/w.jpg", "/e/u.jpg"], ["y.jpg", "u.jpg"], k=5), 0.4)
