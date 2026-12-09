# Seeing Machines

Multimodal retrieval-augmented generation (RAG) and pareidolia benchmark over a 346-image synthetic procedural archive, combining `SigLIP 2` visual-text embeddings with structured 9-field JSON captions from 4-bit NF4 `Gemma 3 4B` and `all-MiniLM-L6-v2` via min-max normalized score fusion.

- **Interactive Benchmark & Retrieval Atlas:** [https://pxlphase.github.io/Seeing-Machines/](https://pxlphase.github.io/Seeing-Machines/)
- **Pipeline Notebook (Colab T4 / Local CUDA):** [`notebooks/seeing_machines.ipynb`](notebooks/seeing_machines.ipynb)

![Seeing Machines Overview](assets/overview.png)

## System Architecture

![Seeing Machines System Architecture](assets/architecture.svg)

Because every frame in the 346-image corpus originates from deterministic procedural systems (`TouchDesigner` particle solvers, 2D fluid simulations, and `GLSL` shaders) with no depicted real-world objects, the pipeline can directly audit when vision-language models separate literal visual structure from hallucinated figurative resemblance:

1. **Route A — Joint Visual-Text Space (`google/siglip2-base-patch16-224`):** Encodes all 346 frames and incoming text queries into $L_2$-normalized 768-dimensional vectors (`cached artifacts/embeddings_siglip2.npy`), capturing continuous color, luminance, and geometric contour similarity without intermediate text bottlenecks.
2. **Route B — Structured Pareidolia Captioning (`google/gemma-3-4b-it`, 4-bit NF4 + `all-MiniLM-L6-v2`):** Runs 4-bit NormalFloat (`bitsandbytes`, `fp16` compute, greedy decoding, `seed = 42`) to emit a strict 9-field JSON record per frame (`literal_description`, `perceived_subject`, `resemblance_confidence` $\in \{\text{abstract}, \text{low}, \text{medium}, \text{high}\}$, `composition`, `color_palette`, `texture`, `mood`, `notable_elements`, `ambiguous_or_uncertain`). Flattened records are indexed into 384-dimensional unit vectors (`cached artifacts/caption_embeddings.npy`).
3. **Min-Max Score Calibration & Hybrid Fusion (`seeing_machines_eval.py`):** Because `SigLIP 2` pairwise-sigmoid cosine similarities and `MiniLM` sentence cosine similarities occupy incompatible numerical intervals, each route is min-max normalized across the 346-frame corpus per query before convex combination:

$$S_{\text{hybrid}}(q, i) = \alpha \cdot \frac{s_{\text{vis}}(q, i) - \min_j s_{\text{vis}}(q, j)}{\max_j s_{\text{vis}}(q, j) - \min_j s_{\text{vis}}(q, j) + \epsilon} + (1 - \alpha) \cdot \frac{s_{\text{cap}}(q, i) - \min_j s_{\text{cap}}(q, j)}{\max_j s_{\text{cap}}(q, j) - \min_j s_{\text{cap}}(q, j) + \epsilon}$$

4. **Grounded VLM Critic (`Gradio`):** Exposes live `alpha` interpolation (`0.0` to `1.0`) and compares text-only RAG (retrieved JSON captions in prompt context) against direct multimodal grounding (top-2 retrieved images resized to `448 px` within a 15 GB T4 VRAM budget).

## Quantitative Results

Evaluated on 20 hand-labeled queries spanning figurative pareidolia, structural geometry, motion cues, and chromatic tone (`41` ground-truth positive labels across `346` frames, `1–4` positives per query). Because sparse queries have fewer than 5 positives in the archive, the maximum achievable mean `Precision@5` is **`0.410`** (`41 / 100`), not `1.000`.

| Retrieval Route | Embedding Tensor | Mean `Precision@5` | Share of `0.41` Ceiling | Relative Lift of Hybrid (`α = 0.5`) |
| :--- | :---: | :---: | :---: | :---: |
| Caption-only (`4-bit Gemma 3 4B` JSON + `MiniLM-L6-v2`) | `(346, 384)` | `0.20` | `49%` | `+55%` (`0.20 → 0.31`) |
| Visual-only (`SigLIP 2` `base-patch16-224`) | `(346, 768)` | `0.27` | `66%` | `+15%` (`0.27 → 0.31`) |
| **Hybrid Score Fusion (`α = 0.5`, min-max calibrated)** | **`768 + 384`** | **`0.31`** | **`76%`** | **Baseline best (`+15%` / `+55%`)** |
| Theoretical Gold-Set Ceiling (`41` positives / `20 × 5` slots) | — | `0.41` | `100%` | — |

### Representative Per-Query Regime Breakdown

| Query Regime | Example Queries | Visual `P@5` | Caption `P@5` | Hybrid `P@5` | Mechanism |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Cross-route synergy** | `"dark and shadowy composition"`, `"scattered random noise"`, `"thin wispy strands"` | `0.00 – 0.20` | `0.00 – 0.20` | **`0.40`** | Disjoint true positives ranked #3–#8 in each route rise into Top-5 after min-max fusion |
| **Caption-dominant structure** | `"a human figure"`, `"a grid or lattice structure"` | `0.00` | **`0.40`** | **`0.40`** | Explicit `perceived_subject` / `notable_elements` fields recover structural pareidolia missed by `SigLIP 2` |
| **Caption dilution failure** | `"cool blue tones"` | **`0.60`** | `0.00` | `0.20` | Fixed `α = 0.5` injects flat caption noise over high-confidence continuous chromatic matches |

## Quickstart

```bash
# 1. Install dependencies in a virtual environment
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 2. Run CPU smoke tests against precomputed 346-image embeddings and 9-field JSON captions (<1s)
pytest -q tests/test_smoke.py

# 3. Inspect cached corpus shapes and theoretical Precision@5 ceiling from Python
python -c "from seeing_machines_eval import load_cached_artifacts, theoretical_precision_at_k_ceiling; a = load_cached_artifacts(); print(a.siglip2_embeddings.shape, a.caption_embeddings.shape, theoretical_precision_at_k_ceiling())"
```

To re-run end-to-end 4-bit `Gemma 3 4B` captioning and launch the four interactive `Gradio` interfaces on a GPU runtime, open [`notebooks/seeing_machines.ipynb`](notebooks/seeing_machines.ipynb) on a 15 GB T4 GPU (Google Colab or local CUDA) and point `CFG["drive_root"]` to an image directory.

## Limitations & Failure Modes

- **Static global fusion weight (`α = 0.5`) dilutes chromatic queries:** On purely perceptual color queries (`"cool blue tones"`), `SigLIP 2` achieves `P@5 = 0.60` while `MiniLM` over discrete `color_palette` strings scores `0.00`, dragging fused precision down to `0.20`. Next step: replace static `α` with query-adaptive gating $\alpha(q)$ driven by per-route score entropy (or top-1 to median z-score margin) so flat, uninformative route distributions are down-weighted automatically.
- **Schema conservatism vs. figurative recall trade-off (`"tree"` vs. `"galaxy"`):** Instructing `Gemma 3 4B` not to force object names in `literal_description` suppressed true conical silhouette recall on `"tree"` (labeled `"abstract"`, `0.00` caption recall), yet did not prevent rationalized pareidolia on `"a galaxy or nebula"` (where radial `GLSL` kaleidoscope streaks were justified as cosmic glow). Multi-sample self-consistency or calibrated VLM log-probs over `resemblance_confidence` are needed instead of single greedy JSON decoding.
- **Irreversible mood hallucination at index time (`"a calm and peaceful scene"`):** A stark high-contrast monochrome pattern was captioned `"serene, contemplative"` by `Gemma 3 4B`, causing `MiniLM` to rank it #1 ahead of low-contrast warm gradients. Because caption text is frozen at index build time, retrieval has no visual verification loop unless top-K candidates are re-ranked by a multimodal cross-encoder.
- **Statistical resolution of the 20-query single-annotator benchmark:** With 20 queries (`100` Top-5 slots, `41` positives), a `0.04` shift in mean `Precision@5` corresponds to `4` retrieved slots. Expanding to `>=100` stratified queries with multi-rater inter-annotator agreement (Cohen's $\kappa$) is required before claiming fine-grained significance across model checkpoints.
