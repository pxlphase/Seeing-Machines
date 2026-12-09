# Seeing Machines

A multimodal retrieval system over a 346-image archive of procedural TouchDesigner and GLSL renders, built around one question: **how does a vision-language model read figurative meaning into synthetic images that were never meant to depict real-world objects?**

Because every frame comes from deterministic particle, fluid, and shader systems with known parameters, the archive serves as a controlled testbed for separating literal visual structure from VLM pareidolia.

- Interactive Retrieval Atlas: [pxlphase.github.io/Seeing-Machines](https://pxlphase.github.io/Seeing-Machines/)
- Case study: [pxlphase.github.io/projects/seeing-machines](https://pxlphase.github.io/projects/seeing-machines/)
- Notebook (Colab T4 / CUDA): [`notebooks/seeing_machines.ipynb`](notebooks/seeing_machines.ipynb)

<p>
  <img src="sample (2).jpg" width="32%" alt="Procedural filament cluster" />
  <img src="sample (4).png" width="32%" alt="Algorithmic pixel matrix" />
  <img src="sample (5).jpg" width="32%" alt="Reaction-diffusion relief" />
</p>

## Architecture

1. **Visual route (`google/siglip2-base-patch16-224`):** Encodes all 346 frames and incoming queries into normalized 768-d embeddings (`cached artifacts/embeddings_siglip2.npy`).
2. **Structured caption route (`google/gemma-3-4b-it`, 4-bit NF4 + `all-MiniLM-L6-v2`):** Generates a 9-field JSON record per frame separating `literal_description` (visual primitives only, no object nouns) from `perceived_subject` and `resemblance_confidence` (`abstract | low | medium | high`), indexed as 384-d embeddings (`cached artifacts/caption_embeddings.npy`).
3. **Min-max hybrid fusion (`seeing_machines_eval.py`):** Per-query min-max normalization brings both cosine similarity distributions onto `[0, 1]` before linear blending `alpha * siglip2_norm + (1 - alpha) * caption_norm`, exposed alongside caption- vs. pixel-grounded chat in `Gradio`.

## Results (20 Labeled Queries, 346 Frames)

Each query has 1 to 4 true matches in the archive (`41` total positive labels across `100` Top-5 slots), setting the maximum achievable mean `Precision@5` ceiling at **`0.41`**.

| Route | Mean `Precision@5` | Share of `0.41` Ceiling | Hybrid Relative Lift |
| :--- | :---: | :---: | :---: |
| Caption-only (`4-bit Gemma 3 4B` + `MiniLM`) | `0.20` | `49%` | `+55%` (`0.20 → 0.31`) |
| Visual-only (`SigLIP 2`) | `0.27` | `66%` | `+15%` (`0.27 → 0.31`) |
| **Hybrid (`alpha = 0.5`)** | **`0.31`** | **`76%`** | — |

- **Where fusion helps:** Hybrid reached `0.40` on *"dark and shadowy composition"*, *"scattered random noise"*, and *"thin wispy strands"* where single routes scored `0.00–0.20` by promoting disjoint mid-ranked positives into the Top 5.
- **Where captions carry structure:** On *"a human figure"* and *"a grid or lattice structure"*, captions scored `0.40` vs. `0.00` for `SigLIP 2`.
- **Where static `alpha = 0.5` hurts:** On *"cool blue tones"*, `SigLIP 2` scored `0.60`, captions `0.00`, and hybrid dropped to `0.20` because per-query min-max stretches flat caption noise to `1.0`.

## Quickstart

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# Validate cached 346-image embeddings, 9-field JSON schema, and fusion math (<1s on CPU)
pytest -q tests/test_smoke.py
```

To run 4-bit `Gemma 3 4B` captioning and the interactive `Gradio` apps end to end, open [`notebooks/seeing_machines.ipynb`](notebooks/seeing_machines.ipynb) on a 15 GB T4 GPU.

## Failure Modes

- **Fixed `alpha = 0.5` dilution:** Needs query-adaptive gating $\alpha(q)$ based on pre-normalization score margin or Reciprocal Rank Fusion (RRF).
- **Schema conservatism vs. recall:** Discouraging object nouns in `literal_description` caused a conical evergreen particle render (*"tree"*) to be tagged `"abstract"` and missed by text search, while radial GLSL symmetries were still rationalized as *"a galaxy or nebula"*.
- **Frozen index-time mood errors:** High-contrast stark patterns captioned as *"serene, contemplative"* outranked calmer gradients on *"a calm and peaceful scene"* with no visual reranker to catch the caption error at query time.
- **Benchmark size:** 20 single-annotator queries (`100` Top-5 slots); differences of `0.04` represent 4 retrieved slots.
