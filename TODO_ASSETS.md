# Asset Capture Checklist (`Seeing-Machines`)

`assets/overview.png` (corpus + 9-field JSON schema + `Precision@5` benchmark composite) and `assets/architecture.svg` (dual-route multimodal RAG architecture) are generated and committed, alongside the interactive web atlas at `https://pxlphase.github.io/Seeing-Machines/`.

## Optional Screen Recording to Add Later

- **Target path:** `assets/demo.gif` (or `assets/demo.mp4` <= 8 MB)
- **Duration & resolution:** 10–14 seconds, `1280x720` @ 24 fps
- **Exact sequence to record:**
  1. Open the Level 3 Gradio Hybrid Retrieval & Multimodal Grounding tab in `notebooks/seeing_machines.ipynb`.
  2. Query `"dark and shadowy composition"` or `"a grid or lattice structure"` and drag the `alpha` slider from `1.0` (`SigLIP 2` visual-only) -> `0.5` (hybrid score fusion) -> `0.0` (4-bit `Gemma 3 4B` caption-only) to show complementary frames entering the Top-5 gallery.
  3. Trigger one grounded VLM response comparing caption-context vs. direct 448 px pixel-context grounding.
