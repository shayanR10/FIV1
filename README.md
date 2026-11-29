# FIV1.2

### Work in Progress

Building upon the original single-stream ConvNeXt baseline, FIV1.2 introduces an advanced triple-stream multi-modal architecture, cross-attention fusion, orthogonal contrastive loss, custom Sharpness-Aware Minimization (SAM) optimization, post-hoc temperature calibration, and an end-to-end automated data curation pipeline combining PBDB taxonomy alignment, SigLIP 2 specimen filtering, SAM 2 background stripping, and Open3D 3D mesh rendering.

---

## Data Pipeline & Curation Architecture

### 1. Multi-Source Scientific Scraper (`GBIF` + `iDigBio` + `MorphoSource`)
FIV1.2 automates dataset generation across 2D specimen photography and 3D paleontological scans while enforcing open academic licensing (`CC0` and `CC-BY` allowlists, rejecting `-NC` / `-ND` restrictions on 2D archives):

- **PBDB Taxonomic Alignment:** Queries the live Paleobiology Database API (`base_name=Dinosauria&status=accepted`) to normalize candidate genera/species and map every accepted taxon to its parent hierarchy (`genus`, `subfamily`, `family`, `superfamily`, `infraorder`).
- **2D Specimen Acquisition (`GBIF` + `iDigBio`):** Pulls verified `FOSSIL_SPECIMEN` still-image occurrences, deduplicates records via SHA-256 content hashes, and logs full provenance (`institutionCode`, `catalogNumber`, `datasetKey`, coordinates, license, and SHA-256) to `manifests/gbif_records.jsonl`.
- **3D Fossil Mesh Acquisition (`MorphoSource`):** Searches open-access 3D meshes (`PLY`, `OBJ`, `STL`, `GLB`), validates binary/ASCII headers, and classifies meshes into three morphological tiers (`isolated_element`, `skull_or_vertebrae`, `whole_skeleton`) using vertex/triangle topology and bounding-box aspect ratios.

### 2. Zero-Shot Visual Curation & Preprocessing
- **SigLIP 2 Fossil Verification (`google/siglip2-base-patch16-224`):** Evaluates downloaded specimen candidates against positive taxon-specific fossil prompts (`"a photo of a fossil dinosaur bone, tooth, or skull of {taxon}"`, `"a museum dinosaur skeleton exhibit of {taxon}"`) versus negative distractor prompts (maps, charts, label cards, bare rock outcrops, CGI renders). Candidates must clear `best_pos ≥ 0.15` and `best_pos > best_neg` before entering the dataset.
- **SAM 2 Background Stripping (`sam2.1_t.pt`):** Segments foreground fossil specimens from museum mounts, pedestals, and rock background noise, exporting RGBA alpha-masked specimen cutouts (`fossil_masked_dataset/`).
- **Automated Multi-View 3D Mesh Rendering (`Open3D`):** Renders 3D fossil scans into multi-angle spatial depth/normal projections for Stream 3 ingestion.
- **Empty-Class Filtering & Auto-Discovery:** Dataset loaders automatically resolve nested image roots and filter empty taxon directories (`allow_empty=True` + active target remapping) so output neurons only allocate to populated species.

---

## Model Architecture

### 1. Triple-Stream Pipeline & Anti-Memorization Guards
FIV1.2 processes macro morphology, micro-surface textures, and 3D spatial geometry in parallel before fusing them into a unified representation:

- **Stream 1 (Macro Morphology):** Powered by BioCLIP-2 Vision Transformer (`hf-hub:imageomics/bioclip-2`), extracting global semantic biological representations projected down to 256 dimensions via LayerNorm and GELU activations (`z₁`). Bottom transformer blocks (`75%`) are selectively frozen while the top blocks (`ln_post`, `proj`, `head`) fine-tune with layer-wise learning rate decay (`decay = 0.75`).
- **Stream 2 (Micro-Texture Analysis):** Powered by ConvNeXt-Tiny paired with `Stream2NoiseGuard` (Gaussian blur + LAB-space CLAHE local contrast enhancement + 10% Laplacian edge blending + aggressive `0.3–0.6` scale random resized crops) to isolate bone grain, trabecular structure, and matrix textures without memorizing background artifacts, projected to 256 dimensions (`z₂`).
- **Stream 3 (3D Spatial Geometry):** Powered by a second ConvNeXt-Tiny backbone configured for multi-view depth/normal renders, projected to 256 dimensions (`z₃`). Includes an automated zero-tensor guard (`spatialIN.abs().sum() == 0`) that forces `z₃ = 0` when 3D data is absent, preserving full backward compatibility on 2D-only field images.

### 2. Cross-Attentive Fusion Neck
To ensure true cross-modal interaction rather than a degenerate linear projection, stream vectors are stacked into a sequence tensor `Z = [z₁; z₂; z₃] ∈ ℝ^(B × 3 × 256)` before multi-head attention and learned stream gating:

`gate = σ(Linear([z₁; z₂; z₃]))`

`fused = (LayerNorm(Attention([z₁, z₂, z₃]) + [z₁, z₂, z₃]) × gate).reshape(Batch, -1)`

---

## Multi-Task Hierarchical (MTL) Heads & Loss Calculations

The model features six concurrent classification heads (`Species + Unknown` + 5 PBDB taxonomic ranks) using Multi-Sample Dropout (`MSDhead`, `numsamples1 = 5`, `p = 0.2`) to stabilize training on sparse fossil classes.

- **Total Network Loss (`L_total`):** Combines label-smoothed cross-entropy across all populated taxonomic heads with hierarchical rank weighting and an orthogonal stream penalty:

  `L_total = L_species + ∑ (w_r × L_rank_r) + L_ortho`   *(for all ranks `r` with valid targets in the batch)*

- **Species Classification Loss (`L_species`):** Cross-Entropy with label smoothing (`ε = 0.1`) applied directly to the target distribution:

  `L_species = -∑ [ ((1 - ε) × y_i + ε / C) × log(ŷ_i) ]`

- **Hierarchical Rank Weights (`w_r`):**
  - Genus: `w_genus = 0.50`
  - Family: `w_family = 0.25`
  - Superfamily / Subfamily / Infraorder: `w_r = 0.15`

- **Orthogonal Stream Contrastive Loss (`L_ortho`):** Prevents representation collapse across streams by penalizing cosine similarity between L2-normalized stream projections (`ẑ₁, ẑ₂, ẑ₃`):

  `L_ortho = (α / 3) × ( |⟨ẑ₁, ẑ₂⟩| + |⟨ẑ₁, ẑ₃⟩| + |⟨ẑ₂, ẑ₃⟩| )`

  *(where `α = 0.1`, and `ẑ = z / (‖z‖₂ + 10⁻⁸)`)*

---

## Optimization Math & Numerical Stability Protocol

To train ViT-L/14 (`BioCLIP-2`) + dual ConvNeXt backbones safely on T4 GPUs without FP16 exponent overflow or `NaN` gradient explosions, FIV1.2 executes full `float32` precision with micro-batching (`batch_size = 4`), global gradient norm clipping (`max_norm = 1.0`), and a custom Sharpness-Aware Minimization (`SAM`) optimizer wrapped around `AdamW`:

### SAM Two-Step Perturbation Calculus
1. **First Forward-Backward Pass:** Evaluates `L` in `float32` (skipping any rank head whose batch targets are all `-1`) and computes initial gradients `∇_W L`.
2. **Finite-State Gradient Filtering (`_grad_norm`):** Filters all parameter gradients with `torch.isfinite` before computing the global L2 norm, preventing `NaN` propagation or division-by-zero.
3. **Adversarial Perturbation Vector (`δ_adv`):** Shifts weights into a local adversarial neighborhood (`ρ = 0.05`) while cloning original parameters to `old_p`:

   `δ_adv = ρ × ( ∇_W L / (‖∇_W L‖₂ + 10⁻¹²) )`

   `W_perturbed = W + δ_adv`

4. **Second Forward-Backward Pass:** Re-evaluates loss at the perturbed weights:

   `L_p = L(W + δ_adv)`

5. **Defensive Weight Rollback Check:** If `L_p` is non-finite (`not torch.isfinite(L_p)`), training immediately aborts the update, restores weights from `old_p`, clears gradients, and skips the batch.
6. **Clipped Parameter Update:** Restores `old_p`, clips global gradient norms (`max_norm = 1.0`), and applies the `AdamW` step:

   `W ← W - η × ∇_W L_p`

- **Safe Logit Bounding (`safe_logits`):** All six classification heads pass through a safety wrapper prior to loss evaluation, clamping logits to `[-30.0, 30.0]` and sanitizing `NaN`/infs:

  `logits_safe = clamp(nan_to_num(logits, 0.0), -30.0, 30.0)`

---

## Post-Hoc Calibration, OOD Handling & PBDB Fallback Logic

To eliminate overconfident softmax predictions on rare species and handle out-of-distribution specimens (e.g., modern bones, rocks, non-fossil objects), FIV1.2 calibrates each head independently on a held-out calibration split (`validation_calibration`):

- **Inverse-Frequency Weighted Temperature Scaling:** Fits a per-head scalar temperature `T_h ∈ [0.05, 100.0]` via `L-BFGS` (`strong_wolfe` line search) weighted inversely by class frequency so rare dinosaur taxa contribute equally during calibration:

  `P_calibrated(h) = softmax(logits_h / T_h)`

- **Inference Confidence Thresholds (`confidencelevel = (0.85, 0.50)`):**
  - **High Confidence (`p_max ≥ 0.85`):** Confirms exact species-level identification.
  - **Medium Confidence (`0.50 ≤ p_max < 0.85`):** Triggers graceful taxonomic fallback, climbing the live PBDB parent tree (`fallingback`) to the accepted `genus`, `subfamily`, `family`, `superfamily`, or `infraorder`.
  - **Low Confidence / OOD (`p_max < 0.50`):** Refuses species-level commitment and defaults to the broadest matching PBDB clade (`Unidentified Dinosauria` if unresolved).
