Link to repo: https://github.com/isoknockknock/hexagonal-sampling

# Hexagonal vs. Square Sampling for Digital Image Processing

Implementation-based experimental study accompanying the project proposal
*"A Comprehensive Analysis of Hexagonal Sampling and Comparison with Square Sampling for Digital Image Processing"*.

Operators are written **once, for any lattice** (`hexproc/ops.py`) and run unchanged on the square grid and on a hexagonal lattice of equal sample density, so differences come from the lattice, not from implementation differences.

## Contents
| Path | What |
|---|---|
| `hexproc/lattice.py` | `SquareLattice`, `HexLattice` (odd-row storage, axial neighbour offsets, equal-density spacing d=1.0746) |
| `hexproc/convert.py` | square→hex (cubic), hex→square (cubic spline in axial coords) and `JincInterpolator` (isotropic Lanczos-jinc, both lattices) |
| `hexproc/ops.py` | mean/Gaussian filters, central/Sobel-type/DoG/Scharr gradients, unsharp & Laplacian sharpening, erosion/dilation/opening/closing |
| `hexproc/metrics.py`, `synth.py` | MSE/PSNR/SSIM, edge AUC/F1, angular error, IoU; analytic scenes |
| `experiments/exp1…exp6`, `run_all.py`, `make_figures.py` | experiments, figure and table generation |
| `tests/test_hexproc.py` | unit tests (`pytest -q tests`) |
| `results/` | raw + summary CSVs, `figures/*.png`, `tables/*.tex/csv`, logs |
| `paper/main.tex`, `paper/main.pdf` | research paper |
| `presentation/HexSampling_Final_Presentation.pptx` (+ `build_deck.js`) | final presentation |
| `docs/` | original project proposal |

## Reproduce
```bash
pip install -r requirements.txt
pytest -q tests                      # unit tests
python experiments/run_all.py        # all experiments, figures, tables (~15 min, 1 core)
cd paper && pdflatex main.tex && pdflatex main.tex     # rebuild the paper
```
Natural scenes come from `skimage.data` (camera, astronaut, moon, coins, chelsea, rocket) and need no download.
Random seeds are fixed. Timing (Exp 6) depends on the machine; the numbers in the paper were obtained on one CPU core.

## Experiments
1. **exp1_isotropy** – gain/direction (an)isotropy of operators on analytic gratings sampled natively.
2. **exp2_edges** – edge detection on analytic disks/rotated squares vs noise (AUC, F1, direction error).
3. **exp3_natural** – natural scenes under a sensor model: 3a denoising, 3b sharpening, 3c edge detection (pseudo ground truth), 3d rotation equivariance; run with `RECON=spline` and `RECON=jinc`.
4. **exp4_morphology** – orientation dependence of erosion/dilation; salt-and-pepper removal.
5. **exp5_sampling** – alias-free (Brillouin-zone) geometry; natural-scene fidelity vs sample count; plane-wave reconstruction.
6. **exp6_cost** – time, memory, taps, conversion cost.

## Headline results (details in `paper/main.pdf`)
* Compact operators (Sobel, central difference, small means) are 15–40× more isotropic on the hexagonal lattice (gain anisotropy 14–20 % → <1.5 %; direction error 2.7° → 0.07°); this advantage vanishes against Scharr or Gaussian-derivative σ ≥ 1.
* Matched denoising/sharpening on natural images: |ΔPSNR| ≤ 0.17 dB; no sample saving for natural images.
* The reconstruction kernel can reverse conclusions: round-trip PSNR hex vs square = 49.4 vs 53.2 dB (cubic spline) but 52.9 vs 51.5 dB (isotropic jinc).
* Generic hexagonal operators cost 1.0–1.5× the square ones; optimised square libraries are far faster.

## Notes / limitations
Synthetic noise model, 6 scenes at 256², pseudo ground truth for natural-image edges, jinc kernel has ≈1 % low-frequency error, operators of unequal support (7- vs 9-point) are flagged rather than hidden. See the paper's *Threats to validity*.



