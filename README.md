# SVD Image Compression

Compress a photo with a singular value decomposition built by hand from the eigendecomposition of `AᵀA`, using only NumPy and Matplotlib.

This is a solution to the open challenge in [Challenge_SVD_ImageCompression_7.1-7.2.pdf](Challenge_SVD_ImageCompression_7.1-7.2.pdf).

![Singular value spectrum, relative error by rank, and the rank-100 reconstruction](Figure_1.png)

## How it works

A grayscale image is an `m × n` matrix `A`, and the SVD writes it as a sum of rank-one pieces ordered by importance:

```text
A = σ₁u₁v₁ᵀ + σ₂u₂v₂ᵀ + ... + σᵣuᵣvᵣᵀ,   σ₁ ≥ σ₂ ≥ ... ≥ 0
```

Keeping only the first `k` pieces gives `A_k`, the best rank-`k` approximation of `A`.

The script does the following:

1. Loads the image and converts it to grayscale with luminosity weights `(0.2126, 0.7152, 0.0722)`.
2. Gets `V` and `σᵢ²` from `np.linalg.eigh(AᵀA)`, then computes `uᵢ = Avᵢ / σᵢ`.
3. Checks that `UΣVᵀ` reproduces `A`.
4. Measures the relative error `‖A - A_k‖ / ‖A‖` every 50 ranks and overlays the Eckart-Young prediction from the discarded singular values.
5. Displays the rank-100 image and prints its storage ratio, `mn / (k(m + n + 1))`.

## Usage

```bash
python3 -m pip install numpy matplotlib
python3 imageCompression.py
```

Run it from the repository root, because the image path is relative.
The error sweep rebuilds the full-size image at about 60 ranks, so it can take a while; the current rank is printed as it goes.

To use your own image, change the filename passed to `load_grayscale` in `imageCompression.py`.
PNG is the easiest format to load.
To change the displayed rank, edit `k = 100` near the end of the script and update the plot title to match.

## Results

For the included 4032 × 3024 photo at rank 100:

| Measure | Value |
| --- | --- |
| Relative error | about 8% |
| Values stored | 705,700 instead of 12,192,768 |
| Storage ratio | about 17.3× |

The singular values fall steeply at first and then level into a long tail, so most of the image is captured by a small fraction of the 3024 possible ranks.
The measured error matches the Eckart-Young prediction at every rank tested.

The storage ratio counts matrix entries, not bytes on disk, so it is not directly comparable to PNG or JPEG file sizes.

## Limitations

- Output is grayscale only.
- The script displays its figure but does not save a compressed file.
- Forming `AᵀA` squares the condition number, so very small singular values lose accuracy.
- Rank-deficient images, such as a solid color, are not handled because computing `U` divides by singular values that are zero.
