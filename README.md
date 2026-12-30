# SVD Image Compression

Compresses a grayscale photo with an SVD built by hand from the eigendecomposition of `AᵀA`, using only NumPy and Matplotlib.

![Singular values, error by rank, and the rank-100 image](Figure_1.png)

At rank 100, the 4032 × 3024 photo needs about 17× fewer stored values, with about 8% relative error.

## Run

```bash
python3 -m pip install numpy matplotlib
python3 imageCompression.py
```

To use your own image, change the filename in `imageCompression.py`.
