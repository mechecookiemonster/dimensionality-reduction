# dimensionality-reduction-analysis

Dimensionality Reduction Methods on Sparse Data

Comparative analysis of dimensionality reduction techniques (PCA, UMAP, t-SNE, LLE, NMF) applied to sparse user-item matrices and image data. Implements location-based imputation for missing demographics, evaluates speed-quality trade-offs in ML pipelines, and demonstrates SVD applications in image compression and video background separation.

## Setup

Open in Google Colab or run locally:

```bash
pip install numpy pandas scikit-learn scipy umap-learn opencv-python matplotlib seaborn
```

Upload `Ratings.csv` and `Users.csv` when prompted (Book Recommendation Dataset from Kaggle).

## Tasks

1. **Sparse Features Classification** — Age prediction from 280k×300k user-book interactions
2. **MNIST Visualization** — 6 DR methods compared on digit clustering quality
3. **Image Compression** — SVD-based rank approximation analysis
4. **Video Background Separation** — Low-rank decomposition for foreground extraction

Academic project exploring practical applications of dimensionality reduction.

**Stack:** Python, scikit-learn, SciPy (sparse), UMAP, OpenCV, pandas

**Data:** [Book Recommendation Dataset](https://www.kaggle.com/datasets/arashnic/book-recommendation-dataset) · [MNIST](http://yann.lecun.com/exdb/mnist/)
