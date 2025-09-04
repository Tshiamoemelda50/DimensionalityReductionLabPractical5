# dimensionality_reduction_lab.py
import numpy as np
import matplotlib.pyplot as plt
from sklearn import datasets
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.manifold import TSNE

# === Load dataset ===
print("=== Loading Wine dataset from UCI ===\n")
wine = datasets.load_wine()
X, y = wine.data, wine.target
target_names = wine.target_names

# Standardize
X_std = StandardScaler().fit_transform(X)

# === PCA from scratch ===
print("=== PCA (from scratch) ===\n")
cov_mat = np.cov(X_std.T)
eigen_vals, eigen_vecs = np.linalg.eig(cov_mat)

# Explained variance
tot = sum(eigen_vals)
var_exp = [(i / tot) for i in sorted(eigen_vals, reverse=True)]
cum_var_exp = np.cumsum(var_exp)

print("Eigenvalues:\n", eigen_vals)
print("\nExplained variance ratio:\n", var_exp)
print("\nCumulative explained variance:\n", cum_var_exp)

# 2D projection
eigen_pairs = [(np.abs(eigen_vals[i]), eigen_vecs[:, i]) for i in range(len(eigen_vals))]
eigen_pairs.sort(key=lambda k: k[0], reverse=True)
w = np.hstack((eigen_pairs[0][1][:, np.newaxis],
               eigen_pairs[1][1][:, np.newaxis]))
X_pca_scratch = X_std.dot(w)

plt.figure(figsize=(6, 5))
for lab, col in zip(np.unique(y), ['r', 'g', 'b']):
    plt.scatter(X_pca_scratch[y == lab, 0],
                X_pca_scratch[y == lab, 1],
                label=target_names[lab],
                alpha=0.7)
plt.xlabel('PC 1')
plt.ylabel('PC 2')
plt.title("PCA (from scratch)")
plt.legend()

# === PCA with scikit-learn ===
print("\n=== PCA (scikit-learn) ===\n")
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_std)
print("Explained variance ratio:", pca.explained_variance_ratio_)

plt.figure(figsize=(6, 5))
for lab, col in zip(np.unique(y), ['r', 'g', 'b']):
    plt.scatter(X_pca[y == lab, 0],
                X_pca[y == lab, 1],
                label=target_names[lab],
                alpha=0.7)
plt.xlabel('PC 1')
plt.ylabel('PC 2')
plt.title("PCA (scikit-learn)")
plt.legend()

# === LDA ===
print("\n=== Linear Discriminant Analysis (LDA) ===\n")
lda = LDA(n_components=2)
X_lda = lda.fit_transform(X_std, y)

plt.figure(figsize=(6, 5))
for lab, col in zip(np.unique(y), ['r', 'g', 'b']):
    plt.scatter(X_lda[y == lab, 0],
                X_lda[y == lab, 1],
                label=target_names[lab],
                alpha=0.7)
plt.xlabel('LD 1')
plt.ylabel('LD 2')
plt.title("LDA")
plt.legend()

# === t-SNE ===
print("\n=== t-SNE ===\n")
tsne = TSNE(n_components=2, random_state=42, perplexity=30)
X_tsne = tsne.fit_transform(X_std)

plt.figure(figsize=(6, 5))
for lab, col in zip(np.unique(y), ['r', 'g', 'b']):
    plt.scatter(X_tsne[y == lab, 0],
                X_tsne[y == lab, 1],
                label=target_names[lab],
                alpha=0.7)
plt.xlabel('t-SNE 1')
plt.ylabel('t-SNE 2')
plt.title("t-SNE")
plt.legend()
plt.show()
