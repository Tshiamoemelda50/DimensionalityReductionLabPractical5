Dimensionality Reduction Lab (PCA, LDA, KPCA, t-SNE)

Analysis Questions & Answers

1. Explained Variance

The explained variance decreases as the number of components increases, because each new component explains less variance than the previous one.

In the Wine dataset:

First 2 PCs explain ~55%.

First 3 PCs explain ~66%.

About 9–10 PCs are needed to reach ~95% variance.

2. PCA vs. LDA

PCA projects data by maximizing variance, without using class labels.

LDA projects data by maximizing class separability, which directly benefits classification tasks.

As a result, LDA typically achieves higher accuracy than PCA when used as a preprocessing step for classification.

3. KPCA Gamma Parameter

With γ=0.01 (too small): the transformation underfits, classes overlap, and separation is poor.

With γ=100 (too large): the transformation overfits, resulting in noisy and unstable separation.

With γ≈15 (medium): the classes are separated cleanly, producing the best linear separability.

4. Classifier Performance

Original Wine data: Logistic Regression achieved high accuracy (~97–98%).

PCA-transformed (2 PCs): Accuracy dropped slightly (~96%) because some discriminative information was lost.

LDA-transformed: Accuracy was higher than PCA (closer to the original data performance), since LDA uses label information.

Observation: LDA > PCA for classification; PCA is still useful for dimensionality reduction with less accuracy loss.

5. Limitations

When PCA fails: PCA fails on nonlinear datasets such as half-moons or concentric circles, because it only captures linear variance.

How KPCA helps: KPCA maps data into a higher-dimensional feature space using the RBF kernel, making nonlinear structures linearly separable.