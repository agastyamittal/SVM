# What is an SVM?

A Support Vector Machine is a supervised learning algorithm. It is used for binary classification. Its goal is to find the optimal hyperplane that separates two classes with the max margin.

## How Training Works

This implementation uses Stochastic Gradient Descent (SGD). SGD updates weights one sample at a time rather than on the full dataset. For each sample, there are two possible cases:

**1. Correctly classified and outside the margin** (y(w dot x - b) >= 1):
Shrink the weights slightly: w = w - lr * (2 * lamdba_param * w)

**2. Misclassified or inside the margin** (y(w dot x - b) < 1):
Apply both regularization and a correction term: w = w - lr * (2 * lamdba_param * w - yi * xi) and b = b - lr * yi

Implementation of Hinge Loss.

## Strengths

There are many strengths of SVMs. Here are some of them that I came across during my learning and experience.
- Effective in high-dimensional spaces. SVM works well even in this scenario
- Memory efficient since only support vectors (datapoints on the margin lines) influence the model, not the full dataset
- Versatile. SVM can be extended to non-linear classification using the kernel trick (not implemented here, will do next)
- Robust to outliers. Since it is mainly influenced by the support vectors, it is resistant to outlier points

## Weaknesses
There are some weaknesses too.
- Doesn't scale well to large datasets. SGD implementation is O(n × features × iterations), and kernel SVMs are O(n²) to O(n³) according to online resources
- Requires feature scaling since SVMs are sensitive to the scale of input features; normalize or standardize your data before training
- Only binary classification, so multi-class requires strategies like one-vs-one or one-vs-rest
- No probability outputs. SVM only return the class, not the probability.