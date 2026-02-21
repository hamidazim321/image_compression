import numpy as np
from PIL import Image
import matplotlib.pyplot as plt



img = Image.open('./images/dog.jpg').convert('L')
A = np.array(img)
A = A.astype(float) / 255.0

n = A.shape[0]
x = np.linspace(-1, 1, n)
p = 500
B = np.column_stack([x**i for i in range(p)])
Q,R = np.linalg.qr(B)

A_projected = Q @ Q.T @ A

E = np.linalg.norm(A - A_projected, 'fro')
A_norm = np.linalg.norm(A, 'fro')
relative_error = E / A_norm

n, m = A.shape
original_elements = n * m
compressed_elements = (n * p) + (p * m)

reduction_percentage = (1 - (compressed_elements / original_elements)) * 100

print(f"Original elements: {original_elements:,}")
print(f"Compressed elements: {compressed_elements:,}")
print(f"Storage Reduction: {reduction_percentage:.2f}%")
print(f"Relative Error: {relative_error:.4f}")

fig, axes = plt.subplots(1, 2, figsize=(12, 6))

axes[0].imshow(A, cmap='gray')
axes[0].set_title("Original Image (High Rank)")

axes[1].imshow(A_projected, cmap='gray')
axes[1].set_title(f"Compressed Image (Basis p={p})")

plt.show()

