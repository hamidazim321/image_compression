import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

img = Image.open('./images/dog.jpg').convert('L')
A = np.array(img)
A = A.astype(float) / 255.0

def svd_compress(A, p):
  A_compressed = np.zeros_like(A)
  eigenvalue , eigenvector = np.linalg.eigh(A.T @ A)
  idx = np.argsort(eigenvalue)[::-1]
  eigenvalue = eigenvalue[idx]
  eigenvector = eigenvector[:, idx]
  V_p = eigenvector[:, :p]
  
  A_compressed = A @ V_p @ V_p.T
  return A_compressed
p = 50
A_compressed = svd_compress(A, p)

A_compressed_uint8 = (A_compressed * 255).astype(np.uint8) 
compressed_img = Image.fromarray(A_compressed_uint8)
compressed_img.save('./images/dog_compressed.jpg')

fig, axes = plt.subplots(1, 2, figsize=(12, 6))

axes[0].imshow(A, cmap='gray')
axes[0].set_title("Original Image (High Rank)")

axes[1].imshow(A_compressed, cmap='gray')
axes[1].set_title(f"Compressed Image (Basis p={p})")

plt.show()

