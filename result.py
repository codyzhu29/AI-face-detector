import matplotlib.pyplot as plt
import numpy as np

# 横轴：7 个测试数据集
x_labels = ["StyleGAN", "StableD.", "LatentD.", "FLUX", "Fake", "Real", "Total"]
x = np.arange(len(x_labels))

# 六种训练方法的名字（对应每一行）
methods = ["Zero-shot", "4shot StyleGAN", "4shot StableD.", "4shot LatentD.", "4shot FLUX", "16-shot"]

# 每一行是一个训练方法在 7 个测试集上的准确率
accuracy = np.array([
    [21.6, 18.4, 30.4, 1.6, 18.0, 76.9, 47.45],  # Zero
    [73.6, 69.6, 49.2, 32.4, 56.2, 67.0, 61.6],  # GAN
    [48.8, 78.8, 31.2, 31.6, 47.6, 87.5, 67.55], # Stable
    [78.8, 69.6, 72.8, 4.0, 56.3, 57.2, 56.75],  # Latent
    [6.4, 35.2, 7.6, 97.2, 36.6, 90.7, 63.65],   # Flux
    [89.2, 98.0, 58.8, 92.0, 84.5, 80.9, 82.70]  # All
])

plt.figure(figsize=(10, 6))

# 一条折线 = 一行（一个训练方法）
for i, method in enumerate(methods):
    plt.plot(x, accuracy[i], marker='o', label=method)

plt.xticks(x, x_labels)
plt.xlabel("Test Dataset")
plt.ylabel("Accuracy (%)")
plt.title("Accuracy of Each Training Method Across Test Datasets")
plt.grid(True, linestyle='--', alpha=0.4)
plt.legend(title="Training Method", bbox_to_anchor=(1.05, 1), loc='upper left')
plt.tight_layout()
plt.show()
