# import matplotlib.pyplot as plt
# import numpy as np

# models = ["SVM", "CNN", "LCNN", "AASIST"]

# train_eer = np.array([1.24, 0.20, 0.00, 1.74])
# dev_eer   = np.array([21.47, 2.39, 0.16, 3.03])
# eval_eer  = np.array([20.69, 9.92, 6.71, 4.60])

# max_eer = max(eval_eer)

# norm_train = train_eer / max_eer
# norm_dev   = dev_eer / max_eer
# norm_eval  = eval_eer / max_eer

# x = np.arange(len(models))
# width = 0.25

# # ✅ Soft, professional color palette
# colors = {
#     "train": "#6B8EAC",   # muted blue
#     "dev":   "#90A955",   # soft olive green
#     "eval":  "#C97C5D"    # muted terracotta
# }

# plt.figure(figsize=(8, 5))

# plt.bar(x - width, norm_train, width, label="Train EER", color=colors["train"])
# plt.bar(x, norm_dev, width, label="Dev EER", color=colors["dev"])
# plt.bar(x + width, norm_eval, width, label="Eval EER", color=colors["eval"])

# plt.xticks(x, models)
# plt.ylabel("Normalized EER")
# plt.title("Normalized Performance Comparison Across Models")

# # ✅ cleaner legend
# plt.legend(frameon=False)

# # ✅ subtle grid (helps readability in papers)
# plt.grid(axis='y', linestyle='--', alpha=0.4)

# # ✅ remove top/right spines (modern style)
# ax = plt.gca()
# ax.spines['top'].set_visible(False)
# ax.spines['right'].set_visible(False)

# plt.tight_layout()

# plt.savefig("model_comparison.png", dpi=300, bbox_inches='tight')
# plt.show()

import matplotlib.pyplot as plt

# LCNN data
epochs = [1, 2, 3, 4, 5]
train_eer = [16.30, 0.78, 0.11, 0.04, 0.00]
dev_eer   = [16.62, 1.45, 0.36, 0.24, 0.16]

plt.figure(figsize=(7, 5))

# soft academic colors
plt.plot(epochs, train_eer, marker='o', color="#6B8EAC", label="Train EER")
plt.plot(epochs, dev_eer, marker='o', color="#C97C5D", label="Dev EER")

plt.xlabel("Epoch")
plt.ylabel("EER (%)")
plt.title("LCNN: Training Dynamics Across Epochs")

plt.legend(frameon=False)
plt.grid(axis='y', linestyle='--', alpha=0.4)

# clean style
ax = plt.gca()
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

plt.tight_layout()
plt.savefig("lcnn_ablation.png", dpi=300, bbox_inches='tight')
plt.show()