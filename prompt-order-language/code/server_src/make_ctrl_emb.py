"""Control text embeddings: (ctrl) index 0 = English embeddings paired with a RANDOM other caption (permutation seed 7); (null) all zeros."""
import numpy as np, torch
R = "$ROOT/"
E = np.load(R + "data/ml_text_emb.npy")
perm = torch.randperm(E.shape[1], generator=torch.Generator().manual_seed(7)).numpy()
C = np.zeros_like(E); C[0] = E[0][perm]; np.save(R + "data/ml_text_emb_ctrl.npy", C)
np.save(R + "data/ml_text_emb_null.npy", np.zeros_like(E)); print("ctrl/null embeddings saved")
