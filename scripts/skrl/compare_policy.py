"""讀取比較實驗的 skrl checkpoint，給 play_compare.py 與 eval_compare.py 共用。"""

import torch


def load_policy(path, device):
    """觀測正規化 + MLP，取平均動作（不加探索雜訊）。"""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    w, norm = ckpt["policy"], ckpt["observation_preprocessor"]
    mean, std = norm["running_mean"].float(), norm["running_variance"].float().sqrt() + 1e-8
    layers = [k[:-7] for k in w if k.endswith(".weight") and "value" not in k]

    def policy(x):
        x = torch.clamp((x - mean) / std, -5, 5)
        for i, name in enumerate(layers):
            x = x @ w[name + ".weight"].T + w[name + ".bias"]
            if i < len(layers) - 1:
                x = torch.nn.functional.elu(x)
        return x

    return policy
