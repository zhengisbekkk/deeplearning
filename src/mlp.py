"""MLP model and training loop for Part C and Part D.

Notebook 03 uses these functions to tune and train one model (seed 42).
Notebook 04 uses the same functions to train the model with three seeds.
"""
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score
from torch import nn


def get_device():
    """Use the Apple GPU (mps) if it exists, then CUDA, then the CPU."""
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


class ResidualBlock(nn.Module):
    """BatchNorm, Linear, GELU, Dropout. The input is added to the output (skip connection)."""

    def __init__(self, dim, dropout):
        super().__init__()
        self.layers = nn.Sequential(
            nn.BatchNorm1d(dim),
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return x + self.layers(x)


class ResidualMLP(nn.Module):
    """Input layer, then residual blocks, then one output logit.

    With n_blocks=2 the network has 3 hidden layers (the input layer and 2 residual blocks).
    The output is a logit. Use sigmoid to get the attack probability.
    """

    def __init__(self, n_features, hidden=256, n_blocks=2, dropout=0.2):
        super().__init__()
        self.input_layer = nn.Sequential(
            nn.Linear(n_features, hidden),
            nn.BatchNorm1d(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.blocks = nn.Sequential(*[ResidualBlock(hidden, dropout) for _ in range(n_blocks)])
        self.head = nn.Sequential(nn.BatchNorm1d(hidden), nn.Linear(hidden, 1))

    def forward(self, x):
        return self.head(self.blocks(self.input_layer(x))).squeeze(1)


def count_params(model):
    """Number of trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def predict_scores(model, X, device, batch_size=65536):
    """Attack probability for every row of X (a float32 numpy array)."""
    model.eval()
    out = []
    with torch.no_grad():
        for start in range(0, len(X), batch_size):
            batch = torch.from_numpy(np.ascontiguousarray(X[start:start + batch_size])).to(device)
            out.append(torch.sigmoid(model(batch)).float().cpu().numpy())
    return np.concatenate(out)


def train_mlp(X_train, y_train, X_val, y_val, lr, weight_decay, seed,
              hidden=256, n_blocks=2, dropout=0.2, batch_size=2048,
              max_epochs=30, patience=5, device=None, verbose=True):
    """Train the MLP.

    * Loss: BCEWithLogitsLoss with pos_weight = (number of benign) / (number of attacks) in Train.
    * Optimizer: AdamW with cosine annealing of the learning rate over max_epochs.
    * Early stopping: stop when the Validation PR-AUC does not improve for `patience` epochs,
      then restore the weights of the best epoch.

    Returns the model, a table with one row per epoch, and a dict with the run information.
    """
    device = device or get_device()
    torch.manual_seed(seed)
    np.random.seed(seed)

    model = ResidualMLP(X_train.shape[1], hidden, n_blocks, dropout).to(device)
    n_pos = max(int((y_train == 1).sum()), 1)
    pos_weight = torch.tensor([(y_train == 0).sum() / n_pos], dtype=torch.float32, device=device)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs)

    Xt = torch.from_numpy(np.ascontiguousarray(X_train)).to(device)
    yt = torch.from_numpy(y_train.astype("float32")).to(device)
    Xv = torch.from_numpy(np.ascontiguousarray(X_val)).to(device)
    yv = torch.from_numpy(y_val.astype("float32")).to(device)

    generator = torch.Generator()
    generator.manual_seed(seed)
    n_steps = len(Xt) // batch_size                 # the last small batch is dropped (BatchNorm needs more than 1 row)

    history, best_state, best_pr, best_epoch, bad_epochs = [], None, -1.0, 0, 0
    t_start = time.perf_counter()
    for epoch in range(1, max_epochs + 1):
        model.train()
        order = torch.randperm(len(Xt), generator=generator).to(device)
        running = torch.zeros((), device=device)
        for step in range(n_steps):
            idx = order[step * batch_size:(step + 1) * batch_size]
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(Xt[idx]), yt[idx])
            loss.backward()
            optimizer.step()
            running += loss.detach()
        train_loss = float(running / n_steps)
        current_lr = optimizer.param_groups[0]["lr"]
        scheduler.step()

        model.eval()
        with torch.no_grad():
            logits = torch.cat([model(Xv[s:s + 65536]) for s in range(0, len(Xv), 65536)])
            val_loss = float(loss_fn(logits, yv))
            val_score = torch.sigmoid(logits).float().cpu().numpy()
        val_pr = float(average_precision_score(y_val, val_score))
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss,
                        "val_pr_auc": val_pr, "lr": current_lr,
                        "elapsed_s": round(time.perf_counter() - t_start, 1)})
        if verbose:
            print(f"epoch {epoch:2d} | train loss {train_loss:.4f} | val loss {val_loss:.4f} | val PR-AUC {val_pr:.4f} | {history[-1]['elapsed_s']:.0f}s")

        if val_pr > best_pr:
            best_pr, best_epoch, bad_epochs = val_pr, epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                if verbose:
                    print(f"Early stopping at epoch {epoch}. Best epoch: {best_epoch}")
                break

    train_time = time.perf_counter() - t_start
    model.load_state_dict(best_state)               # restore the best checkpoint
    model.eval()
    info = {"best_epoch": best_epoch, "best_val_pr_auc": best_pr, "epochs_run": len(history),
            "train_time_s": round(train_time, 1), "n_params": count_params(model),
            "device": str(device), "seed": seed}
    return model, pd.DataFrame(history), info
