"""
lstm_model.py
A minimal LSTM autoencoder for univariate sensor sequences. Trained on
 sequences to reconstruct its own input; reconstruction
error at test time is the anomaly score.
"""
import torch
import torch.nn as nn


class LSTMAutoencoder(nn.Module):
    def __init__(self, window_size=30, n_features=1, hidden_size=32, latent_size=8):
        super().__init__()
        self.window_size = window_size

        self.encoder = nn.LSTM(
            input_size=n_features, hidden_size=hidden_size, batch_first=True
        )
        self.to_latent = nn.Linear(hidden_size, latent_size)
        self.from_latent = nn.Linear(latent_size, hidden_size)
        self.decoder = nn.LSTM(
            input_size=hidden_size, hidden_size=hidden_size, batch_first=True
        )
        self.output_layer = nn.Linear(hidden_size, n_features)

    def forward(self, x):
        # x: (batch, window_size, n_features)
        _, (h_n, _) = self.encoder(x)
        z = self.to_latent(h_n[-1])                     # (batch, latent_size)
        h0 = self.from_latent(z)                        # (batch, hidden_size)
        h0_seq = h0.unsqueeze(1).repeat(1, self.window_size, 1)
        dec_out, _ = self.decoder(h0_seq)
        recon = self.output_layer(dec_out)               # (batch, window_size, n_features)
        return recon


def train_autoencoder(model, train_loader, val_loader, epochs=15, lr=1e-3, device="cpu"):
    model.to(device)
    optim = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    history = {"train_loss": [], "val_loss": []}

    for epoch in range(epochs):
        model.train()
        train_losses = []
        for (batch,) in train_loader:
            batch = batch.to(device)
            optim.zero_grad()
            recon = model(batch)
            loss = loss_fn(recon, batch)
            loss.backward()
            optim.step()
            train_losses.append(loss.item())

        model.eval()
        val_losses = []
        with torch.no_grad():
            for (batch,) in val_loader:
                batch = batch.to(device)
                recon = model(batch)
                val_losses.append(loss_fn(recon, batch).item())

        history["train_loss"].append(sum(train_losses) / len(train_losses))
        history["val_loss"].append(sum(val_losses) / len(val_losses))
        print(f"epoch {epoch+1:02d}/{epochs}  train_loss={history['train_loss'][-1]:.5f}  "
              f"val_loss={history['val_loss'][-1]:.5f}")

    return history


@torch.no_grad()
def reconstruction_errors(model, loader, device="cpu"):
    model.eval()
    errors = []
    for (batch,) in loader:
        batch = batch.to(device)
        recon = model(batch)
        # per-window MSE
        err = ((recon - batch) ** 2).mean(dim=(1, 2))
        errors.append(err.cpu().numpy())
    import numpy as np
    return np.concatenate(errors)
