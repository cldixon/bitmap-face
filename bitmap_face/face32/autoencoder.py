"""
32 x 32 bits <-> a 16-number expression latent.

A small convolutional VAE. The variational part is there for one reason: a plain
autoencoder can reconstruct every face perfectly and still leave gaps between
them, and a face that moves through a gap flickers into noise. A light KL term
keeps the space packed, so a straight line between two latents decodes to a
sequence of faces rather than a sequence of glitches.

A second, tiny head reads the face's knobs (FaceParams) back out of the latent.
It costs almost nothing and does two jobs: it nudges the latent toward axes that
mean something to a person, and it gives the next stage -- a head on a language
model -- a way to check what a predicted latent *says* without decoding it.

At inference only the decoder matters: about 0.7M parameters, well under a
millisecond a face on a laptop CPU, so the latent can be produced once per token
and still animate.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
from torch import nn
from torch.nn import functional as F

from bitmap_face.face32 import LATENT, SIZE


@dataclass
class Config:
    latent: int = LATENT
    width: int = 32  # channels in the first conv; doubles twice
    hidden: int = 256
    n_params: int = 26  # len(FaceParams fields)

    def dict(self) -> dict:
        return asdict(self)


class FaceVAE(nn.Module):
    def __init__(self, cfg: Config | None = None) -> None:
        super().__init__()
        cfg = cfg or Config()
        self.cfg = cfg
        w = cfg.width
        self.enc = nn.Sequential(
            nn.Conv2d(1, w, 4, 2, 1),
            nn.GELU(),  # 16
            nn.Conv2d(w, 2 * w, 4, 2, 1),
            nn.GELU(),  # 8
            nn.Conv2d(2 * w, 4 * w, 4, 2, 1),
            nn.GELU(),  # 4
            nn.Flatten(),
            nn.Linear(4 * w * 16, cfg.hidden),
            nn.GELU(),
        )
        self.mu = nn.Linear(cfg.hidden, cfg.latent)
        self.logvar = nn.Linear(cfg.hidden, cfg.latent)
        self.dec_fc = nn.Sequential(
            nn.Linear(cfg.latent, cfg.hidden),
            nn.GELU(),
            nn.Linear(cfg.hidden, 4 * w * 16),
            nn.GELU(),
        )
        self.dec = nn.Sequential(
            nn.ConvTranspose2d(4 * w, 2 * w, 4, 2, 1),
            nn.GELU(),  # 8
            nn.ConvTranspose2d(2 * w, w, 4, 2, 1),
            nn.GELU(),  # 16
            nn.ConvTranspose2d(w, w, 4, 2, 1),
            nn.GELU(),  # 32
            nn.Conv2d(w, 1, 3, 1, 1),
        )
        self.aux = nn.Linear(cfg.latent, cfg.n_params)

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """x: (B, 32, 32) or (B, 1, 32, 32) in {0, 1}. Returns (mu, logvar)."""
        if x.dim() == 3:
            x = x.unsqueeze(1)
        h = self.enc(x.float() * 2 - 1)
        return self.mu(h), self.logvar(h).clamp(-10, 6)

    def decode_logits(self, z: torch.Tensor) -> torch.Tensor:
        w = self.cfg.width
        h = self.dec_fc(z).view(-1, 4 * w, 4, 4)
        return self.dec(h).squeeze(1)  # (B, 32, 32)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Latent -> hard 0/1 bitmap."""
        return (self.decode_logits(z) > 0).to(torch.uint8)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        mu, logvar = self.encode(x)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar) if self.training else mu
        return {
            "mu": mu,
            "logvar": logvar,
            "logits": self.decode_logits(z),
            "params": torch.sigmoid(self.aux(mu)),
        }


def losses(
    out: dict[str, torch.Tensor],
    bits: torch.Tensor,
    params: torch.Tensor,
    beta: float,
    gamma: float,
) -> dict[str, torch.Tensor]:
    """Per-face sums, averaged over the batch, so the numbers read as 'pixels' and 'nats'."""
    recon = F.binary_cross_entropy_with_logits(out["logits"], bits.float(), reduction="none")
    recon = recon.sum((1, 2)).mean()
    kl = (-0.5 * (1 + out["logvar"] - out["mu"] ** 2 - out["logvar"].exp())).sum(1).mean()
    aux = F.mse_loss(out["params"], params, reduction="none").sum(1).mean()
    return {"loss": recon + beta * kl + gamma * aux, "recon": recon, "kl": kl, "aux": aux}


def save(model: FaceVAE, path, metrics: dict | None = None) -> None:
    torch.save(
        {"config": model.cfg.dict(), "state_dict": model.state_dict(), "metrics": metrics or {}},
        path,
    )


def load(path) -> FaceVAE:
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    model = FaceVAE(Config(**ckpt["config"]))
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model


__all__ = ["SIZE", "Config", "FaceVAE", "load", "losses", "save"]
