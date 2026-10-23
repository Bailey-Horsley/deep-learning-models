import os
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence

WEIGHTS_FILENAME = "outline_autoencoder_best.pt"

class OutlineEncoder(nn.Module):
    def __init__(self, point_dim=2, embed_dim=64, hidden_dim=128, latent_dim=32, num_layers=2, dropout=0.1):
        super().__init__()

        self.point_embed = nn.Sequential(nn.Linear(point_dim, embed_dim), nn.ReLU())
        self.gru = nn.GRU(input_size=embed_dim, hidden_size=hidden_dim, num_layers=num_layers, batch_first=True, bidirectional=True, dropout=dropout if num_layers > 1 else 0.0)
        self.latent_head = nn.Sequential(nn.Linear(hidden_dim * 2, 128), nn.ReLU(), nn.Linear(128, latent_dim))
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.latent_dim = latent_dim

    def forward(self, points, lengths):
        x = self.point_embed(points)
        lengths_cpu = lengths.detach().cpu()

        packed = pack_padded_sequence(x, lengths_cpu, batch_first=True, enforce_sorted=False)
        _, h_n = self.gru(packed)
        h_n = h_n.view(self.num_layers, 2, points.size(0), self.hidden_dim)
        h_forward = h_n[-1, 0]
        h_backward = h_n[-1, 1]
        h = torch.cat([h_forward, h_backward], dim=1)
        latents = self.latent_head(h)

        return latents

class OutlineDecoder(nn.Module):
    def __init__(self, latent_dim=32, hidden_dim=512, num_output_points=200, output_dim=2):
        super().__init__()

        self.num_output_points = num_output_points
        self.output_dim = output_dim

        self.net = nn.Sequential(
            nn.Linear(latent_dim, 128),
            nn.ReLU(),

            nn.Linear(128, 256),
            nn.ReLU(),

            nn.Linear(256, hidden_dim),
            nn.ReLU(),

            nn.Linear(hidden_dim, num_output_points * output_dim),
            nn.Tanh()
        )

    def forward(self, latents):
        x = self.net(latents)
        points = x.view(-1, self.num_output_points, self.output_dim)
        return points

class OutlineAutoencoder(nn.Module):
    def __init__(self, point_dim=2, embed_dim=64, encoder_hidden_dim=128, latent_dim=32, encoder_num_layers=2, encoder_dropout=0.1, decoder_hidden_dim=512, num_output_points=200):
        super().__init__()

        self.encoder = OutlineEncoder(
            point_dim=point_dim,
            embed_dim=embed_dim,
            hidden_dim=encoder_hidden_dim,
            latent_dim=latent_dim,
            num_layers=encoder_num_layers,
            dropout=encoder_dropout
        )

        self.decoder = OutlineDecoder(latent_dim=latent_dim, hidden_dim=decoder_hidden_dim, num_output_points=num_output_points, output_dim=2)

    def forward(self, points, lengths):
        latents = self.encoder(points, lengths)
        recon = self.decoder(latents)
        return recon, latents

_MODEL_CACHE = {}

def _weights_path():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(os.path.dirname(script_dir), "models", WEIGHTS_FILENAME)

    return path

def _load_model(device):
    device = torch.device(device)
    cache_key = str(device)

    if cache_key in _MODEL_CACHE:
        return _MODEL_CACHE[cache_key]

    checkpoint = torch.load(_weights_path(), map_location=device)

    config = checkpoint.get(
        "config",
        {
            "point_dim": 2,
            "embed_dim": 64,
            "encoder_hidden_dim": 128,
            "latent_dim": 32,
            "encoder_num_layers": 2,
            "encoder_dropout": 0.1,
            "decoder_hidden_dim": 512,
            "num_output_points": 200,
        }
    )

    model = OutlineAutoencoder(**config).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    _MODEL_CACHE[cache_key] = model
    return model

def encode(points, lengths):
    device = points.device
    model = _load_model(device)

    points = points.float()
    lengths = lengths.long()

    with torch.no_grad():
        latents = model.encoder(points, lengths)

    return latents

def decode(latents):
    device = latents.device
    model = _load_model(device)

    latents = latents.float()

    with torch.no_grad():
        points = model.decoder(latents)

    return points