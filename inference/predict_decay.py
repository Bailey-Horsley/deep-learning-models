import os
import torch
import torch.nn as nn

CHECKPOINT_FILENAME = "decay_model_fe.pth"

class DecayMLP(nn.Module):
    def __init__(self, input_dim=9, hidden_1=128, hidden_2=128, dropout_rate=0.1):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_1),
            nn.GELU(),
            nn.Dropout(dropout_rate),

            nn.Linear(hidden_1, hidden_2),
            nn.GELU(),
            nn.Dropout(dropout_rate),

            nn.Linear(hidden_2, 1)
        )

    def forward(self, x):
        return self.network(x)

def _add_engineered_features(parameters):
    altitude = parameters[:, 0:1]
    mass = parameters[:, 1:2]
    area = parameters[:, 2:3]
    eccentricity = parameters[:, 3:4]
    drag_coefficient = parameters[:, 5:6]

    earth_radius_km = 6371.0
    safe_mass = torch.clamp(mass, min=1e-8)

    area_to_mass_ratio = area / safe_mass
    effective_drag_ratio = drag_coefficient * area / safe_mass
    perigee_altitude_km = ((earth_radius_km + altitude) * (1.0 - eccentricity)) - earth_radius_km

    return torch.cat([parameters, effective_drag_ratio, perigee_altitude_km, area_to_mass_ratio], dim=1)

def predict(parameters):
    """Return predicted orbital decay times in days for a B x 6 tensor."""
    if not torch.is_tensor(parameters):
        parameters = torch.tensor(parameters, dtype=torch.float32)
    parameters = parameters.detach().clone().float()
    if parameters.ndim != 2 or parameters.shape[1] != 6:
        raise ValueError("parameters must be a B x 6 tensor")

    base_dir = os.path.dirname(os.path.abspath(__file__))
    checkpoint_path = os.path.join(os.path.dirname(base_dir), "models", CHECKPOINT_FILENAME)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    x = _add_engineered_features(parameters)
    center = checkpoint["scaler_center"].detach().clone().to(dtype=torch.float32).view(1, -1)
    scale = checkpoint["scaler_scale"].detach().clone().to(dtype=torch.float32).view(1, -1)
    x = (x - center) / scale

    model = DecayMLP()
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    with torch.no_grad():
        prediction_log = model(x)
        prediction_days = torch.expm1(prediction_log)
        prediction_days = torch.clamp(prediction_days, min=0.0)
    return prediction_days
