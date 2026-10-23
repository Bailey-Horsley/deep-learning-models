import torch
import torch.nn as nn
import os

class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()

        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.activation = nn.ReLU(inplace=True)

        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False), 
                nn.BatchNorm2d(out_channels)
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x):
        identity = self.shortcut(x)

        x = self.conv1(x)
        x = self.bn1(x)
        x = self.activation(x)
        x = self.conv2(x)
        x = self.bn2(x)
        x = x + identity
        x = self.activation(x)

        return x

class DiceProductCNN(nn.Module):
    def __init__(self, num_classes, dropout_rate=0.25):
        super().__init__()
        
        self.stem = nn.Sequential(nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=1, bias=False), nn.BatchNorm2d(32), nn.ReLU(inplace=True))
        self.stage1 = nn.Sequential(ResidualBlock(32, 32, stride=1), ResidualBlock(32, 32, stride=1))
        self.stage2 = nn.Sequential(ResidualBlock(32, 64, stride=2), ResidualBlock(64, 64, stride=1))
        self.stage3 = nn.Sequential(ResidualBlock(64, 128, stride=2), ResidualBlock(128, 128, stride=1))
        self.stage4 = nn.Sequential(ResidualBlock(128, 256, stride=2), ResidualBlock(256, 256, stride=1))
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.dropout = nn.Dropout(p=dropout_rate)
        self.classifier = nn.Linear(256, num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        x = self.pool(x)
        x = torch.flatten(x, 1)
        x = self.dropout(x)
        logits = self.classifier(x)

        return logits

def predict(images):
    device = images.device

    script_dir = os.path.dirname(os.path.abspath(__file__))
    checkpoint_path = os.path.join(os.path.dirname(script_dir), "models", "dice_product_cnn.pt")

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

    num_classes = checkpoint["architecture"]["num_classes"]
    dropout_rate = checkpoint["architecture"]["dropout_rate"]
    
    model = DiceProductCNN(num_classes=num_classes, dropout_rate=dropout_rate)
    model.to(device)
    
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    train_mean = torch.tensor(checkpoint["train_mean"], device=device).view(1, 3, 1, 1)
    train_std = torch.tensor(checkpoint["train_std"], device=device).view(1, 3, 1, 1)
    
    normalized_images = (images - train_mean) / train_std

    with torch.no_grad():
        logits = model(normalized_images)
        predicted_classes = torch.argmax(logits, dim=1) 

    product_lookup = torch.tensor(checkpoint["product_values"], device=device, dtype=torch.long)
    predicted_products = product_lookup[predicted_classes]  # Decoded values (Shape: [B])

    return predicted_products.unsqueeze(1)