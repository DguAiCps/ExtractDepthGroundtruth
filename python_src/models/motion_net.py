import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple


class MotionNet(nn.Module):
    """
    CNN-based network for estimating SE(3) motion from frame differences.
    
    Architecture:
    - Input: (B, 1, H, W) grayscale frame difference
    - Output: (B, 6) SE(3) lie algebra vector [tx, ty, tz, rx, ry, rz]
    """
    
    def __init__(self, input_size: Tuple[int, int] = (480, 640), dropout: float = 0.1):
        """
        Initialize MotionNet.
        
        Args:
            input_size: (Height, Width) of input images
            dropout: Dropout probability
        """
        super(MotionNet, self).__init__()
        
        self.input_size = input_size
        self.dropout = dropout
        
        # Feature extraction layers
        self.conv1 = nn.Conv2d(1, 32, kernel_size=7, stride=2, padding=3)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=5, stride=2, padding=2)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1)
        self.conv4 = nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1)
        self.conv5 = nn.Conv2d(256, 512, kernel_size=3, stride=2, padding=1)
        self.conv6 = nn.Conv2d(512, 1024, kernel_size=3, stride=2, padding=1)
        
        # Batch normalization
        self.bn1 = nn.BatchNorm2d(32)
        self.bn2 = nn.BatchNorm2d(64)
        self.bn3 = nn.BatchNorm2d(128)
        self.bn4 = nn.BatchNorm2d(256)
        self.bn5 = nn.BatchNorm2d(512)
        self.bn6 = nn.BatchNorm2d(1024)
        
        # Calculate feature map size after convolutions
        self.feature_size = self._calculate_feature_size()
        
        # Fully connected layers for SE(3) regression
        self.fc1 = nn.Linear(self.feature_size, 512)
        self.fc2 = nn.Linear(512, 256)
        self.fc3 = nn.Linear(256, 128)
        
        # Separate heads for translation and rotation
        self.translation_head = nn.Linear(128, 3)  # [tx, ty, tz]
        self.rotation_head = nn.Linear(128, 3)     # [rx, ry, rz]
        
        # Dropout layers
        self.dropout_layer = nn.Dropout(dropout)
        
        # Initialize weights
        self._initialize_weights()
    
    def _calculate_feature_size(self) -> int:
        """Calculate the size of flattened features after convolutions."""
        h, w = self.input_size
        
        # Simulate forward pass through conv layers
        for _ in range(6):  # 6 conv layers with stride 2
            h = (h + 1) // 2  # Equivalent to stride 2 convolution
            w = (w + 1) // 2
        
        return 1024 * h * w
    
    def _initialize_weights(self):
        """Initialize network weights."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the network.
        
        Args:
            x: Input tensor of shape (B, 1, H, W)
            
        Returns:
            SE(3) vector of shape (B, 6) [tx, ty, tz, rx, ry, rz]
        """
        # Feature extraction
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.relu(self.bn3(self.conv3(x)))
        x = F.relu(self.bn4(self.conv4(x)))
        x = F.relu(self.bn5(self.conv5(x)))
        x = F.relu(self.bn6(self.conv6(x)))
        
        # Flatten for fully connected layers
        x = x.view(x.size(0), -1)
        
        # Fully connected layers with dropout
        x = F.relu(self.fc1(x))
        x = self.dropout_layer(x)
        x = F.relu(self.fc2(x))
        x = self.dropout_layer(x)
        x = F.relu(self.fc3(x))
        x = self.dropout_layer(x)
        
        # Separate prediction heads
        translation = self.translation_head(x)  # (B, 3)
        rotation = self.rotation_head(x)        # (B, 3)
        
        # Concatenate to form SE(3) vector
        se3_vector = torch.cat([translation, rotation], dim=1)  # (B, 6)
        
        return se3_vector
    
    def get_num_parameters(self) -> int:
        """Return total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class LightMotionNet(nn.Module):
    """
    Lightweight version of MotionNet for faster training and inference.
    """
    
    def __init__(self, input_size: Tuple[int, int] = (480, 640), dropout: float = 0.1):
        super(LightMotionNet, self).__init__()
        
        self.input_size = input_size
        
        # Lighter feature extraction
        self.conv1 = nn.Conv2d(1, 16, kernel_size=7, stride=2, padding=3)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=5, stride=2, padding=2)
        self.conv3 = nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1)
        self.conv4 = nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1)
        
        self.bn1 = nn.BatchNorm2d(16)
        self.bn2 = nn.BatchNorm2d(32)
        self.bn3 = nn.BatchNorm2d(64)
        self.bn4 = nn.BatchNorm2d(128)
        
        # Calculate feature size
        self.feature_size = self._calculate_feature_size()
        
        # Simpler FC layers
        self.fc1 = nn.Linear(self.feature_size, 256)
        self.fc2 = nn.Linear(256, 64)
        
        # Output heads
        self.translation_head = nn.Linear(64, 3)
        self.rotation_head = nn.Linear(64, 3)
        
        self.dropout_layer = nn.Dropout(dropout)
        self._initialize_weights()
    
    def _calculate_feature_size(self) -> int:
        h, w = self.input_size
        for _ in range(4):  # 4 conv layers
            h = (h + 1) // 2
            w = (w + 1) // 2
        return 128 * h * w
    
    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Feature extraction
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.relu(self.bn3(self.conv3(x)))
        x = F.relu(self.bn4(self.conv4(x)))
        
        # Flatten and FC layers
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = self.dropout_layer(x)
        x = F.relu(self.fc2(x))
        
        # Output heads
        translation = self.translation_head(x)
        rotation = self.rotation_head(x)
        
        return torch.cat([translation, rotation], dim=1)
    
    def get_num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class ResidualBlock(nn.Module):
    """Residual block for deeper networks."""
    
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super(ResidualBlock, self).__init__()
        
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )
    
    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        out = F.relu(out)
        return out


class ResMotionNet(nn.Module):
    """ResNet-based motion estimation network."""
    
    def __init__(self, input_size: Tuple[int, int] = (480, 640), dropout: float = 0.1):
        super(ResMotionNet, self).__init__()
        
        self.input_size = input_size
        
        # Initial convolution
        self.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        
        # Residual blocks
        self.layer1 = self._make_layer(64, 64, 2, stride=1)
        self.layer2 = self._make_layer(64, 128, 2, stride=2)
        self.layer3 = self._make_layer(128, 256, 2, stride=2)
        self.layer4 = self._make_layer(256, 512, 2, stride=2)
        
        # Global average pooling
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        
        # FC layers
        self.fc1 = nn.Linear(512, 256)
        self.fc2 = nn.Linear(256, 128)
        
        # Output heads
        self.translation_head = nn.Linear(128, 3)
        self.rotation_head = nn.Linear(128, 3)
        
        self.dropout_layer = nn.Dropout(dropout)
        self._initialize_weights()
    
    def _make_layer(self, in_channels: int, out_channels: int, blocks: int, stride: int):
        layers = []
        layers.append(ResidualBlock(in_channels, out_channels, stride))
        for _ in range(1, blocks):
            layers.append(ResidualBlock(out_channels, out_channels))
        return nn.Sequential(*layers)
    
    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.maxpool(x)
        
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        
        x = F.relu(self.fc1(x))
        x = self.dropout_layer(x)
        x = F.relu(self.fc2(x))
        
        translation = self.translation_head(x)
        rotation = self.rotation_head(x)
        
        return torch.cat([translation, rotation], dim=1)
    
    def get_num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)