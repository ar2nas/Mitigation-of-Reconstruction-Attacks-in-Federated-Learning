import torch
import torch.nn as nn
from torchvision.models import resnet18, ResNet18_Weights

class ResNetCheXpertDP(nn.Module):
    def __init__(self, num_classes=14, hidden_size=256, dropout_rate=0.8, freeze_backbone=False):
        super(ResNetCheXpertDP, self).__init__()
        self.num_classes = num_classes

        # Load pre-trained ResNet18
        self.resnet = resnet18(weights=ResNet18_Weights.DEFAULT)

        # Replace BatchNorm with GroupNorm in ResNet to make it compatible with Differential Privacy
        self._replace_batchnorm_with_groupnorm(self.resnet)

        # Optionally freeze feature extraction layers
        if freeze_backbone:
            for param in self.resnet.parameters():
                param.requires_grad = False

        # Modify the classifier
        num_features = self.resnet.fc.in_features
        self.resnet.fc = nn.Sequential(
            nn.Linear(num_features, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_size, num_classes)
        )

        # Initialize weights for new layers
        self._initialize_weights()

    def forward(self, x):
        return self.resnet(x)

    def _initialize_weights(self):
        """Initialize weights for newly added layers."""
        for m in self.resnet.fc:
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def _replace_batchnorm_with_groupnorm(self, module):
        """Recursively replace BatchNorm layers with GroupNorm."""
        for name, child in module.named_children():
            if isinstance(child, nn.BatchNorm2d):
                # Replace BatchNorm2d with GroupNorm with 32 groups
                setattr(module, name, nn.GroupNorm(32, child.num_features))
            else:
                self._replace_batchnorm_with_groupnorm(child)
    
    def _get_init_param(self):
        return {'num_classes': self.num_classes}


