import torch
import torch.nn as nn
from torchvision.models import resnet18, ResNet18_Weights

class resNetCheXpert(nn.Module):
    def __init__(self, num_classes=14, hidden_size=256, dropout_rate=0.8, freeze_backbone=False):
        super(resNetCheXpert, self).__init__()
        
        # Load pre-trained ResNet18
        self.resnet = resnet18(weights=ResNet18_Weights.DEFAULT)
        
        # Optionally freeze feature extraction layers
        if freeze_backbone:
            for param in self.resnet.parameters():
                param.requires_grad = True
        
        # Get the number of features from the last layer
        num_features = self.resnet.fc.in_features
        
        # Replace the final fully connected layer with custom classifier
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
        for m in self.resnet.fc:
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)