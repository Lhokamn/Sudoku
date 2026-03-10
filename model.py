import torch
import torch.nn as nn

class SudokuCNN(nn.Module):
    def __init__(self):
        super(SudokuCNN, self).__init__()
        self.conv1 = nn.Conv2d(1, 64, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(128, 128, kernel_size=3, padding=1)
        # --- NOUVELLES COUCHES : Pour voir toute la grille ---
        self.conv4 = nn.Conv2d(128, 128, kernel_size=3, padding=1)
        self.conv5 = nn.Conv2d(128, 128, kernel_size=3, padding=1)
        
        self.relu = nn.ReLU()
        self.out_layer = nn.Conv2d(128, 9, kernel_size=1)

    def forward(self, x):
        x = x.float() / 9.0 
        x = x.unsqueeze(0).unsqueeze(0) 
        
        x = self.relu(self.conv1(x))
        x = self.relu(self.conv2(x))
        x = self.relu(self.conv3(x))
        # --- PASSAGE DANS LES NOUVELLES COUCHES ---
        x = self.relu(self.conv4(x))
        x = self.relu(self.conv5(x))
        
        logits = self.out_layer(x)
        return logits.squeeze(0)