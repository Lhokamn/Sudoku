import torch
import torch.nn as nn
import torch.nn.functional as F

class SudokuCNN(nn.Module):
    def __init__(self):
        super(SudokuCNN, self).__init__()
        # Le réseau "regarde" la grille à travers plusieurs filtres
        self.conv1 = nn.Conv2d(10, 64, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(128, 128, kernel_size=3, padding=1)
        
        self.fc1 = nn.Linear(128 * 9 * 9, 1024)
        self.fc2 = nn.Linear(1024, 729) # 9x9 cases * 9 chiffres possibles = 729

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))
        
        x = x.view(x.size(0), -1) 
        x = F.relu(self.fc1(x))
        q_values = self.fc2(x)
        
        return q_values