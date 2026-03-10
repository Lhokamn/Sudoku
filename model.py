import torch
import torch.nn as nn
import torch.nn.functional as F

class SudokuCNN(nn.Module):
    def __init__(self):
        super(SudokuCNN, self).__init__()
        # Entrée : 10 canaux (1 canal pour "vide", 9 canaux pour les chiffres 1-9)
        # La grille fait 9x9
        self.conv1 = nn.Conv2d(in_channels=10, out_channels=64, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(in_channels=64, out_channels=128, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(in_channels=128, out_channels=128, kernel_size=3, padding=1)
        
        # Couche finale pour prendre la décision
        # 128 canaux * 9 * 9 = 10368 neurones
        self.fc1 = nn.Linear(128 * 9 * 9, 1024)
        # Sortie : 729 actions possibles (9 lignes * 9 colonnes * 9 chiffres)
        self.fc2 = nn.Linear(1024, 729)

    def forward(self, x):
        # Passage dans les couches de convolution avec fonction d'activation ReLU
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))
        
        # Aplatir le tenseur pour le passer aux couches "Linear"
        x = x.view(x.size(0), -1) 
        
        x = F.relu(self.fc1(x))
        q_values = self.fc2(x) # Les "scores" pour chaque action possible
        
        return q_values
