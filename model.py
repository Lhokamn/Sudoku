import torch
import torch.nn as nn

class SudokuCNN(nn.Module):
    def __init__(self):
        super(SudokuCNN, self).__init__()
        # Entrée : 1 canal (la grille 9x9)
        self.conv1 = nn.Conv2d(1, 64, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(128, 128, kernel_size=3, padding=1)
        self.relu = nn.ReLU()
        
        # Sortie : 9 canaux (un pour chaque chiffre de 1 à 9)
        self.out_layer = nn.Conv2d(128, 9, kernel_size=1)

    def forward(self, x):
        # Normalisation de la grille (0-9 vers 0-1)
        x = x.float() / 9.0 
        x = x.unsqueeze(0).unsqueeze(0) # Ajout des dimensions de batch et channel
        
        x = self.relu(self.conv1(x))
        x = self.relu(self.conv2(x))
        x = self.relu(self.conv3(x))
        
        logits = self.out_layer(x)
        return logits.squeeze(0) # Retourne un tenseur de taille (9, 9, 9)