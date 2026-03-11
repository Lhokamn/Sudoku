import torch
import torch.nn as nn

class SudokuCNN(nn.Module):
    def __init__(self):
        super(SudokuCNN, self).__init__()
        # NOUVEAU : On écoute 10 canaux (Un calque pour les cases vides, et 9 calques pour les chiffres 1 à 9)
        self.conv1 = nn.Conv2d(10, 64, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(128, 128, kernel_size=3, padding=1)
        self.conv4 = nn.Conv2d(128, 128, kernel_size=3, padding=1)
        self.conv5 = nn.Conv2d(128, 128, kernel_size=3, padding=1)
        
        self.relu = nn.ReLU()
        self.out_layer = nn.Conv2d(128, 9, kernel_size=1)

    def forward(self, x):
        if x.dim() == 2:
            x = x.unsqueeze(0) # Ajoute la dimension du Batch si nécessaire
            
        # NOUVEAU : L'encodage One-Hot qui change tout ! 
        # Transforme la grille en 10 calques binaires (0 ou 1) empilés.
        x_one_hot = torch.nn.functional.one_hot(x.long(), num_classes=10) 
        x_one_hot = x_one_hot.permute(0, 3, 1, 2).float() 
        
        out = self.relu(self.conv1(x_one_hot))
        out = self.relu(self.conv2(out))
        out = self.relu(self.conv3(out))
        out = self.relu(self.conv4(out))
        out = self.relu(self.conv5(out))
        
        logits = self.out_layer(out)
        
        if logits.size(0) == 1:
            return logits.squeeze(0)
        return logits