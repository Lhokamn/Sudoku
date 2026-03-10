import numpy as np
import torch
import random

    

class SudokuEnv:
    def __init__(self):
        self.grid = np.zeros((9, 9), dtype=int)
        self.reset()

    def reset(self):
        # 1. Créer une grille valide de base (astuce mathématique)
        base = 3
        side = base * base
        def pattern(r, c): return (base * (r % base) + r // base + c) % side
        
        # Mélanger aléatoirement les groupes, les lignes et les colonnes
        rBase = range(base)
        rows  = [g * base + r for g in random.sample(rBase, len(rBase)) for r in random.sample(rBase, len(rBase))]
        cols  = [g * base + c for g in random.sample(rBase, len(rBase)) for c in random.sample(rBase, len(rBase))]
        nums  = random.sample(range(1, base * base + 1), base * base)
        
        # Construire la grille complète et valide
        self.grid = np.array([[nums[pattern(r, c)] for c in cols] for r in rows])
        
        # 2. Effacer des cases aléatoirement pour créer le puzzle (ex: retirer 40 cases)
        cases_a_retirer = 40
        for _ in range(cases_a_retirer):
            r, c = random.randint(0, 8), random.randint(0, 8)
            self.grid[r, c] = 0 # 0 signifie "case vide"
            
        return self._get_state()

    def _get_state(self):
        """ Transforme la grille 9x9 en un tenseur 10x9x9 pour le CNN """
        state = np.zeros((10, 9, 9), dtype=np.float32)
        for r in range(9):
            for c in range(9):
                val = self.grid[r, c]
                state[val, r, c] = 1.0 # val=0 correspond à "vide", 1-9 aux chiffres
        return torch.tensor(state).unsqueeze(0) # Ajoute la dimension du "batch"

    def step(self, action_index):
        """ L'IA joue un coup. On retourne le nouvel état, la récompense et si c'est fini """
        # Décoder l'action (de 0 à 728) vers (ligne, colonne, chiffre)
        row = action_index // 81
        col = (action_index % 81) // 9
        val = (action_index % 9) + 1

        reward = 0
        done = False

        if self.grid[row, col] != 0:
            # Pénalité : La case est déjà remplie !
            reward = -10
        elif not self._is_valid(row, col, val):
            # Pénalité : Le coup crée un conflit selon les règles du Sudoku
            reward = -5
        else:
            # Bonne action : on place le chiffre
            self.grid[row, col] = val
            reward = 1
            
            # Vérifie si la grille est totalement remplie
            if np.all(self.grid != 0):
                reward = 100
                done = True

        return self._get_state(), reward, done, (row, col, val)

    def _is_valid(self, row, col, val):
        # 1. Vérifier la ligne
        if val in self.grid[row, :]:
            return False
            
        # 2. Vérifier la colonne
        if val in self.grid[:, col]:
            return False
            
        # 3. Vérifier le carré 3x3
        # On trouve le coin en haut à gauche du carré 3x3 actuel
        start_row = (row // 3) * 3
        start_col = (col // 3) * 3
        
        # On extrait la sous-grille 3x3 et on vérifie si la valeur y est
        subgrid = self.grid[start_row:start_row+3, start_col:start_col+3]
        if val in subgrid:
            return False
            
        return True
