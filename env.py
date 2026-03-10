import numpy as np
import random
import torch

class SudokuEnv:
    def __init__(self):
        self.grid = np.zeros((9, 9), dtype=int)
        self.initial_grid = np.zeros((9, 9), dtype=int) # Garde en mémoire les cases intouchables
        
    def reset(self, empty_cells=40):
        """Génère un nouveau vrai Sudoku et efface 'empty_cells' cases."""
        self.grid = self._generate_complete_grid()
        self._remove_numbers(empty_cells)
        self.initial_grid = self.grid.copy()
        return self._get_state()
        
    def _generate_complete_grid(self):
        """Astuce mathématique pour générer une grille 9x9 valide instantanément."""
        base = 3
        side = base * base
        def pattern(r, c): return (base * (r % base) + r // base + c) % side
        
        rBase = range(base)
        rows = [g * base + r for g in random.sample(rBase, len(rBase)) for r in random.sample(rBase, len(rBase))]
        cols = [g * base + c for g in random.sample(rBase, len(rBase)) for c in random.sample(rBase, len(rBase))]
        nums = random.sample(range(1, side + 1), side)
        
        return np.array([[nums[pattern(r, c)] for c in cols] for r in rows])
        
    def _remove_numbers(self, count):
        """Efface des cases aléatoirement."""
        cells = [(r, c) for r in range(9) for c in range(9)]
        random.shuffle(cells)
        for i in range(count):
            r, c = cells[i]
            self.grid[r, c] = 0

    def _get_state(self):
        """Transforme la grille pour le réseau de neurones (10 canaux)."""
        state = np.zeros((10, 9, 9), dtype=np.float32)
        for r in range(9):
            for c in range(9):
                val = self.grid[r, c]
                state[val, r, c] = 1.0
        return torch.tensor(state).unsqueeze(0)
        
    def step(self, action_index):
        # Décodage de l'action (0 à 728)
        row = action_index // 81
        col = (action_index % 81) // 9
        val = (action_index % 9) + 1

        # Vérification 1 : Ne pas modifier les cases de départ
        if self.initial_grid[row, col] != 0:
            return self._get_state(), -10, False, (row, col, val), "Erreur: Tente de modifier une case de départ"
        
        # Vérification 2 : Ne pas écraser une case déjà remplie par l'IA
        if self.grid[row, col] != 0:
            return self._get_state(), -5, False, (row, col, val), "Erreur: Case déjà remplie par l'IA"

        # Vérification 3 : Les règles du Sudoku
        if not self._is_valid(row, col, val):
            return self._get_state(), -10, False, (row, col, val), "Erreur: Conflit (Ligne, Colonne ou Bloc 3x3)"
        
        # L'action est valide
        self.grid[row, col] = val
        
        # Vérification de victoire
        if np.all(self.grid != 0):
            return self._get_state(), 100, True, (row, col, val), "SUCCÈS : Grille terminée !"
            
        return self._get_state(), 1, False, (row, col, val), "Succès : Chiffre valide placé"

    def _is_valid(self, row, col, val):
        if val in self.grid[row, :]: return False
        if val in self.grid[:, col]: return False
        start_row, start_col = 3 * (row // 3), 3 * (col // 3)
        if val in self.grid[start_row:start_row+3, start_col:start_col+3]: return False
        return True