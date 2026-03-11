import numpy as np

class SudokuEnv:
    def __init__(self):
        self.board = np.zeros((9, 9), dtype=int)
        self.solution = np.zeros((9, 9), dtype=int) # L'Oracle
    
    def reset(self, puzzle, solution):
        self.board = np.copy(puzzle)
        self.solution = np.copy(solution)
        return self.board

    def step(self, row, col, value):
        # L'IA tente de jouer sur une case déjà pleine
        if self.board[row, col] != 0:
            return -1.0, False 
        
        # NOUVEAU : L'IA propose un chiffre qui n'est PAS la vraie solution
        if value != self.solution[row, col]:
            return -1.0, False 
        
        # C'est LE bon chiffre !
        self.board[row, col] = value
        if self.is_solved():
            return 10.0, True # Victoire !
        
        return 0.1, False # Un pas de plus vers la victoire

    def is_solved(self):
        return np.all(self.board != 0)