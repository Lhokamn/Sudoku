import torch
import torch.nn as nn
import numpy as np
import os
import random
from collections import deque
from model import SudokuCNN

class SudokuAgent:
    def __init__(self, model_path="sudoku_ai.pth"):
        self.model = SudokuCNN()
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=0.001)
        self.model_path = model_path
        
        self.epsilon = 1.0        
        self.epsilon_min = 0.05  
        self.epsilon_decay = 0.995
        
        # --- NOUVEAU : La Mémoire ---
        self.memory = deque(maxlen=10000) # Se souvient de ses 10 000 derniers coups
        self.batch_size = 128              # Apprend sur 64 souvenirs à la fois
        
        self.load_model()

    def act(self, board, coups_interdits=None, analyze=False, log_filepath=None):
        if coups_interdits is None:
            coups_interdits = set()
            
        board_tensor = torch.tensor(board)
        with torch.no_grad():
            logits = self.model(board_tensor) 
            probabilities = torch.softmax(logits, dim=0)
        
        empty_cells = [(r, c) for r in range(9) for c in range(9) if board[r, c] == 0]
        if not empty_cells:
            return None

        best_action = None
        analysis_log = []

        if random.random() < self.epsilon:
            # Exploration : on choisit au hasard, mais on évite les coups déjà interdits
            coups_possibles = []
            for r, c in empty_cells:
                for v in range(1, 10):
                    if (r, c, v) not in coups_interdits:
                        coups_possibles.append((r, c, v))
            
            if coups_possibles:
                best_action = random.choice(coups_possibles)
            else:
                return None # Plus aucun coup valide possible sur cette grille
            
            if analyze and log_filepath:
                with open(log_filepath, "a", encoding="utf-8") as f:
                    f.write(f"\n[?] EXPLORATION ({int(self.epsilon*100)}% de hasard global)\n")
                    f.write(f"-> DÉCISION : Elle choisit la case {best_action[0:2]} avec le chiffre {best_action[2]}\n")
                    f.write("-------------------------------\n")
        else:
            # Exploitation : on prend la meilleure idée qui n'est pas interdite
            best_prob = -1
            for r, c in empty_cells:
                probs_for_cell = probabilities[:, r, c]
                
                # On trie les 9 valeurs possibles par ordre de probabilité (décroissant)
                sorted_indices = torch.argsort(probs_for_cell, descending=True)
                
                # On cherche la meilleure valeur qui n'est pas dans les coups interdits
                for idx in sorted_indices:
                    v = idx.item() + 1
                    confidence = probs_for_cell[idx].item()
                    
                    if (r, c, v) not in coups_interdits:
                        if analyze:
                            analysis_log.append({
                                "case": (r, c),
                                "choix_prefere": v,
                                "confiance": round(confidence * 100, 2)
                            })
                            
                        if confidence > best_prob:
                            best_prob = confidence
                            best_action = (r, c, v)
                        break # On a trouvé le meilleur coup légal pour cette case, on passe à la case suivante

            if analyze and analysis_log and log_filepath:
                analysis_log = sorted(analysis_log, key=lambda x: x["confiance"], reverse=True)
                with open(log_filepath, "a", encoding="utf-8") as f:
                    f.write(f"\n--- NOUVELLE ÉTAPE (Mode Intelligence) ---\n")
                    f.write(f"L'IA a examiné les cases vides (en évitant les erreurs déjà faites).\n")
                    f.write("Top 3 de ses certitudes :\n")
                    for i in range(min(3, len(analysis_log))):
                        log = analysis_log[i]
                        f.write(f" - En {log['case']}, placer un {log['choix_prefere']} (Certitude: {log['confiance']}%)\n")
                    f.write(f"-> DÉCISION : Elle choisit la case {best_action[0:2]} avec le chiffre {best_action[2]}\n")
                    f.write("-------------------------------\n")

        return best_action

    # --- NOUVELLES FONCTIONS D'APPRENTISSAGE ---

    def remember(self, state, action, reward):
        """Stocke l'expérience dans la mémoire"""
        self.memory.append((state, action, reward))

    def replay(self):
        """L'IA 'rêve' et apprend de ses expériences passées"""
        # On attend d'avoir assez de souvenirs pour s'entraîner
        if len(self.memory) < self.batch_size:
            return
            
        # On pioche un lot de souvenirs au hasard (bons et mauvais mélangés)
        batch = random.sample(self.memory, self.batch_size)
        
        self.optimizer.zero_grad()
        total_loss = 0
        
        for state, action, reward in batch:
            board_tensor = torch.tensor(state)
            logits = self.model(board_tensor)
            probs = torch.softmax(logits, dim=0)
            probs = torch.clamp(probs, 1e-6, 1.0 - 1e-6)
            
            row, col, value = action
            action_prob = probs[value - 1, row, col]
            
            log_prob = torch.log(action_prob)
            loss = -1 * reward * log_prob
            total_loss += loss
            
        # On calcule la moyenne de la perte et on met à jour les neurones
        total_loss = total_loss / self.batch_size
        total_loss.backward()
        self.optimizer.step()

    def decay_epsilon(self):
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay

    def save_model(self, episode, trous, victoires):
        """Sauvegarde le cerveau ET la progression de l'entraînement"""
        torch.save({
            'state_dict': self.model.state_dict(), 
            'epsilon': self.epsilon,
            'episode': episode,       # NOUVEAU : On retient l'épisode
            'trous': trous,           # NOUVEAU : On retient la difficulté
            'victoires': victoires    # NOUVEAU : On retient le combo
        }, self.model_path)
        print("💾 Mémoire et progression de l'IA sauvegardées !")

    def load_model(self):
        """Charge le cerveau et initialise les variables de progression"""
        self.start_episode = 1
        self.trous_actuels = 1
        self.victoires_consecutives = 0
        
        if os.path.exists(self.model_path):
            checkpoint = torch.load(self.model_path)
            if isinstance(checkpoint, dict) and 'state_dict' in checkpoint:
                self.model.load_state_dict(checkpoint['state_dict'])
                self.epsilon = checkpoint.get('epsilon', 1.0)
                
                # NOUVEAU : On récupère la progression passée
                self.start_episode = checkpoint.get('episode', 0) + 1 # On reprend au suivant
                self.trous_actuels = checkpoint.get('trous', 1)
                self.victoires_consecutives = checkpoint.get('victoires', 0)
            else:
                self.model.load_state_dict(checkpoint)
                
            print(f"🧠 Mémoire chargée ! Reprise à l'épisode {self.start_episode} | Difficulté: {self.trous_actuels} trous")
        else:
            print("🌱 Nouvelle IA. Elle démarre de zéro.")