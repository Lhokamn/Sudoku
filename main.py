import argparse
import numpy as np
import os
import random
import csv
from tqdm import tqdm
from sudoku import Sudoku
from environment import SudokuEnv
from agent import SudokuAgent

def get_random_puzzle(trous=1):
    """Génère une grille avec un nombre précis de trous."""
    solution_raw = Sudoku(3).difficulty(0.1).solve().board
    
    board_clean = np.zeros((9, 9), dtype=int)
    solution_clean = np.zeros((9, 9), dtype=int)
    
    for r in range(9):
        for c in range(9):
            val = solution_raw[r][c]
            board_clean[r][c] = val
            solution_clean[r][c] = val
            
    cases_a_vider = random.sample([(r, c) for r in range(9) for c in range(9)], trous)
    for r, c in cases_a_vider:
        board_clean[r][c] = 0
                
    return board_clean, solution_clean

def main():
    parser = argparse.ArgumentParser(description="Sudoku AI Learner")
    parser.add_argument('--episodes', type=int, default=5000, help="Nombre d'épisodes d'apprentissage")
    parser.add_argument('--analyze', action='store_true', help="Générer des fichiers de log détaillés")
    args = parser.parse_args()

    if args.analyze and not os.path.exists("logs"):
        os.makedirs("logs")

    env = SudokuEnv()
    agent = SudokuAgent() # En s'initialisant, il charge automatiquement le modèle et la progression

    # --- NOUVEAU : On récupère la progression ---
    start_episode = agent.start_episode
    trous_actuels = agent.trous_actuels
    victoires_consecutives = agent.victoires_consecutives
    end_episode = start_episode + args.episodes - 1

    print(f"\n🚀 Démarrage de l'entraînement de l'épisode {start_episode} à {end_episode}...")
    
    csv_filename = "evolution_ia.csv"
    if not os.path.exists(csv_filename):
        with open(csv_filename, mode='w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(["Episode", "Trous", "Etapes", "Erreurs", "Epsilon", "Victoire"])
    
    # NOUVEAU : La boucle commence à "start_episode"
    for episode in range(start_episode, end_episode + 1):
        puzzle, solution = get_random_puzzle(trous=trous_actuels)
        board = env.reset(puzzle, solution)
        done = False
        steps = 0
        erreurs = 0
        
        max_erreurs = max(10, trous_actuels * 3) 
        coups_interdits = set()
        
        log_filepath = None
        if args.analyze:
            log_filepath = f"logs/episode_{episode:06d}.txt" # Mis à 6 chiffres pour les grands entraînements
            with open(log_filepath, "w", encoding="utf-8") as f:
                f.write(f"=== JOURNAL DE BORD : ÉPISODE {episode} ===\n\n")
        
        while not done and steps < 81 and erreurs < max_erreurs:
            state_before = np.copy(board)
            action = agent.act(state_before, coups_interdits=coups_interdits, analyze=args.analyze, log_filepath=log_filepath)
            
            if action is None:
                break
            
            row, col, value = action
            reward, done = env.step(row, col, value)
            
            agent.remember(state_before, action, reward)
            
            if reward < 0:
                erreurs += 1
                coups_interdits.add(action)
            else:
                coups_interdits.clear()
            
            steps += 1

        agent.replay()
        
        victoire_int = 1 if done else 0
        with open(csv_filename, mode='a', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow([episode, trous_actuels, steps, erreurs, round(agent.epsilon, 4), victoire_int])

        if done and erreurs <= trous_actuels:
            victoires_consecutives += 1
        else:
            victoires_consecutives = 0
            
        # NOUVEAU : On est passé à 50 victoires de suite pour valider un niveau (pour plus de robustesse)
        if victoires_consecutives >= 50:
            trous_actuels += 1
            victoires_consecutives = 0
            print(f"\n🎉 NIVEAU SUPÉRIEUR ! L'IA est devenue trop forte, on passe à {trous_actuels} trous !\n")

        if episode % 10 == 0 or episode == end_episode:
            status = "🏆 VICTOIRE !" if done else f"Abandon (Erreurs: {erreurs}/{max_erreurs})"
            print(f"Ép. {episode:06d} | Diff: {trous_actuels:02d} trous | Étapes: {steps:02d} | Hasard: {round(agent.epsilon*100, 1):04.1f}% | {status}")

        agent.decay_epsilon()

    # NOUVEAU : On transmet la progression à sauvegarder
    agent.save_model(episode, trous_actuels, victoires_consecutives)
    print(f"\n📊 Les données d'évolution ont été sauvegardées dans '{csv_filename}'.")

if __name__ == "__main__":
    main()