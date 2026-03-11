import argparse
import numpy as np
import os
import random
import csv
from tqdm import tqdm
from sudoku import Sudoku
from environment import SudokuEnv
from agent import SudokuAgent
from math import log10, log
from collections import deque # NOUVEAU : Pour la fenêtre glissante

def get_random_puzzle(trous=1):
    graine = random.randint(1, 1000000)
    solution_raw = Sudoku(3, seed=graine).difficulty(0.1).solve().board
    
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

def format_board(board):
    """Renvoie une représentation textuelle lisible d'une grille de Sudoku."""
    return "\n".join(
        " ".join(str(int(cell)) if cell != 0 else "." for cell in row)
        for row in board
    )


def main():
    parser = argparse.ArgumentParser(description="Sudoku AI Learner")
    parser.add_argument('--episodes', type=int, default=5000, help="Nombre d'épisodes d'apprentissage")
    parser.add_argument('--analyze', action='store_true', help="Générer des fichiers de log détaillés")
    args = parser.parse_args()

    if args.analyze and not os.path.exists("logs"):
        os.makedirs("logs")

    env = SudokuEnv()
    agent = SudokuAgent()

    start_episode = agent.start_episode
    trous_actuels = agent.trous_actuels
    
    # On garde la variable pour la compatibilité de sauvegarde, mais on ne l'utilise plus pour la logique
    victoires_consecutives = agent.victoires_consecutives 
    
    end_episode = start_episode + args.episodes - 1

    print(f"\n🚀 Démarrage de l'entraînement de l'épisode {start_episode} à {end_episode}...")
    
    csv_filename = "evolution_ia.csv"
    if not os.path.exists(csv_filename):
        with open(csv_filename, mode='w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(["Episode", "Trous", "Etapes", "Erreurs", "Epsilon", "Victoire"])
            
    # --- NOUVEAU : L'Historique des 50 dernières parties ---
    historique_victoires = deque(maxlen=50) 
    
    for episode in range(start_episode, end_episode + 1):
        puzzle, solution = get_random_puzzle(trous=trous_actuels)
        board = env.reset(puzzle, solution)
        done = False
        steps = 0
        erreurs = 0
        
        max_erreurs = max(5, trous_actuels * 2) 
        coups_interdits = set()
        
        log_filepath = None
        if args.analyze:
            log_filepath = f"logs/episode_{episode:06d}.txt"
            with open(log_filepath, "w", encoding="utf-8") as f:
                f.write(f"=== JOURNAL DE BORD : ÉPISODE {episode} ===\n\n")
                f.write("--- Grille de départ (0 = case vide) ---\n")
                f.write(format_board(puzzle) + "\n\n")
                f.write("--- Solution attendue ---\n")
                f.write(format_board(solution) + "\n\n")

        while not done and steps < 81:
            state_before = np.copy(board)
            action = agent.act(state_before, coups_interdits=coups_interdits, analyze=args.analyze, log_filepath=log_filepath)
            
            if action is None:
                break
            
            row, col, value = action
            base_reward, done = env.step(row, col, value)
            
            if base_reward < 0:
                erreurs += 1
                coups_interdits.add(action)
                # Punition douce pour une erreur d'exploration (-1.0)
                agent.remember(state_before, action, -1.0)
                
                if erreurs >= max_erreurs:
                    if args.analyze:
                        with open(log_filepath, "a", encoding="utf-8") as f:
                            f.write(f"\n[!] GAME OVER. Trop d'erreurs ({erreurs}).\n")
                    # Punition de Game Over modérée (-5.0 au lieu de -50)
                    agent.remember(state_before, action, -5.0)
                    break 
            else:
                coups_interdits.clear()
                if done:
                    if erreurs == 0:
                        # Victoire parfaite équilibrée (+10.0 au lieu de +100)
                        agent.remember(state_before, action, 10.0) 
                    else:
                        # Victoire brouillonne (+1.0)
                        agent.remember(state_before, action, 1.0)  
                else:
                    # Avancée d'une case valide (+0.1)
                    agent.remember(state_before, action, 0.1)
            
            steps += 1

        if args.analyze and log_filepath:
            with open(log_filepath, "a", encoding="utf-8") as f:
                f.write("\n--- Grille finale (après jeu) ---\n")
                f.write(format_board(board) + "\n\n")
                f.write(f"Résultat : {'VICTOIRE' if done else 'ÉCHEC'} (étapes={steps}, erreurs={erreurs})\n")
                f.write("=== FIN DE L'ÉPISODE ===\n")

        for _ in range(2):
            agent.replay()
        
        victoire_int = 1 if done else 0
        with open(csv_filename, mode='a', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow([episode, trous_actuels, steps, erreurs, round(agent.epsilon, 4), victoire_int])

        # --- NOUVELLE LOGIQUE DE DIPLÔME ---
        # 1 pour un sans-faute, 0 sinon
        if done and erreurs == 0:
            historique_victoires.append(1)
        else:
            historique_victoires.append(0)
            
        # Si elle a fait au moins 50 parties à ce niveau, et qu'elle en a réussi 40 parfaites (80%)
        if len(historique_victoires) == 50 and sum(historique_victoires) >= 40:
            trous_actuels += 1
            historique_victoires.clear() # On remet à zéro pour le nouveau niveau
            print(f"\n🎉 NIVEAU SUPÉRIEUR ! L'IA a 80% de réussite globale, on passe à {trous_actuels} trous !\n")

        if episode % 10 == 0 or episode == end_episode:
            status = "🏆 VICTOIRE !" if done else f"Abandon (Erreurs: {erreurs}/{max_erreurs})"
            reussite_actuelle = sum(historique_victoires)
            total_joue = len(historique_victoires)
            taux = (reussite_actuelle / total_joue * 100) if total_joue > 0 else 0
            
            print(f"Ép. {episode:06d} | Diff: {trous_actuels:02d} trous | Taux de réussite: {taux:05.1f}% | Hasard: {round(agent.epsilon*100, 1):04.1f}% | {status}")

        if episode % 1000 == 0:
            print(f"\n🔄 --- AUTO-SAUVEGARDE (Épisode {episode}) ---")
            agent.save_model(episode, trous_actuels, victoires_consecutives)
            print("-------------------------------------------\n")

        agent.decay_epsilon()

    agent.save_model(episode, trous_actuels, victoires_consecutives)
    print(f"\n📊 Les données d'évolution ont été sauvegardées dans '{csv_filename}'.")

if __name__ == "__main__":
    main()