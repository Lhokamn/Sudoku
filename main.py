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
    # CORRECTION BUG N°1 : On force une graine aléatoire dynamique pour débloquer le jeu !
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
    victoires_consecutives = agent.victoires_consecutives
    end_episode = start_episode + args.episodes - 1

    print(f"\n🚀 Démarrage de l'entraînement de l'épisode {start_episode} à {end_episode}...")
    
    csv_filename = "evolution_ia.csv"
    if not os.path.exists(csv_filename):
        with open(csv_filename, mode='w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(["Episode", "Trous", "Etapes", "Erreurs", "Epsilon", "Victoire"])
    
    for episode in range(start_episode, end_episode + 1):
        puzzle, solution = get_random_puzzle(trous=trous_actuels)
        board = env.reset(puzzle, solution)
        done = False
        steps = 0
        erreurs = 0
        
        # On redonne un filet de sécurité pour laisser l'IA explorer
        max_erreurs = max(5, trous_actuels * 2) 
        coups_interdits = set()
        
        log_filepath = None
        if args.analyze:
            log_filepath = f"logs/episode_{episode:06d}.txt"
            with open(log_filepath, "w", encoding="utf-8") as f:
                f.write(f"=== JOURNAL DE BORD : ÉPISODE {episode} ===\n\n")
        
        while not done and steps < 81:
            state_before = np.copy(board)
            action = agent.act(state_before, coups_interdits=coups_interdits, analyze=args.analyze, log_filepath=log_filepath)
            
            if action is None:
                break
            
            row, col, value = action
            # L'environnement renvoie la base, mais on va modifier la récompense juste en dessous !
            base_reward, done = env.step(row, col, value)
            
            if base_reward < 0:
                erreurs += 1
                coups_interdits.add(action)
                agent.remember(state_before, action, base_reward) # Punition normale (-1)
                
                if erreurs >= max_erreurs:
                    if args.analyze:
                        with open(log_filepath, "a", encoding="utf-8") as f:
                            f.write(f"\n[!] GAME OVER. Trop d'erreurs ({erreurs}).\n")
                    break 
            else:
                coups_interdits.clear()
                
                # CORRECTION BUG N°2 : LA PRIME DE PERFECTION (Anti-Triche)
                if done:
                    if erreurs == 0:
                        agent.remember(state_before, action, 100) # JACKPOT (Coup de génie absolu)
                    else:
                        agent.remember(state_before, action, 10)  # Récompense très faible car elle a triché en tâtonnant
                else:
                    agent.remember(state_before, action, base_reward) # Avancée normale (+1)
            
            steps += 1

        for _ in range(4):
            agent.replay()
        
        victoire_int = 1 if done else 0
        with open(csv_filename, mode='a', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow([episode, trous_actuels, steps, erreurs, round(agent.epsilon, 4), victoire_int])

        # On exige le sans-faute absolu (0 erreur), mais seulement sur 5 parties !
        if done and erreurs == 0:
            victoires_consecutives += 1
        else:
            victoires_consecutives = 0
            
        if victoires_consecutives >= 5:
            trous_actuels += 1
            victoires_consecutives = 0
            print(f"\n🎉 NIVEAU SUPÉRIEUR ! L'IA fait des sans-fautes, on passe à {trous_actuels} trous !\n")

        if episode % 10 == 0 or episode == end_episode:
            status = "🏆 VICTOIRE !" if done else f"Abandon (Erreurs: {erreurs}/{max_erreurs})"
            print(f"Ép. {episode:06d} | Diff: {trous_actuels:02d} trous | Étapes: {steps:02d} | Erreurs: {erreurs:02d} | Hasard: {round(agent.epsilon*100, 1):04.1f}% | {status}")

        agent.decay_epsilon()

    agent.save_model(episode, trous_actuels, victoires_consecutives)
    print(f"\n📊 Les données d'évolution ont été sauvegardées dans '{csv_filename}'.")

if __name__ == "__main__":
    main()