import os
import random
from collections import deque
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

from env import SudokuEnv
from model import SudokuCNN

class ReplayBuffer:
    def __init__(self, capacity=20000):
        self.buffer = deque(maxlen=capacity)
    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))
    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        return torch.cat(states), actions, rewards, torch.cat(next_states), dones
    def __len__(self):
        return len(self.buffer)

os.makedirs("logs", exist_ok=True)
env = SudokuEnv()
model = SudokuCNN()

chemin_sauvegarde = "sudoku_ai_brain.pth"
epsilon = 1.0
epsilon_min = 0.05
epsilon_decay = 0.995

if os.path.exists(chemin_sauvegarde):
    model.load_state_dict(torch.load(chemin_sauvegarde))
    print("🧠 Cerveau chargé ! L'IA reprend son apprentissage.")
    epsilon = 0.5 
else:
    print("👶 Début de l'apprentissage de zéro.")

optimizer = optim.Adam(model.parameters(), lr=0.0005)
loss_fn = nn.MSELoss()
memory = ReplayBuffer()

episodes = 10
batch_size = 128
gamma = 0.99 

print("Lancement des parties...")

for episode in range(episodes):
    state = env.reset(empty_cells=40)
    done = False
    coup_numero = 0
    
    # Mode Analyse : On enregistre seulement les 5 dernières parties pour ne pas saturer ton disque dur
    log_actif = (episode >= episodes - 5)
    if log_actif:
        log_file = open(f"logs/analyse_partie_{episode}.txt", "w", encoding="utf-8")
        log_file.write(f"--- ANALYSE DE LA PARTIE {episode} ---\n\n")

    while not done and coup_numero < 81: # Max 81 coups pour remplir la grille
        coup_numero += 1
        
        with torch.no_grad():
            q_values = model(state)
            # Transformation des scores abstraits en pourcentages lisibles
            probabilites = F.softmax(q_values, dim=1).squeeze()

        if random.random() < epsilon:
            action_index = random.randint(0, 728)
            if log_actif:
                log_file.write(f"[Coup {coup_numero}] Choix ALÉATOIRE (Exploration)\n")
        else:
            # L'IA RÉFLÉCHIT
            action_index = torch.argmax(q_values).item()
            
            if log_actif:
                # On extrait les 3 meilleures idées de l'IA pour analyser son raisonnement
                top_probs, top_indices = torch.topk(probabilites, 3)
                log_file.write(f"[Coup {coup_numero}] Réflexion de l'IA :\n")
                
                for i in range(3):
                    idx = top_indices[i].item()
                    p_row, p_col, p_val = idx // 81, (idx % 81) // 9, (idx % 9) + 1
                    certitude = top_probs[i].item() * 100
                    log_file.write(f"   > Option {i+1} : Ligne {p_row}, Col {p_col}, Placer le '{p_val}' (Certitude: {certitude:.2f}%)\n")

        # Exécution de l'action
        next_state, reward, done, (r, c, v), explication = env.step(action_index)
        
        if log_actif:
            log_file.write(f"   => Résultat de l'action jouée : {explication} (Récompense: {reward})\n\n")

        memory.push(state, action_index, reward, next_state, done)
        
        # Apprentissage
        if len(memory) >= batch_size:
            b_states, b_actions, b_rewards, b_next_states, b_dones = memory.sample(batch_size)
            b_actions = torch.tensor(b_actions, dtype=torch.long).unsqueeze(1)
            b_rewards = torch.tensor(b_rewards, dtype=torch.float32)
            b_dones = torch.tensor(b_dones, dtype=torch.float32)
            
            current_q_values = model(b_states).gather(1, b_actions).squeeze(1)
            with torch.no_grad():
                max_next_q_values = model(b_next_states).max(1)[0]
                target_q_values = b_rewards + (gamma * max_next_q_values * (1 - b_dones))
            
            loss = loss_fn(current_q_values, target_q_values)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
        state = next_state

    if log_actif:
        log_file.close()
    
    if epsilon > epsilon_min:
        epsilon *= epsilon_decay
        
    if episode % 50 == 0 or episode == episodes - 1:
        print(f"Épisode {episode} terminé. (Hasard actuel : {epsilon*100:.1f}%)")

print("Entraînement terminé !")
torch.save(model.state_dict(), chemin_sauvegarde)
print(f"💾 Cerveau de l'IA mis à jour sous '{chemin_sauvegarde}' !")