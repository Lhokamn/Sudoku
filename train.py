import os
import random
from collections import deque
import torch
import torch.nn as nn
import torch.optim as optim

# Importation de tes autres fichiers
from env import SudokuEnv
from model import SudokuCNN

# --- 1. CLASSE MÉMOIRE (Replay Buffer) ---
class ReplayBuffer:
    def __init__(self, capacity=10000):
        self.buffer = deque(maxlen=capacity)
    
    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))
        
    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        return torch.cat(states), actions, rewards, torch.cat(next_states), dones
    
    def __len__(self):
        return len(self.buffer)

# --- 2. INITIALISATION ---
os.makedirs("logs", exist_ok=True)
env = SudokuEnv()
model = SudokuCNN()

# Paramètres d'apprentissage (Hasard au début)
epsilon = 1.0       
epsilon_min = 0.1   # Minimum 10% de hasard pour ne pas rester bloqué
epsilon_decay = 0.995

# --- NOUVEAU : CHARGEMENT DU CERVEAU ---
chemin_sauvegarde = "sudoku_ai_brain.pth"

if os.path.exists(chemin_sauvegarde):
    # Si l'IA a déjà été entraînée, on charge son cerveau
    model.load_state_dict(torch.load(chemin_sauvegarde))
    print("🧠 Cerveau précédent chargé avec succès ! L'IA se souvient.")
    # On baisse le hasard car elle n'est plus débutante
    epsilon = 0.5 
else:
    print("👶 Aucun cerveau trouvé, l'IA commence de zéro.")
# ---------------------------------------

optimizer = optim.Adam(model.parameters(), lr=0.001)
loss_fn = nn.MSELoss()
memory = ReplayBuffer()

episodes = 50     # J'ai passé le nombre de parties à 1000 pour un vrai test !
batch_size = 64     # Nombre de souvenirs analysés à chaque entraînement
gamma = 0.99        # Vision à long terme de l'IA

print("Début de l'entraînement...")

# --- 3. BOUCLE PRINCIPALE ---
for episode in range(episodes):
    state = env.reset()
    done = False
    coup_numero = 0
    
    # Création du fichier de log pour analyser la partie
    log_file = open(f"logs/partie_{episode}.txt", "w", encoding="utf-8")
    log_file.write(f"--- DÉBUT DE LA PARTIE {episode} ---\n")

    while not done and coup_numero < 100: # Limité à 100 coups
        coup_numero += 1
        
        # Le réseau calcule les Q-values
        with torch.no_grad():
            q_values = model(state)

        # Choix de l'action : Hasard ou Réflexion
        if random.random() < epsilon:
            action_index = random.randint(0, 728)
            log_file.write(f"Coup {coup_numero} : Choix ALÉATOIRE (Exploration)\n")
        else:
            action_index = torch.argmax(q_values).item()
            top_value = q_values[0, action_index].item()
            log_file.write(f"Coup {coup_numero} : Choix IA (Q-Value : {top_value:.2f})\n")

        # L'action est jouée dans l'environnement
        next_state, reward, done, (r, c, v) = env.step(action_index)
        log_file.write(f"Action tentée : Ligne {r}, Col {c}, Chiffre {v} | Récompense : {reward}\n\n")

        # Sauvegarde dans la mémoire
        memory.push(state, action_index, reward, next_state, done)
        
        # --- ENTRAÎNEMENT (BACKPROPAGATION) ---
        if len(memory) >= batch_size:
            # On pioche 64 souvenirs
            b_states, b_actions, b_rewards, b_next_states, b_dones = memory.sample(batch_size)
            
            # Formatage pour PyTorch
            b_actions = torch.tensor(b_actions, dtype=torch.long).unsqueeze(1)
            b_rewards = torch.tensor(b_rewards, dtype=torch.float32)
            b_dones = torch.tensor(b_dones, dtype=torch.float32)
            
            # Calcul de l'erreur
            current_q_values = model(b_states).gather(1, b_actions).squeeze(1)
            
            with torch.no_grad():
                max_next_q_values = model(b_next_states).max(1)[0]
                target_q_values = b_rewards + (gamma * max_next_q_values * (1 - b_dones))
            
            loss = loss_fn(current_q_values, target_q_values)
            
            # Mise à jour du cerveau
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
        # On passe au coup suivant
        state = next_state

    log_file.close()
    
    # Baisse de l'exploration (le hasard) au fur et à mesure
    if epsilon > epsilon_min:
        epsilon *= epsilon_decay
        
    # On affiche l'avancement tous les 50 épisodes pour ne pas spammer la console
    if episode % 50 == 0 or episode == episodes - 1:
        print(f"Épisode {episode} terminé en {coup_numero} coups. (Hasard actuel : {epsilon:.2f})")

print("Entraînement terminé !")

# --- NOUVEAU : SAUVEGARDE DU CERVEAU À LA FIN ---
torch.save(model.state_dict(), chemin_sauvegarde)
print(f"💾 Cerveau de l'IA sauvegardé sous '{chemin_sauvegarde}' !")