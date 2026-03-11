import pandas as pd
import matplotlib.pyplot as plt

# Charger les données du CSV généré par l'IA
df = pd.read_csv("evolution_ia.csv")

# Calculer une moyenne glissante pour lisser la courbe des erreurs (sur 50 épisodes)
df['Erreurs_Lissees'] = df['Erreurs'].rolling(window=50).mean()

fig, ax1 = plt.subplots(figsize=(10, 6))

# Courbe rouge : Le nombre d'erreurs de l'IA
color = 'tab:red'
ax1.set_xlabel('Épisodes')
ax1.set_ylabel('Erreurs par partie (Moyenne lissée)', color=color)
ax1.plot(df['Episode'], df['Erreurs_Lissees'], color=color, linewidth=2, label='Erreurs')
ax1.tick_params(axis='y', labelcolor=color)

# Courbe bleue : Le nombre de trous (La difficulté atteinte)
ax2 = ax1.twinx()  
color = 'tab:blue'
ax2.set_ylabel('Difficulté (Nombre de trous)', color=color)  
ax2.plot(df['Episode'], df['Trous'], color=color, linewidth=2, linestyle='dashed', label='Trous')
ax2.tick_params(axis='y', labelcolor=color)

# Titre et sauvegarde
plt.title("Évolution de l'Intelligence de l'IA au Sudoku")
fig.tight_layout()  
plt.savefig("progression.png")
print("✅ Graphique généré et sauvegardé sous 'progression.png'")