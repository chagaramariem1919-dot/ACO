import random
import numpy as np

def calculer_distance_totale(solution, matrice_distances):
    """Calcule la distance totale d'un parcours."""
    distance = 0
    for i in range(len(solution) - 1):
        distance += matrice_distances[solution[i]][solution[i + 1]]
    distance += matrice_distances[solution[-1]][solution[0]]
    return distance


def initialiser_pheromones(n, valeur_initiale=1.0):
    """Initialise la matrice de phéromones avec une valeur constante."""
    return np.full((n, n), valeur_initiale)


def probabilites_transition(ville_actuelle, villes_non_visitees, pheromones, distances, alpha, beta):
    """Calcule la probabilité de choisir chaque prochaine ville."""
    numerateurs = []
    for ville in villes_non_visitees:
        tau = pheromones[ville_actuelle][ville] ** alpha
        eta = (1 / distances[ville_actuelle][ville]) ** beta if distances[ville_actuelle][ville] != 0 else 0
        numerateurs.append(tau * eta)
    denominateur = sum(numerateurs)
    probabilites = [n / denominateur for n in numerateurs]
    return probabilites


def construire_solution(matrice_distances, pheromones, alpha, beta):
    """Construit un parcours complet pour une fourmi."""
    n = len(matrice_distances)
    solution = [random.randint(0, n - 1)]
    villes_non_visitees = set(range(n)) - {solution[0]}
    
    while villes_non_visitees:
        ville_actuelle = solution[-1]
        villes_possibles = list(villes_non_visitees)
        probs = probabilites_transition(ville_actuelle, villes_possibles, pheromones, matrice_distances, alpha, beta)
        prochaine_ville = random.choices(villes_possibles, weights=probs, k=1)[0]
        solution.append(prochaine_ville)
        villes_non_visitees.remove(prochaine_ville)
    
    return solution


def mettre_a_jour_pheromones(pheromones, solutions, distances_solutions, rho, Q=100):
    """Met à jour les phéromones selon les solutions trouvées."""
    n = len(pheromones)
    # Évaporation
    pheromones *= (1 - rho)
    
    # Dépôt de phéromones
    for k in range(len(solutions)):
        for i in range(n - 1):
            a, b = solutions[k][i], solutions[k][i + 1]
            pheromones[a][b] += Q / distances_solutions[k]
            pheromones[b][a] += Q / distances_solutions[k]
        # Retour au point de départ
        a, b = solutions[k][-1], solutions[k][0]
        pheromones[a][b] += Q / distances_solutions[k]
        pheromones[b][a] += Q / distances_solutions[k]
    
    return pheromones


def ACO_TSP(matrice_distances, nb_fourmis=30, iterations=200, alpha=1.0, beta=5.0, rho=0.5, Q=100):
    """Algorithme ACO pour le TSP."""
    n = len(matrice_distances)
    pheromones = initialiser_pheromones(n)
    
    meilleure_solution = None
    meilleure_distance = float('inf')
    historique = []

    print("=== ALGORITHME ACO POUR LE TSP ===")
    print(f"Nombre de fourmis : {nb_fourmis}")
    print(f"Nombre d’itérations : {iterations}")
    
    for it in range(iterations):
        solutions = []
        distances_solutions = []
        
        # Construction des solutions
        for _ in range(nb_fourmis):
            s = construire_solution(matrice_distances, pheromones, alpha, beta)
            d = calculer_distance_totale(s, matrice_distances)
            solutions.append(s)
            distances_solutions.append(d)
        
        # Mise à jour du meilleur
        min_dist = min(distances_solutions)
        if min_dist < meilleure_distance:
            meilleure_distance = min_dist
            meilleure_solution = solutions[np.argmin(distances_solutions)]
        
        # Mise à jour des phéromones
        pheromones = mettre_a_jour_pheromones(pheromones, solutions, distances_solutions, rho, Q)
        
        historique.append(meilleure_distance)
        if it % 20 == 0 or it == iterations - 1:
            print(f"Itération {it:3d} → Meilleure distance : {meilleure_distance:.2f}")
    
    print("Optimisation terminée ✅")
    return meilleure_solution, meilleure_distance, historique


# ======== MATRICE DE TEST ========
matrice_distances = [
    [0, 2, 2, 7, 15, 2, 5, 7, 6, 5],
    [2, 0, 10, 4, 7, 3, 7, 15, 8, 2],
    [2, 10, 0, 1, 4, 3, 3, 4, 2, 3],
    [7, 4, 1, 0, 2, 15, 7, 7, 5, 4],
    [7, 10, 4, 2, 0, 7, 3, 2, 2, 7],
    [2, 3, 3, 7, 7, 0, 1, 7, 2, 10],
    [5, 7, 3, 7, 3, 1, 0, 2, 1, 3],
    [7, 7, 4, 7, 2, 7, 2, 0, 1, 10],
    [6, 8, 2, 5, 2, 2, 1, 1, 0, 15],
    [5, 2, 3, 4, 7, 10, 3, 10, 15, 0]
]

# ======== EXÉCUTION ========
meilleure_solution, meilleure_distance, historique = ACO_TSP(
    matrice_distances,
    nb_fourmis=40,
    iterations=200,
    alpha=1.0,
    beta=5.0,
    rho=0.4
)

print("\n=== RÉSULTATS FINAUX ===")
print(f"Meilleure solution trouvée : {meilleure_solution}")
print(f"Distance minimale : {meilleure_distance:.2f}")
