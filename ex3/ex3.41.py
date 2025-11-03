import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import differential_evolution, minimize
import time
from typing import List, Dict, Any

class AntColonyOptimizer:
    """Спрощена реалізація методу мурашиних колоній"""
    
    def __init__(self, n_ants: int = 20, n_iterations: int = 100, 
                 evaporation: float = 0.5, alpha: float = 1.0, beta: float = 2.0):
        self.n_ants = n_ants
        self.n_iterations = n_iterations
        self.evaporation = evaporation
        self.alpha = alpha  # Вага феромонів
        self.beta = beta    # Вага евристики
    
    def solve_tsp(self, distances: np.ndarray) -> Dict[str, Any]:
        """Розв'язання задачі комівояжера"""
        n_cities = distances.shape[0]
        pheromone = np.ones((n_cities, n_cities))
        best_path = None
        best_distance = float('inf')
        convergence = []
        
        for iteration in range(self.n_iterations):
            paths = []
            path_lengths = []
            
            for ant in range(self.n_ants):
                path = self.construct_path(pheromone, distances)
                distance = self.calculate_path_distance(path, distances)
                
                paths.append(path)
                path_lengths.append(distance)
                
                if distance < best_distance:
                    best_distance = distance
                    best_path = path.copy()
            
            # Оновлення феромонів
            pheromone *= (1 - self.evaporation)
            self.update_pheromone(pheromone, paths, path_lengths)
            
            convergence.append(best_distance)
        
        return {
            'best_path': best_path,
            'best_distance': best_distance,
            'convergence': convergence
        }
    
    def construct_path(self, pheromone: np.ndarray, distances: np.ndarray) -> List[int]:
        """Побудова шляху для одного мураха"""
        n_cities = pheromone.shape[0]
        current_city = np.random.randint(n_cities)
        path = [current_city]
        unvisited = set(range(n_cities)) - {current_city}
        
        while unvisited:
            probabilities = []
            for city in unvisited:
                prob = (pheromone[current_city, city] ** self.alpha) * \
                       ((1.0 / (distances[current_city, city] + 1e-10)) ** self.beta)
                probabilities.append(prob)
            
            probabilities = np.array(probabilities)
            if probabilities.sum() > 0:
                probabilities /= probabilities.sum()
            else:
                probabilities = np.ones(len(unvisited)) / len(unvisited)
            
            next_city = list(unvisited)[np.random.choice(len(unvisited), p=probabilities)]
            path.append(next_city)
            unvisited.remove(next_city)
            current_city = next_city
        
        return path
    
    def calculate_path_distance(self, path: List[int], distances: np.ndarray) -> float:
        """Розрахунок довжини шляху"""
        total_distance = 0
        for i in range(len(path)):
            total_distance += distances[path[i-1], path[i]]
        return total_distance
    
    def update_pheromone(self, pheromone: np.ndarray, paths: List[List[int]], 
                        path_lengths: List[float]) -> None:
        """Оновлення феромонів"""
        for path, length in zip(paths, path_lengths):
            for i in range(len(path)):
                pheromone[path[i-1], path[i]] += 1.0 / length
                pheromone[path[i], path[i-1]] += 1.0 / length

def compare_optimization_methods():
    """Порівняння різних методів оптимізації"""
    
    # Тестові функції
    def sphere(x):
        return sum(xi**2 for xi in x)
    
    def rastrigin(x):
        A = 10
        return A * len(x) + sum(xi**2 - A * np.cos(2 * np.pi * xi) for xi in x)
    
    def create_tsp_problem(n_cities: int = 10):
        """Створення випадкової задачі комівояжера"""
        np.random.seed(42)
        cities = np.random.rand(n_cities, 2) * 100
        distances = np.zeros((n_cities, n_cities))
        for i in range(n_cities):
            for j in range(n_cities):
                distances[i, j] = np.linalg.norm(cities[i] - cities[j])
        return distances, cities
    
    # Порівняння для неперервної оптимізації
    print("ПОРІВНЯННЯ МЕТОДІВ ОПТИМІЗАЦІЇ")
    print("=" * 60)
    
    bounds = [(-5, 5), (-5, 5)]
    methods_comparison = []
    
    # 1. Диференціальна еволюція
    start_time = time.time()
    result_de = differential_evolution(rastrigin, bounds, maxiter=50, seed=42, disp=False)
    time_de = time.time() - start_time
    
    methods_comparison.append({
        'Метод': 'Диференціальна еволюція',
        'Значення': result_de.fun,
        'Час (с)': time_de,
        'Обчислень функції': result_de.nfev,
        'Тип': 'Еволюційний'
    })
    
    # 2. Градієнтний метод
    start_time = time.time()
    x0 = np.random.uniform(-3, 3, 2)
    result_bfgs = minimize(rastrigin, x0, method='BFGS', bounds=bounds)
    time_bfgs = time.time() - start_time
    
    methods_comparison.append({
        'Метод': 'Градієнтний (BFGS)',
        'Значення': result_bfgs.fun,
        'Час (с)': time_de,
        'Обчислень функції': result_bfgs.nfev,
        'Тип': 'Градієнтний'
    })
    
    # 3. Мурашині колонії для задачі комівояжера
    distances, cities = create_tsp_problem(10)
    aco = AntColonyOptimizer(n_ants=20, n_iterations=50)
    
    start_time = time.time()
    result_aco = aco.solve_tsp(distances)
    time_aco = time.time() - start_time
    
    methods_comparison.append({
        'Метод': 'Мурашині колонії',
        'Значення': result_aco['best_distance'],
        'Час (с)': time_aco,
        'Обчислень функції': len(result_aco['convergence']),
        'Тип': 'Роєвий інтелект'
    })
    
    # Вивід результатів
    print(f"{'Метод':<25} | {'Значення':<10} | {'Час (с)':<8} | {'Обчислень':<10} | {'Тип':<15}")
    print("-" * 80)
    for method in methods_comparison:
        print(f"{method['Метод']:<25} | {method['Значення']:<10.4f} | {method['Час (с)']:<8.3f} | "
              f"{method['Обчислень функції']:<10} | {method['Тип']:<15}")
    
    return methods_comparison, result_aco

def plot_comparison_results(methods_comparison: List[Dict], aco_result: Dict):
    """Візуалізація результатів порівняння"""
    
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
    
    # Графік 1: Якість рішень
    methods = [m['Метод'] for m in methods_comparison]
    values = [m['Значення'] for m in methods_comparison]
    
    bars = ax1.bar(methods, values, alpha=0.7, 
                   color=['blue', 'green', 'red'])
    ax1.set_ylabel('Значення цільової функції')
    ax1.set_title('Якість знайдених рішень')
    ax1.tick_params(axis='x', rotation=45)
    
    for bar in bars:
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.4f}', ha='center', va='bottom')
    
    # Графік 2: Час виконання
    times = [m['Час (с)'] for m in methods_comparison]
    bars = ax2.bar(methods, times, alpha=0.7, 
                   color=['blue', 'green', 'red'])
    ax2.set_ylabel('Час (секунди)')
    ax2.set_title('Час виконання')
    ax2.tick_params(axis='x', rotation=45)
    
    for bar in bars:
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.3f}', ha='center', va='bottom')
    
    # Графік 3: Збіжність мурашиного алгоритму
    ax3.plot(aco_result['convergence'], 'r-', linewidth=2)
    ax3.set_xlabel('Ітерація')
    ax3.set_ylabel('Довжина найкращого шляху')
    ax3.set_title('Збіжність методу мурашиних колоній')
    ax3.grid(True, alpha=0.3)
    
    # Графік 4: Кількість обчислень
    nfevs = [m['Обчислень функції'] for m in methods_comparison]
    bars = ax4.bar(methods, nfevs, alpha=0.7, 
                   color=['blue', 'green', 'red'])
    ax4.set_ylabel('Кількість обчислень')
    ax4.set_title('Обчислювальна складність')
    ax4.tick_params(axis='x', rotation=45)
    
    for bar in bars:
        height = bar.get_height()
        ax4.text(bar.get_x() + bar.get_width()/2., height,
                f'{height}', ha='center', va='bottom')
    
    plt.tight_layout()
    plt.show()

def plot_methods_applications():
    """Графік застосування методів оптимізації"""
    
    applications = {
        'Комбінаторні задачі': (2, 8, 1, 9),
        'Неперервна оптимізація': (9, 7, 8, 3),
        'Багатомодальні функції': (6, 8, 4, 7),
        'Обмежені задачі': (7, 6, 8, 5),
        'Великі простори пошуку': (5, 7, 6, 8),
        'Паралельні обчислення': (6, 5, 4, 9)
    }
    
    methods = ['Градієнтний', 'Генетичний', 'DE', 'Мурашині']
    categories = list(applications.keys())
    
    x = np.arange(len(categories))
    width = 0.2
    
    fig, ax = plt.subplots(figsize=(14, 8))
    
    for i, method in enumerate(methods):
        scores = [app[i] for app in applications.values()]
        ax.bar(x + i*width, scores, width, label=method, alpha=0.7)
    
    ax.set_xlabel('Типи задач оптимізації')
    ax.set_ylabel('Ефективність (1-10)')
    ax.set_title('Застосування різних методів оптимізації')
    ax.set_xticks(x + width*1.5)
    ax.set_xticklabels(categories, rotation=45, ha='right')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()

# Запуск порівняння
if __name__ == "__main__":
    methods_comparison, aco_result = compare_optimization_methods()
    plot_comparison_results(methods_comparison, aco_result)
    plot_methods_applications()
    
    print("\nВИСНОВКИ ПОРІВНЯННЯ:")
    print("• Мурашині алгоритми ефективні для комбінаторних задач (TSP, розклад)")
    print("• Градієнтні методи швидкі для неперервних опуклих функцій")
    print("• Еволюційні методи універсальні для складних багатомодальних задач")
    print("• Вибір методу залежить від типу задачі та вимог до якості рішення")