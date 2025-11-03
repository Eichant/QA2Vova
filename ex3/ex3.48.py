import numpy as np
import matplotlib.pyplot as plt
import networkx as nx
from scipy import sparse
import time
from typing import List, Dict, Tuple
import seaborn as sns

class MATLABACOSimulation:
    """Імітація MATLAB-інструментів для реалізації ACO"""
    
    def __init__(self):
        self.comparison_data = []
    
    def demonstrate_matlab_equivalents(self):
        """Демонстрація еквівалентів MATLAB функцій у Python"""
        
        print("АНАЛІЗ ІНСТРУМЕНТІВ MATLAB ДЛЯ РЕАЛІЗАЦІЇ ACO")
        print("=" * 60)
        
        # Таблиця еквівалентів MATLAB-Python
        tools_comparison = {
            'Матричні операції': {
                'MATLAB': 'A * B, A.*B, sparse',
                'Python': 'np.dot(), np.multiply(), scipy.sparse',
                'Призначення': 'Робота з матрицями феромонів та відстаней'
            },
            'Графові структури': {
                'MATLAB': 'graph, digraph objects',
                'Python': 'networkx.Graph, adjacency matrices',
                'Призначення': 'Представлення задачі оптимізації'
            },
            'Випадкові числа': {
                'MATLAB': 'rand, randperm, randsample',
                'Python': 'np.random, random.sample',
                'Призначення': 'Імітація випадкової поведінки мурах'
            },
            'Візуалізація': {
                'MATLAB': 'plot, digraph.plot, surf',
                'Python': 'matplotlib, networkx.draw, seaborn',
                'Призначення': 'Візуалізація процесу оптимізації'
            },
            'Оптимізація': {
                'MATLAB': 'fmincon, ga, particleswarm',
                'Python': 'scipy.optimize, DEAP',
                'Призначення': 'Гібридні підходи оптимізації'
            },
            'Паралельні обчислення': {
                'MATLAB': 'parfor, parpool',
                'Python': 'multiprocessing, joblib',
                'Призначення': 'Прискорення обчислень ACO'
            }
        }
        
        print("\nЕКВІВАЛЕНТИ ІНСТРУМЕНТІВ MATLAB У PYTHON:")
        print("-" * 80)
        for tool, info in tools_comparison.items():
            print(f"\n{tool}:")
            print(f"  MATLAB: {info['MATLAB']}")
            print(f"  Python: {info['Python']}")
            print(f"  Призначення: {info['Призначення']}")
    
    def create_aco_with_matlab_tools(self, n_cities: int = 15):
        """Реалізація ACO з використанням аналогів MATLAB інструментів"""
        
        # 1. Створення матриці відстаней (аналог MATLAB rand)
        print(f"\n1. ГЕНЕРАЦІЯ ЗАДАЧІ КОМІВОЯЖЕРА ({n_cities} МІСТ)")
        np.random.seed(42)
        cities = np.random.rand(n_cities, 2) * 100
        
        # MATLAB: distances = zeros(n_cities, n_cities)
        distances = np.zeros((n_cities, n_cities))
        for i in range(n_cities):
            for j in range(n_cities):
                # MATLAB: distances(i,j) = norm(cities(i,:) - cities(j,:))
                distances[i, j] = np.linalg.norm(cities[i] - cities[j])
        
        print(f"   Створено матрицю відстаней {distances.shape}")
        
        # 2. Ініціалізація феромонів (аналог MATLAB ones)
        # MATLAB: pheromone = ones(n_cities, n_cities)
        pheromone = np.ones((n_cities, n_cities))
        
        # 3. Параметри алгоритму
        n_ants = 25
        n_iterations = 100
        evaporation = 0.5
        alpha = 1.0
        beta = 2.0
        Q = 100
        
        best_path = None
        best_distance = float('inf')
        convergence = []
        
        print(f"\n2. ЗАПУСК АЛГОРИТМУ ACO")
        print(f"   Кількість мурах: {n_ants}")
        print(f"   Кількість ітерацій: {n_iterations}")
        
        start_time = time.time()
        
        for iteration in range(n_iterations):
            paths = []
            path_lengths = []
            
            for ant in range(n_ants):
                # Побудова шляху для кожного мураха
                current_city = np.random.randint(n_cities)
                path = [current_city]
                unvisited = set(range(n_cities)) - {current_city}
                
                while unvisited:
                    # MATLAB: probabilities = pheromone(current_city, :) .^ alpha .* (1./distances(current_city, :)) .^ beta
                    probabilities = []
                    for city in unvisited:
                        prob = (pheromone[current_city, city] ** alpha) * \
                               ((1.0 / (distances[current_city, city] + 1e-10)) ** beta)
                        probabilities.append(prob)
                    
                    # MATLAB: probabilities = probabilities / sum(probabilities)
                    probabilities = np.array(probabilities)
                    if probabilities.sum() > 0:
                        probabilities /= probabilities.sum()
                    else:
                        probabilities = np.ones(len(unvisited)) / len(unvisited)
                    
                    # MATLAB: next_city = randsample(unvisited, 1, true, probabilities)
                    next_city = list(unvisited)[np.random.choice(len(unvisited), p=probabilities)]
                    path.append(next_city)
                    unvisited.remove(next_city)
                    current_city = next_city
                
                distance = self.calculate_path_distance(path, distances)
                paths.append(path)
                path_lengths.append(distance)
                
                if distance < best_distance:
                    best_distance = distance
                    best_path = path.copy()
            
            # Оновлення феромонів
            # MATLAB: pheromone = pheromone * (1 - evaporation)
            pheromone *= (1 - evaporation)
            
            # Додавання нового феромону
            for path, length in zip(paths, path_lengths):
                for i in range(len(path)):
                    # MATLAB: pheromone(path(i), path(i+1)) = pheromone(path(i), path(i+1)) + Q/length
                    pheromone[path[i-1], path[i]] += Q / length
                    pheromone[path[i], path[i-1]] += Q / length
            
            convergence.append(best_distance)
            
            if iteration % 20 == 0:
                print(f"   Ітерація {iteration}: найкраща довжина = {best_distance:.2f}")
        
        computation_time = time.time() - start_time
        
        results = {
            'best_path': best_path,
            'best_distance': best_distance,
            'convergence': convergence,
            'computation_time': computation_time,
            'cities': cities,
            'distances': distances
        }
        
        return results
    
    def calculate_path_distance(self, path: List[int], distances: np.ndarray) -> float:
        """Розрахунок довжини шляху"""
        total_distance = 0
        for i in range(len(path)):
            total_distance += distances[path[i-1], path[i]]
        return total_distance
    
    def visualize_matlab_style_results(self, results: Dict):
        """Візуалізація результатів у стилі MATLAB"""
        
        # Створення графіків аналогічно MATLAB
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
        
        # Графік 1: Маршрут (аналог MATLAB plot)
        cities = results['cities']
        best_path = results['best_path']
        
        # З'єднуємо міста у маршруті
        path_coords = cities[best_path + [best_path[0]]]
        ax1.plot(path_coords[:, 0], path_coords[:, 1], 'ro-', linewidth=2, markersize=6)
        ax1.scatter(cities[:, 0], cities[:, 1], s=100, alpha=0.7)
        
        # Додаємо номери міст (аналог MATLAB text)
        for i, (x, y) in enumerate(cities):
            ax1.text(x, y, f'{i}', fontsize=8, ha='center', va='center', 
                    bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.7))
        
        ax1.set_title(f'Найкращий маршрут (довжина: {results["best_distance"]:.2f})')
        ax1.set_xlabel('X координата')
        ax1.set_ylabel('Y координата')
        ax1.grid(True, alpha=0.3)
        
        # Графік 2: Збіжність (аналог MATLAB plot)
        ax2.plot(results['convergence'], 'b-', linewidth=2)
        ax2.set_xlabel('Ітерація')
        ax2.set_ylabel('Довжина найкращого маршруту')
        ax2.set_title('Крива збіжності алгоритму')
        ax2.grid(True, alpha=0.3)
        
        # Графік 3: Матриця феромонів (аналог MATLAB imagesc)
        pheromone_matrix = np.zeros_like(results['distances'])
        # Імітація матриці феромонів для візуалізації
        for i in range(len(results['best_path'])):
            city_i = results['best_path'][i-1]
            city_j = results['best_path'][i]
            pheromone_matrix[city_i, city_j] = 1.0
        
        im = ax3.imshow(pheromone_matrix, cmap='hot', interpolation='nearest')
        ax3.set_title('Матриця феромонів (візуалізація)')
        ax3.set_xlabel('Місто')
        ax3.set_ylabel('Місто')
        plt.colorbar(im, ax=ax3)
        
        # Графік 4: Продуктивність (аналог MATLAB bar)
        performance_data = {
            'Час обчислення': results['computation_time'],
            'Кількість ітерацій': len(results['convergence']),
            'Кількість міст': len(results['cities']),
            'Довжина маршруту': results['best_distance']
        }
        
        categories = list(performance_data.keys())
        values = list(performance_data.values())
        
        bars = ax4.bar(categories, values, alpha=0.7, color=['blue', 'green', 'orange', 'red'])
        ax4.set_title('Характеристики продуктивності')
        ax4.tick_params(axis='x', rotation=45)
        
        for bar in bars:
            height = bar.get_height()
            ax4.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.2f}', ha='center', va='bottom')
        
        plt.tight_layout()
        plt.show()
    
    def compare_implementation_approaches(self):
        """Порівняння різних підходів до реалізації ACO"""
        
        print("\n3. ПОРІВНЯННЯ ПІДХОДІВ ДО РЕАЛІЗАЦІЇ ACO")
        print("=" * 50)
        
        approaches = {
            'Чистий MATLAB': {
                'Переваги': ['Вбудовані оптимізаційні функції', 'Швидка робота з матрицями', 'Зручна візуалізація'],
                'Недоліки': ['Комерційна ліцензія', 'Обмежена гнучкість', 'Залежність від платформи'],
                'Складність': 'Низька',
                'Продуктивність': 'Висока'
            },
            'Python + NumPy': {
                'Переваги': ['Безкоштовність', 'Велика спільнота', 'Гнучкість реалізації'],
                'Недоліки': ['Потреба в додаткових бібліотеках', 'Дещо повільніша робота'],
                'Складність': 'Середня',
                'Продуктивність': 'Висока'
            },
            'Гібридний підхід': {
                'Переваги': ['Оптимальна продуктивність', 'Використання переваг обох платформ'],
                'Недоліки': ['Складність інтеграції', 'Додаткові налаштування'],
                'Складність': 'Висока',
                'Продуктивність': 'Дуже висока'
            }
        }
        
        for approach, info in approaches.items():
            print(f"\n{approach}:")
            print(f"  Переваги: {', '.join(info['Переваги'])}")
            print(f"  Недоліки: {', '.join(info['Недоліки'])}")
            print(f"  Складність: {info['Складність']}")
            print(f"  Продуктивність: {info['Продуктивність']}")

def main():
    """Головна функція демонстрації"""
    
    simulator = MATLABACOSimulation()
    
    # 1. Аналіз інструментів
    simulator.demonstrate_matlab_equivalents()
    
    # 2. Реалізація ACO
    results = simulator.create_aco_with_matlab_tools(n_cities=15)
    
    # 3. Візуалізація результатів
    simulator.visualize_matlab_style_results(results)
    
    # 4. Порівняння підходів
    simulator.compare_implementation_approaches()
    
    print("\n" + "=" * 60)
    print("ВИСНОВКИ ЩОДО ВИКОРИСТАННЯ MATLAB ДЛЯ ACO:")
    print("=" * 60)
    print("✓ MATLAB ідеальний для швидкої прототипізації ACO")
    print("✓ Вбудовані матричні операції прискорюють обчислення")
    print("✓ Global Optimization Toolbox дозволяє створювати гібридні алгоритми")
    print("✓ Parallel Computing Toolbox значно прискорює великі обчислення")
    print("✓ Python пропонує більшу гнучкість та безкоштовні альтернативи")

if __name__ == "__main__":
    main()