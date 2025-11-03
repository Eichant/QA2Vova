import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import qmc
from scipy.spatial import distance

def debug_coverage_calculation(population, bounds, grid_size=10):
    """Детальний розрахунок покриття з дебаггінгом"""
    x_min, x_max = bounds[0]
    y_min, y_max = bounds[1]
    
    print(f"\n--- ДЕБАГ Покриття для {len(population)} точок ---")
    print(f"Межі: x=[{x_min}, {x_max}], y=[{y_min}, {y_max}]")
    print(f"Розмір сітки: {grid_size}×{grid_size} = {grid_size*grid_size} комірок")
    
    grid = np.zeros((grid_size, grid_size))
    
    for idx, point in enumerate(population):
        # Нормалізація координат до [0, grid_size-1]
        i = int((point[0] - x_min) / (x_max - x_min) * (grid_size - 1))
        j = int((point[1] - y_min) / (y_max - y_min) * (grid_size - 1))
        i = np.clip(i, 0, grid_size - 1)
        j = np.clip(j, 0, grid_size - 1)
        
        if idx < 3:  # Показуємо тільки перші 3 точки для дебагу
            print(f"Точка {idx}: ({point[0]:.2f}, {point[1]:.2f}) -> комірка [{i}, {j}]")
        
        grid[i, j] = 1
    
    coverage = np.sum(grid) / (grid_size * grid_size)
    
    print(f"Заповнено комірок: {int(np.sum(grid))} з {grid_size*grid_size}")
    print(f"Покриття: {coverage:.1%}")
    
    return coverage

def calculate_metrics_corrected(strategies, bounds):
    """Повний перерахунок метрик з правильними параметрами"""
    
    corrected_metrics = {}
    
    for name, population in strategies.items():
        print(f"\n=== Аналіз {name} ===")
        print(f"Кількість точок: {len(population)}")
        print(f"Діапазон X: [{np.min(population[:, 0]):.2f}, {np.max(population[:, 0]):.2f}]")
        print(f"Діапазон Y: [{np.min(population[:, 1]):.2f}, {np.max(population[:, 1]):.2f}]")
        
        # Розрахунок покриття
        coverage = debug_coverage_calculation(population, bounds, grid_size=10)
        
        # Розрахунок рівномірності
        if len(population) > 1:
            dist_matrix = distance.cdist(population, population)
            np.fill_diagonal(dist_matrix, np.inf)
            min_distances = np.min(dist_matrix, axis=1)
            uniformity = np.std(min_distances) / np.mean(min_distances)
            mean_distance = np.mean(min_distances)
        else:
            uniformity = 0
            mean_distance = 0
        
        corrected_metrics[name] = {
            'покриття': coverage,
            'рівномірність': uniformity,
            'середня_відстань': mean_distance
        }
    
    return corrected_metrics

def create_strategies_with_debug():
    """Створення стратегій з перевіркою"""
    bounds = [(-5, 5), (-5, 5)]
    pop_size = 50
    
    np.random.seed(42)  # Для відтворюваності
    
    # 1. Випадкова
    random_pop = np.random.uniform(-5, 5, (pop_size, 2))
    
    # 2. Квазівипадкова (Halton)
    sampler_halton = qmc.Halton(d=2, seed=42)
    sample_halton = sampler_halton.random(n=pop_size)
    quasirandom_pop = qmc.scale(sample_halton, [-5, -5], [5, 5])
    
    # 3. Латинський гіперкуб
    sampler_lhs = qmc.LatinHypercube(d=2, seed=42)
    sample_lhs = sampler_lhs.random(n=pop_size)
    lhs_pop = qmc.scale(sample_lhs, [-5, -5], [5, 5])
    
    # 4. Стратегічна
    strategic_pop = np.random.uniform(-5, 5, (pop_size-3, 2))
    known_points = np.array([[0.5, 0.5], [-0.5, -0.5], [1.0, -1.0]])
    strategic_pop = np.vstack([known_points, strategic_pop])
    
    strategies = {
        'Випадкова': random_pop,
        'Квазівипадкова': quasirandom_pop,
        'Латинський гіперкуб': lhs_pop,
        'Стратегічна': strategic_pop
    }
    
    return strategies, bounds

# Альтернативний метод розрахунку покриття
def calculate_coverage_simple(population, bounds, grid_size=10):
    """Спрощений та надійний розрахунок покриття"""
    x_min, x_max = bounds[0]
    y_min, y_max = bounds[1]
    
    grid = np.zeros((grid_size, grid_size))
    
    for point in population:
        # Перетворюємо координати в індекси сітки
        i = int((point[0] - x_min) / (x_max - x_min) * grid_size)
        j = int((point[1] - y_min) / (y_max - y_min) * grid_size)
        
        # Корекція для крайнього випадку
        if i == grid_size: i = grid_size - 1
        if j == grid_size: j = grid_size - 1
        
        grid[i, j] = 1
    
    coverage = np.sum(grid) / (grid_size * grid_size)
    return coverage

# Головна програма
def main():
    print("ДЕТАЛЬНИЙ АНАЛІЗ СТРАТЕГІЙ ІНІЦІАЛІЗАЦІЇ")
    print("=" * 50)
    
    # Створюємо стратегії
    strategies, bounds = create_strategies_with_debug()
    
    # Розраховуємо метрики
    metrics = calculate_metrics_corrected(strategies, bounds)
    
    # Додатково: перераховуємо покриття правильним методом
    print("\n" + "=" * 60)
    print("ПЕРЕРАХУНОК ПОКРИТТЯ ПРАВИЛЬНИМ МЕТОДОМ:")
    print("=" * 60)
    
    for name, population in strategies.items():
        coverage_corrected = calculate_coverage_simple(population, bounds, grid_size=10)
        print(f"{name:20} | Покриття: {coverage_corrected:.1%}")
        metrics[name]['покриття'] = coverage_corrected  # Оновлюємо значення
    
    # Виводимо фінальні результати
    print("\n" + "=" * 60)
    print("ФІНАЛЬНІ КОРЕКТНІ РЕЗУЛЬТАТИ:")
    print("=" * 60)
    for name, metric in metrics.items():
        print(f"{name:20} | Покриття: {metric['покриття']:6.1%} | "
              f"Рівномірність: {metric['рівномірність']:6.3f} | "
              f"Відстань: {metric['середня_відстань']:6.3f}")
    
    # Візуалізація
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    axes = axes.flatten()
    
    for idx, (name, population) in enumerate(strategies.items()):
        coverage = metrics[name]['покриття']
        uniformity = metrics[name]['рівномірність']
        
        axes[idx].scatter(population[:, 0], population[:, 1], alpha=0.7, s=30)
        axes[idx].set_title(f'{name}\nПокриття: {coverage:.1%}\nРівномірність: {uniformity:.3f}', fontsize=12)
        axes[idx].set_xlabel('x₁', fontsize=10)
        axes[idx].set_ylabel('x₂', fontsize=10)
        axes[idx].grid(True, alpha=0.3)
        axes[idx].set_xlim(-5, 5)
        axes[idx].set_ylim(-5, 5)
        
        # Додаємо сітку для візуалізації покриття
        for i in range(-5, 6):
            axes[idx].axvline(i, color='gray', alpha=0.2, linestyle='--')
            axes[idx].axhline(i, color='gray', alpha=0.2, linestyle='--')
    
    plt.tight_layout()
    plt.show()

# Запуск
if __name__ == "__main__":
    main()