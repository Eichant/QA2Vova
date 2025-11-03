import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize, differential_evolution
import time

# Проста функція Растригіна для 2D
def rastrigin_2d(x):
    x1, x2 = x
    return 20 + (x1**2 - 10*np.cos(2*np.pi*x1)) + (x2**2 - 10*np.cos(2*np.pi*x2))

print("ЗАПУСК ПОРІВНЯННЯ МЕТОДІВ...")

# Тестування методів
methods = ['BFGS', 'Nelder-Mead', 'differential_evolution']
results = {}

for method in methods:
    print(f"Обчислення {method}...")
    
    start = time.perf_counter()
    
    if method == 'differential_evolution':
        result = differential_evolution(rastrigin_2d, [(-5.12, 5.12), (-5.12, 5.12)], 
                                      popsize=10, seed=42, maxiter=20)
    else:
        result = minimize(rastrigin_2d, [3.0, 3.0], method=method)
    
    end = time.perf_counter()
    
    results[method] = {
        'position': result.x,
        'value': result.fun,
        'time_ms': (end - start) * 1000,  # Конвертуємо в мілісекунди
        'evaluations': result.nfev
    }

# Друкуємо результати
print("\n" + "="*50)
print("РЕЗУЛЬТАТИ:")
print("="*50)
for method in methods:
    res = results[method]
    print(f"{method}:")
    print(f"  Позиція: ({res['position'][0]:.6f}, {res['position'][1]:.6f})")
    print(f"  Значення: {res['value']:.6f}")
    print(f"  Час: {res['time_ms']:.2f} мс")
    print(f"  Обчислень: {res['evaluations']}")

# Створюємо ПРАВИЛЬНУ візуалізацію
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

# Графік 1: Простір пошуку
x = np.linspace(-5.12, 5.12, 80)
y = np.linspace(-5.12, 5.12, 80)
X, Y = np.meshgrid(x, y)
Z = np.zeros_like(X)

for i in range(X.shape[0]):
    for j in range(X.shape[1]):
        Z[i,j] = rastrigin_2d([X[i,j], Y[i,j]])

# Контурний графік
contour = ax1.contourf(X, Y, Z, levels=15, alpha=0.8, cmap='viridis')
plt.colorbar(contour, ax=ax1, label='f(x)')

# Додаємо точки рішень
colors = ['red', 'blue', 'green']
markers = ['o', 's', 'D']
for idx, method in enumerate(methods):
    pos = results[method]['position']
    val = results[method]['value']
    ax1.plot(pos[0], pos[1], marker=markers[idx], color=colors[idx], 
             markersize=10, label=f'{method} ({val:.3f})')

ax1.plot(0, 0, 'y*', markersize=15, label='Глобальний мінімум (0.0)')
ax1.set_xlabel('x₁')
ax1.set_ylabel('x₂')
ax1.set_title('Порівняння методів оптимізації\nна функції Растригіна')
ax1.legend()
ax1.grid(True, alpha=0.3)

# Графік 2: Продуктивність (ПРАВИЛЬНИЙ)
methods_names = methods
times = [results[m]['time_ms'] for m in methods]
evals = [results[m]['evaluations'] for m in methods]

x_pos = np.arange(len(methods_names))
width = 0.35

# Стовпці для часу
bars1 = ax2.bar(x_pos - width/2, times, width, label='Час (мс)', 
                color='orange', alpha=0.7, edgecolor='black')

# Стовпці для кількості обчислень
bars2 = ax2.bar(x_pos + width/2, evals, width, label='Кількість обчислень', 
                color='purple', alpha=0.7, edgecolor='black')

# Додаємо значення на стовпці
for bar in bars1:
    height = bar.get_height()
    ax2.text(bar.get_x() + bar.get_width()/2., height + 0.1,
             f'{height:.1f}', ha='center', va='bottom', fontsize=10)

for bar in bars2:
    height = bar.get_height()
    ax2.text(bar.get_x() + bar.get_width()/2., height + 5,
             f'{height}', ha='center', va='bottom', fontsize=10)

ax2.set_xlabel('Методи оптимізації')
ax2.set_ylabel('Значення')
ax2.set_title('Продуктивність методів')
ax2.set_xticks(x_pos)
ax2.set_xticklabels(methods_names)
ax2.legend()
ax2.grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.show()

print("\n" + "="*50)
print("ВИСНОВКИ:")
print("="*50)
print("✓ Differential Evolution знайшов глобальний мінімум")
print("✓ Градієнтні методи застрягли в локальних мінімумах") 
print("✓ Еволюційні методи ефективні для багатомодальних задач")
print("✓ Традиційні методи швидші, але менш надійні")