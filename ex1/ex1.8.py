import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize
import time

def rosenbrock(x):
    return (1 - x[0])**2 + 100 * (x[1] - x[0]**2)**2

def himmelblau(x):
    return (x[0]**2 + x[1] - 11)**2 + (x[0] + x[1]**2 - 7)**2

# Початкові точки
x0_rosen = np.array([-1.5, 2.0])
x0_himmel = np.array([0.0, 0.0])

# Методи для порівняння
methods = ['BFGS', 'CG', 'L-BFGS-B']
results = {}

print("Порівняння методів оптимізації:")
print("=" * 50)

for method in methods:
    print(f"\nМетод: {method}")
    
    # Тестування на функції Розенброка
    start_time = time.time()
    res_rosen = minimize(rosenbrock, x0_rosen, method=method, 
                        options={'disp': False, 'return_all': True})
    time_rosen = time.time() - start_time
    
    # Тестування на функції Гіммельблау
    start_time = time.time()
    res_himmel = minimize(himmelblau, x0_himmel, method=method,
                         options={'disp': False, 'return_all': True})
    time_himmel = time.time() - start_time
    
    results[method] = {
        'rosenbrock': {'result': res_rosen, 'time': time_rosen},
        'himmelblau': {'result': res_himmel, 'time': time_himmel}
    }
    
    print(f"Розенброк: {res_rosen.nit} ітерацій, час: {time_rosen:.4f}с")
    print(f"Гіммельблау: {res_himmel.nit} ітерацій, час: {time_himmel:.4f}с")

# Візуалізація результатів
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

# Функція Розенброка
x = np.linspace(-2, 2, 100)
y = np.linspace(-1, 3, 100)
X, Y = np.meshgrid(x, y)
Z_rosen = np.log(rosenbrock([X, Y]) + 1)

ax1.contourf(X, Y, Z_rosen, levels=50, alpha=0.7)
colors = ['red', 'blue', 'green']
for i, method in enumerate(methods):
    if hasattr(results[method]['rosenbrock']['result'], 'allvecs'):
        path = np.array(results[method]['rosenbrock']['result'].allvecs)
        ax1.plot(path[:, 0], path[:, 1], color=colors[i], marker='o', 
                markersize=2, linewidth=1, label=method)
ax1.plot(x0_rosen[0], x0_rosen[1], 'ko', markersize=8, label='Початок')
ax1.plot(1, 1, 'y*', markersize=15, label='Мінімум')
ax1.set_title('Функція Розенброка')
ax1.legend()
ax1.grid(True)

# Функція Гіммельблау
x = np.linspace(-5, 5, 100)
y = np.linspace(-5, 5, 100)
X, Y = np.meshgrid(x, y)
Z_himmel = np.log(himmelblau([X, Y]) + 1)

ax2.contourf(X, Y, Z_himmel, levels=50, alpha=0.7)
for i, method in enumerate(methods):
    if hasattr(results[method]['himmelblau']['result'], 'allvecs'):
        path = np.array(results[method]['himmelblau']['result'].allvecs)
        ax2.plot(path[:, 0], path[:, 1], color=colors[i], marker='o', 
                markersize=2, linewidth=1, label=method)
ax2.plot(x0_himmel[0], x0_himmel[1], 'ko', markersize=8, label='Початок')
minima = np.array([[3.0, 2.0], [-2.805, 3.131], [-3.779, -3.283], [3.584, -1.848]])
for m in minima:
    ax2.plot(m[0], m[1], 'y*', markersize=10)
ax2.set_title('Функція Гіммельблау')
ax2.legend()
ax2.grid(True)

plt.tight_layout()
plt.show()

# Аналіз продуктивності
print("\n" + "=" * 50)
print("АНАЛІЗ ПРОДУКТИВНОСТІ:")
print("=" * 50)

for method in methods:
    rosen = results[method]['rosenbrock']
    himmel = results[method]['himmelblau']
    
    print(f"\n{method}:")
    print(f"  Розенброк - Ітерації: {rosen['result'].nit}, Час: {rosen['time']:.4f}с, Успіх: {rosen['result'].success}")
    print(f"  Гіммельблау - Ітерації: {himmel['result'].nit}, Час: {himmel['time']:.4f}с, Успіх: {himmel['result'].success}")