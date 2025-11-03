import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import linprog

def f(x):
    return (x[0] - 3)**2 + (x[1] - 2)**2

def grad_f(x):
    return np.array([2*(x[0]-3), 2*(x[1]-2)])

# Обмеження: x1 + 2*x2 <= 4, x1 >= 0, x2 >= 0
A = np.array([[1, 2]])
b = np.array([4])

def is_feasible(x):
    return all([x[0] >= 0, x[1] >= 0, (A @ x)[0] <= b[0]])

def zoutendijk_simple(x0, max_iter=50):
    x = x0.copy()
    path = [x0.copy()]
    
    for i in range(max_iter):
        grad = grad_f(x)
        
        # Активні обмеження
        active = []
        if abs((A @ x)[0] - b[0]) < 1e-6:
            active.append(A[0])
        if abs(x[0]) < 1e-6:
            active.append([1, 0])
        if abs(x[1]) < 1e-6:
            active.append([0, 1])
        
        # Пошук напрямку
        if not active:
            d = -grad / np.linalg.norm(grad)
        else:
            A_active = np.array(active)
            res = linprog(grad, A_ub=A_active, b_ub=np.zeros(len(active)), 
                         bounds=[(-1, 1), (-1, 1)], method='highs')
            d = res.x if res.success else np.zeros(2)
        
        # Умова зупинки
        if np.linalg.norm(d) < 1e-6 or np.dot(grad, d) > -1e-6:
            break
        
        # Лінійний пошук
        alpha_max = 2.0
        for alpha in np.linspace(0, 5, 50):
            if not is_feasible(x + alpha * d):
                alpha_max = alpha
                break
        
        best_alpha = 0
        best_val = f(x)
        for alpha in np.linspace(0, alpha_max, 20):
            x_test = x + alpha * d
            if is_feasible(x_test):
                val = f(x_test)
                if val < best_val:
                    best_val = val
                    best_alpha = alpha
        
        if best_alpha > 0:
            x = x + best_alpha * d
            path.append(x.copy())
    
    return np.array(path), x

# Запуск
x0 = np.array([0.5, 0.5])
path, x_opt = zoutendijk_simple(x0)

print(f"Початкова точка: {x0}")
print(f"Знайдений мінімум: {x_opt}")
print(f"Значення функції: {f(x_opt):.6f}")
print(f"Перевірка обмежень: x1 + 2*x2 = {(A @ x_opt)[0]:.6f}")

# Візуалізація
x1 = np.linspace(0, 4, 100)
x2 = np.linspace(0, 2, 100)
X1, X2 = np.meshgrid(x1, x2)
Z = f([X1, X2])

plt.figure(figsize=(10, 6))
plt.contourf(X1, X2, Z, levels=50, alpha=0.7)
plt.colorbar()

# Допустима область
x2_bound = (4 - x1) / 2
plt.fill_between(x1, 0, x2_bound, color='gray', alpha=0.3)

plt.plot(path[:, 0], path[:, 1], 'ro-', markersize=3, linewidth=1)
plt.plot(x0[0], x0[1], 'bo', markersize=8, label='Початок')
plt.plot(2, 1, 'g*', markersize=12, label='Мінімум (2,1)')
plt.plot(x_opt[0], x_opt[1], 'rx', markersize=10, label=f'Результат ({x_opt[0]:.3f}, {x_opt[1]:.3f})')

plt.xlabel('x1')
plt.ylabel('x2')
plt.title('Метод Заутендайка')
plt.legend()
plt.grid(True)
plt.show()