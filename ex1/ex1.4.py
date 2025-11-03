import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize

# Цільова функція Розенброка
def rosenbrock(x):
    return (1 - x[0])**2 + 100 * (x[1] - x[0]**2)**2

# Обчислення градієнта
def rosenbrock_grad(x):
    return np.array([-2*(1 - x[0]) - 400*x[0]*(x[1] - x[0]**2),
                     200*(x[1] - x[0]**2)])

# Реалізація методу спряжених градієнтів (Флетчер-Рівз)
def conjugate_gradient_fr(f, grad_f, x0, max_iter=1000, tol=1e-6):
    x = x0.copy()
    grad = grad_f(x)
    d = -grad
    path = [x0.copy()]
    
    for i in range(max_iter):
        # Додати перевірку на числову стабільність
        if np.any(np.isnan(x)) or np.any(np.isinf(x)):
            print(f"Помилка: числова нестабільність на ітерації {i}")
            break
            
        # Обмежити крок для лінійного пошуку
        def line_search(alpha):
            return f(x + alpha * d)
        
        try:
            res = minimize(line_search, 0.1, bounds=[(1e-10, 1.0)])
            alpha = res.x[0]
        except:
            alpha = 0.01  # Резервне значення
            
        x_new = x + alpha * d
        
        # Перевірка на збіжність
        if np.linalg.norm(x_new - x) < tol:
            break
            
        grad_new = grad_f(x_new)
        path.append(x_new.copy())
        
        # Перевірка перед діленням
        grad_norm_sq = np.dot(grad, grad)
        if grad_norm_sq < 1e-15:
            break
            
        beta = np.dot(grad_new, grad_new) / grad_norm_sq
        
        d = -grad_new + beta * d
        x = x_new
        grad = grad_new
        
    return np.array(path), x

# Початкова точка
x0 = np.array([-1.5, 2.0])

# Запуск методу
path_fr, x_opt = conjugate_gradient_fr(rosenbrock, rosenbrock_grad, x0)

# Візуалізація з правильними налаштуваннями
plt.figure(figsize=(12, 8))

# Правильні діапазони для осей
x1 = np.linspace(-2, 2, 400)
x2 = np.linspace(-1, 3, 400)
X1, X2 = np.meshgrid(x1, x2)
Z = np.log(rosenbrock([X1, X2]) + 1)

# Контурний графік
contour = plt.contourf(X1, X2, Z, levels=50, alpha=0.7)
plt.colorbar(contour, label='log(f(x) + 1)')

# Траєкторія пошуку
plt.plot(path_fr[:, 0], path_fr[:, 1], 'ro-', markersize=4, linewidth=1.5, 
         label='Шлях Флетчер-Рівз', alpha=0.8)

# Початкова та кінцева точки
plt.plot(x0[0], x0[1], 'bo', markersize=8, label='Початок (-1.5, 2.0)')
plt.plot(1, 1, 'g*', markersize=15, label='Мінімум (1,1)')
plt.plot(x_opt[0], x_opt[1], 'rx', markersize=10, label=f'Знайдено ({x_opt[0]:.6f}, {x_opt[1]:.6f})')

plt.xlabel('x1')
plt.ylabel('x2')
plt.title('Метод Спряжених Градієнтів (Флетчер-Рівз) на функції Розенброка')
plt.legend()
plt.grid(True, alpha=0.3)

# Правильні межі для осей
plt.xlim(-2, 2)
plt.ylim(-1, 3)

plt.tight_layout()
plt.show()

print(f"Знайдений мінімум: {x_opt}")
print(f"Кількість ітерацій: {len(path_fr)}")
print(f"Значення функції в мінімумі: {rosenbrock(x_opt)}")