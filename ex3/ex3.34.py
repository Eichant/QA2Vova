import matplotlib.pyplot as plt
import numpy as np

# Створення порівняльної діаграми
def create_comparison_chart():
    """Порівняння ООП та АОП за ключовими характеристиками"""
    
    # Характеристики для порівняння
    categories = ['Структурність', 'Автономність', 'Масштабованість', 
                  'Гнучкість', 'Складність', 'Передбачуваність']
    
    # Оцінки за шкалою 1-10
    oop_scores = [9, 3, 6, 5, 7, 9]    # Об'єктно-орієнтоване програмування
    aop_scores = [4, 9, 8, 9, 4, 3]    # Агентно-орієнтоване програмування
    
    # Створення графіка
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # Графік 1: Стовпчикова діаграма
    x = np.arange(len(categories))
    width = 0.35
    
    ax1.bar(x - width/2, oop_scores, width, label='ООП', alpha=0.7, color='blue')
    ax1.bar(x + width/2, aop_scores, width, label='АОП', alpha=0.7, color='red')
    
    ax1.set_xlabel('Характеристики')
    ax1.set_ylabel('Оцінка (1-10)')
    ax1.set_title('Порівняння ООП та АОП')
    ax1.set_xticks(x)
    ax1.set_xticklabels(categories, rotation=45)
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Додаємо значення на стовпці
    for i, v in enumerate(oop_scores):
        ax1.text(i - width/2, v + 0.1, str(v), ha='center')
    for i, v in enumerate(aop_scores):
        ax1.text(i + width/2, v + 0.1, str(v), ha='center')
    
    # Графік 2: Радарна діаграма (виправлена версія)
    angles = np.linspace(0, 2*np.pi, len(categories), endpoint=False)
    angles = np.concatenate((angles, [angles[0]]))  # Замикаємо діаграму
    
    oop_scores_radar = oop_scores + [oop_scores[0]]
    aop_scores_radar = aop_scores + [aop_scores[0]]
    
    ax2 = fig.add_subplot(122, polar=True)
    ax2.plot(angles, oop_scores_radar, 'o-', linewidth=2, label='ООП', color='blue')
    ax2.fill(angles, oop_scores_radar, alpha=0.25, color='blue')
    ax2.plot(angles, aop_scores_radar, 'o-', linewidth=2, label='АОП', color='red')
    ax2.fill(angles, aop_scores_radar, alpha=0.25, color='red')
    
    ax2.set_theta_offset(np.pi / 2)
    ax2.set_theta_direction(-1)
    ax2.set_thetagrids(angles[:-1] * 180/np.pi, categories)
    ax2.set_ylim(0, 10)
    ax2.set_title('Радарна діаграма порівняння', size=14, pad=20)
    ax2.legend(loc='upper right')
    
    plt.tight_layout()
    plt.show()

# Таблиця порівняння
def print_comparison_table():
    """Вивід таблиці порівняння"""
    
    print("ТАБЛИЦЯ ПОРІВНЯННЯ ООП ТА АОП")
    print("=" * 80)
    print(f"{'Аспект':<25} | {'ООП':<25} | {'АОП':<25}")
    print("-" * 80)
    
    comparison_data = [
        ["Основна одиниця", "Об'єкт", "Агент"],
        ["Інкапсуляція", "Дані + методи", "Поведінка + стан"],
        ["Комунікація", "Виклик методів", "Обмін повідомленнями"],
        ["Автономність", "Обмежена", "Висока"],
        ["Управління", "Централізоване", "Децентралізоване"],
        ["Мета", "Виконання завдань", "Досягнення цілей"],
        ["Складність", "Середня", "Висока"],
        ["Застосування", "Бізнес-додатки", "Мультиагентні системи"],
        ["Переваги", "Структурність, передбачуваність", "Гнучкість, адаптивність"],
        ["Недоліки", "Жорстка структура", "Складність налагодження"]
    ]
    
    for row in comparison_data:
        print(f"{row[0]:<25} | {row[1]:<25} | {row[2]:<25}")

# Графік застосувань
def create_applications_chart():
    """Графік областей застосування"""
    
    applications = {
        'Веб-додатки': (9, 2),
        'Бізнес-системи': (8, 3),
        'Бази даних': (7, 1),
        'Ігри': (6, 5),
        'Робототехніка': (3, 8),
        'ШІ системи': (4, 9),
        'Мережеві системи': (5, 7),
        'Моделювання': (4, 8)
    }
    
    categories = list(applications.keys())
    oop_scores = [app[0] for app in applications.values()]
    aop_scores = [app[1] for app in applications.values()]
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    x = np.arange(len(categories))
    width = 0.35
    
    bars1 = ax.bar(x - width/2, oop_scores, width, label='ООП', alpha=0.7, color='blue')
    bars2 = ax.bar(x + width/2, aop_scores, width, label='АОП', alpha=0.7, color='red')
    
    ax.set_xlabel('Області застосування')
    ax.set_ylabel('Придатність (1-10)')
    ax.set_title('Застосування ООП та АОП у різних областях')
    ax.set_xticks(x)
    ax.set_xticklabels(categories, rotation=45, ha='right')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Додаємо значення на стовпці
    for bar in bars1:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{height}', ha='center', va='bottom')
    
    for bar in bars2:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{height}', ha='center', va='bottom')
    
    plt.tight_layout()
    plt.show()

# Додатковий графік - еволюція складності
def create_complexity_chart():
    """Графік еволюції складності систем"""
    
    years = [1990, 1995, 2000, 2005, 2010, 2015, 2020, 2023]
    
    # Умовні дані про популярність підходів
    oop_popularity = [20, 45, 70, 85, 80, 75, 70, 65]
    aop_popularity = [0, 5, 15, 25, 40, 55, 70, 80]
    hybrid_popularity = [0, 0, 5, 15, 30, 45, 60, 75]
    
    plt.figure(figsize=(12, 6))
    plt.plot(years, oop_popularity, 'o-', linewidth=2, label='ООП', color='blue')
    plt.plot(years, aop_popularity, 's-', linewidth=2, label='АОП', color='red')
    plt.plot(years, hybrid_popularity, '^-', linewidth=2, label='Гібридні підходи', color='green')
    
    plt.xlabel('Рік')
    plt.ylabel('Популярність (%)')
    plt.title('Еволюція підходів до програмування (1990-2023)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.xticks(years)
    plt.tight_layout()
    plt.show()

# Простий приклад коду для демонстрації
def simple_code_example():
    """Простий приклад відмінностей у коді"""
    
    print("\nПРОСТИЙ ПРИКЛАД ВІДМІННОСТЕЙ:")
    print("=" * 50)
    
    # ООП приклад
    print("ООП - Банківський рахунок:")
    print("""
class BankAccount:
    def __init__(self, balance):
        self.balance = balance
    
    def withdraw(self, amount):
        if amount <= self.balance:
            self.balance -= amount
            return True
        return False

# Використання
account = BankAccount(1000)
account.withdraw(500)
    """)
    
    # АОП приклад
    print("\nАОП - Торговий агент:")
    print("""
class TradingAgent:
    def perceive(self, market_data):
        self.market_data = market_data
    
    def decide(self):
        if self.market_data['trend'] == 'up':
            return 'buy'
        return 'hold'
    
    def act(self):
        decision = self.decide()
        # Автономна дія
        return decision

# Використання
agent = TradingAgent()
agent.perceive({'trend': 'up'})
action = agent.act()
    """)

# Запуск всіх графіків
def main():
    print("ПОРІВНЯННЯ АГЕНТНО-ОРІЄНТОВАНОГО ТА ОБ'ЄКТНО-ОРІЄНТОВАНОГО ПРОГРАМУВАННЯ")
    print("=" * 80)
    
    # Вивід таблиці
    print_comparison_table()
    
    # Простий приклад коду
    simple_code_example()
    
    # Створення графіків
    create_comparison_chart()
    create_applications_chart()
    create_complexity_chart()
    
    print("\nВИСНОВКИ:")
    print("• ООП краще для структурованих систем з чіткими правилами")
    print("• АОП краще для складних адаптивних систем")
    print("• Обидва підходи можуть поєднуватися в сучасних системах")
    print("• Сучасні системи часто використовують гібридний підхід")

if __name__ == "__main__":
    main()