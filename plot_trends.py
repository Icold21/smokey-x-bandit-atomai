import pandas as pd
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = 'Helvetica'

df = pd.read_csv('trends.csv')
means = df.iloc[:, 1:].mean().sort_values()

plt.figure(figsize=(10, 5.2), dpi=300)
colors = ['#CFD8DC', '#B0BEC5', '#90CAF9', '#66BB6A', '#2E7D32']
bars = plt.barh(means.index, means.values, color=colors, height=0.55)

plt.title('Реальный индекс интереса в Google Trends (РФ, нояб. 2025 – нояб. 2026)', fontsize=11, fontweight='bold', pad=15)
plt.xlabel('Средний балл популярности (0–100, источник: Google Trends)', fontsize=10)
plt.xlim(0, max(means.values) * 1.25)
plt.grid(axis='x', linestyle='--', alpha=0.5)
plt.gca().spines['top'].set_visible(False)
plt.gca().spines['right'].set_visible(False)

for bar in bars:
    w = bar.get_width()
    plt.text(w + 0.5, bar.get_y() + bar.get_height()/2, f'{w:.1f} б.', va='center', fontweight='bold')

plt.tight_layout()
plt.savefig('demand_infographic.png', dpi=300)
