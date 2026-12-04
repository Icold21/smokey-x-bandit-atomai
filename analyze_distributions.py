import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

plt.rcParams['font.sans-serif'] = 'Helvetica'

base = pd.read_csv('queries_base.csv')

# Читаем Excel строго с 7-й строки (индекс 7), где лежат точные заголовки
freq_df = pd.read_excel('wordstat_raw.xlsx', skiprows=7)
freq_df = freq_df[['Предложенные фразы', 'Примерное количество запросов']].dropna()
freq_df.columns = ['query', 'monthly_shows']

freq_df['query'] = freq_df['query'].astype(str).str.strip().str.lower()
freq_df['monthly_shows'] = pd.to_numeric(freq_df['monthly_shows'], errors='coerce').fillna(0)
freq_df = freq_df.groupby('query', as_index=False)['monthly_shows'].max()

df = pd.merge(base, freq_df, on='query', how='left')
df['monthly_shows'] = df['monthly_shows'].fillna(0)

# Переводим показы в единый индекс популярности (0–100 баллов по логарифмической шкале)
max_log = np.log1p(df['monthly_shows'].max())
df['popularity_index'] = (np.log1p(df['monthly_shows']) / max_log * 100).round(2) if max_log > 0 else 0.0
df.to_csv('final_180_wordstat.csv', index=False)

# 1. Описательная статистика
themes = ['КБЖУ и калории', 'Рецепты и готовка', 'ПП-советы и польза']
print("\n=== ОПИСАТЕЛЬНАЯ СТАТИСТИКА ПО ТЕМАМ (n=180 ЗАПРОСОВ, ЯНДЕКС ВОРДСТАТ) ===")
summary = df.groupby('theme').agg(
    count=('query', 'count'),
    median_index=('popularity_index', 'median'),
    mean_index=('popularity_index', 'mean'),
    iqr_index=('popularity_index', lambda x: np.percentile(x, 75) - np.percentile(x, 25)),
    median_shows=('monthly_shows', 'median'),
    mean_shows=('monthly_shows', 'mean')
).round(2)
print(summary)

# 2. Непараметрический анализ медиан
groups = [df[df['theme'] == t]['popularity_index'].values for t in themes]
kw_stat, kw_p = stats.kruskal(*groups)
print(f"\n=== ТЕСТ КРАСКЕЛА-УОЛЛИСА (СРАВНЕНИЕ ВСЕХ 3 МЕДИАН) ===")
print(f"H = {kw_stat:.3f}, p-value = {kw_p:.6f}")

print("\n=== ПОПАРНЫЙ U-КРИТЕРИЙ МАННА-УИТНИ (ПОПРАВКА БОНФЕРРОНИ: p < 0.0167) ===")
for i in range(len(themes)):
    for j in range(i + 1, len(themes)):
        t1, t2 = themes[i], themes[j]
        g1 = df[df['theme'] == t1]['popularity_index']
        g2 = df[df['theme'] == t2]['popularity_index']
        u_stat, p_val = stats.mannwhitneyu(g1, g2, alternative='two-sided')
        sig = "СТАТИСТИЧЕСКИ ЗНАЧИМО" if p_val < 0.0167 else "нет значимых различий"
        print(f"{t1} (Med={g1.median():.2f}) vs {t2} (Med={g2.median():.2f}) -> U={u_stat:.1f}, p={p_val:.6f} [{sig}]")

# 3. Совместная гистограмма распределений с медианами и средними
palette = {
    'КБЖУ и калории': '#1E88E5',      # Синий
    'Рецепты и готовка': '#2E7D32',   # Зелёный
    'ПП-советы и польза': '#FB8C00'   # Оранжевый
}

plt.figure(figsize=(13, 6.5), dpi=300)

for theme in themes:
    subset = df[df['theme'] == theme]['popularity_index']
    color = palette[theme]
    med = subset.median()
    mean = subset.mean()
    
    sns.histplot(
        subset, bins=16, kde=True, stat='density',
        color=color, alpha=0.22, edgecolor=color, linewidth=1.1,
        label=f'{theme} (n={len(subset)})'
    )
    
    plt.axvline(med, color=color, linestyle='-', linewidth=2.4,
                label=f'  Медиана [{theme}]: {med:.2f}')
    plt.axvline(mean, color=color, linestyle='--', linewidth=1.7,
                label=f'  Среднее [{theme}]: {mean:.2f}')

plt.title('Совместное распределение индекса популярности по 3 продуктовым темам (n=180, РФ)',
          fontsize=12.5, fontweight='bold', pad=15)
plt.xlabel('Индекс популярности запроса (0–100 баллов, лог. шкала на основе Яндекс Вордстат)', fontsize=10.5)
plt.ylabel('Плотность распределения', fontsize=10.5)
plt.xlim(-2, 105)
plt.grid(axis='y', linestyle=':', alpha=0.6)
plt.gca().spines['top'].set_visible(False)
plt.gca().spines['right'].set_visible(False)
plt.legend(frameon=True, facecolor='white', framealpha=0.95, fontsize=8.8, loc='upper right')

plt.tight_layout()
plt.savefig('distributions_comparison.png', dpi=300)
print("\nСовместная гистограмма сохранена в distributions_comparison.png")
