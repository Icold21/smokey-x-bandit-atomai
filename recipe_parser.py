import json
import re
from typing import List, Dict, Optional

class RecipeKnowledgeBuilder:
    """
    Парсер и нормализатор кулинарных баз данных для формирования
    структурированной ПП-базы знаний (knowledge_base.json).
    """

    # Стоп-слова для отсева не-ПП рецептов (жарка в масле, сахар, майонез)
    STOP_WORDS = {'майонез', 'фритюр', 'маргарин', 'сахарная пудра', 'сгущенка', 'жирный'}
    MAX_PP_KCAL = 250.0  # Порог калорийности на 100 г для ПП-категории

    TARGET_CLASSES = {
        'apple': ['яблок'],
        'banana': ['банан'],
        'pear': ['груш'],
        'orange': ['апельсин']
    }

    def __init__(self, kb_path: str = 'knowledge_base.json'):
        self.kb_path = kb_path
        with open(kb_path, 'r', encoding='utf-8') as f:
            self.kb = json.load(f)

    def _is_healthy_recipe(self, title: str, kcal: float) -> bool:
        """Фильтр соответствия принципам правильного питания (ПП)."""
        title_lower = title.lower()
        if any(word in title_lower for word in self.STOP_WORDS):
            return False
        if kcal > self.MAX_PP_KCAL:
            return False
        return True

    def parse_and_enrich_from_raw(self, raw_records: List[Dict]) -> int:
        """
        Парсит сырые записи из внешнего источника/каталога, классифицирует по 4 классам CV,
        фильтрует по критериям ПП и добавляет уникальные блюда в базу знаний.
        """
        added_count = 0
        for item in raw_records:
            title = re.sub(r'\s+', ' ', str(item.get('title', '')).strip())
            kcal = float(item.get('kcal_per_100g', 0))
            category = item.get('category', 'Перекус')
            time_min = int(item.get('time_min', 15))

            if not title or not self._is_healthy_recipe(title, kcal):
                continue

            # Определяем целевой класс фрукта по ключевым морфемам
            matched_fruits = [
                f_cls for f_cls, stems in self.TARGET_CLASSES.items()
                if any(stem in title.lower() for stem in stems)
            ]

            if len(matched_fruits) == 1:
                f_cls = matched_fruits[0]
                existing_titles = {r['title'].lower() for r in self.kb['fruits'][f_cls]['recipes']}
                if title.lower() not in existing_titles:
                    self.kb['fruits'][f_cls]['recipes'].append({
                        'title': title,
                        'category': category,
                        'time_min': time_min,
                        'kcal_per_100g': kcal
                    })
                    added_count += 1

        if added_count > 0:
            self.save()
        return added_count

    def save(self):
        with open(self.kb_path, 'w', encoding='utf-8') as f:
            json.dump(self.kb, f, ensure_ascii=False, indent=2)

    # === ИНТЕРФЕЙС ДЛЯ ИНТЕГРАЦИИ В ОСНОВНОЕ ПРИЛОЖЕНИЕ ===
    def get_nutrition_and_advice(self, fruit_class: str, weight_grams: float, goal: str = 'weight_loss') -> Dict:
        """Возвращает пересчитанное КБЖУ на массу порции, ПП-совет и список рецептов."""
        fruit = self.kb['fruits'].get(fruit_class)
        if not fruit:
            return {}

        factor = weight_grams / 100.0
        base = fruit['per_100g']
        return {
            'fruit': fruit['name_ru'],
            'weight_g': weight_grams,
            'nutrition': {
                'kcal': round(base['kcal'] * factor, 1),
                'protein': round(base['protein'] * factor, 1),
                'fat': round(base['fat'] * factor, 1),
                'carbs': round(base['carbs'] * factor, 1),
                'fiber': round(base['fiber'] * factor, 1)
            },
            'best_time': fruit['best_time'],
            'advice': fruit['pp_advice'].get(goal, fruit['pp_advice']['health']),
            'recipes': fruit['recipes']
        }

    def get_combo_recipes(self, detected_classes: List[str]) -> List[Dict]:
        """Подбирает комбо-рецепты, если на фото обнаружено несколько разных фруктов."""
        unique_set = set(detected_classes)
        if len(unique_set) < 2:
            return []
        return [
            combo for combo in self.kb.get('combo_scenarios', [])
            if set(combo['detected']).issubset(unique_set)
        ]


if __name__ == '__main__':
    builder = RecipeKnowledgeBuilder('knowledge_base.json')
    
    # Демонстрация парсинга и фильтрации новых сырых записей
    sample_raw_feed = [
        {"title": "Яблочный пирог во фритюре с сахарной пудрой", "category": "Выпечка", "time_min": 30, "kcal_per_100g": 380}, # Отсеется фильтром
        {"title": "ПП-смузи из банана и шпината", "category": "Напиток", "time_min": 5, "kcal_per_100g": 72} # Пройдёт или отсеется как дубль
    ]
    added = builder.parse_and_enrich_from_raw(sample_raw_feed)
    
    total_single = sum(len(v['recipes']) for v in builder.kb['fruits'].values())
    total_combo = len(builder.kb['combo_scenarios'])
    print(f"База знаний валидирована: {total_single} одиночных + {total_combo} комбо-рецептов (добавлено новых: {added}).")
    
    # Пример вызова для интерфейса
    demo = builder.get_nutrition_and_advice('banana', weight_grams=135, goal='sport')
    print(f"Пример расчёта (Банан, 135 г): {demo['nutrition']['kcal']} ккал | Совет: {demo['advice']}")
