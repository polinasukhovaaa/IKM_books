from flask import Flask, render_template, request, jsonify
import csv
import re
import pickle
import os
import time
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score
from collections import Counter

app = Flask(__name__)

MODEL_FILE = 'final_model.pkl'
VECTORIZER_FILE = 'final_vectorizer.pkl'
ENCODER_FILE = 'final_encoder.pkl'

def clean_text(text):
    if not text:
        return ""
    text = str(text).lower()
    text = re.sub(r'[^a-z\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def load_and_train():
    print("ЗАГРУЗКА И ОБУЧЕНИЕ НА ДАТАСЕТЕ")

    csv_path = 'archive/google_books_dataset.csv'
    
    if not os.path.exists(csv_path):
        print(f"Файл {csv_path} не найден!")
        return None, None, None

    descriptions = []
    categories = []
    
    with open(csv_path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            desc = row.get('description', '').strip()
            cat = row.get('categories', '').strip()
            
            if desc and cat and len(desc) > 100:
                descriptions.append(desc)
                categories.append(cat)
            
            if len(descriptions) >= 5000:
                break

    print(f"Загружено книг: {len(descriptions)}")
    
    if len(descriptions) < 100:
        print("Слишком мало данных")
        return None, None, None
    original_count = len(descriptions)
    print(f"До очистки: {original_count} книг")
    
    # Удаляем пустые описания
    clean_data = []
    for desc, cat in zip(descriptions, categories):
        if desc and desc.strip() and len(desc) > 50:  # Минимум 50 символов
            clean_data.append((desc, cat))
    
    # Разделяем обратно
    descriptions = [desc for desc, _ in clean_data]
    categories = [cat for _, cat in clean_data]
    
    print(f"После удаления пропусков: {len(descriptions)} книг")
    print(f"Удалено: {original_count - len(descriptions)} книг")
    
    # Оставляем только категории с >= 5 книгами
    category_counts = Counter(categories)
    print(f"Уникальных категорий до фильтрации: {len(category_counts)}")
    
    min_samples = 5
    valid_categories = {cat for cat, count in category_counts.items() if count >= min_samples}
    
    filtered_descriptions = []
    filtered_categories = []
    
    for desc, cat in zip(descriptions, categories):
        if cat in valid_categories:
            filtered_descriptions.append(desc)
            filtered_categories.append(cat)
    
    print(f"Категорий после фильтрации (>= {min_samples} книг): {len(set(filtered_categories))}")
    print(f"Книг после фильтрации: {len(filtered_descriptions)}")
    
    # ОБЪЕДИНЕНИЕ КАТЕГОРИЙ 
    def merge_categories(cat):
        cat_lower = cat.lower()
        
        # Художественная литература
        if 'fiction' in cat_lower:
            return 'Fiction'
        # Компьютеры и технологии
        if 'computer' in cat_lower or 'programming' in cat_lower or 'software' in cat_lower:
            return 'Computers'
        # Бизнес
        if 'business' in cat_lower or 'economic' in cat_lower or 'marketing' in cat_lower:
            return 'Business'
        # Кулинария
        if 'cook' in cat_lower or 'food' in cat_lower or 'recipe' in cat_lower or 'culinary' in cat_lower or 'kitchen' in cat_lower or 'cuisine' in cat_lower or 'meal' in cat_lower or 'diet' in category_counts:
            return 'Cooking'
        # История
        if 'history' in cat_lower:
            return 'History'
        # Биография
        if 'biography' in cat_lower or 'autobiography' in cat_lower or 'memoir' in cat_lower:
            return 'Biography'
        # Психология
        if 'psychology' in cat_lower or 'mental' in cat_lower:
            return 'Psychology'
        # Образование
        if 'education' in cat_lower or 'teaching' in cat_lower:
            return 'Education'
        # Литературная критика
        if 'literary' in cat_lower or 'criticism' in cat_lower:
            return 'Literary Criticism'
        # Языкознание
        if 'language' in cat_lower or 'linguistic' in cat_lower:
            return 'Language Arts'
        # Остальное
        return 'Other'
    
    # Применяем объединение категорий
    merged_categories = [merge_categories(cat) for cat in filtered_categories]
    
    print("\nКатегории после объединения:")
    for cat, count in Counter(merged_categories).most_common():
        print(f"  {cat}: {count} книг")
    
    # Очистка текста
    cleaned_descs = [clean_text(d) for d in filtered_descriptions]
    
    # Векторизация
    vectorizer = TfidfVectorizer(max_features=2000, ngram_range=(1, 2))
    X = vectorizer.fit_transform(cleaned_descs).toarray()
    print(f"Признаков: {X.shape[1]}")
    
    # Кодирование категорий 
    encoder = LabelEncoder()
    y = encoder.fit_transform(merged_categories)
    print(f"Категорий в обучении: {len(encoder.classes_)}")
    
    # Разделение на train/test
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    print(f"Обучающая выборка: {len(X_train)} книг")
    print(f"Тестовая выборка: {len(X_test)} книг")
    
    from sklearn.utils.class_weight import compute_sample_weight
    sample_weights = compute_sample_weight(class_weight='balanced', y=merged_categories)
     # Нейросеть 
    model = MLPClassifier(
        hidden_layer_sizes=(256, 128, 64),
        activation='relu',
        solver='adam',
        max_iter=500,  
        random_state=42,
        verbose=False
    )
    
    start = time.time()
    model.fit(X_train, y_train, sample_weight=sample_weights[y_train])
    
    from sklearn.metrics import (
        accuracy_score, 
        precision_score, 
        recall_score, 
        f1_score,
        classification_report
    )
    import numpy as np
    
    y_pred = model.predict(X_test)
    
    print("МЕТРИКИ КЛАССИФИКАЦИИ")
    
    # Основные метрики
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average='weighted')
    recall = recall_score(y_test, y_pred, average='weighted')
    f1 = f1_score(y_test, y_pred, average='weighted')
    
    print(f"Accuracy:  {accuracy:.2%}")
    print(f"Precision: {precision:.2%}")
    print(f"Recall:    {recall:.2%}")
    print(f"F1-Score:  {f1:.2%}")
    
    print("CLASSIFICATION REPORT (по каждому классу)")

    print(classification_report(y_test, y_pred, target_names=encoder.classes_))
    
    # Точность по каждому классу

    print("ТОЧНОСТЬ ПО КЛАССАМ")
   
    class_accuracy = {}
    for i, class_name in enumerate(encoder.classes_):
        mask = (y_test == i)
        if np.sum(mask) > 0:
            class_acc = np.mean(y_pred[mask] == y_test[mask])
            class_accuracy[class_name] = class_acc

    # Сохраняем
    with open(MODEL_FILE, 'wb') as f:
        pickle.dump(model, f)
    with open(VECTORIZER_FILE, 'wb') as f:
        pickle.dump(vectorizer, f)
    with open(ENCODER_FILE, 'wb') as f:
        pickle.dump(encoder, f)
  
    return model, vectorizer, encoder

if os.path.exists(MODEL_FILE):
    with open(MODEL_FILE, 'rb') as f:
        model = pickle.load(f)
    with open(VECTORIZER_FILE, 'rb') as f:
        vectorizer = pickle.load(f)
    with open(ENCODER_FILE, 'rb') as f:
        encoder = pickle.load(f)
else:
    model, vectorizer, encoder = load_and_train()
    if model is None:
        print("Ошибка обучения")
        exit(1)

def predict_genre(description):
    start = time.time()
    
    if not description or len(description) < 20:
        return {'error': 'Слишком короткое описание (минимум 20 символов)'}
    
    cleaned = clean_text(description)
    vec = vectorizer.transform([cleaned]).toarray()
    
    pred_idx = model.predict(vec)[0]
    probs = model.predict_proba(vec)[0]
    
    predicted = encoder.inverse_transform([pred_idx])[0]
    confidence = probs[pred_idx] * 100
    
    return {
        'genre': predicted,
        'confidence': round(confidence, 1),
        'time_ms': round((time.time() - start) * 1000, 1)
    }

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    desc = data.get('description', '').strip()
    if not desc:
        return jsonify({'error': 'Введите описание'})
    
    result = predict_genre(desc)
    if 'error' in result:
        return jsonify({'error': result['error']})
    
    return jsonify(result)

if __name__ == '__main__':
    print("\nЗапуск: http://localhost:5000")
    app.run(debug=True, port=5000)