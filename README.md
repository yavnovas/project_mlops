# ДЗ1. ML-пайплайн и Docker

# 2 - Обучение модели
Ноутбук 01_training.ipynb обучает модель оценки цены за ночь в фунтах стерлингов. Для воспроизведенмия необходимо последовательно запустит ячейки в ноутбуке с предварительным указанием AWS_ACCESS_KEY_ID и WAS_SECRET_ACCESS_KEY

# 3 - Воспроизводимость
В ноутбуке 02_pipeline.ipynb объединяется обработка числовых, категориальных признаков и случайный лес в одном sklearn pipeline. Для воспроизведенмия необходимо последовательно запустит ячейки в ноутбуке. В ноутбуке происходит обучение pipline, оценка на тестовой выборке и сохранение model.pk в текущей папке ноутбука

# 4 - Docker Batch
Сервис train запускает train.py. Скрипт осуществляет все предыдущие этапы и сохраняет /artifacts/model.pkl в именованный том model_artifacts  
Если переменные окружения уже заданы, следует выполнить `docker compose up --build --exit-code-from train train`  
При успешном обучении train завершится со статусом Exited (0)

# 5 - Docker API и Docker Compose
Командой `docker compose up --build` запускается обучение. После успешного завершения сервиса train, compose запускает приложение FastAPI  
API при старте загружает model.pkl из общего тома model_artifacts, подключённого в режиме чтения  

Когда в логе API появится `Application startup complete`, можно отправлять запрос  
```
curl -X POST 'http://127.0.0.1:8000/predict' \
  -H 'Content-Type: application/json' \
  --data-raw '{
    "accommodates": 2,
    "bedrooms": 1,
    "beds": 1,
    "bathrooms": 1,
    "minimum_nights": 2,
    "latitude": 51.5074,
    "longitude": -0.1278,
    "room_type": "Entire home/apt",
    "property_type": "Entire rental unit",
    "neighbourhood_cleansed": "Westminster"
  }'
```
В ответе price_gbp содержит прогноз цены за ночь в фунтах стерлингов. Пропущенные признаки обрабатывает pipeline.  

# ДЗ2. MLflow, тесты, CI и Streamlit

# 1 - MLflow
В ноутбуке 03_mlflow.ipynb сравниваются две конфигурации случайного леса на одной тестовой выборке. Для каждой конфигурации MLflow сохраняет параметры, MAE, RMSE и обученный pipeline в model.pkl  
База SQLite и модели хранятся локально в artifacts/mlflow/

# 2 - Тестирование
Тесты проверяют чтение CSV через подмену S3, подготовку данных, предобработку и прогнозы pipeline, сохранение модели и POST /predict через FastAPI.

Из корня проекта выполнить:  
```
python -m pip install --no-cache-dir -r requirements-test.txt
python -m pytest
```

# 3 - CI: GitHub Actions
Согласно заданию, workflow Tests запускает pytest при push и pull_request: он использует Ubuntu, Python 3.14 и зависимости из requirements-test.txt.

# 4 - Streamlit
Дашборд показывает число объектов, среднее, медиану, распределение по общим интервалам и перцентили.  
Из корня проекта выполниить:
```
python -m pip install -r requirements-streamlit.txt
python -m streamlit run streamlit_app.py
```

Необходимо загрузить один CSV для анализа или два для сравнения, пока файлы не загружены, дашборд показывает заранее подготовленные CSV (базовую и новую выборки)