# ДЗ1. ML-пайплайн и Docker 
# 2 - Обучение модели
Ноутбук 01_training.ipynb обучает модель оценки цены за ночь в фунтах стерлингов. Последовательный запуск ячеек в ноутбуке с предварительным указаннием переменных окружения AWS_ACCESS_KEY_ID и AWS_SECRET_ACCESS_KEY.

# 3 - Воспроизводимость
В ноутбуке 02_pipeline.ipynb объединяется обработка числовых, категориальных признаков и случайный лес в одном sklearn pipeline. Последовательный запуск ячеек обучает pipeline, оценивает его на тестовой выборе и сохраняет model.pkl в текущей папке ноутбука.

# 4 - Docker Batch
Сервис train запускает train.py. Скрипт осуществляет все предыдущие этапы и сохраняет /artifacts/model.pkl в именованный том model_artifacts  
Если переменные окружения уже заданы, следует выполнить `docker compose up --build --exit-code-from train train`  
При успешном обучении train завершится со статусом Exited (0)

# 5 - Docker API и Docker Compose
Командой `docker compose up --build` запускается обучение. После успешного завершения сервиса train, compose запускает приложение FastAPI  
API при старте загружает model.pkl из общего тома model_artifacts, подключённого в режиме чтения  

Когда в логе API появится `Application startup complete`, можно отправлять запрос  
```curl -X POST 'http://127.0.0.1:8000/predict' \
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

`03_mlflow.ipynb` сравнивает две конфигурации случайного леса на одной тестовой выборке. Для каждой конфигурации MLflow сохраняет параметры, MAE, RMSE, R² и обученный pipeline в model.pkl  
База SQLite и модели хранятся локально в artifacts/mlflow/
