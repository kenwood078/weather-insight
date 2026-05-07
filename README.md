# 🌦️ WeatherInsight – погодный аналитический конвейер

[![Python](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.56-red.svg)](https://streamlit.io/)
[![Polars](https://img.shields.io/badge/Polars-1.40-black.svg)](https://pola.rs/)
[![Plotly](https://img.shields.io/badge/Plotly-6.7-blueviolet.svg)](https://plotly.com/)
[![Airflow](https://img.shields.io/badge/Airflow-2.11.2-green)](https://airflow.apache.org/)
[![Docker](https://img.shields.io/badge/Docker-✓-blue)](https://www.docker.com/)

Интерактивный дашборд для анализа и прогнозирования погодных показателей 30 городов мира, работающий в связке с **Apache Airflow** для автоматического ежедневного сбора данных.

- **Airflow DAG** ежедневно получает архивные данные и прогноз от Open-Meteo API, сохраняет их в SQLite.
- **Streamlit** отображает таблицы, графики распределений, сравнение городов и строит прогноз на основе скользящего среднего.

Всё окружение полностью упаковано в Docker Compose.

---

## 📁 Структура проекта
```
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── wait-for-it.sh
├── dags/
│ └── weather_dag.py
├── scripts/
│ └── fetch_and_store.py
├── app.py
├── data/
├── .dockerignore
├── .gitignore
└── README.md
```

---

## 🚀 Быстрый старт (Docker)

1. **Установите Docker** и **Docker Compose** (или Docker Desktop).
2. **Клонируйте репозиторий**:
   ```bash
   git clone https://github.com/kenwood078/weather-insight.git
   cd weather-insight
   ```
3. Соберите образы и запустите сервисы:
   ```bash
   docker compose build
   docker compose up -d
   ```
4. После запуска откройте в браузере:
* Airflow UI: http://localhost:8080 (логин: admin, пароль: admin)
* Streamlit дашборд: http://localhost:8501

5. В Airflow включите DAG weather_pipeline и запустите его вручную.
Как только задачи fetch_forecast и fetch_historical станут зелёными, на дашборде появятся данные.

## 🖥 Локальный запуск (без Docker)

Если вы хотите запустить только дашборд (при уже существующей data/weather.db):
   ```bash
   pip install -r requirements.txt
   streamlit run app.py
   ```
Для ручного наполнения базы данных выполните:
   ```bash
   python scripts/fetch_and_store.py
   ```

## 📊 Данные

Приложение работает с набором метеорологических записей, содержащим как минимум следующие колонки:

| Поле            | Описание                                           |
|-----------------|----------------------------------------------------|
| `city`          | Город                                              |
| `date`          | Дата наблюдения                                    |
| `avg_temp`      | Средняя температура, °C                            |
| `total_precip`  | Количество осадков, мм                             |
| `avg_wind`      | Средняя скорость ветра, м/с                        |
| `is_rainy`      | Бинарный признак дождя (0 – дождя не было, 1 – был)|
| `comfort_index` | Индекс комфорта (рассчитывается на основе температуры, осадков и ветра) |

Данные хранятся в SQLite-базе `data/weather.db`.

---

## ⚙️ Основные возможности Streamlit

- **Фильтрация** - по городам и датам с сохранением состояния. 
- **Предпросмотр данных** - с постраничной таблицей и добавлением категорий (температура, осадки, комфорт).
- **Разведочный анализ данных – EDA** - гистограммы, box-plot, столбчатые диаграммы по городам, матрица рассеяния.
- **Временные ряды и прогнозирование** - методом скользящей средней с настраиваемым горизонтом и окном сглаживания.

Все графики интерактивны (Plotly), данные кэшируются для быстродействия.

## 📦 Зависимости

- **pandas, polars, pyarrow, numpy** – обработка и анализ
- **requests** - HTTP-клиент к Open-Meteo API
- **streamlit, plotly** - веб-интерфейс и визуализация

Полный список в requirements.txt.

## 🛡️ Healthcheck'и и отказоустойчивость

Docker-контейнеры оснащены healthcheck-ами:
* airflow-webserver проверяется через /health.
* airflow-scheduler – по наличию процесса.
* streamlit – через встроенный эндпоинт /_stcore/health.

При перезагрузке или сбоях сервисы автоматически поднимаются благодаря restart: unless-stopped.
