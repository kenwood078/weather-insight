from airflow import DAG
from airflow.operators.python import PythonOperator
from datetime import datetime, timedelta
from scripts.fetch_and_store import fetch_historical, fetch_forecast

# import sys
# import os

# Абсолютный путь к папке scripts внутри контейнера
# SCRIPTS_DIR = '/opt/airflow/project/scripts'
# sys.path.insert(0, SCRIPTS_DIR)

default_args = {
	'owner': 'student',
	'retries': 2,
	'retry_delay': timedelta(minutes=10),
	'execution_timeout': timedelta(minutes=25),
}

dag = DAG(
	'weather_pipeline',
	default_args=default_args,
	description='Fetch forecast + historical weather',
	schedule='@daily',
	start_date=datetime(2026, 5, 6),
	catchup=False,
	dagrun_timeout=timedelta(hours=1),
)

# 1. Получить прогноз на 7 дней для всех городов
forecast_task = PythonOperator(
	task_id='fetch_forecast',
	python_callable=fetch_forecast,
	dag=dag,
)

# 2. Получить исторические данные за последние 90 дней для всех городов
historical_task = PythonOperator(
	task_id='fetch_historical',
	python_callable=fetch_historical,
	dag=dag,
)
