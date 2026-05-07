import logging
import os
import sqlite3
import time
from datetime import datetime, timedelta, timezone

import polars as pl
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

CITIES = {
	"Bangkok": (13.7563, 100.5018),
	"Beijing": (39.9042, 116.4074),
	"Berlin": (52.5200, 13.4050),
	"Buenos Aires": (-34.6037, -58.3816),
	"Cairo": (30.0444, 31.2357),
	"Cape Town": (-33.9249, 18.4241),
	"Chicago": (41.8781, -87.6298),
	"Dubai": (25.276987, 55.296249),
	"Hong Kong": (22.3193, 114.1694),
	"Istanbul": (41.0082, 28.9784),
	"Lagos": (6.5244, 3.3792),
	"Lima": (-12.0464, -77.0365),
	"London": (51.5074, -0.1278),
	"Los Angeles": (34.0522, -118.2437),
	"Madrid": (40.4168, -3.7038),
	"Mexico City": (19.4326, -99.1332),
	"Moscow": (55.7558, 37.6173),
	"Mumbai": (19.0760, 72.8777),
	"Nairobi": (-1.2921, 36.8219),
	"New York": (40.7128, -74.0060),
	"Paris": (48.8566, 2.3522),
	"Rio de Janeiro": (-22.9068, -43.1729),
	"Rome": (41.9028, 12.4964),
	"São Paulo": (-23.5505, -46.6333),
	"Seoul": (37.5665, 126.9780),
	"Shanghai": (31.2304, 121.4737),
	"Singapore": (1.3521, 103.8198),
	"Sydney": (-33.8688, 151.2093),
	"Tokyo": (35.6895, 139.6917),
	"Toronto": (43.6532, -79.3832),
}

# Путь к базе данных
# DB_PATH = 'data/weather.db'
DB_PATH = os.getenv('WEATHER_DB_PATH', 'data/weather.db')


def _build_session() -> requests.Session:
	"""Создаёт сессию с настроенным Retry для внешних API."""
	session = requests.Session()
	retry_strategy = Retry(
		total=3,
		backoff_factor=1,
		status_forcelist=[500, 502, 503, 504],
		allowed_methods=['GET']
	)
	adapter = HTTPAdapter(max_retries=retry_strategy)
	session.mount('https://', adapter)
	return session


def _hourly_to_daily(hourly: dict, city: str) -> pl.DataFrame:
	"""
	Преобразует часовые данные Open-Meteo в дневные агрегаты и рассчитывает
	флаг дождливого дня и индекс комфорта.
	"""
	df = pl.DataFrame({
		'timestamp': pl.Series(hourly['time']).str.to_datetime(),
		'city': city,
		'temperature': hourly['temperature_2m'],
		'precipitation': hourly['precipitation'],
		'wind_speed': hourly['wind_speed_10m']
	})

	df_daily = df.group_by(
		pl.col('city'),
		pl.col('timestamp').dt.date().alias('date')
	).agg(
		pl.col('temperature').mean().alias('avg_temp'),
		pl.col('precipitation').sum().alias('total_precip'),
		pl.col('wind_speed').mean().alias('avg_wind')
	).sort('date')

	# Флаг дождливого дня
	df_daily = df_daily.with_columns(
		(pl.col('total_precip') > 1.0).cast(pl.Int8).alias('is_rainy')
	)

	# Индекс комфорта
	df_daily = df_daily.with_columns(
		(
				- pl.col('total_precip') * 3
				- pl.col('avg_wind') * 0.7
				- (pl.col('avg_temp') - 20).abs() * 0.6
		).alias('comfort_index')
	)

	return df_daily


def get_historical(city: str, lat: float, lon: float) -> pl.DataFrame | None:
	"""Получает и агрегирует исторические данные за последние 90 дней."""
	end_date = datetime.now(timezone.utc).date()
	start_date = end_date - timedelta(days=90)

	params = {
		'latitude': lat,
		'longitude': lon,
		'start_date': start_date.isoformat(),
		'end_date': end_date.isoformat(),
		'hourly': 'temperature_2m,precipitation,wind_speed_10m',
		'timezone': 'UTC'
	}
	session = _build_session()
	try:
		resp = session.get(
			'https://archive-api.open-meteo.com/v1/archive',
			params=params,
			verify=False,
			timeout=15
		)
		resp.raise_for_status()
		hourly = resp.json()['hourly']
		return _hourly_to_daily(hourly, city)
	except Exception as e:
		logger.error(f'Historical fetch failed for {city}: {e}')
		return None


def get_forecast(city: str, lat: float, lon: float) -> pl.DataFrame | None:
	"""Получает и агрегирует прогноз на 7 дней."""
	params = {
		'latitude': lat,
		'longitude': lon,
		'hourly': 'temperature_2m,precipitation,wind_speed_10m',
		'forecast_days': 7,
		'timezone': 'UTC'
	}
	session = _build_session()
	try:
		resp = session.get(
			'https://api.open-meteo.com/v1/forecast',
			params=params,
			verify=False,
			timeout=15
		)
		resp.raise_for_status()
		hourly = resp.json()['hourly']
		return _hourly_to_daily(hourly, city)
	except Exception as e:
		logger.error(f'Forecast fetch failed for {city}: {e}')
		return None


def save_to_db(df: pl.DataFrame):
	conn = sqlite3.connect(DB_PATH)
	df.to_pandas().to_sql('weather', conn, if_exists='append', index=False)
	conn.close()


def deduplicate_db():
	conn = sqlite3.connect(DB_PATH)
	cur = conn.cursor()
	cur.execute("""
        DELETE FROM weather
        WHERE rowid NOT IN (
            SELECT MIN(rowid)
            FROM weather
            GROUP BY city, date
        )
    """)
	conn.commit()
	conn.close()


# ----- Функции, вызываемые из Airflow DAG -----
def fetch_historical():
	"""Получить исторические данные по всем городам и сохранить в БД."""
	logger.info('Fetching historical weather data...')
	all_data = []
	for city, (lat, lon) in CITIES.items():
		logger.info(f'Processing historical data for {city}...')
		time.sleep(0.5)
		df = get_historical(city, lat, lon)
		if df is not None:
			all_data.append(df)
	if all_data:
		full_df = pl.concat(all_data)
		save_to_db(full_df)
		deduplicate_db()
		logger.info('Historical data saved and deduplicated.')
	else:
		logger.warning('No historical data to save.')


def fetch_forecast():
	"""Получить прогноз по всем городам и сохранить в БД."""
	logger.info('Fetching forecast weather data...')
	all_data = []
	for city, (lat, lon) in CITIES.items():
		logger.info(f'Processing forecast data for {city}...')
		time.sleep(0.5)
		df = get_forecast(city, lat, lon)
		if df is not None:
			all_data.append(df)
	if all_data:
		full_df = pl.concat(all_data)
		save_to_db(full_df)
		deduplicate_db()
		logger.info('Forecast data saved and deduplicated.')
	else:
		logger.warning('No forecast data to save.')


# ----- Ручной запуск для отладки -----
def main():
	"""Запуск сбора всех данных вручную (без Airflow)."""
	logger.info('Fetching weather data (historical + forecast)...')
	all_data = []
	for city, (lat, lon) in CITIES.items():
		logger.info(f'Processing {city}...')
		hist = get_historical(city, lat, lon)
		fore = get_forecast(city, lat, lon)
		if hist is not None:
			all_data.append(hist)
		if fore is not None:
			all_data.append(fore)
	if all_data:
		full_df = pl.concat(all_data)
		save_to_db(full_df)
		deduplicate_db()
		logger.info('Data saved and deduplicated.')
	else:
		logger.warning('No data to save.')


if __name__ == "__main__":
	main()
