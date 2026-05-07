import streamlit as st
import sqlite3
import polars as pl
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from datetime import timedelta
import os

# ---------- Конфигурация страницы ----------

st.set_page_config(
	page_title='WeatherInsight',
	page_icon='🌦️',
	layout='wide',
	initial_sidebar_state='expanded'
)

# ---------- Функции и константы ----------

# Путь к базе данных
# DB_PATH = 'data/weather.db'
DB_PATH = os.getenv("WEATHER_DB_PATH", "data/weather.db")

WEATHER_METRICS = ['avg_temp', 'total_precip', 'avg_wind', 'comfort_index']

METRIC_LABELS = {
	'avg_temp': 'Температура, °C',
	'total_precip': 'Количество осадков, мм',
	'avg_wind': 'Скорость ветра, м/с',
	'comfort_index': 'Индекс комфорта, у.е.'
}
METRIC_SHORT_NAMES = {
	'avg_temp': 'Температура',
	'total_precip': 'Количество осадков',
	'avg_wind': 'Скорость ветра',
	'comfort_index': 'Индекс комфорта'
}

PLOT_TEMPLATE = 'plotly_white'


@st.cache_data(show_spinner='Загрузка данных...')
def load_data():
	"""Читает погодные данные из SQLite-базы и возвращает Polars DataFrame."""
	conn = sqlite3.connect(DB_PATH)
	df = pl.read_database('SELECT * FROM weather ORDER BY date', conn)
	conn.close()
	return df

@st.cache_data(show_spinner='Предобработка данных...')
def preprocess_missing_data(df: pl.DataFrame) -> pl.DataFrame:
	"""
	Предобработка DataFrame: очистка, восстановление пропусков.

	Удаляет строки, где отсутствует город или дата.
	Для каждого города:
	   - линейно интерполирует погодные метрики (avg_temp, total_precip, avg_wind),
	   - оставшиеся пропуски на краях заполняет ближайшим известным значением,
	   - удаляет строки, в которых метрики так и не удалось восстановить,
	   - восстанавливает бинарный признак is_rainy,
	   - удаляет строки, где is_rainy остался пропущенным.
	Возвращает очищенный и дополненный DataFrame.
	"""
	df = df.drop_nulls(subset=['city', 'date'])
	if df.is_empty():
		return df

	processed = []
	for city in df['city'].unique().to_list():
		city_df = df.filter(pl.col('city') == city).sort('date')

		# Интерполяция погодных метрик
		city_df = city_df.with_columns(
			pl.col(WEATHER_METRICS).interpolate()
		)

		# Заполнение оставшихся null на краях ближайшим значением
		for col in WEATHER_METRICS:
			city_df = city_df.with_columns(
				pl.col(col).forward_fill().backward_fill()
			)

		city_df = city_df.drop_nulls(subset=WEATHER_METRICS)

		# Восстановление is_rainy из осадков
		rain_threshold = 1.0
		city_df = city_df.with_columns(
			pl.when(pl.col('is_rainy').is_null() & pl.col('total_precip').is_not_null())
			.then((pl.col('total_precip') >= rain_threshold).cast(pl.Int8))
			.otherwise(pl.col('is_rainy'))
			.alias('is_rainy')
		)

		city_df = city_df.drop_nulls(subset=['is_rainy'])

		processed.append(city_df)

	if not processed:
		return df.clear()
	return pl.concat(processed)


@st.cache_data(show_spinner='Обработка данных...')
def get_filtered_df(df: pl.DataFrame, start_date, end_date, cities: list[str]) -> pl.DataFrame:
	"""
	Фильтрация DataFrame по диапазону дат и списку городов.
	Если список городов пуст, возвращает данные по всем городам.
	"""
	if not cities:
		return df.filter(
			(pl.col('date') >= start_date) &
			(pl.col('date') <= end_date)
		)
	return df.filter(
		(pl.col('date') >= start_date) &
		(pl.col('date') <= end_date) &
		(pl.col('city').is_in(cities))
	)


def get_table_height(num_rows: int, row_height: int = 35, min_height: int = 100) -> int:
	"""Высота таблицы в пикселях для корректного отображения в st.dataframe."""
	return max(min_height, num_rows * row_height + 38)


def add_temperature_category(df: pl.DataFrame) -> pl.DataFrame:
	"""
	Категория температуры: холодно (<10°C), умеренно (10..25°C), жарко (>=25°C).
	"""
	return df.with_columns(
		pl.when(pl.col('avg_temp') < 10)
		.then(pl.lit('холодно'))
		.when(pl.col('avg_temp') < 25)
		.then(pl.lit('умеренно'))
		.otherwise(pl.lit('жарко'))
		.alias('Категория температуры')
	)


def add_precipitation_level(df: pl.DataFrame) -> pl.DataFrame:
	"""
	Уровень осадков по суточным суммам (мм):
	  <0.1 – без осадков, 0.1..5.0 – небольшие, >=5.0 – сильные.
	"""
	return df.with_columns(
		pl.when(pl.col('total_precip') < 0.1)
		.then(pl.lit('без осадков'))
		.when(pl.col('total_precip') < 5.0)
		.then(pl.lit('небольшие'))
		.otherwise(pl.lit('сильные'))
		.alias('Уровень осадков')
	)


def add_weather_comfort(df: pl.DataFrame) -> pl.DataFrame:
	"""
	Комфортность погоды на основе температуры и ветра.
	  холодно (<10°C) → ветер усиливает дискомфорт
	  умеренно (10..25°C) → комфортно при слабом ветре (<5 м/с), иначе ветрено
	  жарко (>=25°C) → жарко, а с ветром >5 м/с – жарко и ветрено.
	"""
	return df.with_columns(
		pl.when(pl.col('avg_temp') < 10)
		.then(
			pl.when(pl.col('avg_wind') < 5)
			.then(pl.lit('холодно'))
			.otherwise(pl.lit('холодно и ветрено'))
		)
		.when(pl.col('avg_temp') < 25)
		.then(
			pl.when(pl.col('avg_wind') < 5)
			.then(pl.lit('комфортно'))
			.otherwise(pl.lit('ветрено'))
		)
		.otherwise(
			pl.when(pl.col('avg_wind') < 5)
			.then(pl.lit('жарко'))
			.otherwise(pl.lit('жарко и ветрено'))
		)
		.alias('Комфортность погоды')
	)


@st.cache_data(show_spinner='Построение графика...')
def plot_distribution(df: pl.DataFrame, metric: str, bins: int = 30) -> go.Figure:
	"""Гистограмма распределения выбранной погодной метрики."""
	fig = px.histogram(
		df, x=metric,
		title=f'Гистограмма распределения признака {METRIC_SHORT_NAMES[metric]}',
		nbins=bins, opacity=0.8
	)
	fig.update_xaxes(title_text=METRIC_LABELS[metric])
	fig.update_yaxes(title_text='Количество дней, ед.')
	fig.update_layout(template=PLOT_TEMPLATE)
	return fig


@st.cache_data(show_spinner='Построение графика...')
def plot_box(df: pl.DataFrame, metric: str) -> go.Figure:
	"""Коробчатая диаграмма для выбранной метрики."""
	fig = px.box(
		df,
		x=metric,
		title=f'Коробчатая диаграмма распределения признака {METRIC_SHORT_NAMES[metric]}',
	)
	fig.update_xaxes(title_text=METRIC_LABELS[metric])
	fig.update_layout(template=PLOT_TEMPLATE)
	return fig


@st.cache_data(show_spinner='Построение графика...')
def plot_avg_temp_by_city(df: pl.DataFrame) -> go.Figure:
	"""Столбчатая диаграмма средней температуры по городам"""
	avg_df = (
		df.group_by('city')
		.agg(pl.col('avg_temp').mean().round(1))
		.sort('city')
	)
	fig = px.bar(
		avg_df,
		x='city',
		y='avg_temp',
		color='city',
		title='Средняя температура по городам',
		labels={'avg_temp': METRIC_LABELS['avg_temp'], 'city': 'Город'},
	)
	fig.update_layout(showlegend=False, template=PLOT_TEMPLATE)
	return fig


@st.cache_data(show_spinner='Построение графика...')
def plot_total_precip_by_city(df: pl.DataFrame) -> go.Figure:
	"""Столбчатая диаграмма среднего количества осадков по городам"""
	avg_df = (
		df.group_by('city')
		.agg(pl.col('total_precip').mean().round(1))
		.sort('city')
	)
	fig = px.bar(
		avg_df,
		x='city',
		y='total_precip',
		color='city',
		title='Среднее количество осадков по городам',
		labels={'total_precip': METRIC_LABELS['total_precip'], 'city': 'Город'},
	)
	fig.update_layout(showlegend=False, template=PLOT_TEMPLATE)
	return fig


@st.cache_data(show_spinner='Построение графика...')
def plot_avg_wind_by_city(df: pl.DataFrame) -> go.Figure:
	"""Столбчатая диаграмма средней скорости ветра по городам"""
	avg_df = (
		df.group_by('city')
		.agg(pl.col('avg_wind').mean().round(1))
		.sort('city')
	)
	fig = px.bar(
		avg_df,
		x='city',
		y='avg_wind',
		color='city',
		title='Средняя скорость ветра по городам',
		labels={'avg_wind': METRIC_LABELS['avg_wind'], 'city': 'Город'},
	)
	fig.update_layout(showlegend=False, template=PLOT_TEMPLATE)
	return fig


@st.cache_data(show_spinner='Построение графика...')
def plot_is_rainy_by_city(df: pl.DataFrame) -> go.Figure:
	"""Столбчатая диаграмма количества дождливых дней по городам"""
	avg_df = (
		df.group_by('city')
		.agg(pl.col('is_rainy').sum())
		.sort('city')
	)
	fig = px.bar(
		avg_df,
		x='city',
		y='is_rainy',
		color='city',
		title='Количество дождливых дней по городам',
		labels={'is_rainy': 'Количество дождливых дней', 'city': 'Город'},
	)
	fig.update_layout(showlegend=False, template=PLOT_TEMPLATE)
	return fig

@st.cache_data(show_spinner='Построение графика...')
def plot_comfort_index_by_city(df: pl.DataFrame) -> go.Figure:
	"""Столбчатая диаграмма среднего индекса комфорта по городам"""
	avg_df = (
		df.group_by('city')
		.agg(pl.col('comfort_index').mean().round(1))
		.sort('city')
	)
	fig = px.bar(
		avg_df,
		x='city',
		y='comfort_index',
		color='city',
		title='Средний уровень комфорта по городам (чем выше — тем комфортнее)',
		labels={'comfort_index': METRIC_LABELS['comfort_index'], 'city': 'Город'},
	)
	fig.update_layout(showlegend=False, template=PLOT_TEMPLATE)
	return fig


@st.cache_data(show_spinner='Построение графика...')
def plot_scatter_matrix(df: pl.DataFrame) -> go.Figure:
	"""
	Матрица рассеяния для всех числовых погодных показателей.
	Цвет точек соответствует городу.
	"""
	fig = px.scatter_matrix(
		df,
		dimensions=WEATHER_METRICS,
		color='city',
		title='Матрица рассеяния погодных параметров',
		opacity=0.8,
		labels=METRIC_LABELS
	)
	fig.update_layout(legend_title_text='Город', height=1000, template=PLOT_TEMPLATE)
	return fig


@st.cache_data(show_spinner='Построение графика...')
def plot_time_series(df: pl.DataFrame, metric: str) -> go.Figure:
	"""
	Линейный график изменения выбранной метрики во времени.
	Отдельная линия для каждого города.
	"""
	fig = px.line(
		df,
		x='date',
		y=metric,
		color='city'
	)
	fig.update_layout(
		title=f'Динамика показателя «{METRIC_SHORT_NAMES[metric]}» во времени',
		xaxis_title='Дата',
		yaxis_title=METRIC_LABELS[metric],
		legend_title_text='Город',
		hovermode='x unified',
		template=PLOT_TEMPLATE
	)
	return fig


@st.cache_data(show_spinner='Построение графика...')
def plot_multicity_forecast(
		df: pl.DataFrame,
		cities: list[str],
		metric: str,
		window: int = 7,
		horizon: int = 7,
) -> go.Figure:
	"""
	Прогноз на основе скользящего среднего с линейным продолжением тренда.

	Для каждого города:
	  - вычисляется скользящее среднее заданного показателя;
	  - по последним точкам скользящего среднего подгоняется прямая (линейный тренд);
	  - тренд продлевается на horizon дней вперёд;
	  - вокруг прогноза отображается доверительная полоса (±1 std остатков).
	Прогнозная линия плавно соединяется с последней точкой тренда, чтобы избежать разрыва.

	Args:
		df: Polars DataFrame с колонками 'date', 'city' и числовым metric.
		cities: список городов для прогноза; если пуст, берутся все города из df.
		metric: название колонки для прогнозирования (avg_temp / total_precip / avg_wind).
		window: ширина окна скользящего среднего в днях.
		horizon: на сколько дней вперёд выполняется прогноз.

	Returns:
		Plotly Figure с историческими данными, трендом, прогнозом и доверительной полосой.
	"""
	fig = go.Figure()

	if not cities:
		cities = df['city'].unique().to_list()

	for city in cities:
		city_df = df.filter(pl.col('city') == city).sort('date')

		# Вычисляем скользящее среднее
		city_df = city_df.with_columns(
			pl.col(metric).rolling_mean(window_size=window).alias('trend')
		)

		# Удаляем первые window-1 строк, где скользящее среднее не может быть вычислено (null)
		clean_df = city_df.tail(-(window - 1))

		# Проверяем, достаточное количество точек для построения тренда
		if clean_df.is_empty() or len(clean_df) < window:
			continue

		fit_points = clean_df.tail(window)

		# Глобальные индексы строк в clean_df (от 0 до len(clean_df)-1)
		# Чтобы тренд продолжался от реальной временной позиции
		start_idx = len(clean_df) - window
		x_fit = np.arange(start_idx, len(clean_df), dtype=np.float64)
		y_fit = fit_points['trend'].to_numpy()

		# Линейная регрессия: находим коэффициенты прямой y = a*x + b
		a, b = np.polyfit(x_fit, y_fit, 1)

		# Последняя историческая дата
		last_date = clean_df['date'].max()

		# Генерация списка будущих дат (horizon дней, начиная со следующего дня)
		future_dates = [
			last_date + timedelta(days=i) for i in range(1, horizon + 1)
		]

		# Прогноз: продолжаем числовую ось индексов на horizon шагов вперёд
		next_idx = len(clean_df)
		future_x = np.arange(next_idx, next_idx + horizon)
		forecast_y = a * future_x + b

		# Стандартное отклонение остатков между фактом и трендом
		recent_actual = clean_df[metric].tail(window).to_numpy()
		recent_trend = fit_points['trend'].to_numpy()
		std = (recent_actual - recent_trend).std()

		# Границы доверительной полосы (±1 std)
		upper = forecast_y + std
		lower = forecast_y - std

		# Для плавного соединения тренда с прогнозом берём последнее значение тренда
		last_trend_value = y_fit[-1]

		# Прогнозная линия начинается с последней точки тренда, затем идут будущие значения
		pred_dates = [last_date] + future_dates
		pred_values = [last_trend_value] + list(forecast_y)

		# Доверительная полоса начинается от последней точки тренда
		upper_band = [last_trend_value + std] + list(upper)
		lower_band = [last_trend_value - std] + list(lower)

		# Фактические значения (полупрозрачная линия)
		fig.add_trace(go.Scatter(
			x=clean_df['date'].to_list(), y=clean_df[metric].to_list(),
			mode='lines', name=f'{city} факт',
			line=dict(width=1), opacity=0.5,
			legendgroup=city
		))

		# Скользящее среднее (тренд) - более жирная линия
		fig.add_trace(go.Scatter(
			x=clean_df['date'].to_list(), y=clean_df['trend'].to_list(),
			mode='lines', name=f'{city} тренд',
			line=dict(width=2),
			legendgroup=city
		))

		# Прогноз - пунктирная линия с маркерами
		fig.add_trace(go.Scatter(
			x=pred_dates, y=pred_values,
			mode='lines+markers', name=f'{city} прогноз',
			line=dict(dash='dash'),
			legendgroup=city
		))

		# Доверительная полоса - создание полупрозрачной заливки вокруг прогноза
		fig.add_trace(go.Scatter(
			# Границы в прямом и обратном порядке для создания замкнутой области заливки
			x=pred_dates + pred_dates[::-1],
			y=upper_band + lower_band[::-1],
			fill='toself',
			fillcolor='rgba(0,0,0,0.1)',
			line=dict(width=0),
			name=f'{city} ±1 std',
			legendgroup=city
		))

	fig.update_layout(
		title=f'Прогноз показателя «{METRIC_SHORT_NAMES[metric]}» для нескольких городов',
		xaxis_title='Дата',
		yaxis_title=METRIC_LABELS[metric],
		legend_title_text='Город',
		hovermode='x unified',
		template=PLOT_TEMPLATE
	)

	return fig


# ---------- Основное приложение ----------

def main():
	"""Точка входа в приложение. Организует загрузку данных и интерфейс анализа."""
	st.title('🌦️ WeatherInsight: Погодные тренды')
	with st.spinner('Загрузка и подготовка данных...'):
		if 'df' not in st.session_state:
			try:
				df = load_data()
				# Приведение столбца 'date' к формату datetime
				df = df.with_columns(
					pl.col('date').str.strptime(pl.Date, format='%Y-%m-%d %H:%M:%S')
				)
				# Предобработка пропущенных данных(null)
				df = preprocess_missing_data(df).sort('date')
				st.session_state.df = df
			except Exception as e:
				st.error(f'❌ Не удалось загрузить и обработать данные. '
						 f'Убедитесь, что база данных существует и доступна. '
						 f'Ошибка: {e}')
				st.stop()

	# Локальная ссылка на исходный DataFrame для виджетов фильтрации
	df = st.session_state.df

	with st.sidebar:
		st.header('Фильтры')
		with st.expander('📊 Общая статистика'):
			st.metric('Всего записей: ', f"{len(df)}")
			st.metric('Уникальных городов: ', f"{df['city'].n_unique()}")

		cities = sorted(df['city'].unique().to_list())
		select_city = st.multiselect(
			'Выберите города',
			cities,
			default=cities,
			key='select_city'
		)
		date_range = st.date_input(
			'Выберите диапазон дат для отображения статистики',
			min_value=df['date'].min(),
			max_value=df['date'].max(),
			value=(df['date'].min(), df['date'].max()),
			format='DD/MM/YYYY',
			key='date_range',
		)

	# Обработка диапазона дат
	if isinstance(date_range, tuple) and len(date_range) == 2:
		start_date, end_date = date_range
	else:
		start_date = end_date = date_range[0]

	# ---------- Централизованная фильтрация ----------
	current_params = (start_date, end_date, tuple(sorted(select_city)))

	# Пересчитываем filtered_df только при изменении параметров фильтрации
	if ('filtered_df' not in st.session_state
			or st.session_state.get('last_filter_params') != current_params):
		st.session_state.filtered_df = get_filtered_df(
			st.session_state.df, start_date, end_date, select_city
		)
		st.session_state.last_filter_params = current_params

	# ---------- Вкладки ----------
	tab1, tab2, tab3 = st.tabs(
		['📋 Предварительный просмотр и модификация',
		 '📊 Разведочный анализ данных (EDA)',
		 '📈 Временные ряды и прогнозирование']
	)

	# ===== Вкладка 1: Предварительный просмотр и модификация =====
	with tab1:
		if st.session_state.filtered_df.is_empty():
			st.warning('Нет данных для отображения при выбранных фильтрах.')
		else:
			col1, col2 = st.columns([2, 1])
			with col1:
				container = st.container(border=True, height=185)
				add_column = container.radio(
					'Выберите столбец который хотите добавить:',
					['Категория температуры', 'Уровень осадков', 'Комфортность погоды'],
					horizontal=True,
					key='add_column'
				)
				apply_button = container.button('Добавить', type='primary')

				if apply_button:
					added = False
					if (add_column == 'Категория температуры'
							and 'Категория температуры' not in st.session_state.df.columns):
						st.session_state.df = add_temperature_category(st.session_state.df)
						added = True
						st.success('Столбец «Категория температуры» добавлен')

					elif (add_column == 'Уровень осадков'
					      and 'Уровень осадков' not in st.session_state.df.columns):
						st.session_state.df = add_precipitation_level(st.session_state.df)
						added = True
						st.success('Столбец «Уровень осадков» добавлен')

					elif (add_column == 'Комфортность погоды'
					      and 'Комфортность погоды' not in st.session_state.df.columns):
						st.session_state.df = add_weather_comfort(st.session_state.df)
						added = True
						st.success('Столбец «Комфортность погоды» добавлен')

					else:
						st.info('Столбец уже существует')

					# Если столбец был добавлен, пересчитываем фильтрованный DataFrame
					if added:
						st.session_state.filtered_df = get_filtered_df(
							st.session_state.df, start_date, end_date, select_city
						)
						st.session_state.last_filter_params = current_params

			with col2:
				container = st.container(border=True, height=185)
				page_size = container.selectbox(
					'Строк на странице',
					[10, 20, 50],
					index=0,
					key='page_size')
				total_pages = max(1, (len(st.session_state.filtered_df) + page_size - 1) // page_size)  # округление вверх
				page_number = container.number_input(
					'Страница',
					min_value=1,
					max_value=total_pages,
					value=1,
					key='page_number'
				)
				start = (page_number - 1) * page_size
				displayed_rows = min(page_size, len(st.session_state.filtered_df) - start)

			# Сортировка работает по клику на заголовок столбца в st.dataframe
			st.dataframe(
				st.session_state.filtered_df.slice(start, page_size),
				use_container_width=True,
				height=get_table_height(displayed_rows)
			)
			st.caption(f'Страница {page_number} из {total_pages}')

	# ===== Вкладка 2: Разведочный анализ данных (EDA) =====
	with tab2:
		if st.session_state.filtered_df.is_empty():
			st.warning('Нет данных для отображения при выбранных фильтрах.')
		else:
			with st.expander('Графики распределения признаков', expanded=True):
				bins = st.number_input(
					'Введите количество bins',
					value=30,
					min_value=1,
					max_value=1000,
					key='tab2_bins',
					help='Значения от 0 до 1000'
				)

				col1, col2 = st.columns(2)
				with col1:
					for metric in WEATHER_METRICS:
						fig = plot_distribution(st.session_state.filtered_df, metric, bins)
						st.plotly_chart(fig, use_container_width=True)
				with col2:
					for metric in WEATHER_METRICS:
						fig = plot_box(st.session_state.filtered_df, metric)
						st.plotly_chart(fig, use_container_width=True)

			with st.expander('Графики сравнения погодных показателей между городами',
			                 expanded=True):
				col1, col2 = st.columns(2)
				with col1:
					fig = plot_avg_temp_by_city(st.session_state.filtered_df)
					st.plotly_chart(fig, use_container_width=True)
					fig = plot_avg_wind_by_city(st.session_state.filtered_df)
					st.plotly_chart(fig, use_container_width=True)
				with col2:
					fig = plot_total_precip_by_city(st.session_state.filtered_df)
					st.plotly_chart(fig, use_container_width=True)
					fig = plot_is_rainy_by_city(st.session_state.filtered_df)
					st.plotly_chart(fig, use_container_width=True)

				fig = plot_comfort_index_by_city(st.session_state.filtered_df)
				st.plotly_chart(fig, use_container_width=True)

				fig = plot_scatter_matrix(st.session_state.filtered_df)
				st.plotly_chart(fig, use_container_width=True)

	# ===== Вкладка 3: Временные ряды и прогнозирование =====
	with tab3:
		if st.session_state.filtered_df.is_empty():
			st.warning('Нет данных для отображения при выбранных фильтрах.')
		else:
			selected_metric = st.selectbox(
				'Показатель',
				WEATHER_METRICS,
				key='weather_metric'
			)
			fig = plot_time_series(st.session_state.filtered_df, selected_metric)
			st.plotly_chart(fig, use_container_width=True)

			st.subheader('📈 Прогнозирование на основе метода скользящей средней')
			smoothing_window = st.slider(
				'Окно сглаживания (дней)',
				3,
				30,
				7,
				key='smooth_window'
			)
			forecast_horizon = st.slider(
				'Горизонт прогноза (дней)',
				1,
				30,
				7,
				key='forecast_horizon')
			fig = plot_multicity_forecast(
				st.session_state.filtered_df,
				select_city,
				selected_metric,
				smoothing_window,
				forecast_horizon
			)
			st.plotly_chart(fig, use_container_width=True)


if __name__ == "__main__":
	main()
