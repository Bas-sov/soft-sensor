"""Проверки таблицы model_data.csv, на которой строятся модели (ноутбук 05)."""

from pathlib import Path

import pandas as pd
import pytest

PROJECT_DIR = Path(__file__).resolve().parents[1]
RAW_PATH = PROJECT_DIR / 'data' / 'raw' / 'data_2.csv'
MODEL_DATA_PATH = PROJECT_DIR / 'data' / 'processed' / 'model_data.csv'

# Окно усреднения каждого датчика в минутах (выбрано в ноутбуке 03)
WINDOWS = {
    'KGPN:13-TIC1308': 240,
    'KGPN:12-FIC3119': 120,
    'KGPN:12-TI1239': 480,
}

# Данные не хранятся в репозитории, поэтому без них тесты пропускаются
pytestmark = pytest.mark.skipif(
    not (RAW_PATH.exists() and MODEL_DATA_PATH.exists()),
    reason='Нет файлов данных: запустите ноутбуки 03 и 04',
)


@pytest.fixture(scope='module')
def model_data():
    return pd.read_csv(MODEL_DATA_PATH, parse_dates=['Date'])


@pytest.fixture(scope='module')
def sensor_data():
    df = pd.read_csv(
        RAW_PATH, sep=';', na_values=['Bad', 'Failed'], usecols=['Date', *WINDOWS]
    )
    df['Date'] = pd.to_datetime(df['Date'], format='%d.%m.%Y %H:%M')
    return df


def test_model_data_shape(model_data):
    assert model_data.shape == (755, 8)


def test_lab_has_no_missing(model_data):
    assert model_data['Lab'].notna().all()


def test_dates_are_sorted_and_unique(model_data):
    # От порядка дат зависит временное разбиение на фолды
    assert model_data['Date'].is_unique
    assert model_data['Date'].is_monotonic_increasing


@pytest.mark.parametrize('sensor, window', WINDOWS.items())
def test_window_uses_only_past(model_data, sensor_data, sensor, window):
    # Среднее за окно должно считаться только по показаниям до измерения Lab включительно
    row = model_data.iloc[100]
    lab_time = row['Date']
    window_start = lab_time - pd.Timedelta(minutes=window)
    in_window = (sensor_data['Date'] > window_start) & (sensor_data['Date'] <= lab_time)
    values = sensor_data.loc[in_window, sensor]

    assert len(values) == window // 10
    assert row[f'{sensor}_mean'] == pytest.approx(values.mean())
