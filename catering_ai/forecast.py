"""Chronological one-step model evaluation and recursive weekly forecasting."""
from functools import lru_cache
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from .config import DATA

FEATURES = ['trend', 'sin_week', 'cos_week', 'sin_half', 'cos_half', 'lag1', 'lag4', 'lag52', 'mean4']
RECIPES = {'rice': 0.075, 'vegetables': 0.12, 'fruit': 0.08, 'protein': 0.10}


def feature_row(date, history, index):
    week = int(date.isocalendar().week)
    angle = 2 * np.pi * week / 52
    return [index, np.sin(angle), np.cos(angle), np.sin(2*angle), np.cos(2*angle),
            history[-1], history[-4], history[-52], np.mean(history[-4:])]


def metrics(actual, predicted):
    return {'mae': round(float(mean_absolute_error(actual, predicted)), 2),
            'rmse': round(float(np.sqrt(mean_squared_error(actual, predicted))), 2)}


class DemandForecaster:
    def __init__(self, path=DATA / 'weekly_demand.csv'):
        df = pd.read_csv(path, parse_dates=['week_start']).sort_values('week_start').reset_index(drop=True)
        if len(df) < 104 or df.guests.isna().any() or (df.guests < 0).any() or not (df.week_start.diff().dropna() == pd.Timedelta(days=7)).all():
            raise ValueError('Require at least 104 consecutive weekly observations with non-negative demand.')
        self.df = df
        history = df.guests.tolist()
        X = pd.DataFrame([feature_row(df.week_start.iloc[i], history[:i], i) for i in range(52, len(df))], columns=FEATURES)
        y = df.guests.iloc[52:].to_numpy()
        # Last 12 weeks are untouched test data; previous 12 select the model.
        train_end, val_end = len(y)-24, len(y)-12
        models = {'Ridge': Ridge(alpha=10), 'Random forest': RandomForestRegressor(n_estimators=120, max_depth=6, random_state=42),
                  'Gradient boosting': GradientBoostingRegressor(n_estimators=80, max_depth=2, random_state=42)}
        self.validation = {}
        for name, model in models.items():
            model.fit(X.iloc[:train_end], y[:train_end])
            self.validation[name] = metrics(y[train_end:val_end], model.predict(X.iloc[train_end:val_end]))
        self.validation['Last week baseline'] = metrics(y[train_end:val_end], X.lag1.iloc[train_end:val_end])
        self.selected = min(self.validation, key=lambda name: self.validation[name]['mae'])
        self.model = models.get(self.selected)
        if self.model is not None:
            self.model.fit(X.iloc[:val_end], y[:val_end])
            predicted = self.model.predict(X.iloc[val_end:])
        else:
            predicted = X.lag1.iloc[val_end:]
        self.test = metrics(y[val_end:], predicted)
        self.test_baseline = metrics(y[val_end:], X.lag1.iloc[val_end:])
        self.test_rows = [{'week_start': d.strftime('%Y-%m-%d'), 'actual': int(a), 'predicted': round(float(p), 1)}
                          for d,a,p in zip(df.week_start.iloc[-12:], y[val_end:], predicted)]
        if self.model is not None:
            self.model.fit(X, y)

    def forecast(self, weeks=4, start=None):
        if not 1 <= weeks <= 12:
            raise ValueError('weeks must be between 1 and 12')
        history = self.df.guests.astype(float).tolist()
        last = self.df.week_start.iloc[-1]
        if start is not None and pd.Timestamp(start) != last + pd.Timedelta(weeks=1):
            raise ValueError('Forecast starts immediately after the final dataset week.')
        result = []
        for i in range(weeks):
            date = last + pd.Timedelta(weeks=i+1)
            row = pd.DataFrame([feature_row(date, history, len(history))], columns=FEATURES)
            pred = max(0, round(float(self.model.predict(row)[0] if self.model is not None else history[-1])))
            history.append(pred)
            result.append({'week_start': date.strftime('%Y-%m-%d'), 'predicted_guests': pred})
        return result

    def report(self):
        return {'selected_model': self.selected, 'validation': self.validation, 'test': self.test,
                'test_baseline': self.test_baseline, 'test_rows': self.test_rows,
                'evaluation': 'Rolling one-step with observed historical lags; future forecasts use recursive predictions. Synthetic data only.'}


def ingredient_plan(guests, stock=None, buffer_pct=5):
    if guests < 0 or not 0 <= buffer_pct <= 50:
        raise ValueError('Invalid guest count or buffer')
    stock = stock or {}
    return [{'ingredient': k, 'required_kg': round(guests*v*(1+buffer_pct/100), 2),
             'stock_kg': float(stock.get(k, 0)), 'purchase_kg': round(max(0, guests*v*(1+buffer_pct/100)-float(stock.get(k, 0))), 2)}
            for k,v in RECIPES.items()]


@lru_cache(maxsize=1)
def get_forecaster():
    return DemandForecaster()
