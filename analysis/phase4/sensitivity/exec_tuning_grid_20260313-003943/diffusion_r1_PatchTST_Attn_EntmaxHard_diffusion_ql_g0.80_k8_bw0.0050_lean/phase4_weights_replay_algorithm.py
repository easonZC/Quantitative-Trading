from AlgorithmImports import *
import csv
import math
from datetime import datetime


class Phase4WeightsReplayAlgorithm(QCAlgorithm):
    def initialize(self):
        start_raw = str(self.get_parameter('start_date')).strip()
        end_raw = str(self.get_parameter('end_date')).strip()
        if not start_raw or not end_raw:
            raise ValueError('start_date/end_date parameters are required')
        start_parts = [int(x) for x in start_raw.split('-')]
        end_parts = [int(x) for x in end_raw.split('-')]
        self.set_start_date(start_parts[0], start_parts[1], start_parts[2])
        self.set_end_date(end_parts[0], end_parts[1], end_parts[2])

        initial_cash_raw = str(self.get_parameter('initial_cash')).strip()
        initial_cash = float(initial_cash_raw) if initial_cash_raw else 100000.0
        self.set_cash(initial_cash)

        benchmark = str(self.get_parameter('benchmark')).strip().upper()
        if benchmark:
            self.set_benchmark(benchmark)

        tickers_csv = str(self.get_parameter('tickers')).strip()
        tickers = [token.strip().upper() for token in tickers_csv.split(',') if token.strip()]
        if not tickers:
            raise ValueError('No tickers were provided in tickers parameter')

        self._symbols = {}
        for ticker in tickers:
            security = self.add_equity(
                ticker,
                Resolution.DAILY,
                data_normalization_mode=DataNormalizationMode.RAW,
            )
            self._symbols[ticker] = security.symbol

        self._weights_by_date = {}
        weights_path = str(self.get_parameter('weights_path')).strip()
        if not weights_path:
            raise ValueError('weights_path parameter is required')

        with open(weights_path, 'r', newline='') as csv_file:
            reader = csv.DictReader(csv_file)
            for row in reader:
                ticker = str(row.get('ticker', '')).strip().upper()
                if not ticker or ticker == 'CASH':
                    continue
                date_raw = str(row.get('date', '')).strip()
                if not date_raw:
                    continue
                try:
                    date_key = datetime.strptime(date_raw, '%Y-%m-%d').date()
                except Exception:
                    continue
                try:
                    weight = float(row.get('target_weight', row.get('w_target', '0')))
                except Exception:
                    weight = 0.0
                if not math.isfinite(weight):
                    weight = 0.0
                if date_key not in self._weights_by_date:
                    self._weights_by_date[date_key] = {}
                self._weights_by_date[date_key][ticker] = weight

        self._last_rebalance_date = None

    def on_data(self, slice):
        current_date = self.time.date()
        if current_date == self._last_rebalance_date:
            return
        weights = self._weights_by_date.get(current_date)
        if weights is None:
            return
        self._last_rebalance_date = current_date

        targets = []
        for ticker, symbol in self._symbols.items():
            security = self.Securities[symbol]
            if (not security.HasData) or (security.Price is None) or (security.Price <= 0):
                continue
            weight = float(weights.get(ticker, 0.0))
            targets.append(PortfolioTarget(symbol, weight))
        if targets:
            self.set_holdings(targets, liquidate_existing_holdings=True)
