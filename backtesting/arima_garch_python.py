
import os.path
import pandas as pd
from common.logger import logger
from backtesting.output_analyzer import OutputAnalyzer
from common.my_functions import load_arima_garch_predictions
from os.path import join as pjoin
from common.config import *
import numpy as np
import statsmodels.api as sm
from backtesting.generate_schedules import generate_schedule
import warnings
from statsmodels.tools.sm_exceptions import ConvergenceWarning
import yfinance as yf
import xgboost
from typing import Optional, List, Dict, Tuple, Any
from dataclasses import dataclass


dir_dict = arima_garch_models_dir


class ArimaGarchAnalyzer(OutputAnalyzer):
    """Analyze ARIMA and ARIMA-GARCH model prediction results.
    
    Inherits from OutputAnalyzer and loads CSV files with predictions prepared in R.
    Provides methods for signal generation, regime identification, and strategy optimization.
    """
    def __init__(self, cost: float, 
                 start_capital: float, 
                 start_dte: List[pd.Timestamp], 
                 end_dte: List[pd.Timestamp], 
                 files: Optional[List[str]] = None, 
                 log_level: str = 'INFO', 
                 log_to_file: bool = True):
        """Initialize the ArimaGarchAnalyzer with prediction data.
        
        Args:
            cost (float or str): Transaction cost as decimal (e.g., 0.02 for 2%). If 'default', 
                uses the default cost from Kryńska and Ślepaczuk (2023).
            start_capital (float): Initial capital for investments.
            start_dte (list): List of forecast start dates.
            end_dte (list): List of forecast end dates.
            files (list, optional): List of files to load. If not provided, all files from 
                dir_dict are loaded. Defaults to None.
            log_level (str): Logger level. Defaults to 'INFO'.
            log_to_file (bool): Whether to write logs to file. Defaults to True.
        """

        super().__init__(cost=cost, start_capital=start_capital, start_periods_dates=start_dte, end_periods_dates=end_dte,
                         logger_lvl=log_level, logger_to_file=log_to_file)
        self.class_logger = logger('ArimaGarchAnalyzer', log_level, log_to_file)
        self.class_logger.debug('Zainicjowano klasę')

        self.list_of_files = None
        self._model_input_data = None

        if files is None:
            self.read_output_from_R()
            self.class_logger.info(f'Wczytano pliki do analizy')
        else:
            self.read_output_from_R(files=files)
            self.class_logger.info(f'Wczytano pliki {files} do analizy')

        self.regimes_df = pd.DataFrame(data={'Regime': [np.nan]}, index=self.buy_and_hold_df.index)

    def read_output_from_R(self, 
                           files: Optional[List[str]] = None) -> None:
        """Load ARIMA and ARIMA-GARCH prediction CSV files.
        
        Args:
            files (list, optional): List of files to load. If not provided, all files from 
                dir_dict are loaded. Defaults to None.
        
        Raises:
            ValueError: If the specified file path does not exist.
        """

        self.class_logger.debug('Rozpoczynam pobieranie danych z prognoz modeli ARIMA-GARCH')

        list_of_files = []
        if files is not None:
            for file in files:
                list_of_files.append(dir_dict.get(file))
                path = pjoin(env_path, 'arima_garch_R_output', file)

                if not os.path.exists(path):
                    raise ValueError(f'Podana lokalizacja {path} nie istnieje')

                self.class_logger.debug(f'Plik ze ścieżki {path} zostanie wczytany')

                try:
                    self.__setattr__(dir_dict.get(file),
                                     load_arima_garch_predictions(path, self.class_logger))
                except Exception:
                    self.class_logger.error(f'Plik pod ścieżką {path} nie istnieje')

                self.class_logger.debug(f'Plik {file} został wczytany')
        else:

            for key, value in dir_dict.items():
                list_of_files.append(value)
                self.class_logger.debug(f'Wczytywanie plików: Klucz: {key}, wartość: {value}')

                path = pjoin(env_path, 'arima_garch_R_output/' + key)
                self.class_logger.debug(f'Ścieżka do plików: {path}')

                self.__setattr__(value,
                                 load_arima_garch_predictions(path, self.class_logger))

        self.list_of_files = list_of_files
        self.class_logger.info('Wczytanie outputów z R zakończone sukcesem')

    def predictions_to_signals(self, 
                               objs: Optional[List[str]] = None, 
                               add_to_list: bool = True) -> None:
        """Generate trading signals based on return predictions.
        
        Creates signals (1, -1, or 0) from predicted returns, considering transaction costs.
        Fills zero signals with the previous position and ensures the first position is taken.
        
        Args:
            objs (list, optional): List of class attributes to process. If not provided, 
                signals are generated for all loaded predictions. Defaults to None.
            add_to_list (bool): Whether to add processed objects to ready_strategies list. 
                Defaults to True.
        """

        if objs is None:
            objs = dir_dict.values()

        for o in objs:
            self.class_logger.debug(f'Dla obiektu {o} będą tworzone sygnały transakcyjne')

            df = getattr(self, o)
            df['Signal'] = df['Predictions'].apply(lambda x: 1 if x > self.cost else (-1 if x < -self.cost else 0))

            # Jeżeli koszt jest wyższy niż prognoza, nie zmieniaj pozycji
            df['Signal'] = df['Signal'].replace(0, np.nan).ffill()

            # Zajmij pozycję niezależnie od kosztu w pierwszym dniu
            if df.loc[df.index[0], 'Signal'] not in (1, -1):
                df.loc[df.index[0], 'Signal'] = 1 if df.loc[df.index[1], 'Predictions'] >= 0 else -1

            self.__setattr__(o, df)
            if add_to_list:
                self.list_of_ready_strategies.append(o)

            self.class_logger.debug(f'Utworzono sygnały transakcyjne dla obiektu {o}')

        self.class_logger.debug('Utworzono sygnały transakcyjne na bazie prognoz ze wskazanych modeli')

    def identify_regimes(self, 
                         start_date: pd.Timestamp, 
                         end_date: pd.Timestamp, 
                         n_regimes: int = 3, 
                         primary: bool = True) -> Optional[pd.DataFrame]:
        """Identify volatility regimes using Markov regime-switching model.
        
        Args:
            start_date (datetime): Start date for regime estimation.
            end_date (datetime): End date for regime estimation.
            n_regimes (int): Number of assumed volatility regimes. Defaults to 3.
            primary (bool): If True, assigns regimes to observations. If False, returns 
                regimes for forecasting. Defaults to True.
        
        Returns:
            pd.DataFrame: DataFrame with identified regimes (only if primary=False).
        
        Raises:
            ValueError: If the Markov model fails to converge.
        """

        regimes_window = self.main_df.dropna().copy()
        regimes_window['Returns'] = np.log(regimes_window['ClosePrevious'] / regimes_window['Close'])

        cols = ['Returns']
        regimes_window = regimes_window.loc[(regimes_window.index >= start_date) & (regimes_window.index <= end_date)]
        regimes_window_ret = regimes_window[cols].copy()

        # Próbuj skonwergować model Markova. Jeżeli się nie uda, podnieś błąd. Jego obsługa sprawi, że reżim w kolejnym
        # okresie będzie taki sam jak w obecnym
        converged = False
        max_iter_limit = 1000
        default_max_iter = 200
        accrual = 200
        max_iter = default_max_iter

        model = sm.tsa.MarkovRegression(regimes_window_ret, k_regimes=n_regimes, trend='n', switching_variance=True)

        while not converged and max_iter <= max_iter_limit:
            converged, res_kns = fit_model_with_convergence_handling(model, max_iter)
            if not converged:
                self.class_logger.warning(f"Konwergencja nie osiągnięta przy {max_iter} iteracjach. Zwiększam maksymalną "
                                          f"liczbę iteracji o {accrual}.")
                max_iter += accrual

        if converged:
            self.class_logger.debug(f"Model skonwergował przy maksymalnej liczbie iteracji = {max_iter}.")
        else:
            self.class_logger.error(f"Model nie skonwergował przy maksymalnej liczbie iteracji {max_iter_limit}. "
                                    f"Prognoza reżimu to reżim z poprzedniego dnia")
            raise ValueError(f'Błąd konwergencji algorytmu optymalizacji modelu Markova! Nie udało się skonwergować '
                             f'przy {max_iter} interacjach. Prognoza reżimu to reżim z poprzedniego dnia')

        # Przypisz reżim, który ma najwyższe prawdopodobieństwo
        params = res_kns.params.loc[[True if 'sigma2' in x else False for x in res_kns.params.index]].reset_index()
        params['index'] = params['index'].str.extract(r'\[(\d+)\]')
        params['index'] = params['index'].astype(float)
        params.columns = ['index', 'variance']
        params['rank'] = params['variance'].rank(method='first', ) - 1
        params['check'] = params['index'] != params['rank']
        regime = res_kns.smoothed_marginal_probabilities.idxmax(axis=1)

        #  We plot the filtered and smoothed probabilities of a recession. Filtered refers to an estimate of the probability at time t
        #  based on data up to and including time t (but excluding time t+1, ... , T
        #  Smoothed refers to an estimate of the probability at time  using all the data in the sample.
        #  https://www.statsmodels.org/devel/examples/notebooks/generated/markov_autoregression.html

        regimes_window['Regime'] = regime
        self.regimes_df = regimes_window

        regimes = regimes_window.Regime.unique()

        if primary:
            self.regimes_dict = dict()

            for r in regimes:
                df = regimes_window.loc[regimes_window.Regime == r]
                new_key = f'regime_{str(r)}'
                self.regimes_dict[new_key] = df.index
        else:
            return regimes_window

    def find_best_model_for_regime(self, 
                                   criterion: str, 
                                   n_regimes: int) -> None:
        """Find the best forecasting model for each identified regime.
        
        Args:
            criterion (str): Performance metric to use for model selection (e.g., 'AdjIR').
            n_regimes (int): Number of regimes that should be identified in the training period.
        
        Raises:
            ValueError: If the number of identified regimes does not match the expected count.
        """

        if len(self.regimes_dict.keys()) != n_regimes:
            raise ValueError(f'W okresie treningowym nie zidentyfikowano {n_regimes} reżimów, tylko '
                             f'{len(self.regimes_dict.keys())} reżimy.'
                             f'Być może wydłużenie okresu treningowego pomoże.')

        # Dla każdego reżimu znajdź najlepszy model prognozujący
        criterion_best = {}
        model_best = {}
        for key, value in self.regimes_dict.items():
            criterion_best[key] = -999

            # Ostrzeżenie gdy model został ustalony na podstawie małej liczby obserwacji
            if len(value) < 10:
                self.class_logger.warning(
                    f'Dla {key} zidentyfikowano zaledwie {len(value)} obserwacji. Na tej podstawie zostanie '
                    f'wyznaczony najlepszy model - miej to na uwadzę przy interpretacji')

            # Sprawdź każdy model prognozujący i wybierz najlepszy w danym reżimie wg podanego kryterium
            for f in self.list_of_files:
                model = getattr(self, f)
                df = model.loc[value]

                self.temp_df = df
                self.predictions_to_signals(['temp_df'], add_to_list=False)
                res = self.calculate_investment_value(['temp_df'])

                if criterion_best.get(key) < res.get(criterion):
                    criterion_best[key] = res.get(criterion)
                    model_best[key] = f

        self.criterion_best = criterion_best
        self.model_best = model_best

    def optimise_strategy(self, 
                          schedules: Dict[str, pd.Timestamp], 
                          interval: str, 
                          moving: bool = True, 
                          n_regimes: int = 3) -> None:
        """Backtest strategy with naively forecasted volatility regimes.
        
        Regimes are forecasted naively - the regime in the next period equals the current regime.
        
        Args:
            schedules (dict): Dictionary with configured training and test period schedules.
            interval (str): Duration of test period before updating model parameters.
            moving (bool): If True, training period has fixed 10-year width. If False, 
                expands. Defaults to True.
            n_regimes (int): Number of assumed volatility regimes. Defaults to 3.
        """

        # Utwórz harmonogramy okresów treningowych i testowych
        train_period_beg_first = schedules.get('train_period_beg_first')
        train_period_beg_last = schedules.get('train_period_beg_last') if moving else schedules.get('train_period_beg_first')
        train_period_end_first = schedules.get('train_period_end_first')
        train_period_end_last = schedules.get('train_period_end_last')
        test_period_beg_first = schedules.get('test_period_beg_first')
        test_period_beg_last = schedules.get('test_period_beg_last')
        test_period_end_first = schedules.get('test_period_end_first')
        test_period_end_last = schedules.get('test_period_end_last')

        interval = interval_dict.get(interval)

        train_period_end = generate_schedule(start_date=train_period_end_first,
                                             end_date=train_period_end_last, interval=interval)
        test_period_start = generate_schedule(start_date=test_period_beg_first,
                                              end_date=test_period_beg_last, interval=interval)
        test_period_end = generate_schedule(start_date=test_period_end_first,
                                            end_date=test_period_end_last, interval=interval)

        if train_period_beg_first == train_period_beg_last:
            train_period_start = [train_period_beg_first] * len(train_period_end)
        else:
            train_period_start = generate_schedule(start_date=train_period_beg_first,
                                                   end_date=train_period_beg_last, interval=interval)


        # Backtesting strategii
        for train_start, train_end, test_start, test_end in zip(train_period_start, train_period_end, test_period_start, test_period_end):
            self.regime_predictions_df = pd.DataFrame({'Regime': np.nan, 'Best_model': np.nan, 'Predictions': np.nan},
                                                      index=self.main_df.index[(self.main_df.index >= test_start) & (self.main_df.index <= test_end)])
            self.class_logger.debug(f'Nastąpi identyfikacja reżimów dla dni z okresu {train_start} - {train_end} '
                                    f'w ramach próby treningowej')

            # Zidentyfikuj reżimy i znajdź najlepsze modele predykcyjne
            self.identify_regimes(start_date=train_start, end_date=train_end, n_regimes=n_regimes, primary=True)
            self.find_best_model_for_regime(criterion='AdjIR', n_regimes=n_regimes)

            self.class_logger.info(f'Okres testowy: {train_start} - {train_end}, najlepsze modele per '
                                   f'reżim: {self.model_best}, wartość ich metryki AdjIR: {self.criterion_best}')

            dates_to_predict = self.main_df.index[(self.main_df.index >= test_start) & (self.main_df.index <= test_end)]
            regime_prediction = pd.DataFrame({'Prediction': np.nan}, index=dates_to_predict)

            regime_prediction.iloc[0, 0] = self.regimes_df['Regime'].iloc[-1]
            cnt = 1
            self.class_logger.info(f'Wykonano {cnt}/{len(regime_prediction.index)} prognoz reżimu dla okresu testowego '
                                   f'{test_start} - {test_end}')

            pred = []

            # Dokonaj prognoz reżimów. Naiwna prognoza - reżim w następnym okresie taki sam jak w obecnym
            for date in regime_prediction.index[:-1]:
                try:
                    regimes = self.identify_regimes(start_date=train_start, end_date=date, n_regimes=n_regimes, 
                                                    primary=False)
                    pred.append(regimes['Regime'].iloc[-1])
                except ValueError:
                    pred.append(pred[-1])

                self.class_logger.info(f'Ostatnia dodana prognoza: {pred[-1]}')

                cnt = cnt + 1
                self.class_logger.info(f'Wykonano {cnt}/{len(regime_prediction.index)} prognoz reżimu dla okresu testowego '
                            f'{test_start} - {test_end}')

            # Przypisz do okresów prognozy
            regime_prediction.loc[regime_prediction.index[1:], 'Prediction'] = pred
            self.regime_predictions_df['Regime'] = regime_prediction.loc[:, 'Prediction']
            self.regime_predictions_df['Regime'] = 'regime_' + self.regime_predictions_df['Regime'].astype(int).astype(str)
            self.regime_predictions_df['Best_model'] = self.regime_predictions_df['Regime'].map(self.model_best)

            if np.nan in self.regime_predictions_df['Best_model'] or None in self.regime_predictions_df['Best_model']:
                raise ValueError(f'Wśród prognoz znajduje się błędna wartość. Znajduję się w okresie '
                                 f'testowym {regime_prediction.index[0]} - {regime_prediction.index[-1]}')

            for regime, model in self.model_best.items():
                idx = self.regime_predictions_df.Regime == regime
                predictions_model = getattr(self, model)
                self.regime_predictions_df.loc[idx, 'Predictions'] = predictions_model.loc[self.regime_predictions_df.index, 
                                                                                           'Predictions']

            all_predictions.append(self.regime_predictions_df['Predictions'])
            self.class_logger.info('Dołączono nowe prognozy do listy')
        
        # Concatenate all predictions at once instead of iteratively
        if all_predictions:
            self.df_final = pd.concat(all_predictions)
            self.class_logger.info(f'W atrybucie self.df_final znajdują się prognozy stopy zwrotu z '
                                   f'okresu {self.df_final.index[0]}-{self.df_final.index[-1]}')
    def _prepare_market_data(self) -> pd.DataFrame:
        """Download and prepare market data once, then cache it.
        
        Returns:
            DataFrame with features: log_return_1, high_low_diff, volume, vix_close
        """
        if self._model_input_data is not None:
            return self._model_input_data
        
        self.class_logger.info('Pobieram dane z Yahoo Finance dla S&P500 i VIX')
        
        vix_data = yf.Ticker('^VIX').history(start='1996-01-01', end='2023-12-31')['Close']
        vix_data.index = vix_data.index.tz_localize(None)
        
        sp500_data = yf.Ticker('^GSPC').history(start='1990-01-01', end='2023-12-31')[['High', 'Low', 'Close', 'Volume']]
        sp500_data.index = sp500_data.index.tz_localize(None)
        
        # Przygotuj zmienne
        sp500_data['high_low_diff'] = np.abs(sp500_data['High'] - sp500_data['Low'])
        sp500_data['close_t-1'] = sp500_data['Close'].shift(1)
        sp500_data['log_return_1'] = np.log(sp500_data['Close'] / sp500_data['close_t-1'])
        sp500_data.index = pd.to_datetime(sp500_data.index)
        sp500_data.index = sp500_data.index.tz_localize(None)
        
        # Filtruj do odpowiednich dat
        idx = sp500_data.index >= pd.to_datetime('1996-01-01')
        sp500_data = sp500_data.loc[idx, :]
        
        # Połącz z VIX
        features_cols = ['log_return_1', 'high_low_diff', 'volume', 'vix_close']
        market_data = (sp500_data.merge(vix_data, how='left', left_index=True, right_index=True)
                       .rename(columns={'Close_y': 'vix_close', 'Volume': 'volume'}))[features_cols]
        
        # Zapisz w atrybucie
        self._model_input_data = market_data
        self.class_logger.info(f'Dane pobrane i zapisane jako atrybut: {len(market_data)} wierszy')
        
        return market_data

    def optimise_xgboost(self, 
                         schedules: Dict[str, pd.Timestamp], 
                         interval: str, 
                         moving: bool = True, 
                         n_regimes: int = 3) -> None:
        """Backtest strategy with regimes forecasted using XGBoost model.
        
        Performs hyperparameter tuning of XGBoost for regime classification across multiple
        training and test periods.
        
        Args:
            schedules (dict): Dictionary with configured training, validation, and test period schedules.
            interval (str): Duration of test period before updating model parameters.
            moving (bool): If True, training period has fixed 10-year width. If False, 
                expands. Defaults to True.
            n_regimes (int): Number of assumed volatility regimes. Defaults to 3.
        """

        sp500_data = self._prepare_market_data()

        # Utwórz harmonogramy okresów treningowych, walidacyjnych i testowych
        train_period_beg_first = schedules.get('train_period_beg_first')
        train_period_beg_last = schedules.get('train_period_beg_last') if moving else schedules.get('train_period_beg_first')
        train_period_end_first = schedules.get('train_period_end_first')
        train_period_end_last = schedules.get('train_period_end_last')
        valid_period_beg_first = schedules.get('valid_period_beg_first')
        valid_period_beg_last = schedules.get('valid_period_beg_last')
        valid_period_end_first = schedules.get('valid_period_end_first')
        valid_period_end_last = schedules.get('valid_period_end_last')
        test_period_beg_first = schedules.get('test_period_beg_first')
        test_period_beg_last = schedules.get('test_period_beg_last')
        test_period_end_first = schedules.get('test_period_end_first')
        test_period_end_last = schedules.get('test_period_end_last')

        interval = interval_dict.get(interval)

        train_period_end = generate_schedule(start_date=train_period_end_first,
                                             end_date=train_period_end_last, interval=interval)
        test_period_start = generate_schedule(start_date=test_period_beg_first,
                                              end_date=test_period_beg_last, interval=interval)
        test_period_end = generate_schedule(start_date=test_period_end_first,
                                            end_date=test_period_end_last, interval=interval)
        valid_period_start = generate_schedule(start_date=valid_period_beg_first,
                                              end_date=valid_period_beg_last, interval=interval)
        valid_period_end = generate_schedule(start_date=valid_period_end_first,
                                            end_date=valid_period_end_last, interval=interval)

        if train_period_beg_first == train_period_beg_last:
            train_period_start = [train_period_beg_first] * len(train_period_end)
        else:
            train_period_start = generate_schedule(start_date=train_period_beg_first,
                                                   end_date=train_period_beg_last, interval=interval)

        # Policz liczbę iteracji do loggowania
        all_iterations = (len(train_period_start) * len(learning_rate_list) * len(max_depth_list) * len(min_child_weight_list)
                          * len(gamma_list) * len(subsample_list) * len(colsample_bytree_list)
                          * len(reg_alpha_list) * len(reg_lambda_list))
        self.class_logger.info(f'Całkowita liczba iteracji: {all_iterations}')
        cnt_overall = 0

        # Backtesting strategii
        all_predictions = []
        all_regime_summaries = []
        all_ml_summaries = []
        
        for train_start, train_end, test_start, test_end, valid_start, valid_end in zip(train_period_start, train_period_end, test_period_start, test_period_end, valid_period_start, valid_period_end):

            self.regime_predictions_df = pd.DataFrame({'Regime': np.nan, 'Best_model': np.nan, 'Predictions': np.nan},
                                                      index=self.main_df.index[(self.main_df.index >= test_start) & (self.main_df.index <= test_end)])
            self.class_logger.debug(f'Nastąpi identyfikacja reżimów dla dni z okresu {train_start} - {valid_end} '
                                    f'w ramach próby treningowej i walidacyjnej')

            # Zidentyfikuj reżimy i znajdź najlepsze modele predykcyjne
            self.identify_regimes(start_date=train_start, end_date=valid_end, n_regimes=n_regimes, primary=True)
            self.find_best_model_for_regime(criterion='AdjIR', n_regimes=n_regimes)

            best_models_df = pd.DataFrame({'markov_train_start': train_start.isoformat(),
                                           'markov_train_end': valid_end.isoformat(),
                                           'regime': self.model_best.keys(),
                                           'model': self.model_best.values()})

            all_regime_summaries.append(best_models_df)


            self.class_logger.info(f'Okres optymalizacji modelu Markova: {train_start} - {valid_end}, najlepsze modele per '
                                   f'reżim: {self.model_best}, wartość ich metryki AdjIR: {self.criterion_best}')

            dates_to_predict = self.main_df.index[(self.main_df.index >= test_start) & (self.main_df.index <= test_end)]
            regime_prediction = pd.DataFrame({'Prediction': np.nan}, index=dates_to_predict)

            # Pobierz i przygotuj dane wejściowe do XGBoosta

            idx = sp500_data.index >= pd.to_datetime('1996-01-01')
            sp500_data = sp500_data.loc[idx, :]

            features_cols = ['log_return_1', 'high_low_diff', 'volume', 'vix_close']
            target_col = ['regime']

            # Znajdź dane w danym okresie treningowym
            idx_train = (sp500_data.index >= train_start) & (sp500_data.index <= train_end)
            idx_valid = (sp500_data.index >= valid_start) & (sp500_data.index <= valid_end)
            idx_test = (sp500_data.index >= test_start) & (sp500_data.index <= test_end)
            idx_markov = (sp500_data.index >= train_start) & (sp500_data.index <= valid_end)

            sp500_data_train = sp500_data.loc[idx_train, :]
            sp500_data_valid = sp500_data.loc[idx_valid, :]
            sp500_data_test = sp500_data.loc[idx_test, :]
            sp500_data_markov = sp500_data.loc[idx_markov, :]

            # Oszacuj model Markova
            converged = False
            max_iter_limit = 1000
            default_max_iter = 200
            accrual = 200
            max_iter = default_max_iter

            model = sm.tsa.MarkovRegression(sp500_data_markov.loc[:, 'log_return_1'], k_regimes=n_regimes, trend='n', switching_variance=True)

            while not converged and max_iter <= max_iter_limit:
                converged, res_kns = fit_model_with_convergence_handling(model, max_iter)
                if not converged:
                    self.class_logger.warning(f"Konwergencja nie osiągnięta przy {max_iter} iteracjach. "
                                              f"Zwiększam maksymalną liczbę iteracji o {accrual}.")
                    max_iter += accrual

            # Przypisz obserwacjom reżim
            regime = pd.DataFrame(res_kns.smoothed_marginal_probabilities.idxmax(axis=1), columns=['regime'])
            regime = regime.shift(1)

            sp500_data_train = sp500_data_train.merge(regime, how='left', left_index=True, right_index=True)
            sp500_data_train = sp500_data_train.dropna()
            sp500_data_valid = sp500_data_valid.merge(regime, how='left', left_index=True, right_index=True)

            # Przygotuj dane do XGBoost
            train_X = sp500_data_train.loc[:, features_cols]
            train_Y = sp500_data_train.loc[:, target_col]
            valid_X = sp500_data_valid.loc[:, features_cols]
            valid_Y = sp500_data_valid.loc[:, target_col]
            test_X = sp500_data_test.loc[:, features_cols]

            n_classes = int(train_Y['regime'].nunique())

            # Znajdź najlepszy model XGBoost
            best_metric = -999
            cnt_period = 0
            period_ml_summaries = []

            for lr in learning_rate_list:
                for depth in max_depth_list:
                    for weight in min_child_weight_list:
                        for gamma in gamma_list:
                            for subsample in subsample_list:
                                for colsample in colsample_bytree_list:
                                    for reg_alpha in reg_alpha_list:
                                        for reg_lambda in reg_lambda_list:
                                            iters_per_period = all_iterations / len(train_period_start)

                                            params = assign_params(learning_rate=lr, max_depth=depth, min_child_weight=weight,
                                                                   gamma=gamma, subsample=subsample, colsample_bytree=colsample,
                                                                   num_class=n_classes, reg_alpha=reg_alpha, reg_lambda=reg_lambda)
                                            xgb = xgboost.XGBClassifier(**params)
                                            eval_set = [(valid_X, valid_Y)]
                                            xgb.fit(train_X, train_Y, eval_set=eval_set, verbose=False)

                                            evals_result = xgb.evals_result()
                                            best_iteration = xgb.best_iteration
                                            best_score = evals_result['validation_0']['auc'][best_iteration]

                                            df_values = pd.DataFrame({'train_period_start': [train_start],
                                                                      'train_period_end': [train_end],
                                                                      'valid_period_start': [valid_start],
                                                                      'valid_period_end': [valid_end],
                                                                      'learning_rate': [lr],
                                                                      'max_depth': [depth],
                                                                      'min_child_weight': [weight],
                                                                      'gamma': [gamma],
                                                                      'subsample': [subsample],
                                                                      'colsample': [colsample],
                                                                      'reg_alpha': [reg_alpha],
                                                                      'reg_lambda': [reg_lambda],
                                                                      'best_iteration': [best_iteration],
                                                                      'auc': [best_score]})

                                            period_ml_summaries.append(df_values)


                                            if best_metric < best_score:
                                                best_metric = best_score
                                                self.class_logger.info(f'Hyperparameters tuning: nowy najlepszy model '
                                                                       f'o parametrach learning rate: {lr}, '
                                                                       f'max_depth: {depth}, min_child_weight: {weight}, '
                                                                       f'gamma: {gamma}, subsample: {subsample}, '
                                                                       f'colsample: {colsample}, reg_alpha: {reg_alpha}, '
                                                                       f'reg_lambda: {reg_lambda}. Wartość metryki '
                                                                       f'AUC: {best_score}')
                                                best_ml_model = xgb

                                            cnt_overall += 1
                                            cnt_period += 1

                                            if cnt_period % 200 == 0:
                                                self.class_logger.info(f'Wykonano {int(cnt_period)}/{int(iters_per_period)} '
                                                                       f'iteracji w danym okresie testowym.')

                                            if cnt_overall % 500 == 0:
                                                self.class_logger.info(f'Wykonano {int(cnt_overall)}/{int(all_iterations)} '
                                                                       f'wszystkich iteracji.')

            pred_final = best_ml_model.predict(test_X)
            regime_prediction.Prediction = pred_final
            self.regime_predictions_df['Regime'] = regime_prediction.loc[:, 'Prediction']
            self.regime_predictions_df['Regime'] = 'regime_' + self.regime_predictions_df['Regime'].astype(int).astype(str)
            self.regime_predictions_df['Best_model'] = self.regime_predictions_df['Regime'].map(self.model_best)

            # Przypisz obserwacjom prognozę
            for regime, model in self.model_best.items():
                idx = self.regime_predictions_df.Regime == regime
                predictions_model = getattr(self, model)
                self.regime_predictions_df.loc[idx, 'Predictions'] = predictions_model.loc[self.regime_predictions_df.index,
                                                                                           'Predictions']

            all_predictions.append(self.regime_predictions_df['Predictions'])
            all_ml_summaries.extend(period_ml_summaries)
            self.class_logger.info('Dołączono nowe prognozy do listy')

            # Zapisz wyniki cząstkowe
            _name = 'ml_df_final_' + str(interval) + '_' + str(n_regimes) + '_' + str(2013 if moving else 1996) + '_training'
            _name_summ = 'ml_df_final_regimes_summary_' + str(interval) + '_' + str(n_regimes) + '_' + str(2013 if moving else 1996) + '_training'
            _name_ml = 'ml_df_final_ml_summary_' + str(interval) + '_' + str(n_regimes) + '_' + str(2013 if moving else 1996) + '_training'


            self.df_final.to_csv(env_path + '/backtesting/notebooks/summaries/' + _name + '.csv')
            self.df_regimes_summary.to_csv(env_path + '/backtesting/notebooks/summaries/' + _name_summ + '.csv')
            self.df_summary.to_csv(env_path + '/backtesting/notebooks/summaries/' + _name_ml + '.csv')

            self.class_logger.info(f'W atrybucie self.df_final znajdują się prognozy stopy zwrotu z okresu '
                                   f'{self.df_final.index[0]}-{self.df_final.index[-1]}')


def assign_params(booster: str = 'gbtree',
                  verbosity: int = 1,
                  validate_parameters: bool = False,
                  n_estimators: int = 1000,  # general parameters
                  learning_rate: float = 0.01,  # [0, 1]
                  gamma: float = 0,  # [0, inf),
                  max_depth: int = 5,  # [0, inf)
                  min_child_weight: float = 1,  # [0, inf)
                  max_delta_step: float = 0,  # [0, inf)
                  subsample: float = 0.8,  # [0, 1]
                  colsample_bytree: float = 0.8,  # [0, 1]
                  colsample_bylevel: float = 1,  # [0, 1]
                  colsample_bynode: float = 1,  # [0, 1]
                  reg_lambda: float = 1,  # [0, inf)
                  reg_alpha: float = 1,  # [0, inf)
                  tree_method: str = 'exact',  # ['auto', 'exact', 'approx', 'hist']
                  grow_policy: str = 'depthwise',
                  max_leaves: int = 0,
                  max_bin: int = 256,
                  num_parallel_tree: int = 1,  # booster parameters
                  objective: str = 'multi:softmax',
                  num_class: int = 3,
                  eval_metric: str = 'auc',  # learning task parameters
                  early_stopping_rounds: int = 50  # early stopping
                  ) -> Dict[str, Any]:
    """Assign parameter values for XGBoost classifier.
    
    Creates a dictionary of XGBoost parameters from individual arguments.
    
    Returns:
        dict: Dictionary containing all XGBoost parameters and their values.
    """
    # Use locals() dictionary comprehension instead of dangerous eval()
    return {param: value for param, value in locals().items()}

def fit_model_with_convergence_handling(model: sm.tsa.MarkovRegression, 
                                        max_iter: int) -> Tuple[bool, Any]:
    """Fit Markov regime-switching model with convergence error handling.
    
    Fits the model and returns convergence status by catching ConvergenceWarnings.
    
    Args:
        model: Markov regime-switching model to optimize.
        max_iter (int): Maximum number of iterations for the optimization process.
    
    Returns:
        tuple: (converged: bool, result: Fitted model result).
    """
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always', ConvergenceWarning)
        result = model.fit(maxiter=max_iter, disp=False)
        for warning in w:
            if issubclass(warning.category, ConvergenceWarning):
                return False, result
        return True, result
