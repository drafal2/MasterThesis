
from typing import List, Optional, Union, Dict, Tuple
import pandas as pd
import numpy as np
from common.logger import logger
import matplotlib.pyplot as plt
import yfinance as yf


class OutputAnalyzer:
    """Analyze strategy backtesting results and compare with benchmark.
    
    This class is designed to analyze strategy performance. Upon initialization, a benchmark
    object (Buy & Hold) is created for comparison using various implemented methods.
    """

    def __init__(
        self,
        cost: Union[float, str],
        start_capital: float,
        start_periods_dates: List[pd.Timestamp],
        end_periods_dates: List[pd.Timestamp],
        test_periods_start: Optional[List[pd.Timestamp]] = None,
        test_periods_end: Optional[List[pd.Timestamp]] = None,
        logger_lvl: str = 'INFO',
        logger_to_file: bool = True,
        market_data: Optional[pd.DataFrame] = None
    ):
        """Initialize the OutputAnalyzer with backtesting parameters.
        
        Args:
            cost: Transaction cost as decimal (e.g., 0.02 for 2%) or 'default'
            start_capital: Initial capital for investments
            start_periods_dates: Start dates of training periods in backtesting
            end_periods_dates: End dates of training periods in backtesting
            test_periods_start: Start dates of test periods
            test_periods_end: End dates of test periods
            logger_lvl: Logger level
            logger_to_file: Whether to write logs to file
            market_data: Optional pre-loaded market data to avoid repeated downloads
        
        Raises:
            ValueError: If dates are not provided as lists
        """
        self.class_logger = logger(name='OutputAnalyzer', level=logger_lvl, log_to_file=logger_to_file)
        self.strategy_output_df = None
        self.cost = cost
        self.start_capital = start_capital
        self.schedule_start = start_periods_dates
        self.schedule_end = end_periods_dates
        self.test_schedule_start = test_periods_start
        self.test_schedule_end = test_periods_end
        self.strategies_metrics = None
        self.list_of_ready_strategies = []

        self.class_logger.debug('Zainicjowano klasę')

        if market_data is not None:
            self.main_df = market_data
            self.class_logger.debug('Using provided market data')
        else:
            self.main_df = self._load_market_data()
            self.class_logger.debug('Loaded S&P500 Index data')
            
        self.df_IV = None
        self.class_logger.debug('Wczytano dane wejściowe S&P500 Index')

        self.buy_and_hold_df = self._calculate_buy_and_hold()

        self.class_logger.info(f'Wczytano dane do atrybutu buy_and_hold_df, koszt transakcyjny: {self.cost * 100}%')

    def _load_market_data(self) -> pd.DataFrame:
        """Load market data from Yahoo Finance.
        
        Returns:
            DataFrame with Close and ClosePrevious columns
        """
        df = yf.Ticker('^GSPC').history(start='1993-01-01', end='2023-12-31')[['Close']]
        
        df.index = pd.to_datetime(df.index).tz_localize(None)
        df.rename(columns={'GSPC.Close': 'Close'}, inplace=True)
        df['ClosePrevious'] = df['Close'].shift(1)
        
        return df[['ClosePrevious', 'Close']]

    def _calculate_buy_and_hold(self) -> pd.DataFrame:
        """Calculate Buy & Hold strategy results and metrics.
        
        Computes the Buy & Hold strategy performance, calculates its metrics, and adds them
        to the strategies_metrics DataFrame. Prepares objects for further analysis.
        
        Returns:
            DataFrame containing investment values indexed by date
        
        Raises:
            ValueError: If cost cannot be determined
        """
        try:
            if self.test_schedule_start is None:
                start_dte = self.schedule_start[0]
                end_dte = self.schedule_end[-1]
            else:
                start_dte = self.test_schedule_start[0]
                end_dte = self.test_schedule_end[-1]
        except TypeError:
            raise TypeError('Datę początkową i końcową analizy należy podać jako list()')

        df_IV = self.main_df[
            (self.main_df.index >= start_dte) & (self.main_df.index <= end_dte)
        ].copy()
        self.df_IV = df_IV

        # Ustal koszt transakcyjny
        try:
            if self.cost.lower() == 'default':
                self.cost = (2 + 0.5 * 12.5) / (df_IV['Close'].mean() * 50)
                self.class_logger.debug(f'Koszt dla klasy ustawiony na poziomie domyślnym: {self.cost}')
        except Exception:
            self.class_logger.debug(f'Koszt dla klasy ustawiony na poziomie {self.cost}')

        df = df_IV.copy()

        # Policz wynik strategii benchmarkowej
        prices = df_IV['Close'].values
        returns = np.diff(prices) / prices[:-1]
        
        # Uwzględnij koszt transakcyjny przy otwarciu pozycji na początku
        capital = self.start_capital * (1 - self.cost)
        investment_values = np.zeros(len(prices))
        investment_values[0] = capital
        
        # Oblicz skumulowane zwroty
        for i in range(len(returns)):
            capital *= (1 + returns[i])
            investment_values[i + 1] = capital
        
        result_df = pd.DataFrame(
            {'InvestmentValue': investment_values},
            index=df_IV.index
        )
        
        self.class_logger.info(f'Zakończono obliczanie strategii Buy&Hold od {start_dte} do {end_dte}, końcowa wartość '
                               f'inwestycji: {capital}')

        # Policz metryki oceniające performance
        comp_arc = self.calculate_arc(df=result_df)
        comp_asd = self.calculate_asd(df=result_df)
        comp_max_dd = self.calculate_max_dd(df=result_df)

        strategies_metrics = {'ARC': comp_arc, 'ASD':  comp_asd, 'MaxDD': comp_max_dd,
                              'IR': self.calculate_information_ratio(comp_arc, comp_asd),
                              'AdjIR': self.calculate_adj_information_ratio(comp_arc, comp_asd, comp_max_dd)}

        df_strategies = pd.DataFrame(strategies_metrics, index=['Buy&Hold'])
        self.strategies_metrics = df_strategies

        return result_df

    def calculate_arc(
        self,
        obj: str = 'NoObject',
        df: Optional[pd.DataFrame] = None
    ) -> float:
        """Calculate Annualized Return Compounded (ARC) metric.
        
        Args:
            obj: Attribute name containing 'InvestmentValue' column
            df: DataFrame with 'InvestmentValue' column if obj not provided
        
        Returns:
            Annualized Return Compounded value
        """

        obj = self._validate_data(obj, df)

        computed_arc = (obj['InvestmentValue'].iat[-1] / self.start_capital) ** (252 / len(obj)) - 1
        self.class_logger.debug(f'ARC strategii to {computed_arc}')
        return computed_arc

    def calculate_asd(
        self,
        obj: str = 'NoObject',
        df: Optional[pd.DataFrame] = None
    ) -> float:
        """Calculate Annualized Standard Deviation (ASD) metric.
            
        Args:
            obj: Attribute name containing 'InvestmentValue' column
            df: DataFrame with 'InvestmentValue' column if obj not provided
        
        Returns:
            Annualized Standard Deviation value
        """

        obj = self._validate_data(obj, df)

        if 'StrategyDailyReturn' not in obj.columns:
            obj['StrategyDailyReturn'] = np.log(obj['InvestmentValue'] / obj['InvestmentValue'].shift(1))

        # instrukcja warunkowa na potrzeby policzenia metryk dla strategii z 3 reżimami (gdy dany reżim występuje tylko w jednej obserwacji)
        computed_asd = obj['StrategyDailyReturn'].std(skipna=True, ddof=1 if len(obj) > 1 else 0) * np.sqrt(252)
        self.class_logger.debug(f'ASD strategii to {computed_asd}')
        return computed_asd

    def calculate_max_dd(
        self,
        obj: str = 'NoObject',
        df: Optional[pd.DataFrame] = None
    ) -> float:
        """Calculate Maximum Drawdown (MaxDD) metric.
                
        Args:
            obj: Attribute name containing 'InvestmentValue' column
            df: DataFrame with 'InvestmentValue' column if obj not provided
        
        Returns:
            Maximum Drawdown value
        """

        obj = self._validate_data(obj, df)

        values = np.concatenate([[self.start_capital], obj['InvestmentValue'].values])
        
        running_max = np.maximum.accumulate(values)
        
        drawdowns = (running_max - values) / running_max
        computed_max_dd = np.max(drawdowns)
        
        self.class_logger.debug(f'MaxDD: {computed_max_dd:.6f}')
        return computed_max_dd

    def calculate_information_ratio(self, arc: float, asd: float) -> float:
        """Calculate Information Ratio (IR) metric.
        
        Args:
            arc: Previously calculated ARC value
            asd: Previously calculated ASD value
        
        Returns:
            Information Ratio value
        """

        computed_ir = arc/asd
        self.class_logger.debug(f'Information Ratio strategii to {computed_ir}')
        return computed_ir

    def calculate_adj_information_ratio(
        self,
        arc: float,
        asd: float,
        max_dd: float
    ) -> float:
        """Calculate Adjusted Information Ratio (AdjIR) metric.
        
        Args:
            arc: Previously calculated ARC value
            asd: Previously calculated ASD value
            max_dd: Previously calculated MaxDD value
        
        Returns:
            Adjusted Information Ratio value
        """

        if max_dd == 0:
            return self.calculate_information_ratio(arc, asd)

        computed_air = (arc ** 2 * np.sign(arc)) / (asd * max_dd)
        self.class_logger.debug(f'Adjusted Information Ratio strategii to {computed_air}')
        return computed_air

    def calculate_investment_value(self, objs: List[str]) -> Optional[Dict[str, float]]:
        """Calculate strategy performance metrics and investment values.
        
        OPTIMIZED: Reduced debug logging in loops, more efficient calculations.
        
        Args:
            objs: List of strategy attribute names to analyze
            
        Returns:
            Strategy metrics if processing 'temp_df', otherwise None
        """

        df = self.df_IV.copy()
        df['DailyReturn'] = (df['Close'] - df['ClosePrevious']) / df['ClosePrevious']

        for obj in objs:

            # Zabezpieczenie na wypadek dodania do listy objs nowego obiektu już po wywołaniu metody po raz pierwszy
            if hasattr(self, obj + '_original'):
                obj_to_get = getattr(self, obj + '_original').copy()
            else:
                obj_to_get = getattr(self, obj).copy()
                setattr(self, obj + '_original', obj_to_get)

            self.class_logger.debug(f'Kalkulacja metryk dla atrybutu {obj}')
            df_merged = pd.merge(df, obj_to_get, how='inner', left_index=True, right_index=True)

            # Sprawdzenie czy poprawnie złączono DataFrame'y
            if obj != 'temp_df':
                if len(df) != len(df_merged):
                    raise ValueError(f'Łącząne obiekty pd.DataFrame nie mają wszystkich indeksów (dat) wspólnych, obiekt: {obj}')
                self.class_logger.debug(f'InvestmentValue: Tabele z prognozą {obj} i bazowa df_IV złączone poprawnie')

            df_merged['StrategyDailyReturn'] = df_merged['DailyReturn'] * df_merged['Signal']

            signals = df_merged['Signal'].values
            signal_changes = np.concatenate([[True], signals[1:] != signals[:-1]])
            
            inv_values = np.zeros(len(df_merged))
            costs = np.zeros(len(df_merged))
            
            inv_value = self.start_capital
            
            for idx, (changed, daily_return) in enumerate(
                zip(signal_changes, df_merged['StrategyDailyReturn'].values)
            ):
                if changed:
                    cost = inv_value * self.cost
                    costs[idx] = cost
                    base = inv_value * (1 - self.cost)
                else:
                    costs[idx] = 0
                    base = inv_value
                
                inv_value = base * (1 + daily_return)
                inv_values[idx] = inv_value

            df_merged['InvestmentValue'] = inv_values
            df_merged['Cost'] = costs
            df_merged['CostCumulated'] = np.cumsum(costs)
            setattr(self, obj, df_merged)

            self.class_logger.debug(f'Atrybut {obj} podmieniony przez pd.DataFrame z kalkulacji InvestmentValue. '
                                    f'Można rysować wykresy')

            # Policz metryki oceniające performance
            comp_arc = self.calculate_arc(obj)
            comp_asd = self.calculate_asd(obj)
            comp_max_dd = self.calculate_max_dd(obj)

            strategies_metrics = {'ARC': comp_arc, 'ASD': comp_asd, 'MaxDD': comp_max_dd,
                                  'IR': self.calculate_information_ratio(comp_arc, comp_asd),
                                  'AdjIR': self.calculate_adj_information_ratio(comp_arc, comp_asd, comp_max_dd)}

            self.class_logger.debug(f'Zakończono kalkulacje metryk dla {obj}. Końcowa wartość inwestycji: {inv_value}, '
                                   f'metryki: {strategies_metrics}')

            if obj != 'temp_df':
                strategies_metrics = pd.concat([self.strategies_metrics, pd.DataFrame(strategies_metrics, index=[obj])])
                self.strategies_metrics = strategies_metrics

            else:
                del self.temp_df_original
                return strategies_metrics

    def _validate_data(
        self,
        obj: str,
        df: Optional[pd.DataFrame]
    ) -> pd.DataFrame:
        """Validate and retrieve data object for analysis.
        
        Args:
            obj: Attribute name to check
            df: DataFrame to validate if obj doesn't exist
        
        Returns:
            Validated DataFrame
        
        Raises:
            ValueError: If data is invalid or missing required columns
        """
        try:
            obj = getattr(self, obj)
        except AttributeError:
            if df is not None:
                obj = df.copy()
            else:
                raise ValueError(
                    f'Podany atrybut "{obj}" nie jest zdefiniowany. Nie podano również obiektu klasy pd.DataFrame. '
                    f'Obliczenie nie zostanie wykonane')

        if 'InvestmentValue' not in obj.columns:
            raise ValueError('DataFrame musi posiadać kolumnę "InvestmentValue"')

        return obj

    def plot_buy_and_hold(self) -> None:
        """Plot Buy & Hold strategy investment value over time."""
        
        self.buy_and_hold_df.plot()
        self.class_logger.debug('Przygotowano wykres do narysowania')
        plt.show()

    def plot_strategies(
        self,
        objects: List[str],
        benchmark: bool = True
    ) -> None:
        """Plot tested strategies with optional Buy & Hold benchmark.
        
        Args:
            objects: List of strategy attribute names to plot
            benchmark: Whether to include Buy & Hold on plot
        """

        self.class_logger.info(f'Rozpoczynam rysowanie wykresów z atrybutów {objects}')
        labels = []
        objs_to_plot = []

        if benchmark is True:
            self.class_logger.debug('Benchmark Buy&Hold będzie zawarty na wykresie')
            objs_to_plot.append(self.buy_and_hold_df.copy())
            labels.append('Buy&Hold')

        for obj in objects:
            try:
                df = getattr(self, obj)['InvestmentValue'].copy()
            except AttributeError:
                self.class_logger.error(f'Atrybut {obj} nie istnieje w obiekcie, zatem zostanie pominięty')
                continue

            objs_to_plot.append(df)
            labels.append(obj)

        dfs_to_plot = pd.concat(objs_to_plot, axis=1)

        self.dfs_to_plot = dfs_to_plot
        self.class_logger.info('pd.DataFrame na bazie którego narysowano wykres został zapisany jako '
                               'atrybut o nazwie dfs_to_plot i jest łatwo dostępny z poziomu obiektu')


        plt.figure(figsize=(10, 6))
        plt.plot(dfs_to_plot)
        plt.xlabel('Year')
        plt.ylabel('Investment Value')
        plt.gca().set_facecolor('white')
        plt.legend(labels)
        plt.grid(True, color='gray', linestyle='--', linewidth=0.5)

        ax = plt.gca()
        ax.spines['top'].set_color('black')
        ax.spines['bottom'].set_color('black')
        ax.spines['left'].set_color('black')
        ax.spines['right'].set_color('black')

        plt.show()


if __name__ == '__main__':
    x = OutputAnalyzer(0.02, 10000, [pd.to_datetime('2007-01-01')], [pd.to_datetime('2023-06-30')])
    x.plot_buy_and_hold()

