# Master Thesis: Trading Strategies Based on ARIMA-GARCH Models and Market Regime Switching

This repository contains the complete implementation of a master thesis project focused on developing and backtesting trading strategies for the S&P 500 index using ARIMA-GARCH model predictions combined with market regime identification techniques.

## 📖 Project Overview

This project implements and evaluates quantitative trading strategies that leverage:
- **Time series forecasting** using ARIMA and ARIMA-GARCH models (implemented in R)
- **Volatility regime identification** using Markov Switching models
- **Machine learning enhancements** with XGBoost for regime classification
- **Comprehensive backtesting framework** with transaction costs and multiple rebalancing periods

The core methodology involves:
1. Generating return predictions using various ARIMA-GARCH model specifications
2. Identifying market volatility regimes (low, medium, high)
3. Selecting optimal forecasting models for each regime
4. Backtesting strategies across different time horizons (1M, 2M, 3M, 6M, 12M)
5. Comparing strategy performance against Buy & Hold benchmark

**Data**: S&P 500 Index (^GSPC) from 1993-2023  
**Methodology**: Walk-forward backtesting with rolling/expanding windows  
**Models**: 36 ARIMA-GARCH specifications (ARIMA, sGARCH, eGARCH × GED, SSTD, SNORM, JSU distributions)

## 🗂️ Repository Structure

```
MasterThesis/
├── backtesting/               # Core backtesting framework
│   ├── arima_garch_python.py # Main analysis class for ARIMA-GARCH strategies
│   ├── output_analyzer.py    # Base class for strategy performance analysis
│   ├── generate_schedules.py # Utility for creating backtesting schedules
│   └── notebooks/            # Jupyter notebooks with analysis results
│       ├── all_strategies_results.ipynb              # Comprehensive results
│       ├── final_strategy_3_regimes.ipynb           # 3-regime strategy analysis
│       └── ml_pred_strategy_2_regimes_hyperparams_tuning.ipynb
│
├── common/                    # Shared utilities and configuration
│   ├── config.py             # Configuration parameters and date schedules
│   ├── logger.py             # Custom logging implementation
│   └── my_functions.py       # Helper functions
│
├── arima_garch_R_output/     # Model predictions from R (CSV files)
│   ├── {250,500,1000,1500}_arima.csv
│   ├── {250,500,1000,1500}_eGARCH_{ged,jsu,snorm,sstd}.csv
│   └── {250,500,1000,1500}_sGARCH_{ged,jsu,snorm,sstd}.csv
│
├── switching_regimes_output/ # Strategy results and regime predictions
│   ├── df_final_{3,6,12}_{1996,2013}_{2,3}.csv      # Strategy results
│   └── ml_df_final_{3,6,12}_{1996,2013}_{2,3}_reg.csv # ML-enhanced results
│
├── logs/                     # Execution logs
├── trash/                    # Archived/refactored code versions
└── requirements.txt          # Python dependencies
```

## 🚀 Getting Started

### Prerequisites

- **Python 3.8+** (tested with Python 3.11)
- **R 4.0+** (for ARIMA-GARCH model estimation - already done, outputs provided)
- Internet connection (for downloading S&P 500 data via Yahoo Finance)

### Installation

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd MasterThesis
   ```

2. **Set up Python environment**
   ```bash
   # Create virtual environment (recommended)
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   
   # Install dependencies
   pip install -r requirements.txt
   ```

3. **Verify installation**
   ```python
   python -c "import pandas, numpy, statsmodels, xgboost; print('All packages installed!')"
   ```

### Key Dependencies

- **Data & Analysis**: `pandas`, `numpy`, `scipy`, `statsmodels`
- **Machine Learning**: `xgboost`, `scikit-learn`
- **Financial Data**: `yfinance`, `pandas_market_calendars`, `exchange_calendars`
- **Visualization**: `matplotlib`
- **Interactive**: `jupyter`, `ipykernel`

## 💻 How to Use

### Quick Start Example

```python
from backtesting.arima_garch_python import ArimaGarchAnalyzer
from common.config import schedules_generation_dates
import pandas as pd

# Define backtesting parameters
cost = 0.02  # 2% transaction cost
start_capital = 100000  # $100,000 initial capital
interval = '12M'  # 12-month rebalancing period

# Get configured date schedules
schedules = schedules_generation_dates[interval]

# Initialize analyzer with specific model predictions
analyzer = ArimaGarchAnalyzer(
    cost=cost,
    start_capital=start_capital,
    start_dte=[schedules['train_period_beg_first']],
    end_dte=[schedules['train_period_end_first']],
    files=['1000_arima.csv', '1000_eGARCH_ged.csv'],  # Specify models to load
    log_level='INFO'
)

# Generate trading signals from predictions
analyzer.predictions_to_signals()

# Calculate investment values and performance metrics
results = analyzer.calculate_investment_value(analyzer.list_of_ready_strategies)

# Access metrics
print(analyzer.strategies_metrics)
```

### Working with Regime Switching Strategies

```python
from backtesting.arima_garch_python import ArimaGarchAnalyzer
from common.config import schedules_generation_dates

# Initialize with all models
analyzer = ArimaGarchAnalyzer(
    cost=0.02,
    start_capital=100000,
    start_dte=[schedules_generation_dates['3M']['train_period_beg_first']],
    end_dte=[schedules_generation_dates['3M']['train_period_end_first']]
)

# Generate signals for all loaded models
analyzer.predictions_to_signals()

# Identify market regimes using Markov Switching
analyzer.identify_regimes(
    order=4,          # AR order
    k_regimes=3,      # Number of regimes
    switching_var=True
)

# Find best model for each regime
analyzer.find_best_model_for_regime(
    criterion='AdjIR',  # Adjusted Information Ratio
    n_regimes=3
)

# Backtest the regime-based strategy
analyzer.optimise_strategy(
    schedules=schedules_generation_dates['3M'],
    interval='3M',
    moving=True,      # Use rolling window
    n_regimes=3
)

# Review results
print(analyzer.final_strategy_df)
```

### Using Machine Learning for Regime Prediction

```python
# Instead of naive regime forecasting, use XGBoost
analyzer.optimise_strategy_ml_pred(
    schedules=ml_schedules_generation_dates['6M'],
    interval='6M',
    moving=False,     # Use expanding window
    n_regimes=2,
    train_test_split=0.7,
    random_seed=42,
    # XGBoost hyperparameters
    learning_rate=0.1,
    max_depth=7,
    min_child_weight=3,
    gamma=0.1,
    subsample=0.9,
    colsample_bytree=0.8,
    reg_alpha=0.5,
    reg_lambda=1
)
```

## 📊 Understanding the Data

### Input Data Structure

**ARIMA-GARCH Predictions** (`arima_garch_R_output/`):
- CSV files with daily return predictions
- Naming convention: `{window}_{model}_{distribution}.csv`
  - **Window sizes**: 250, 500, 1000, 1500 (trading days for estimation)
  - **Models**: arima, sGARCH, eGARCH
  - **Distributions**: ged, jsu, snorm, sstd (error distributions)

Example structure:
```
Date,Predictions
1996-01-02,0.0023
1996-01-03,-0.0015
...
```

### Output Data Structure

**Strategy Results** (`switching_regimes_output/`):
- Naming: `df_final_{interval}_{year}_{n_regimes}.csv`
  - **interval**: 3, 6, 12 (months)
  - **year**: 1996 (expanding window), 2013 (rolling window)
  - **n_regimes**: 2 or 3
- Columns: Date, Investment_Value, Selected_Model, Current_Regime, etc.

## 📈 Key Features

### 1. Flexible Backtesting Framework
- **Multiple rebalancing periods**: 1M, 2M, 3M, 6M, 12M
- **Rolling vs. Expanding windows**: Control training data growth
- **Transaction cost modeling**: Realistic performance estimation
- **NYSE trading calendar**: Accounts for market holidays

### 2. Regime Identification
- **Markov Switching Autoregressive models**: Identify volatility states
- **Configurable regimes**: 2 or 3 regime specifications
- **Smoothed probabilities**: Enhanced regime classification
- **Model convergence handling**: Robust estimation with fallbacks

### 3. Model Selection
- **Regime-specific optimization**: Best model per market state
- **Multiple performance metrics**: Sharpe, Sortino, Information Ratio, Max Drawdown
- **Automated selection**: Based on training period performance

### 4. Machine Learning Enhancement
- **XGBoost regime prediction**: Learns regime transitions
- **Hyperparameter tuning**: Grid search capabilities
- **Train-validation-test split**: Proper ML workflow
- **Feature engineering**: Lagged regime probabilities as features

### 5. Comprehensive Analysis
- **Performance metrics**: 15+ metrics including risk-adjusted returns
- **Comparison with benchmark**: Buy & Hold strategy baseline
- **Visualization support**: Built-in plotting capabilities
- **Detailed logging**: Track execution and debug issues

## 🔧 Configuration

### Global Settings (`common/config.py`)

Key configuration dictionaries:

```python
# Date schedules for different strategies
schedules_generation_dates = {
    '1M': dates_1M,   # Monthly rebalancing
    '3M': dates_3M,   # Quarterly rebalancing
    '6M': dates_6M,   # Semi-annual rebalancing
    '12M': dates_12M  # Annual rebalancing
}

# ML-specific schedules (includes validation period)
ml_schedules_generation_dates = {
    '3M': ml_dates_3M,
    '6M': ml_dates_6M,
    '12M': ml_dates_12M
}

# Model file mapping
arima_garch_models_dir = {
    '250_arima.csv': 'arima_250',
    '1000_eGARCH_ged.csv': 'eGARCH_ged_1000',
    # ... etc
}
```

### Logging Configuration

```python
from common.logger import logger

# Create a logger
log = logger(name='MyAnalysis', level='INFO', log_to_file=True)

# Logs are saved to logs/ directory
# Automatic archiving of previous log files
```

## 📓 Jupyter Notebooks

Explore detailed analysis in the `backtesting/notebooks/` directory:

1. **`all_strategies_results.ipynb`**  
   Comprehensive comparison of all strategy variants across different:
   - Rebalancing frequencies (3M, 6M, 12M)
   - Window types (expanding vs. rolling)
   - Number of regimes (2 vs. 3)
   - With/without ML enhancement

2. **`final_strategy_3_regimes.ipynb`**  
   In-depth analysis of 3-regime strategies:
   - Regime identification quality
   - Model selection dynamics
   - Performance over time
   - Regime transition patterns

3. **`ml_pred_strategy_2_regimes_hyperparams_tuning.ipynb`**  
   XGBoost hyperparameter optimization:
   - Grid search results
   - Feature importance analysis
   - Regime prediction accuracy
   - Performance sensitivity to parameters

## 🎯 Methodology Summary

### Strategy Construction Pipeline

```
┌─────────────────────────────┐
│ 1. Load ARIMA-GARCH         │
│    Predictions (R outputs)  │
└──────────┬──────────────────┘
           │
           ▼
┌─────────────────────────────┐
│ 2. Generate Trading Signals │
│    (based on cost threshold)│
└──────────┬──────────────────┘
           │
           ▼
┌─────────────────────────────┐
│ 3. Identify Market Regimes  │
│    (Markov Switching)       │
└──────────┬──────────────────┘
           │
           ▼
┌─────────────────────────────┐
│ 4. Select Best Model        │
│    per Regime (training)    │
└──────────┬──────────────────┘
           │
           ▼
┌─────────────────────────────┐
│ 5. Forecast Regime          │
│    (Naive or ML)            │
└──────────┬──────────────────┘
           │
           ▼
┌─────────────────────────────┐
│ 6. Apply Selected Model     │
│    Signals (testing)        │
└──────────┬──────────────────┘
           │
           ▼
┌─────────────────────────────┐
│ 7. Calculate Performance    │
│    Metrics                  │
└─────────────────────────────┘
```

### Walk-Forward Backtesting

The framework implements rigorous walk-forward testing:
- **Training period**: 10 years (expanding or rolling window)
- **Test period**: Variable (1M to 12M based on interval)
- **Validation period**: 3 years (for ML strategies only)
- **Out-of-sample testing**: 2006-2023 (18 years)

## 📦 Main Classes

### `ArimaGarchAnalyzer` (inherits from `OutputAnalyzer`)

Primary class for strategy analysis.

**Key Methods**:
- `read_output_from_R()`: Load prediction CSV files
- `predictions_to_signals()`: Convert predictions to trading signals
- `identify_regimes()`: Markov Switching regime identification
- `find_best_model_for_regime()`: Optimize model selection per regime
- `optimise_strategy()`: Backtest with naive regime forecasting
- `optimise_strategy_ml_pred()`: Backtest with ML regime forecasting
- `calculate_investment_value()`: Compute strategy returns and metrics

### `OutputAnalyzer`

Base class for performance analysis.

**Key Methods**:
- `_calculate_buy_and_hold()`: Benchmark strategy
- `calculate_investment_value()`: Strategy performance calculation
- `calculate_metrics()`: Comprehensive performance metrics
- `plot_investment_value()`: Visualization utilities

### Utility Functions

**`generate_schedule()`** (`generate_schedules.py`):
- Create backtesting date schedules
- Handle trading calendar (NYSE)
- Support for different rebalancing frequencies

## 🧪 Example Workflows

### Scenario 1: Compare All Models (No Regimes)

```python
from backtesting.arima_garch_python import ArimaGarchAnalyzer

# Load all 36 model predictions
analyzer = ArimaGarchAnalyzer(
    cost='default',  # Uses cost from literature
    start_capital=100000,
    start_dte=[pd.Timestamp('2006-01-01')],
    end_dte=[pd.Timestamp('2023-12-31')]
)

# Generate signals and calculate performance for all
analyzer.predictions_to_signals()
results = analyzer.calculate_investment_value(analyzer.list_of_ready_strategies)

# Find best performing model
best_model = analyzer.strategies_metrics['AdjIR'].idxmax()
print(f"Best model: {best_model}")
print(analyzer.strategies_metrics.loc[best_model])
```

### Scenario 2: Regime-Based Strategy Development

```python
# Full workflow for developing a 3-regime strategy
from common.config import schedules_generation_dates

schedules = schedules_generation_dates['6M']
analyzer = ArimaGarchAnalyzer(
    cost=0.02,
    start_capital=100000,
    start_dte=[schedules['train_period_beg_first']],
    end_dte=[schedules['train_period_end_first']]
)

# Prepare all models
analyzer.predictions_to_signals()

# Train regime-based strategy
analyzer.identify_regimes(order=4, k_regimes=3, switching_var=True)
analyzer.find_best_model_for_regime(criterion='AdjIR', n_regimes=3)

# Backtest over full period
analyzer.optimise_strategy(
    schedules=schedules,
    interval='6M',
    moving=False,  # Expanding window
    n_regimes=3
)

# Save results
analyzer.final_strategy_df.to_csv('my_strategy_results.csv')
```

### Scenario 3: ML-Enhanced Strategy with Hyperparameter Tuning

```python
from common.config import ml_schedules_generation_dates, learning_rate_list, max_depth_list

# Grid search over hyperparameters
best_performance = -np.inf
best_params = {}

for lr in learning_rate_list:
    for depth in max_depth_list:
        analyzer = ArimaGarchAnalyzer(
            cost=0.02,
            start_capital=100000,
            start_dte=[ml_schedules_generation_dates['3M']['train_period_beg_first']],
            end_dte=[ml_schedules_generation_dates['3M']['train_period_end_first']]
        )
        
        analyzer.predictions_to_signals()
        analyzer.optimise_strategy_ml_pred(
            schedules=ml_schedules_generation_dates['3M'],
            interval='3M',
            moving=True,
            n_regimes=2,
            learning_rate=lr,
            max_depth=depth
        )
        
        # Evaluate on validation period
        perf = analyzer.final_strategy_metrics.get('AdjIR')
        
        if perf > best_performance:
            best_performance = perf
            best_params = {'learning_rate': lr, 'max_depth': depth}

print(f"Best hyperparameters: {best_params}")
```

## 📊 Performance Metrics

The framework calculates the following metrics:

- **Return Metrics**: Total Return, Annualized Return
- **Risk Metrics**: Volatility, Max Drawdown
- **Benchmark Comparison**: Information Ratio, Adjusted IR

All metrics account for transaction costs and are calculated on a consistent basis.

## 🛠️ Troubleshooting

### Common Issues

**Issue**: `ModuleNotFoundError: No module named 'common'`  
**Solution**: Ensure you're running scripts from the `MasterThesis` directory. The code uses `get_env_path()` to set the working directory.

**Issue**: `ValueError: Podana lokalizacja ... nie istnieje`  
**Solution**: Verify that CSV files exist in `arima_garch_R_output/` directory. The R model outputs must be present.

**Issue**: `ConvergenceWarning` in Markov Switching  
**Solution**: The code handles this automatically by increasing iterations. If it persists, consider reducing `k_regimes` or using a longer training window.

**Issue**: Yahoo Finance data download fails  
**Solution**: Check internet connection. The code caches data in `main_df`, so re-running may not require re-download.

**Issue**: XGBoost predictions produce NaN  
**Solution**: Ensure sufficient training data. ML strategies require validation periods; check date configurations in `config.py`.


## 📄 License

This project is provided for academic and educational purposes.

---

**Note**: The ARIMA-GARCH model estimation (R component) is not included in this repository. Only the prediction outputs are provided. If you need the R estimation code, please contact the author.

**Last Updated**: January 2026  
**Python Version**: 3.11+  
**Status**: Completed
