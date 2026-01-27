
import pandas as pd
import os

def get_env_path() -> str:
    """Get the MasterThesis project root directory.
    
    Returns:
        Absolute path to the MasterThesis directory.
    """
    current_dir = os.getcwd()
    phrase = "MasterThesis"
    target_path = current_dir.split(phrase)[0] + phrase
    os.chdir(target_path)
    return os.getcwd()

def load_arima_garch_predictions(
    file_path: str, 
    logger
) -> pd.DataFrame:
    """Load ARIMA and ARIMA-GARCH model predictions from a CSV file.
    
    Args:
        file_path: Path to the CSV file to load.
        logger: Logger instance for logging execution details.
        
    Returns:
        DataFrame containing predictions with Date as index.
    """

    dtype_mapping = {'Predictions': float}
    input = pd.read_csv(file_path, dtype=dtype_mapping, parse_dates=['Date'])
    if input.shape[1] == 1:
        input = pd.read_csv(file_path, sep=';', dtype=dtype_mapping, parse_dates=['Date'])

    output = input.iloc[:, 1:].set_index(['Date'])

    input_len = len(input)
    logger.debug(f'load_arima_garch_predictions: Records count: {input_len}, start_date: {output.index[0]}, '
                 f'end date: {output.index[-1]}')

    return output


if __name__ == "__main__":

    from os.path import join as pjoin
    from common.config import env_path
    from common.logger import logger

    path = pjoin(env_path, 'arima_garch_R_output', '1000_arima.csv')

    load_arima_garch_predictions(path, logger('ArimaGarchAnalyzerTest', 'DEBUG', False))
