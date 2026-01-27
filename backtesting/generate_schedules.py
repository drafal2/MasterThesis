
from typing import List
from datetime import datetime
import pandas as pd
import pandas_market_calendars as m_cal
from dateutil.relativedelta import relativedelta


def generate_schedule(
    start_date: datetime,
    end_date: datetime,
    interval: int = 12,
    exchange: str = 'NYSE'
) -> List[pd.Timestamp]:
    """Generate backtesting schedules based on specified parameters.
    
    Important: Provide start_date and end_date in the same convention:
    - For period starts: use first day of month (day == 1)
    - For period ends: use last day of month (day == 31)
    
    Args:
        start_date: First date of the schedule
        end_date: Last date of the schedule
        interval: Duration of a single period in months (default: 12)
        exchange: Exchange calendar name (default: 'NYSE')
    
    Returns:
        List of trading dates from the backtesting schedule

    """

    start_date_original = start_date
    y_diff = relativedelta(end_date, start_date)
    y_diff = y_diff.months + y_diff.years * 12
    y_diff = int(y_diff / interval)

    schedule = []

    if start_date.day == 1:
        for month in range(y_diff):
            date = start_date + relativedelta(months=month * interval)
            schedule.append(date)
    else:
        start_date = start_date + relativedelta(days=1)
        for month in range(y_diff):
            date = start_date + relativedelta(months=month * interval) - relativedelta(days=1)
            schedule.append(date)

    schedule.append(end_date)

    exchange_calendar = m_cal.get_calendar(exchange)
    schedule_to_return = []

    for date in schedule:
        start_date_fun = datetime(date.year, date.month, 1)
        end_date_fun = datetime(date.year if date.month != 12 else date.year+1, date.month + 1 if date.month != 12 else 1, 1) + relativedelta(days=-1)

        selected_dates = exchange_calendar.schedule(start_date=start_date_fun,
                                                    end_date=end_date_fun).index
        idx_len = len(selected_dates) - 1
        idx = 0 if start_date_original.day == 1 else idx_len
        schedule_to_return.append(selected_dates[idx])

    return schedule_to_return
