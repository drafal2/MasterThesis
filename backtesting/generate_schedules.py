
import pandas as pd
import pandas_market_calendars as m_cal
from dateutil.relativedelta import relativedelta


def generate_schedule(start_date, end_date, interval=12, exchange='NYSE'):
    """Generate backtesting schedules based on specified date ranges and intervals.
    
    Important: Provide start_date and end_date in the same convention. If returning period 
    starts, use first day of month (start_date.day == 1 & end_date.day == 1). If returning 
    period ends, use last day of month (start_date.day == 31 & end_date.day == 31).
    
    Args:
        start_date (datetime): First date of the schedule.
        end_date (datetime): Last date of the schedule.
        interval (int): Duration of a single period in months. For example, 3 means each 
            period lasts 3 months. Defaults to 12.
        exchange (str): Exchange calendar to consider when creating the schedule. 
            Defaults to 'NYSE'.
    
    Returns:
        list: List of trading dates from the backtesting schedule.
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
        date_d = date.day
        date_m = date.month
        date_y = date.year

        start_date_fun = pd.to_datetime(str(date_y) + '-' + str(date_m) + '-01')
        end_date_fun = pd.to_datetime(str(date_y if date_m != 12 else date_y+1) + '-' + str(date_m + 1 if date_m != 12 else 1) + '-01') + relativedelta(days=-1)

        selected_dates = exchange_calendar.schedule(start_date=start_date_fun,
                                                    end_date=end_date_fun).index
        idx_len = len(selected_dates) - 1
        idx = 0 if start_date_original.day == 1 else idx_len
        schedule_to_return.append(selected_dates[idx])

    return schedule_to_return
