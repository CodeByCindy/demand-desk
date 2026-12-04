"""Grid reporting areas published by CAISO OASIS. Nothing here is generated data."""
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
TZ = ZoneInfo('America/Los_Angeles')
REGION = 'CA ISO-TAC'
REGIONS = {
    'CA ISO-TAC': 'California ISO (whole grid)',
    'PGE-TAC': 'PG&E area',
    'SCE-TAC': 'Southern California Edison area',
    'SDGE-TAC': 'San Diego Gas & Electric area',
    'LADWP': 'Los Angeles Dept. of Water & Power',
}
def today(): return datetime.now(TZ).date()
def default_date(): return today() + timedelta(days=1)
