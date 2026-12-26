"""Step 2: clean the raw alternative.me Fear & Greed download and check it.
Usage: py fetch_fear_greed.py <raw_file>   (raw file = saved response of
https://api.alternative.me/fng/?limit=0&format=csv&date_format=world)
Writes data/fear_greed.csv (date, value, classification), sorted by date.
Missing days are NOT filled here; they are reported."""
import re, sys
import pandas as pd

raw = open(sys.argv[1], encoding='utf-8').read().splitlines()
pat = re.compile(r'^\s*(\d{2}-\d{2}-\d{4}),(\d+),([A-Za-z ]+?)\s*$')
rows = [m.groups() for m in map(pat.match, raw) if m]
skipped = [l for l in raw if not pat.match(l)]
d = pd.DataFrame(rows, columns=['date', 'value', 'classification'])
d['date'] = pd.to_datetime(d['date'], format='%d-%m-%Y')
d['value'] = d['value'].astype(int)

print('non-data lines skipped:', [s.strip() for s in skipped])
print('rows:', len(d), '| range:', d.date.min().date(), 'to', d.date.max().date())
dup = d[d.date.duplicated(keep=False)].sort_values('date')
print('duplicated dates:', dup.date.nunique()); print(dup.to_string() if len(dup) else '  none')
if len(dup.drop_duplicates()) > dup.date.nunique():
    sys.exit('Duplicated dates with CONFLICTING values: stop and ask.')
d = d.drop_duplicates('date').sort_values('date').reset_index(drop=True)

full = pd.date_range(d.date.min(), d.date.max())
missing = full.difference(d.date)
print('missing days, whole file:', [str(x.date()) for x in missing])
study = [x for x in missing if pd.Timestamp('2019-01-01') <= x <= pd.Timestamp('2025-12-31')]
print('missing days, 2019-01-01..2025-12-31 (study period):', [str(x.date()) for x in study])
print('value range:', d.value.min(), 'to', d.value.max(), '| NaN:', int(d.value.isna().sum()))
d.to_csv('data/fear_greed.csv', index=False)
print('saved data/fear_greed.csv')
