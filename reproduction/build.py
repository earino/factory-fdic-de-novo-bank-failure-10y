import pathlib
import numpy as np
import pandas as pd
from source_io import fetch

ID = 'cert'
TIME = 'first_report_date'
CARRY = 'estymd'
TARGET = 'failed_10y'
FEATURES = ['ASSET', 'EQV', 'NCLNLSR', 'ROA', 'NETINC', 'DEP', 'LNLSNET', 'COREDEP', 'BKCLASS', 'STALP', 'AGE_MONTHS']
COLUMNS = [ID, TIME, CARRY] + FEATURES + [TARGET]
ALLOWED_BKCLASS = {'N', 'NM', 'SM', 'SB', 'SI', 'SL'}
MISSING = {'', 'NA', 'N/A', 'NULL', 'NONE', 'NAN', '-', '--'}
MISSING_DATE = MISSING | {'0', '00000000', '000000'}
MISSING_CERT = MISSING | {'0'}
PAGE = 10000
FIN_CORE = ['CERT', 'REPDTE', 'ASSET', 'EQV', 'NCLNLSR', 'ROA', 'NETINC', 'DEP', 'LNLSNET', 'COREDEP']
FIN_EXTRA = ['BKCLASS', 'STALP', 'ESTYMD']
INST_REQUIRED = ['CERT', 'ESTYMD', 'BKCLASS', 'STALP', 'ULTCERT', 'NEWCERT']


def _bounded(text, limit=4000):
    text = str(text)
    if len(text) <= limit:
        return text
    return text[:limit - 20] + '...[truncated]'


def _clean(series):
    return series.astype('string').fillna('').str.strip()


def _cert_key(series):
    s = _clean(series).str.upper()
    suffix = s.str.endswith('.0')
    s = s.mask(suffix, s.str.slice(0, -2))
    s = s.str.lstrip('0')
    s = s.mask(s == '', '0')
    return s


def _num(series):
    s = _clean(series).str.replace(',', '', regex=False)
    s = s.mask(s.str.upper().isin(MISSING))
    return pd.to_numeric(s, errors='coerce')


def _date(series):
    s = _clean(series)
    s = s.mask(s.str.upper().isin(MISSING_DATE))
    out = pd.to_datetime(s, errors='coerce')
    mask = s.str.fullmatch('[0-9]{8}')
    if bool(mask.any()):
        out = out.copy()
        out.loc[mask] = pd.to_datetime(s[mask], format='%Y%m%d', errors='coerce')
    return out


def _nonmissing_count(series):
    if pd.api.types.is_numeric_dtype(series):
        return int(series.notna().sum())
    return int((_clean(series) != '').sum())


def _add_check(checks, name, observed, expected, passed, kind=None):
    item = {'check': name, 'observed': str(observed), 'expected': str(expected), 'passed': bool(passed)}
    if kind is not None:
        item['kind'] = kind
    checks.append(item)
    return item


def _require_columns(df, required, member, checks, check_name):
    headers = list(df.columns)
    missing = [c for c in required if c not in headers]
    observed = 'headers ' + repr(headers) + '; missing names ' + repr(missing) + '; member ' + str(member)
    passed = len(missing) == 0
    _add_check(checks, check_name, observed, 'required columns ' + repr(required), passed)
    if not passed:
        raise AssertionError(_bounded(check_name + ' failed. ' + observed + '; expected ' + repr(required)))


def _read_csv(path):
    try:
        return pd.read_csv(path, dtype=str, keep_default_na=False, na_values=[''], encoding='utf-8-sig', low_memory=False)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def _download_institutions(cache, checks):
    frames = []
    members = []
    offset = 0
    while True:
        url = 'https://api.fdic.gov/banks/institutions?format=csv&limit=' + str(PAGE) + '&offset=' + str(offset)
        name = 'institutions_' + str(offset) + '.csv'
        path = fetch(url, cache, name)
        df = _read_csv(path)
        members.append(name)
        if df.shape[0] == 0:
            break
        frames.append(df)
        if df.shape[0] < PAGE:
            break
        offset += PAGE
    if len(frames) == 0:
        raise AssertionError('No institutions records were downloaded')
    inst = pd.concat(frames, ignore_index=True)
    _require_columns(inst, INST_REQUIRED, members[0], checks, 'Institutions endpoint required columns')
    inst['CERT_S'] = _clean(inst['CERT'])
    inst['CERT_KEY'] = _cert_key(inst['CERT'])
    unique = int(inst['CERT_KEY'].nunique())
    dups = int(inst.shape[0] - unique)
    ok = bool(unique == 27838)
    _add_check(checks, 'Institutions master unique certificate count', 'unique certificate numbers ' + str(unique) + '; duplicate rows ' + str(dups) + '; member ' + str(members[0]), 'publisher evidence 27838 records', ok)
    if not ok:
        raise AssertionError(_bounded('Institutions master unique certificate count failed. unique ' + str(unique) + '; duplicates ' + str(dups) + '; headers ' + repr(list(inst.columns)) + '; member ' + str(members[0]) + '; expected 27838'))
    inst = inst.drop_duplicates('CERT_KEY', keep='first').copy()
    ex = inst[inst['CERT_KEY'] == '57488']
    if ex.shape[0] == 0:
        _add_check(checks, 'Institutions source example certificate 57488 fields', 'row missing', 'ESTYMD 2005-01-25; BKCLASS NM; ULTCERT 20179', False)
        raise AssertionError(_bounded('Institutions source example certificate 57488 fields failed. row missing; headers ' + repr(list(inst.columns)) + '; member ' + str(members[0])))
    row = ex.iloc[0]
    est = _date(pd.Series([row['ESTYMD']])).iloc[0]
    est_s = str(est.date()) if pd.notna(est) else ''
    bk = str(_clean(pd.Series([row['BKCLASS']])).iloc[0]).upper()
    ult = str(_clean(pd.Series([row['ULTCERT']])).iloc[0]).upper()
    new = str(_clean(pd.Series([row['NEWCERT']])).iloc[0]).upper()
    observed = 'ESTYMD ' + est_s + '; BKCLASS ' + bk + '; ULTCERT ' + ult + '; NEWCERT ' + new
    passed = bool(est_s == '2005-01-25' and bk == 'NM' and ult == '20179')
    _add_check(checks, 'Institutions source example certificate 57488 fields', observed, 'ESTYMD 2005-01-25; BKCLASS NM; ULTCERT 20179 as the ultimate parent certificate; NEWCERT recorded separately', passed)
    if not passed:
        raise AssertionError(_bounded('Institutions source example certificate 57488 fields failed. ' + observed + '; headers ' + repr(list(inst.columns)) + '; member ' + str(members[0])))
    return inst


def _download_financials(cache, checks):
    frames = []
    members = []
    counts = {}
    use_extra = True
    for year in range(1990, 2010):
        offset = 0
        year_total = 0
        while True:
            fields = FIN_CORE + (FIN_EXTRA if use_extra else [])
            url = ('https://api.fdic.gov/banks/financials?format=csv&limit=' + str(PAGE) +
                   '&offset=' + str(offset) +
                   '&fields=' + ','.join(fields) +
                   '&filters=REPDTE%3A' + str(year) + '1231')
            name = 'financials_' + str(year) + '_' + str(offset) + '.csv'
            try:
                path = fetch(url, cache, name)
            except Exception as exc:
                if use_extra and offset == 0 and year_total == 0:
                    use_extra = False
                    continue
                endpoint = url.split('?')[0]
                raise AssertionError(_bounded('Financials download failed for year ' + str(year) + ' at offset ' + str(offset) + '; observed error ' + repr(str(exc)) + '; endpoint ' + endpoint + '; page size ' + str(PAGE))) from exc
            df = _read_csv(path)
            members.append(name)
            if df.shape[0] == 0:
                break
            frames.append(df)
            year_total += int(df.shape[0])
            if df.shape[0] < PAGE:
                break
            offset += PAGE
        counts[year] = year_total
    if len(frames) == 0:
        raise AssertionError('No financials records were downloaded from the annual December snapshots')
    fin = pd.concat(frames, ignore_index=True)
    missing_core = [c for c in FIN_CORE if c not in list(fin.columns)]
    core_ok = bool(len(missing_core) == 0 and PAGE <= 10000)
    _add_check(checks, 'Financials request shape and core field set',
               'page size ' + str(PAGE) + '; extra fields requested ' + str(use_extra) + '; missing core fields ' + repr(missing_core) + '; first members ' + repr(members[:3]),
               'page size at or below the published maximum of 10000 and every core Call Report field present',
               core_ok)
    if not core_ok:
        raise AssertionError(_bounded('Financials request shape and core field set failed. page size ' + str(PAGE) + '; missing core fields ' + repr(missing_core) + '; headers ' + repr(list(fin.columns)) + '; member ' + str(members[0] if members else 'none') + '; expected ' + repr(FIN_CORE)))
    return fin, members, counts, use_extra


def build(output, cache):
    output = pathlib.Path(output)
    cache = pathlib.Path(cache)
    checks = []
    (output / 'public').mkdir(parents=True, exist_ok=True)
    (output / 'private').mkdir(parents=True, exist_ok=True)

    inst = _download_institutions(cache, checks)
    fin, fin_members, fin_counts, used_extra = _download_financials(cache, checks)

    _require_columns(fin, FIN_CORE, fin_members[0], checks, 'Financials endpoint required columns')
    fin['CERT_S'] = _clean(fin['CERT'])
    fin['CERT_KEY'] = _cert_key(fin['CERT'])
    missing_cert = int((fin['CERT_S'] == '').sum())
    cert_ok = bool(missing_cert == 0)
    _add_check(checks, 'Financials certificate numbers nonmissing', 'missing certificate rows ' + str(missing_cert), '0 missing certificate rows', cert_ok)
    if not cert_ok:
        raise AssertionError(_bounded('Financials certificate numbers nonmissing failed. missing ' + str(missing_cert) + '; headers ' + repr(list(fin.columns)) + '; member ' + str(fin_members[0])))

    inst['ESTYMD_S'] = _clean(inst['ESTYMD'])
    inst['BKCLASS_S'] = _clean(inst['BKCLASS']).str.upper()
    inst['STALP_S'] = _clean(inst['STALP']).str.upper()
    inst['NEWCERT_S'] = _clean(inst['NEWCERT']).str.upper()
    master = inst.set_index('CERT_KEY')

    for col in ['ESTYMD', 'BKCLASS', 'STALP']:
        source_col = col + '_S'
        mapped = _clean(fin['CERT_KEY'].map(master[source_col]))
        if col not in list(fin.columns):
            fin[col] = mapped
        else:
            current = _clean(fin[col])
            if col == 'ESTYMD':
                fin[col] = mapped.where(mapped != '', current)
            else:
                fin[col] = current.where(~current.str.upper().isin(MISSING), mapped)

    fin['REPDTE_DT'] = _date(fin['REPDTE'])
    fin['ESTYMD_DT'] = _date(fin['ESTYMD'])
    bad_rep = int(fin['REPDTE_DT'].isna().sum())
    rep_ok = bool(bad_rep == 0)
    _add_check(checks, 'Financials report dates parse', 'unparseable report dates ' + str(bad_rep), '0 unparseable report dates', rep_ok)
    if not rep_ok:
        raise AssertionError(_bounded('Financials report dates parse failed. unparseable ' + str(bad_rep) + '; headers ' + repr(list(fin.columns)) + '; member ' + str(fin_members[0])))
    bad_dec = int((fin['REPDTE_DT'].dt.month != 12).sum() + (fin['REPDTE_DT'].dt.day != 31).sum())
    dec_ok = bool(bad_dec == 0)
    _add_check(checks, 'Financials snapshots are December 31 only', 'non-December-31 rows ' + str(bad_dec), '0 rows outside December 31', dec_ok)
    if not dec_ok:
        raise AssertionError(_bounded('Financials snapshots are December 31 only failed. non-December-31 rows ' + str(bad_dec) + '; headers ' + repr(list(fin.columns)) + '; member ' + str(fin_members[0])))

    for year, expected in [(1990, 15425), (2007, 8631)]:
        observed = int(fin_counts.get(year, -1))
        passed = bool(observed == expected)
        _add_check(checks, 'Financials snapshot count ' + str(year), 'paged total rows ' + str(observed), 'publisher evidence ' + str(expected), passed)
        if not passed:
            raise AssertionError(_bounded('Financials snapshot count ' + str(year) + ' failed. observed ' + str(observed) + '; expected ' + str(expected) + ' across paged requests for the December snapshot of that year'))

    ex_fin = fin[(fin['CERT_KEY'] == '10002') & (fin['REPDTE_DT'].dt.strftime('%Y%m%d') == '20071231')]
    if ex_fin.shape[0] == 0:
        _add_check(checks, 'Financials source example certificate 10002 at 2007-12-31', 'row missing', 'ASSET 252697; EQV 10.634; NCLNLSR 2.023; ROA 0.8206', False)
        raise AssertionError(_bounded('Financials source example certificate 10002 at 2007-12-31 failed. row missing; headers ' + repr(list(fin.columns)) + '; member ' + str(fin_members[0])))
    ex_row = ex_fin.iloc[0]
    ex_asset = float(_num(pd.Series([ex_row['ASSET']])).iloc[0])
    ex_eqv = float(_num(pd.Series([ex_row['EQV']])).iloc[0])
    ex_ncl = float(_num(pd.Series([ex_row['NCLNLSR']])).iloc[0])
    ex_roa = float(_num(pd.Series([ex_row['ROA']])).iloc[0])
    ex_fin_observed = 'ASSET ' + str(ex_asset) + '; EQV ' + str(ex_eqv) + '; NCLNLSR ' + str(ex_ncl) + '; ROA ' + str(ex_roa)
    ex_fin_passed = bool(np.isclose(ex_asset, 252697, rtol=0, atol=0.5) and np.isclose(ex_eqv, 10.634, rtol=0, atol=0.001) and np.isclose(ex_ncl, 2.023, rtol=0, atol=0.001) and np.isclose(ex_roa, 0.8206, rtol=0, atol=0.001))
    _add_check(checks, 'Financials source example certificate 10002 at 2007-12-31', ex_fin_observed, 'ASSET 252697; EQV 10.634; NCLNLSR 2.023; ROA 0.8206', ex_fin_passed)
    if not ex_fin_passed:
        raise AssertionError(_bounded('Financials source example certificate 10002 at 2007-12-31 failed. ' + ex_fin_observed + '; member ' + str(fin_members[0])))

    fin = fin.sort_values(['CERT_KEY', 'REPDTE_DT'], kind='mergesort')
    first = fin.drop_duplicates('CERT_KEY', keep='first').copy()
    report_years = first['REPDTE_DT'].dt.year
    range_ok = bool(report_years.notna().all() and ((report_years >= 1990) & (report_years <= 2009)).all())
    _add_check(checks, 'First report years inside the 1990-2009 snapshots', 'min year ' + str(report_years.min()) + '; max year ' + str(report_years.max()), 'all first report years between 1990 and 2009', range_ok)
    if not range_ok:
        raise AssertionError(_bounded('First report years inside the 1990-2009 snapshots failed. min ' + str(report_years.min()) + '; max ' + str(report_years.max())))

    est_raw = _clean(first['ESTYMD'])
    est_nonmissing = ~est_raw.str.upper().isin(MISSING_DATE)
    est_invalid = est_nonmissing & first['ESTYMD_DT'].isna()
    est_invalid_count = int(est_invalid.sum())
    est_parse_ok = bool(est_invalid_count == 0)
    _add_check(checks, 'Establishment dates parse for candidate rows', 'unparseable nonempty establishment dates ' + str(est_invalid_count), '0 unparseable nonempty establishment dates', est_parse_ok)
    if not est_parse_ok:
        raise AssertionError(_bounded('Establishment dates parse for candidate rows failed. unparseable ' + str(est_invalid_count) + '; sample ' + repr(est_raw[est_invalid].head(5).tolist()) + '; headers ' + repr(list(first.columns)) + '; member ' + str(fin_members[0])))
    est_missing_rows = int(first['ESTYMD_DT'].isna().sum())
    first = first[first['ESTYMD_DT'].notna()].copy()
    future_rows = int((first['ESTYMD_DT'] > first['REPDTE_DT']).sum())
    cutoff = first['REPDTE_DT'] - pd.DateOffset(months=24)
    in_window = (first['ESTYMD_DT'] >= cutoff) & (first['ESTYMD_DT'] <= first['REPDTE_DT'])
    age_excluded = int((~in_window).sum())
    first = first[in_window].copy()
    age_days = (first['REPDTE_DT'] - first['ESTYMD_DT']).dt.days
    est_ok = bool(first.shape[0] > 0 and ((age_days >= 0) & (first['ESTYMD_DT'] >= first['REPDTE_DT'] - pd.DateOffset(months=24))).all())
    _add_check(checks, 'Establishment date inside the 24 months before the first report', 'missing establishment dates ' + str(est_missing_rows) + '; future establishment dates ' + str(future_rows) + '; outside-window rows ' + str(age_excluded) + '; min age days ' + str(age_days.min()) + '; max age days ' + str(age_days.max()) + '; rows ' + str(first.shape[0]), 'establishment date present and between 0 and 24 months before the first report', est_ok)
    if not est_ok:
        raise AssertionError(_bounded('Establishment date inside the 24 months before the first report failed. missing ' + str(est_missing_rows) + '; future ' + str(future_rows) + '; outside ' + str(age_excluded) + '; min age ' + str(age_days.min()) + '; max age ' + str(age_days.max()) + '; rows ' + str(first.shape[0])))

    for col in ['ASSET', 'EQV', 'NCLNLSR', 'ROA']:
        first[col + '_NUM'] = _num(first[col])
    invalid_counts = {}
    for col in ['ASSET', 'EQV', 'NCLNLSR', 'ROA']:
        raw = _clean(first[col])
        nonmissing = ~raw.str.upper().isin(MISSING)
        invalid_counts[col] = int((nonmissing & first[col + '_NUM'].isna()).sum())
    parse_ok = bool(sum(invalid_counts.values()) == 0)
    _add_check(checks, 'Required financial fields parse', 'invalid nonempty counts ' + repr(invalid_counts), '0 invalid nonempty counts for ASSET, EQV, NCLNLSR and ROA', parse_ok)
    if not parse_ok:
        raise AssertionError(_bounded('Required financial fields parse failed. counts ' + repr(invalid_counts)))
    missing_counts = {col: int(first[col + '_NUM'].isna().sum()) for col in ['ASSET', 'EQV', 'NCLNLSR', 'ROA']}
    for col in ['ASSET', 'EQV', 'NCLNLSR', 'ROA']:
        first = first[first[col + '_NUM'].notna()].copy()
    required_ok = bool(first.shape[0] > 0 and all(first[col + '_NUM'].notna().all() for col in ['ASSET', 'EQV', 'NCLNLSR', 'ROA']))
    _add_check(checks, 'Required financial fields nonmissing', 'missing before exclusion ' + repr(missing_counts) + '; rows left ' + str(first.shape[0]), 'rows with missing required fields excluded; no zero fill', required_ok)
    if not required_ok:
        raise AssertionError(_bounded('Required financial fields nonmissing failed. counts ' + repr(missing_counts) + '; rows left ' + str(first.shape[0])))
    first = first[first['ASSET_NUM'] > 0].copy()
    min_asset = float(first['ASSET_NUM'].min()) if first.shape[0] > 0 else float('nan')
    asset_ok = bool(first.shape[0] > 0 and min_asset > 0)
    _add_check(checks, 'Positive total assets', 'minimum ASSET ' + str(min_asset), 'ASSET greater than 0', asset_ok)
    if not asset_ok:
        raise AssertionError(_bounded('Positive total assets failed. minimum ASSET ' + str(min_asset)))

    first['BKCLASS_S'] = _clean(first['BKCLASS']).str.upper()
    bk_counts = first['BKCLASS_S'].value_counts(dropna=False).to_dict()
    first = first[first['BKCLASS_S'].isin(ALLOWED_BKCLASS)].copy()
    included_classes = sorted(set(first['BKCLASS_S'].unique()))
    allowed_ok = bool(first.shape[0] > 0 and set(included_classes).issubset(ALLOWED_BKCLASS))
    _add_check(checks, 'Charter class filter', 'included classes ' + repr(included_classes) + '; counts before filter ' + repr(bk_counts), 'included classes subset of the declared set and excluded codes counted rather than aborting', allowed_ok)
    if not allowed_ok:
        raise AssertionError(_bounded('Charter class filter failed. included ' + repr(included_classes) + '; counts ' + repr(bk_counts)))
    first['STALP_S'] = _clean(first['STALP']).str.upper()

    first['CERT_KEY'] = _cert_key(first['CERT_KEY'])
    cert_num = pd.to_numeric(first['CERT_KEY'], errors='coerce')
    invalid_cert = cert_num.isna() | (cert_num <= 0)
    invalid_cert_n = int(invalid_cert.sum())
    invalid_cert_sample = first.loc[invalid_cert, 'CERT_KEY'].head(10).tolist()
    first = first[~invalid_cert].copy()
    first[ID] = cert_num[~invalid_cert].astype('int64')
    cert_id_ok = bool(first.shape[0] > 0 and first[ID].gt(0).all())
    _add_check(checks, 'Cohort certificate numbers usable as row identifiers', 'rows excluded for a non-positive or nonnumeric certificate number ' + str(invalid_cert_n) + '; sample ' + repr(invalid_cert_sample) + '; retained rows ' + str(first.shape[0]), 'retained cohort rows all carry a positive integer certificate number; unusable numbers are excluded and counted', cert_id_ok)
    if not cert_id_ok:
        raise AssertionError(_bounded('Cohort certificate numbers usable as row identifiers failed. excluded ' + str(invalid_cert_n) + '; sample ' + repr(invalid_cert_sample) + '; retained ' + str(first.shape[0])))
    dup_cert = int(first[ID].duplicated().sum())
    dup_ok = bool(dup_cert == 0)
    _add_check(checks, 'One row per certificate', 'duplicate certificate rows ' + str(dup_cert) + '; rows ' + str(first.shape[0]), '0 duplicate certificate rows', dup_ok)
    if not dup_ok:
        raise AssertionError(_bounded('One row per certificate failed. duplicates ' + str(dup_cert)))

    inst_new = _clean(inst['NEWCERT']).str.upper()
    valid_new = ~inst_new.isin(MISSING_CERT)
    successor_keys = set(_cert_key(inst.loc[valid_new, 'NEWCERT']).tolist())
    successor_keys.discard('0')
    successor_ok = bool(len(successor_keys) > 0)
    _add_check(checks, 'NEWCERT successor link table', 'distinct successor certificate numbers ' + str(len(successor_keys)) + '; sample ' + repr(sorted(successor_keys)[:5]), 'at least one NEWCERT link is available to identify institutions that are successors of another record', successor_ok)
    if not successor_ok:
        raise AssertionError(_bounded('NEWCERT successor link table failed. headers ' + repr(list(inst.columns)) + '; member institutions_0.csv'))
    first['IS_SUCCESSOR'] = first['CERT_KEY'].isin(successor_keys)
    successor_before = int(first['IS_SUCCESSOR'].sum())
    first = first[~first['IS_SUCCESSOR']].copy()
    successor_after = int(first['IS_SUCCESSOR'].sum())
    successor_kept_ok = bool(first.shape[0] > 0 and successor_after == 0)
    _add_check(checks, 'Successor institution filter', 'excluded successor rows ' + str(successor_before) + '; rows kept ' + str(first.shape[0]), '0 kept rows appear as the successor of another institution through NEWCERT', successor_kept_ok)
    if not successor_kept_ok:
        raise AssertionError(_bounded('Successor institution filter failed. excluded ' + str(successor_before) + '; rows kept ' + str(first.shape[0])))
    ult_nonmissing = int((~_clean(inst['ULTCERT']).str.upper().isin(MISSING_CERT)).sum())
    new_nonmissing = int(valid_new.sum())
    _add_check(checks, 'Institution certificate linkage fields', 'ULTCERT nonmissing ' + str(ult_nonmissing) + '; NEWCERT nonmissing ' + str(new_nonmissing), 'ULTCERT recorded as the ultimate parent certificate and not used for successor exclusion; NEWCERT links identify successor institutions', bool('ULTCERT' in inst.columns and 'NEWCERT' in inst.columns))
    if not ('ULTCERT' in inst.columns and 'NEWCERT' in inst.columns):
        raise AssertionError(_bounded('Institution certificate linkage fields failed. headers ' + repr(list(inst.columns)) + '; member institutions_0.csv'))

    fail_url = 'https://api.fdic.gov/banks/failures?format=csv&limit=' + str(PAGE) + '&fields=CERT,NAME,FAILDATE,RESTYPE'
    fail_name = 'failures.csv'
    fail_path = fetch(fail_url, cache, fail_name)
    fail_raw = _read_csv(fail_path)
    _require_columns(fail_raw, ['CERT', 'NAME', 'FAILDATE', 'RESTYPE'], fail_name, checks, 'Failures endpoint required columns')
    fail_raw['CERT_KEY'] = _cert_key(fail_raw['CERT'])
    fail_raw['FAILDATE_DT'] = _date(fail_raw['FAILDATE'])
    fail_raw['RESTYPE_S'] = _clean(fail_raw['RESTYPE']).str.upper()
    failure_rows = fail_raw[fail_raw['RESTYPE_S'] == 'FAILURE'].copy()
    restype_counts = fail_raw['RESTYPE_S'].value_counts(dropna=False).to_dict()
    restype_ok = bool(failure_rows.shape[0] > 0)
    _add_check(checks, 'Failures transaction type codes', 'counts ' + repr(restype_counts), 'FAILURE rows present and used for labels; assistance and other codes counted and never labelled as failures', restype_ok)
    if not restype_ok:
        raise AssertionError(_bounded('Failures transaction type codes failed. counts ' + repr(restype_counts) + '; member ' + fail_name))
    bad_fail_dates = failure_rows[(~_clean(failure_rows['FAILDATE']).str.upper().isin(MISSING_DATE)) & failure_rows['FAILDATE_DT'].isna()]
    missing_fail_dates = int(failure_rows['FAILDATE_DT'].isna().sum())
    fail_date_ok = bool(bad_fail_dates.shape[0] == 0 and missing_fail_dates == 0)
    _add_check(checks, 'Failure dates present and parse for FAILURE records', 'unparseable nonempty dates ' + str(bad_fail_dates.shape[0]) + '; missing dates ' + str(missing_fail_dates), '0 unparseable and 0 missing FAILURE dates', fail_date_ok)
    if not fail_date_ok:
        raise AssertionError(_bounded('Failure dates present and parse for FAILURE records failed. unparseable ' + str(bad_fail_dates.shape[0]) + '; missing ' + str(missing_fail_dates) + '; sample ' + repr(bad_fail_dates['FAILDATE'].head(5).tolist()) + '; headers ' + repr(list(fail_raw.columns)) + '; member ' + fail_name))
    ex_fail = fail_raw[(fail_raw['CERT_KEY'] == '24660') & (fail_raw['RESTYPE_S'] == 'FAILURE')]
    if ex_fail.shape[0] == 0:
        _add_check(checks, 'Failures source example certificate 24660', 'row missing', 'NAME DOUGLASS NATIONAL BANK; FAILDATE 2008-01-25; RESTYPE FAILURE', False)
        raise AssertionError(_bounded('Failures source example certificate 24660 failed. row missing; headers ' + repr(list(fail_raw.columns)) + '; member ' + fail_name))
    ex_row = ex_fail.iloc[0]
    ex_fail_date_s = ''
    if pd.notna(ex_row['FAILDATE_DT']):
        ex_fail_date_s = str(ex_row['FAILDATE_DT'].date())
    ex_fail_observed = 'NAME ' + str(ex_row['NAME']) + '; FAILDATE ' + ex_fail_date_s + '; RESTYPE ' + str(ex_row['RESTYPE_S'])
    ex_fail_passed = bool(('DOUGLASS NATIONAL BANK' in str(ex_row['NAME']).upper()) and (ex_fail_date_s == '2008-01-25'))
    _add_check(checks, 'Failures source example certificate 24660', ex_fail_observed, 'NAME DOUGLASS NATIONAL BANK; FAILDATE 2008-01-25; RESTYPE FAILURE', ex_fail_passed)
    if not ex_fail_passed:
        raise AssertionError(_bounded('Failures source example certificate 24660 failed. ' + ex_fail_observed + '; member ' + fail_name))

    fail_use = failure_rows[failure_rows['FAILDATE_DT'].notna()].copy()
    max_fail = fail_use['FAILDATE_DT'].max()
    if pd.isna(max_fail):
        raise AssertionError('Failure records with usable dates are required to observe target windows')
    window_end = first['REPDTE_DT'] + pd.DateOffset(years=10)
    censored_mask = window_end > max_fail
    censored_n = int(censored_mask.sum())
    censored_ids = first.loc[censored_mask, 'CERT_KEY'].head(20).tolist()
    first = first[~censored_mask].copy()
    last_end = (first['REPDTE_DT'] + pd.DateOffset(years=10)).max() if first.shape[0] > 0 else pd.NaT
    last_end_s = str(last_end.date()) if pd.notna(last_end) else 'none'
    observed_ok = bool(first.shape[0] > 0 and ((first['REPDTE_DT'] + pd.DateOffset(years=10)) <= max_fail).all())
    _add_check(checks, 'Ten-year target windows observed in the failure feed', 'rows removed for an unobserved window ' + str(censored_n) + '; sample ' + repr(censored_ids) + '; last failure date ' + str(max_fail.date()) + '; latest retained window end ' + last_end_s + '; rows kept ' + str(first.shape[0]), 'every retained bank has its ten-year window end on or before the last observed failure date, so an unobserved failure can never become a negative label', observed_ok)
    if not observed_ok:
        raise AssertionError(_bounded('Ten-year target windows observed in the failure feed failed. removed ' + str(censored_n) + '; last failure date ' + str(max_fail.date()) + '; latest retained window end ' + last_end_s + '; rows kept ' + str(first.shape[0])))
    cohort_ok = bool(first.shape[0] > 0)
    _add_check(checks, 'Candidate cohort nonempty', 'rows ' + str(first.shape[0]), 'at least one eligible bank', cohort_ok)
    if not cohort_ok:
        raise AssertionError('Candidate cohort nonempty failed. no eligible banks')

    first[TIME] = first['REPDTE_DT'].dt.strftime('%Y-%m-%d')
    first[CARRY] = first['ESTYMD_DT'].dt.strftime('%Y-%m-%d')
    first['AGE_MONTHS'] = ((first['REPDTE_DT'] - first['ESTYMD_DT']).dt.days / 30.4375).round(3)
    first['ASSET'] = first['ASSET_NUM']
    first['EQV'] = first['EQV_NUM']
    first['NCLNLSR'] = first['NCLNLSR_NUM']
    first['ROA'] = first['ROA_NUM']
    for col in ['NETINC', 'DEP', 'LNLSNET', 'COREDEP']:
        first[col + '_NUM'] = _num(first[col])
    opt_invalid = {}
    for col in ['NETINC', 'DEP', 'LNLSNET', 'COREDEP']:
        raw = _clean(first[col])
        nonmissing = ~raw.str.upper().isin(MISSING)
        opt_invalid[col] = int((nonmissing & first[col + '_NUM'].isna()).sum())
    opt_ok = bool(sum(opt_invalid.values()) == 0)
    _add_check(checks, 'Optional financial fields parse', 'invalid nonempty counts ' + repr(opt_invalid), '0 invalid nonempty counts; missing values retained rather than zero filled', opt_ok)
    if not opt_ok:
        raise AssertionError(_bounded('Optional financial fields parse failed. counts ' + repr(opt_invalid)))
    first['NETINC'] = first['NETINC_NUM']
    first['DEP'] = first['DEP_NUM']
    first['LNLSNET'] = first['LNLSNET_NUM']
    first['COREDEP'] = first['COREDEP_NUM']
    first['BKCLASS'] = first['BKCLASS_S']
    first['STALP'] = first['STALP_S']

    merged = first[['CERT_KEY', 'REPDTE_DT']].merge(fail_use[['CERT_KEY', 'FAILDATE_DT']], on='CERT_KEY', how='left')
    merged['IN_WINDOW'] = (merged['FAILDATE_DT'] > merged['REPDTE_DT']) & (merged['FAILDATE_DT'] <= merged['REPDTE_DT'] + pd.DateOffset(years=10))
    merged['IN_WINDOW'] = merged['IN_WINDOW'].fillna(False)
    labels = merged.groupby('CERT_KEY', sort=False)['IN_WINDOW'].any()
    first[TARGET] = first['CERT_KEY'].map(labels).fillna(False).astype(int)
    sample_report = first['REPDTE_DT'].min()
    sample_end = sample_report + pd.DateOffset(years=10)
    expected_end = pd.Timestamp(year=sample_report.year + 10, month=sample_report.month, day=sample_report.day)
    unit_ok = bool(sample_end == expected_end)
    _add_check(checks, 'Ten-year target horizon unit and frame', 'sample report date ' + str(sample_report.date()) + '; window end ' + str(sample_end.date()), 'window end is the report date plus 10 calendar years', unit_ok, kind='unit')
    if not unit_ok:
        raise AssertionError(_bounded('Ten-year target horizon unit and frame failed. sample report ' + str(sample_report.date()) + '; window end ' + str(sample_end.date())))
    label_vals = sorted(set(int(v) for v in first[TARGET].unique()))
    label_ok = bool(set(label_vals).issubset({0, 1}))
    _add_check(checks, 'Assembled target values binary', 'values ' + repr(label_vals), 'subset of 0 and 1; unknown outcomes excluded rather than labelled negative', label_ok)
    if not label_ok:
        raise AssertionError('Assembled target values binary failed. values ' + repr(label_vals))

    first['report_year'] = first['REPDTE_DT'].dt.year
    train = first[first['report_year'] <= 1999].copy()
    eval_df = first[(first['report_year'] >= 2000) & (first['report_year'] <= 2004)].copy()
    holdout = first[first['report_year'] >= 2005].copy()
    split_map = {'train': train, 'eval': eval_df, 'holdout': holdout}
    for name in ['train', 'eval', 'holdout']:
        df = split_map[name]
        nonempty = bool(df.shape[0] > 0)
        _add_check(checks, 'Nonempty split ' + name, 'rows ' + str(df.shape[0]), 'at least one row', nonempty)
        if not nonempty:
            raise AssertionError('Nonempty split ' + name + ' failed. rows ' + str(df.shape[0]))
        pos = int(df[TARGET].sum())
        pos_ok = bool(pos > 0)
        _add_check(checks, 'Positive target events in ' + name, 'positives ' + str(pos) + '; rows ' + str(df.shape[0]), 'at least one positive event', pos_ok)
        if not pos_ok:
            raise AssertionError('Positive target events in ' + name + ' failed. positives ' + str(pos) + '; rows ' + str(df.shape[0]))

    out_frames = {}
    for name in ['train', 'eval', 'holdout']:
        out = split_map[name][COLUMNS].copy()
        out = out.sort_values([TIME, ID], kind='mergesort').reset_index(drop=True)
        out_frames[name] = out
        cols_ok = bool(list(out.columns) == COLUMNS)
        _add_check(checks, 'Output columns ' + name, repr(list(out.columns)), repr(COLUMNS), cols_ok)
        if not cols_ok:
            raise AssertionError(_bounded('Output columns ' + name + ' failed. observed ' + repr(list(out.columns)) + '; expected ' + repr(COLUMNS)))
    all_target = pd.concat([out_frames['train'][TARGET], out_frames['eval'][TARGET], out_frames['holdout'][TARGET]], ignore_index=True)
    target_vals = sorted(set(int(v) for v in all_target.unique()))
    binary_ok = bool(set(target_vals).issubset({0, 1}))
    _add_check(checks, 'Target is binary 0 or 1', 'values ' + repr(target_vals), 'subset of 0 and 1', binary_ok)
    if not binary_ok:
        raise AssertionError('Target is binary 0 or 1 failed. values ' + repr(target_vals))
    all_ids = pd.concat([out_frames['train'][ID], out_frames['eval'][ID], out_frames['holdout'][ID]], ignore_index=True)
    dup_ids = int(all_ids.duplicated().sum())
    ids_ok = bool(dup_ids == 0)
    _add_check(checks, 'Stable IDs unique across splits', 'duplicate IDs ' + str(dup_ids), '0 duplicate IDs', ids_ok)
    if not ids_ok:
        raise AssertionError('Stable IDs unique across splits failed. duplicates ' + str(dup_ids))
    windows = {'train': ('1990-01-01', '2000-01-01'), 'eval': ('2000-01-01', '2005-01-01'), 'holdout': ('2005-01-01', '2010-01-01')}
    for name in ['train', 'eval', 'holdout']:
        df = out_frames[name]
        start, end = windows[name]
        min_d = str(df[TIME].min())
        max_d = str(df[TIME].max())
        win_ok = bool((min_d >= start) and (max_d < end))
        _add_check(checks, 'Split window ' + name, 'min ' + min_d + '; max ' + max_d, 'half-open ' + start + ' to ' + end, win_ok)
        if not win_ok:
            raise AssertionError('Split window ' + name + ' failed. min ' + min_d + '; max ' + max_d)
    id_sets = {name: set(out_frames[name][ID].tolist()) for name in ['train', 'eval', 'holdout']}
    overlaps = {}
    pairs = [('train', 'eval'), ('train', 'holdout'), ('eval', 'holdout')]
    for a, b in pairs:
        overlaps[a + '_' + b] = len(id_sets[a] & id_sets[b])
    disjoint_ok = bool(all(v == 0 for v in overlaps.values()))
    _add_check(checks, 'Split IDs disjoint', 'overlaps ' + repr(overlaps), '0 overlapping IDs', disjoint_ok)
    if not disjoint_ok:
        raise AssertionError('Split IDs disjoint failed. overlaps ' + repr(overlaps))
    for name in ['train', 'eval', 'holdout']:
        df = out_frames[name]
        carried = _nonmissing_count(df[CARRY])
        distinct_dates = int(df[CARRY].nunique())
        carry_ok = bool(carried == df.shape[0] and distinct_dates > 1)
        _add_check(checks, 'Institution entry date carry column in ' + name, 'nonmissing ' + str(carried) + '; distinct entry dates ' + str(distinct_dates) + '; rows ' + str(df.shape[0]), 'every row carries the establishment date already used for AGE_MONTHS and the split holds more than one distinct entry date', carry_ok)
        if not carry_ok:
            raise AssertionError(_bounded('Institution entry date carry column in ' + name + ' failed. nonmissing ' + str(carried) + '; distinct ' + str(distinct_dates) + '; rows ' + str(df.shape[0])))
    for col in FEATURES:
        counts = {}
        for name in ['train', 'eval', 'holdout']:
            counts[name] = _nonmissing_count(out_frames[name][col])
        total = sum(counts.values())
        cov_ok = bool(total > 0)
        _add_check(checks, 'Feature nonmissing coverage ' + col, 'nonmissing by split ' + repr(counts), 'at least one nonmissing value overall; missing retained rather than zero filled', cov_ok)
        if not cov_ok:
            raise AssertionError('Feature nonmissing coverage ' + col + ' failed. counts ' + repr(counts))
    out_frames['train'].to_csv(output / 'public' / 'train.csv', index=False)
    out_frames['eval'].to_csv(output / 'public' / 'eval.csv', index=False)
    out_frames['holdout'].to_csv(output / 'private' / 'holdout.csv', index=False)

    failed = [c for c in checks if not c['passed']]
    if len(failed) > 0:
        parts = []
        for c in failed:
            parts.append(str(c['check']) + '; observed ' + str(c['observed']) + '; expected ' + str(c['expected']))
        raise AssertionError(_bounded('Source checks failed: ' + ' || '.join(parts)))
    return checks
