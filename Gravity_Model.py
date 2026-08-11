import pandas as pd
import numpy as np
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor, OLSInfluence
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.stattools import durbin_watson, jarque_bera
from math import radians, sin, cos, sqrt, atan2
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from gdp_levels import gdp_usd_avg_2021_2024  # corrected GDP-level lookup, see change-log item 1

plt.rcParams.update({'font.size': 12, 'axes.spines.top': False, 'axes.spines.right': False})

print("=" * 70)
print("STEP 6: GRAVITY MODEL (Objective iii - Part B)")
print("=" * 70)

flows = pd.read_csv('network_flows.csv')
print(f"\nLoaded {len(flows)} flows")

# =========================================================
# Step 6.1: GDP (CORRECTED -- see change-log item 1)
# =========================================================
print("\nAdding GDP data (World Bank, GDP current US$, 2024)...")

countries_in_flows = set(flows['manufacturer_country']) | set(flows['scan_country'])
missing = [c for c in countries_in_flows if c not in gdp_usd_avg_2021_2024]
if missing:
    print(f"   WARNING: no GDP-level data for {missing} -- imputing network median. "
          f"This should not normally trigger; check gdp_levels.py if it does.")
    median_gdp = np.median(list(gdp_usd_avg_2021_2024.values()))
    for c in missing:
        gdp_usd_avg_2021_2024[c] = median_gdp
else:
    print(f"   GDP level found for all {len(countries_in_flows)} countries in the network -- no imputation needed")

flows['gdp_source'] = flows['manufacturer_country'].map(gdp_usd_avg_2021_2024)
flows['gdp_target'] = flows['scan_country'].map(gdp_usd_avg_2021_2024)

# =========================================================
# Step 6.2: Haversine distance
# =========================================================
print("\nCalculating geographic distances (Haversine formula)...")

def haversine_distance(lat1, lon1, lat2, lon2):
    R = 6371
    lat1, lon1, lat2, lon2 = map(radians, [lat1, lon1, lat2, lon2])
    dlat, dlon = lat2 - lat1, lon2 - lon1
    a = sin(dlat/2)**2 + cos(lat1)*cos(lat2)*sin(dlon/2)**2
    return R * 2 * atan2(sqrt(a), sqrt(1-a))

country_coords = {
    'MW': (-13.2543, 34.3015), 'MZ': (-18.6657, 35.5296), 'TZ': (-6.3690, 34.8888),
    'ZM': (-13.1339, 27.8493), 'KE': (-1.2864, 36.8172), 'UG': (1.3733, 32.2903),
    'RW': (-1.9403, 29.8739), 'CD': (-4.0383, 21.7587), 'ZA': (-30.5595, 22.9375),
    'ZW': (-19.0154, 29.1549), 'GH': (7.9465, -1.0232), 'NG': (9.0820, 8.6753),
    'CM': (7.3697, 12.3547), 'AO': (-11.2027, 17.8739), 'EG': (26.8206, 30.8025),
    'DZ': (28.0339, 1.6596), 'SN': (14.4974, -14.4524), 'CI': (7.5399, -5.5471),
    'LS': (-29.6099, 28.2336), 'SZ': (-26.5225, 31.4659), 'KM': (-11.8750, 43.8722),
    'GB': (51.5074, -0.1278), 'FR': (46.6034, 1.8883), 'DE': (51.1657, 10.4515),
    'BE': (50.8503, 4.3517), 'NL': (52.1326, 5.2913), 'PT': (39.3999, -8.2245),
    'CH': (46.8182, 8.2275), 'PL': (51.9194, 19.1451), 'ES': (40.4637, -3.7492),
    'AT': (47.5162, 14.5501), 'DK': (56.2639, 9.5018), 'GR': (39.0742, 21.8243),
    'HU': (47.1625, 19.5033), 'IE': (53.1424, -7.6921), 'UA': (48.3794, 31.1656),
    'RU': (61.5240, 105.3188), 'TR': (38.9637, 35.2433), 'US': (37.0902, -95.7129),
    'CA': (56.1304, -106.3468), 'BR': (-14.2350, -51.9253), 'AR': (-38.4161, -63.6167),
    'CL': (-35.6751, -71.5430), 'CO': (4.5709, -74.2973), 'CN': (35.8617, 104.1954),
    'IN': (20.5937, 78.9629), 'JP': (36.2048, 138.2529), 'KR': (35.9078, 127.7669),
    'ID': (-0.7893, 113.9213), 'MY': (4.2105, 101.9758), 'SG': (1.3521, 103.8198),
    'TH': (15.8700, 100.9925), 'VN': (14.0583, 108.2772), 'PH': (12.8797, 121.7740),
    'BD': (23.6850, 90.3563), 'SA': (23.8859, 45.0792), 'AE': (23.4241, 53.8478),
    'QA': (25.3548, 51.1839), 'KW': (29.3117, 47.4818), 'AU': (-25.2744, 133.7751),
    'LR': (6.4281, -9.4295), 'SL': (8.4606, -11.7799), 'GM': (13.4432, -15.3101),
    'MT': (35.9375, 14.3754), 'CY': (35.1264, 33.4299), 'LT': (55.1694, 23.8813),
    'LU': (49.8153, 6.1296), 'BM': (32.3078, -64.7505),
}

flows['distance_km'] = 0.0
flows['same_country'] = 0
for idx, row in flows.iterrows():
    src, tgt = row['manufacturer_country'], row['scan_country']
    if src == tgt:
        flows.loc[idx, 'same_country'] = 1
        flows.loc[idx, 'distance_km'] = 100.0
    elif src in country_coords and tgt in country_coords:
        lat1, lon1 = country_coords[src]
        lat2, lon2 = country_coords[tgt]
        flows.loc[idx, 'distance_km'] = haversine_distance(lat1, lon1, lat2, lon2)
    else:
        flows.loc[idx, 'distance_km'] = 5000.0

print(f"   Average distance: {flows['distance_km'].mean():.0f} km")
print(f"   Domestic flows: {flows['same_country'].sum()} ({flows['same_country'].mean()*100:.1f}%)")

# =========================================================
# Step 6.3: Contiguity (shared borders)
# =========================================================
print("\nAdding contiguity (shared borders)...")

borders = [
    ('MW','TZ'),('MW','ZM'),('MW','MZ'),('TZ','KE'),('TZ','UG'),('TZ','RW'),('TZ','ZM'),
    ('TZ','CD'),('ZM','CD'),('ZM','AO'),('ZM','ZW'),('ZM','MW'),('ZM','TZ'),
    ('ZW','MZ'),('ZW','ZA'),('ZW','ZM'),('ZW','BW'),('ZA','MZ'),('ZA','ZW'),
    ('ZA','ZM'),('ZA','BW'),('ZA','NA'),('KE','TZ'),('KE','UG'),('KE','SS'),
    ('KE','SO'),('KE','ET'),('UG','KE'),('UG','TZ'),('UG','RW'),('UG','CD'),('UG','SS'),
    ('RW','UG'),('RW','TZ'),('RW','CD'),('RW','BI'),('CD','TZ'),('CD','UG'),
    ('CD','RW'),('CD','ZM'),('CD','AO'),('AO','CD'),('AO','ZM'),('AO','NA'),
    ('NA','ZA'),('NA','AO'),('NA','BW'),('NA','ZM'),('BW','ZA'),('BW','NA'),
    ('BW','ZM'),('BW','ZW'),('MZ','MW'),('MZ','TZ'),('MZ','ZM'),('MZ','ZW'),('MZ','ZA'),
    ('GH','NG'),('GH','CM'),('GH','BJ'),('GH','TG'),('NG','GH'),('NG','CM'),
    ('NG','BJ'),('NG','TG'),('NG','NE'),('CM','NG'),('CM','GH'),('CM','CF'),
    ('CM','GQ'),('CM','GA'),('BJ','GH'),('BJ','NG'),('BJ','TG'),('BJ','NE'),
    ('TG','GH'),('TG','BJ'),('TG','NG'),('NE','NG'),('NE','BJ'),('NE','TD'),('NE','ML'),
    ('ML','NE'),('ML','MR'),('ML','SN'),('ML','GN'),('ML','CI'),('MR','ML'),
    ('MR','SN'),('MR','DZ'),('MR','MA'),('SN','MR'),('SN','ML'),('SN','GN'),('SN','GW'),
    ('GN','SN'),('GN','ML'),('GN','CI'),('GN','GW'),('CI','ML'),('CI','GN'),
    ('CI','GW'),('CI','BF'),('CI','GH'),('BF','CI'),('BF','ML'),('BF','NE'),('BF','BJ'),('BF','TG'),
    ('DZ','MR'),('DZ','MA'),('DZ','LY'),('DZ','NE'),('DZ','TN'),('MA','MR'),('MA','DZ'),
    ('LY','DZ'),('LY','NE'),('LY','TD'),('LY','SD'),('LY','EG'),('EG','LY'),('EG','SD'),('EG','IL'),
    ('SD','EG'),('SD','LY'),('SD','TD'),('SD','SS'),('SD','ET'),('SS','SD'),('SS','ET'),
    ('SS','KE'),('SS','UG'),('SS','CD'),('ET','SD'),('ET','SS'),('ET','KE'),('ET','SO'),
    ('ET','DJ'),('ET','ER'),('SO','ET'),('SO','KE'),('SO','DJ'),('DJ','ET'),('DJ','SO'),
    ('DJ','ER'),('ER','ET'),('ER','DJ'),('ER','SD'),('BI','RW'),('BI','CD'),('BI','TZ'),
    ('CF','CM'),('CF','CG'),('CF','CD'),('CF','TD'),('CF','SS'),('TD','CF'),('TD','CD'),
    ('TD','NE'),('TD','LY'),('TD','SD'),('CG','CF'),('CG','CD'),('CG','AO'),('CG','GA'),
    ('CG','CM'),('GA','CM'),('GA','CG'),('GA','GQ'),('GQ','CM'),('GQ','GA'),
    ('US','CA'),('US','MX'),('CA','US'),('MX','US'),
    ('BR','CO'),('BR','VE'),('BR','GY'),('BR','SR'),('BR','PE'),('BR','BO'),('BR','PY'),
    ('BR','AR'),('BR','UY'),('AR','CL'),('AR','BO'),('AR','PY'),('AR','BR'),('AR','UY'),
    ('CL','PE'),('CL','BO'),('CL','AR'),('CO','VE'),('CO','EC'),('CO','PE'),('CO','BR'),
    ('PE','EC'),('PE','BR'),('PE','BO'),('PE','CL'),('BO','PE'),('BO','BR'),('BO','PY'),
    ('BO','AR'),('BO','CL'),('PY','AR'),('PY','BO'),('PY','BR'),('UY','AR'),('UY','BR'),
    ('GB','FR'),('GB','BE'),('GB','NL'),('GB','DE'),('GB','DK'),
    ('FR','GB'),('FR','BE'),('FR','NL'),('FR','DE'),('FR','CH'),('FR','IT'),('FR','ES'),
    ('BE','GB'),('BE','FR'),('BE','NL'),('BE','DE'),('BE','LU'),
    ('NL','GB'),('NL','BE'),('NL','FR'),('NL','DE'),
    ('DE','GB'),('DE','FR'),('DE','BE'),('DE','NL'),('DE','DK'),('DE','PL'),('DE','CZ'),
    ('DE','AT'),('DE','CH'),('DE','LU'),('PL','DE'),('PL','CZ'),('PL','SK'),('PL','UA'),
    ('CZ','DE'),('CZ','PL'),('CZ','SK'),('CZ','AT'),('AT','DE'),('AT','CZ'),('AT','SK'),
    ('AT','HU'),('AT','IT'),('AT','CH'),('CH','FR'),('CH','DE'),('CH','AT'),('CH','IT'),
    ('IT','FR'),('IT','CH'),('IT','AT'),('IT','SI'),('ES','FR'),('ES','PT'),('PT','ES'),
    ('CN','RU'),('CN','MN'),('CN','KZ'),('CN','KG'),('CN','TJ'),('CN','PK'),('CN','IN'),
    ('CN','NP'),('CN','MM'),('CN','LA'),('CN','VN'),('IN','PK'),('IN','CN'),('IN','NP'),
    ('IN','BT'),('IN','MM'),('IN','BD'),('PK','AF'),('PK','IR'),('PK','IN'),('PK','CN'),
    ('AF','IR'),('AF','PK'),('AF','TJ'),('AF','CN'),('MM','IN'),('MM','BD'),('MM','CN'),
    ('MM','LA'),('MM','TH'),('LA','CN'),('LA','MM'),('LA','TH'),('LA','VN'),('LA','KH'),
    ('TH','MM'),('TH','LA'),('TH','KH'),('TH','MY'),('KH','LA'),('KH','TH'),('KH','VN'),
    ('VN','CN'),('VN','LA'),('VN','KH'),('MY','TH'),('MY','SG'),('MY','ID'),('SG','MY'),
    ('ID','MY'),('ID','PG'),('PG','ID'),('PG','AU'),('AU','PG'),('AU','NZ'),('NZ','AU'),
    ('RU','CN'),('RU','MN'),('RU','KZ'),('RU','UA'),('RU','FI'),('RU','NO'),
]

flows['contiguity'] = 0
for idx, row in flows.iterrows():
    pair = (row['manufacturer_country'], row['scan_country'])
    if pair in borders or pair[::-1] in borders:
        flows.loc[idx, 'contiguity'] = 1

print(f"   Flows between neighbors: {flows['contiguity'].sum()} ({flows['contiguity'].mean()*100:.1f}%)")

# =========================================================
# Step 6.4: Colonial ties
# =========================================================
print("\nAdding colonial relationships...")

colonial_links = [
    ('GB','MW'),('GB','KE'),('GB','UG'),('GB','TZ'),('GB','ZM'),('GB','ZW'),
    ('GB','GH'),('GB','NG'),('GB','SL'),('GB','EG'),('GB','SD'),('GB','SO'),
    ('GB','ET'),('GB','ER'),('GB','DJ'),('FR','DZ'),('FR','CM'),('FR','CD'),
    ('FR','KM'),('FR','MG'),('FR','MA'),('FR','MR'),('FR','NE'),('FR','SN'),
    ('FR','TD'),('FR','CI'),('FR','BJ'),('FR','CF'),('FR','GA'),('FR','CG'),
    ('PT','MZ'),('PT','AO'),('PT','GW'),('PT','CV'),('PT','ST'),
    ('BE','CD'),('BE','RW'),('BE','BI'),('DE','TZ'),('DE','CM'),('DE','NG'),('DE','GH'),
    ('IT','SO'),('IT','ER'),('IT','LY'),('ES','MA'),('ES','EH'),('ES','GQ'),
    ('NL','GH'),('NL','ZA'),('NL','SR'),('NL','ID'),('US','PH'),('US','PR'),
    ('US','GU'),('US','AS'),('GB','MY'),('GB','SG'),('GB','HK'),('GB','BN'),
    ('GB','PG'),('GB','FJ'),('GB','SB'),('GB','VU'),
]

flows['colonial_tie'] = 0
for idx, row in flows.iterrows():
    pair = (row['manufacturer_country'], row['scan_country'])
    if pair in colonial_links or pair[::-1] in colonial_links:
        flows.loc[idx, 'colonial_tie'] = 1

print(f"   Flows with colonial ties: {flows['colonial_tie'].sum()} ({flows['colonial_tie'].mean()*100:.1f}%)")

# =========================================================
# Step 6.5: Log transforms
# =========================================================
print("\nPreparing variables for regression...")

flows['bottles_plus1'] = flows['bottle_count'] + 1
flows['log_bottles'] = np.log(flows['bottles_plus1'])
flows['log_distance'] = np.log(flows['distance_km'])
flows['log_gdp_source'] = np.log(flows['gdp_source'])
flows['log_gdp_target'] = np.log(flows['gdp_target'])

flows.to_csv('gravity_model_data_CORRECTED.csv', index=False)
print("   Saved 'gravity_model_data_CORRECTED.csv'")

# =========================================================
# Step 6.6: OLS regression -- classical AND robust (HC3) SEs
# =========================================================
print("\nRunning OLS regression...")

X = flows[['log_distance', 'log_gdp_source', 'log_gdp_target',
           'same_country', 'colonial_tie', 'contiguity']]
X = sm.add_constant(X)
y = flows['log_bottles']

mask = np.isfinite(X).all(axis=1) & np.isfinite(y)
X, y = X[mask], y[mask]

model = sm.OLS(y, X).fit()
model_robust = sm.OLS(y, X).fit(cov_type='HC3')

print("\n" + "=" * 60)
print("OLS -- CLASSICAL STANDARD ERRORS")
print("=" * 60)
print(model.summary())

print("\n" + "=" * 60)
print("OLS -- HC3 ROBUST STANDARD ERRORS (use this one -- see diagnostics below)")
print("=" * 60)
print(model_robust.summary())

# =========================================================
# Step 6.7: Diagnostic tests (NONE of this existed before)
# =========================================================
print("\n" + "=" * 60)
print("REGRESSION ASSUMPTION DIAGNOSTICS")
print("=" * 60)

print("\nVariance Inflation Factors (multicollinearity; VIF > 10 is concerning):")
for i, col in enumerate(X.columns):
    if col == 'const':
        continue
    vif = variance_inflation_factor(X.values, i)
    print(f"   {col:20s} VIF = {vif:.2f}")

bp_stat, bp_pval, _, _ = het_breuschpagan(model.resid, X)
print(f"\nBreusch-Pagan test (heteroscedasticity): LM = {bp_stat:.3f}, p = {bp_pval:.4f}")
if bp_pval < 0.05:
    print("   -> Heteroscedasticity present. Report the HC3 robust results, not classical OLS.")
else:
    print("   -> No significant heteroscedasticity detected.")

jb_stat, jb_pval, skew, kurt = jarque_bera(model.resid)
print(f"\nJarque-Bera test (residual normality): JB = {jb_stat:.3f}, p = {jb_pval:.4f}, "
      f"skew = {skew:.3f}, kurtosis = {kurt:.3f}")
print("   -> Residuals are approximately normal" if jb_pval > 0.05 else "   -> Residuals deviate from normality")

dw = durbin_watson(model.resid)
print(f"\nDurbin-Watson statistic (autocorrelation): {dw:.3f} (2.0 = no autocorrelation)")

influence = OLSInfluence(model)
cooks_d = influence.cooks_distance[0]
n = len(y)
influential = np.where(cooks_d > 4 / n)[0]
print(f"\nCook's distance: {len(influential)} observation(s) exceed the 4/n rule-of-thumb threshold")
if len(influential) > 0:
    print("   Flagged flows:")
    for i in influential[:10]:
        print(f"      {flows.iloc[i]['manufacturer_country']} -> {flows.iloc[i]['scan_country']}: "
              f"{flows.iloc[i]['bottle_count']:,} bottles, Cook's D = {cooks_d[i]:.4f}")

with open('gravity_model_results_CORRECTED.txt', 'w') as f:
    f.write("OLS -- CLASSICAL STANDARD ERRORS\n")
    f.write(model.summary().as_text())
    f.write("\n\nOLS -- HC3 ROBUST STANDARD ERRORS\n")
    f.write(model_robust.summary().as_text())
    f.write(f"\n\nBreusch-Pagan: LM={bp_stat:.3f}, p={bp_pval:.4f}\n")
    f.write(f"Jarque-Bera: JB={jb_stat:.3f}, p={jb_pval:.4f}\n")
    f.write(f"Durbin-Watson: {dw:.3f}\n")
print("\nSaved full results to 'gravity_model_results_CORRECTED.txt'")

# =========================================================
# Step 6.8: Plots -- ONE PER FILE, NO TITLES
# =========================================================
print("\nCreating diagnostic plots (individual files, no titles)...")

fitted = model.fittedvalues
resid = model.resid
std_resid = influence.resid_studentized_internal
leverage = influence.hat_matrix_diag

def save(fig, name):
    fig.tight_layout()
    fig.savefig(f'{name}.png', dpi=300, bbox_inches='tight', pad_inches=0.05)
    plt.close(fig)
    print(f"   Saved {name}.png")

# 1. Actual vs Predicted
fig, ax = plt.subplots(figsize=(6, 5))
ax.scatter(y, fitted, alpha=0.5, edgecolor='k', linewidth=0.3, s=35)
lims = [min(y.min(), fitted.min()), max(y.max(), fitted.max())]
ax.plot(lims, lims, color='red', linestyle='--', linewidth=1)
ax.set_xlabel('Actual log(bottles + 1)')
ax.set_ylabel('Predicted log(bottles + 1)')
save(fig, 'fig_actual_vs_predicted')

# 2. Coefficient plot (robust SEs)
coefs = model_robust.params.drop('const')
errors = model_robust.bse.drop('const')
coef_names = ['Distance', 'GDP Source', 'GDP Target', 'Same Country', 'Colonial Tie', 'Contiguity']
fig, ax = plt.subplots(figsize=(6, 5))
colors_coef = ['firebrick' if c < 0 else 'seagreen' for c in coefs]
ax.barh(coef_names, coefs, xerr=1.96 * errors, color=colors_coef, alpha=0.8, capsize=3)
ax.axvline(0, color='black', linewidth=0.7)
ax.set_xlabel('Coefficient (95% CI, HC3 robust SE)')
save(fig, 'fig_coefficients')

# 3. Residuals vs Fitted
fig, ax = plt.subplots(figsize=(6, 5))
ax.scatter(fitted, resid, alpha=0.5, edgecolor='k', linewidth=0.3, s=35)
ax.axhline(0, color='red', linestyle='--', linewidth=1)
lo = sm.nonparametric.lowess(resid, fitted, frac=0.6)
ax.plot(lo[:, 0], lo[:, 1], color='firebrick', linewidth=1.5)
ax.set_xlabel('Fitted values')
ax.set_ylabel('Residuals')
save(fig, 'fig_residuals_vs_fitted')

# 4. Normal Q-Q
fig, ax = plt.subplots(figsize=(6, 5))
(osm, osr), (slope, intercept, r) = stats.probplot(std_resid, dist='norm')
ax.scatter(osm, osr, alpha=0.5, edgecolor='k', linewidth=0.3, s=35)
ax.plot(osm, slope * np.array(osm) + intercept, color='red', linestyle='--', linewidth=1)
ax.set_xlabel('Theoretical quantiles')
ax.set_ylabel('Standardized residuals')
save(fig, 'fig_qq_plot')

# 5. Scale-Location
fig, ax = plt.subplots(figsize=(6, 5))
sqrt_std_resid = np.sqrt(np.abs(std_resid))
ax.scatter(fitted, sqrt_std_resid, alpha=0.5, edgecolor='k', linewidth=0.3, s=35)
lo2 = sm.nonparametric.lowess(sqrt_std_resid, fitted, frac=0.6)
ax.plot(lo2[:, 0], lo2[:, 1], color='firebrick', linewidth=1.5)
ax.set_xlabel('Fitted values')
ax.set_ylabel(r'$\sqrt{|\mathrm{Standardized\ residuals}|}$')
save(fig, 'fig_scale_location')

# 6. Residuals vs Leverage
fig, ax = plt.subplots(figsize=(6, 5))
ax.scatter(leverage, std_resid, alpha=0.5, edgecolor='k', linewidth=0.3, s=35)
ax.axhline(0, color='grey', linestyle=':', linewidth=1)
p = X.shape[1]
lev_range = np.linspace(0.001, leverage.max() * 1.1, 100)
for cd_level in [0.5, 1.0]:
    crit = np.sqrt(cd_level * p * (1 - lev_range) / lev_range)
    ax.plot(lev_range, crit, color='red', linestyle='--', linewidth=0.8)
    ax.plot(lev_range, -crit, color='red', linestyle='--', linewidth=0.8)
ax.set_xlim(0, leverage.max() * 1.2)
ax.set_ylim(std_resid.min() - 1, std_resid.max() + 1)
ax.set_xlabel('Leverage')
ax.set_ylabel('Standardized residuals')
save(fig, 'fig_residuals_vs_leverage')

# 7. Cook's distance
fig, ax = plt.subplots(figsize=(6, 5))
ax.stem(np.arange(len(cooks_d)), cooks_d, markerfmt=',', basefmt=' ')
ax.axhline(4 / n, color='red', linestyle='--', linewidth=1)
ax.set_xlabel('Observation index')
ax.set_ylabel("Cook's distance")
save(fig, 'fig_cooks_distance')

# =========================================================
# Step 6.9: Key findings summary
# =========================================================
print("\n" + "=" * 60)
print("GRAVITY MODEL KEY FINDINGS (corrected GDP, robust SE)")
print("=" * 60)
print(f"\nModel fit: R-sq = {model.rsquared:.3f}, Adj R-sq = {model.rsquared_adj:.3f}, "
      f"F = {model.fvalue:.1f} (p={model.f_pvalue:.4f}), n = {int(model.nobs)}")
print("\nVariable effects (robust HC3 p-values):")
for name, coef, pval in zip(coef_names, coefs, model_robust.pvalues.drop('const')):
    stars = '***' if pval < 0.001 else '**' if pval < 0.01 else '*' if pval < 0.05 else ''
    print(f"   {name:15s}: {coef:8.4f}  (p={pval:.4f}) {stars}")

print("\n" + "=" * 70)
print("STEP 6 COMPLETE - Objective iii (Part B) Achieved")
print("=" * 70)