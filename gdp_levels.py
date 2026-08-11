# GDP (current US$, millions), IMF World Economic Outlook (October 2025 edition)
# via https://en.wikipedia.org/wiki/List_of_countries_by_past_and_projected_GDP_(nominal)
# cross-referenced against https://data.worldbank.org/indicator/NY.GDP.MKTP.CD
#
# CHANGE FROM PRIOR VERSION: previously used a SINGLE year (2024) as a
# rough stand-in. The flow data (network_flows.csv) is an aggregate over
# 2021-2025 (2025 only partial), so the correct economic-size measure is
# an AVERAGE over the years the flow data actually covers -- 2021-2024
# (matching the thesis's own stated principle of smoothing annual
# fluctuations, just extended to cover the true data period instead of
# the original 2021-2023 window, which excluded 2024 entirely).
#
# gdp_millions_by_year[code] = [2021, 2022, 2023, 2024] in millions USD
gdp_millions_by_year = {
    'AE': [422441, 511403, 522622, 552325], 'AO': [84375, 142442, 112483, 115214],
    'AR': [486040, 633520, 648895, 637234], 'AT': [480786, 472145, 511833, 523956],
    'AU': [1655838, 1725433, 1742311, 1795492], 'BD': [416265, 460201, 451534, 450461],
    'BE': [598920, 594081, 644840, 664365], 'BR': [1670650, 1951849, 2191137, 2179413],
    'CA': [2022382, 2190411, 2173340, 2243637], 'CD': [57718, 66161, 67426, 74498],
    'CH': [814696, 828513, 894815, 938153], 'CI': [72833, 71075, 79630, 87096],
    'CL': [315411, 301270, 335627, 330210], 'CM': [45036, 44442, 49287, 54394],
    'CN': [18190803, 18307816, 18270351, 18749759], 'CO': [318525, 345632, 366292, 418818],
    'CY': [30393, 30960, 33897, 36322], 'DE': [4358147, 4204327, 4563523, 4684182],
    'DK': [406110, 400115, 404652, 424525], 'DZ': [185850, 225652, 248087, 269140],
    'EG': [423300, 475231, 393828, 383105], 'ES': [1462216, 1449990, 1619949, 1725152],
    'FR': [2968405, 2796987, 3061093, 3160902], 'GB': [3144079, 3125404, 3371118, 3644636],
    'GH': [79514, 73919, 80547, 82825], 'GM': [2045, 2135, 2245, 2355],
    'GR': [218449, 219053, 243569, 257067], 'HU': [183283, 178321, 214098, 223060],
    'ID': [1186510, 1319101, 1371169, 1396300], 'IE': [530747, 548773, 567537, 608974],
    'IN': [3167271, 3346107, 3638490, 3909892], 'JP': [5039148, 4263231, 4204573, 4019382],
    'KE': [109875, 114733, 108206, 119307], 'KM': [1273, 1224, 1328, 1442],
    'KR': [1942314, 1799363, 1844801, 1875388], 'KW': [148346, 183539, 165396, 160226],
    'LR': [3509, 3974, 4390, 4778], 'LS': [2445, 2275, 2215, 2298],
    'LT': [67068, 71082, 79824, 84847], 'LU': [86444, 80865, 88815, 93252],
    'MT': [19753, 18943, 22617, 24964], 'MW': [12475, 12531, 13439, 11797],
    'MY': [373785, 407830, 399949, 422227], 'MZ': [16168, 18884, 20921, 22745],
    'NG': [609479, 645682, 487347, 252109], 'NL': [1055173, 1047364, 1135803, 1214562],
    'PH': [394087, 404353, 437055, 461617], 'PL': [689253, 695734, 812959, 914553],
    'PT': [256226, 257101, 289781, 308581], 'QA': [179732, 235709, 213003, 219631],
    'RU': [1828927, 2295526, 2059759, 2173225], 'RW': [11066, 13313, 14331, 14251],
    'SA': [982661, 1239075, 1218585, 1239805], 'SG': [436591, 509018, 505440, 547387],
    'SL': [7165, 7119, 6397, 7792], 'SN': [27584, 27750, 30701, 32816],
    'SZ': [4786, 4741, 4604, 4944], 'TH': [506195, 495645, 515906, 526518],
    'TR': [827673, 924752, 1153295, 1358251], 'TZ': [67964, 74173, 78368, 79236],
    'UA': [199835, 161987, 181228, 190687], 'UG': [42808, 47263, 52003, 56232],
    'US': [23725650, 26054600, 27811500, 29298025], 'VN': [370076, 411068, 433008, 459472],
    'ZA': [419878, 407430, 381334, 401076], 'ZM': [22096, 29164, 27578, 26326],
    'ZW': [52413, 48570, 44372, 49154],
}

# Bermuda: not covered by IMF WEO (UK overseas territory, not an IMF member).
# Single-year World Bank estimate used as a documented exception -- flag this
# if Bermuda ever becomes influential in the regression (it is a tiny, low-volume
# node in this network: 941 exports, 0 imports).
gdp_millions_by_year['BM'] = [9234, 9234, 9234, 9234]

# 4-year average (2021-2024), matching the years the flow data actually covers
gdp_usd_avg_2021_2024 = {
    code: (sum(years) / len(years)) * 1_000_000
    for code, years in gdp_millions_by_year.items()
}
