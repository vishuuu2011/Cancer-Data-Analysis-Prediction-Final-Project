# Real-World Breast Cancer Dataset Sources & Methodology

All population-level datasets are strictly separated from the WDBC tabular diagnostic dataset.

## IARC / WHO — Cancer Over Time (v2.2 / CI5 12 & WHO Mortality)
- **URL:** https://gco.iarc.who.int/overtime/en
- **Available Years:** Country-dependent (India incidence: 2003–2017; USA: 1951–2023; UK mort: 1951–2024)
- **Geographic Coverage:** National or sub-national PBCRs (India = Mumbai, Chennai, Barshi, Dindigul Ambilikkai; ~1.5% pop)
- **Units:** Counts (cases/deaths) and ASR per 100,000 women
- **Data Type:** Observed (Registry / Vital Registration)
- **Limitations:** India lacks national observed annual mortality in Cancer Over Time; sub-national PBCRs reflect urban/selected cohorts.

## IARC / WHO — GLOBOCAN 2024 (v1.1 / Cancer Today)
- **URL:** https://gco.iarc.who.int/today/en
- **Available Years:** 2024 (single reference year)
- **Geographic Coverage:** National level
- **Units:** Cases, deaths, prevalent cases, and ASR per 100,000 women
- **Data Type:** Estimated / Modeled
- **Limitations:** Single-year modeled national estimates (never replicated across other years).

## ICMR-NCDIR (Govt. of India) — National Cancer Registry Programme (NCRP) Report 2020 — Chapter 7
- **URL:** https://www.ncdirindia.org/All_Reports/Report_2020/resources/Chapter7CancerBreast.pdf
- **Available Years:** 2012–2016 (5-year registry reporting period)
- **Geographic Coverage:** District/city/state registry catchment areas across North, South, East, West, Central & North East India
- **Units:** Registered cases (n) and rates per 100,000 females
- **Data Type:** Observed (Registry Period)
- **Limitations:** Represents a 5-year pooled period (preserved as 2012–2016, never split into fake annual rows); does not cover 100% of India.

## World Health Organization (WHO) — Global Health Observatory (SA_0000001438 & CANCERSURVIVAL_BREASTCANCER)
- **URL:** https://www.who.int/data/gho
- **Available Years:** 2002, 2004 (death rate); 2021 (5-year net survival)
- **Geographic Coverage:** National level
- **Units:** Per 100,000 population (ASR) and Percent (%)
- **Data Type:** Estimated / Modeled
- **Limitations:** Sparse historical snapshot years for India; not a continuous annual series.

## WHO Mortality DB / Our World in Data — Breast Cancer Death Rate in Women
- **URL:** https://ourworldindata.org/grapher/breast-cancer-death-rate-in-women
- **Available Years:** 1950–2024 (varies by country)
- **Geographic Coverage:** National vital registration systems
- **Units:** Per 100,000 women (age-standardized)
- **Data Type:** Observed (Vital Registration)
- **Limitations:** India is absent because civil vital registration cause-of-death data does not meet WHO Mortality DB completeness criteria.

## National Cancer Institute (NCI) — SEER Cancer Stat Facts: Female Breast Cancer
- **URL:** https://seer.cancer.gov/statfacts/html/breast.html
- **Available Years:** 1975–2024 (U.S. / SEER 8 / SEER 12 / SEER 21)
- **Geographic Coverage:** U.S. SEER cancer registries & U.S. mortality
- **Units:** Per 100,000 females and Percent (%)
- **Data Type:** Observed & Modeled Trends
- **Limitations:** Covers the United States only; recent years with pending follow-up remain NaN.
