# Brain tumour mortality and the ICD-10 behaviour boundary

Analysis code and query specifications for a study of how the case definition affects reported mortality from brain tumours in United States death certificate data, 1999 to 2024.

## Question

Analyses of brain tumour mortality from United States vital statistics usually count deaths whose underlying cause is C71, malignant neoplasm of brain. ICD-10 also classifies brain tumours of uncertain or unknown behaviour (D43.0 to D43.2) and benign brain tumours (D33.0 to D33.2). In the NCHS coding index a neoplasm of unspecified behaviour is assigned to the uncertain-behaviour column, so a death certified as "brain tumour" without further description is coded to D43. The study asks how the share of brain tumour deaths in each behaviour block has changed, and whether trends and state comparisons based on C71 depend on that boundary.

## Data

Underlying-cause and multiple-cause deaths and populations from the CDC WONDER Multiple Cause of Death databases: file D77 (1999 to 2020, bridged race) and file D157 (2018 to 2024, single race). National tables were requested through the WONDER API; state tables through the interactive request form, because the API does not allow grouping by geography. D77 is used to 2020 and D157 from 2021; the overlapping years agree cell for cell. WONDER suppresses counts of 1 to 9; suppressed cells are treated as zero, with an upper bound of 9, and are never recovered from totals. Requests were sent one at a time; the query times recorded in the responses were at least 2 s apart (median 17 s) in the July 2026 extraction and at least 31 s apart (median 33 s) in December 2026.

## Methods

Three definitions: C71.0 to C71.9; D43.0 to D43.2; and a broad definition combining C71, D33.0 to D33.2 and D43.0 to D43.2, which holds anatomical site constant and varies only behaviour. Rates are directly standardised to the 2000 US standard population (11 age groups) with Fay-Feuer gamma intervals. Trends are estimated by joinpoint regression implementing the algorithm of the NCI Joinpoint program in Python (weighted least squares on the log rate, up to four joinpoints, sequential permutation tests, AAPC). The implementation is checked against independently written code (`src/btmd/jpcheck.py`: exhaustive refit of all joinpoint locations, re-coded permutation test, AAPC identity, continuous joinpoints), and `results/tables/joinpoint_input.csv` gives the rates and standard errors for re-analysis with the NCI program. Sensitivity analyses use log-linear models with Newey-West standard errors and age-period count models. Within age bands, changes in the C71, D43.0 to D43.2 and D33.0 to D33.2 rates between 1999-2003 and 2020-2024 are compared, with the share of the uncertain-behaviour fall offset by a C71 rise (Poisson bootstrap intervals). Deaths leaving both behaviour blocks are examined with a series of records mentioning a brain code in any cause field, the underlying causes of records mentioning D43.0 to D43.2, and candidate destination codes, pooled over 1999-2003, 2010-2014 and 2020-2024. State analyses (1999 to 2020 pooled) use empirical Bayes shrinkage of the uncertain-behaviour share, sampling-error-corrected correlations, between-state dispersion on absolute and relative scales, and a Poisson replicate benchmark for quartile reclassification.

## Main results

- The uncertain-behaviour share of brain-coded deaths fell from 18.7% in 1999 to 7.5% in 2024; the age-standardised D43.0 to D43.2 rate fell from 1.05 to 0.34 per 100,000 (AAPC −4.25%), in every age band.
- The C71 rate went from 4.53 to 4.22 per 100,000 (AAPC −0.25%) and the broad rate from 5.62 to 4.58 (AAPC −0.80%). The ratio of the two fell by 0.52% per year.
- At 85 years or older the rise in the C71 rate offset 79% of the fall in the uncertain-behaviour rate, at 75 to 84 years 33%; below 75 years the C71 rate did not rise. Records mentioning any of the brain codes fell in parallel with the broad series.
- Candidate destination codes (G93.5-G93.6, G93.8-G93.9, D48.9) rose at older ages, mainly after 2010-2014. At 85 years or older their rise (2.79 per 100,000) exceeded the fall in the broad rate (1.48), so the direction of the true change in brain tumour mortality at these ages cannot be determined from death certificates.
- Across states the uncertain-behaviour share ranged from 5.0% to 22.6%. State uncertain-behaviour rates were not clearly associated with C71 rates (Spearman −0.20 (95% CI −0.49 to 0.10)); 19 of 51 jurisdictions changed quartile between definitions, against a median of 10 between independent Poisson replicates.

## Repository layout

```
queries/api/        WONDER API request documents, one XML file per national table
queries/form/       interactive-form parameters for the state tables
queries/proposed/   interactive-form requests specified but not yet run (state tables
                    for 1999-2009, 2010-2020 and 2018-2024)
scripts/            re-run requests, check totals, run the analysis
src/btmd/           parsing, standardisation, trend models, joinpoint, state analysis, figures
checks/             expected row counts and fingerprints for every request; totals only for tables without suppressed cells
```

## Reproducing the analysis

The reported results were produced with Python 3.13 (3.11 or later should work).

```
pip install -r requirements.txt

# 1. Retrieve the tables (one request at a time, 60 s apart by default)
python scripts/rerun_queries.py            # national tables via the API
python scripts/rerun_queries.py --form     # state tables via the request form

# 2. Confirm that the responses match those analysed
python scripts/check_totals.py

# 3. Produce results/results.json, results/tables/ and figures/
python scripts/run_all.py
```

Responses are written to `data/raw/` and are not distributed with the repository. If CDC revises a file, `check_totals.py` reports the affected requests. The form requests in `queries/proposed/` can be submitted with `python scripts/rerun_queries.py --form --proposed`. Figures use the Inter typeface if it is installed.

### How the request documents were validated

Each file in `queries/api/` is a complete request that is posted unchanged. It was built from the parameters echoed in the cached response, merged over the request-form defaults of the dataset (`queries/form_defaults_*.json`). The echo alone is not a valid request, and merged naively over the form defaults it returns a table for all causes of death, because the form puts the ICD-10 and year selectors in regular Finder mode, in which the service ignores the echoed `V_` selections without any message. `queries/wonder_request.py` therefore switches every restricted Finder to advanced mode. Rebuilt in this way, the requests for five tables of different structure from both files (D77 and D157) were sent again in December 2026 and returned tables identical cell for cell to the cached responses. `scripts/rerun_queries.py` sends one request at a time, 60 s apart by default (`--interval`, minimum 30 s). The requests added in December 2026 ask for zero and suppressed rows to be shown, so that true zeros can be told apart from suppressed cells.

Use of CDC WONDER data is subject to the CDC data use restrictions (https://wonder.cdc.gov/datause.html), which do not allow death counts of nine or fewer to be presented or published. Suppressed counts should not be derived either.

## Citation

See `CITATION.cff`.

## Licence

Code: MIT (see `LICENSE`).
