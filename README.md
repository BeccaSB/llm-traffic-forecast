# Forecasting LLM traffic with uncertainty, and what it means for scaling

Rebecca Sherwood, beccabailey@outlook.com

**Question:** if an autoscaler provisions for the upper end of a forecast range,
does it do better than one forecast plus a tuned safety buffer?

A small pilot that extends my MSIT capstone (Prophet-based predictive
auto-scaling on simulated data) to a real LLM workload.

## Result

Forecasting total tokens per minute, 5 minutes ahead, tested on 15-16 May 2024:

| Model | MAPE | Actual value inside the "90%" range |
|---|---|---|
| Last observed value | 12.8% | no range |
| Linear quantile regression | 10.7% | 88.8% |
| Prophet (refitted daily) | 19.5% | 99.7% (far too wide) |

Replica-hours needed for the **same** overload on the test days:

| Policy | 3% overload | 5% overload |
|---|---|---|
| Last value + buffer | 1940 | 1850 |
| Quantile median + buffer | 1804 | 1754 |
| Prophet + buffer | 1799 | 1747 |
| **Quantile upper bound** | **1751** | **1700** |

Using the range saved about **3% replica-hours** over a buffer on the same model,
on both test days. That is a small gain from two days of one workload, not proof
that it holds in general.

![Cost against overload](results/tradeoff.png)

When settings are picked on 14 May and then applied to the test days, the
Prophet result depends on the machine: on Windows it picked a 15% buffer (3.9%
overload), on Linux a 10% buffer (8.7%, missing the 5% target). Prophet's numbers
differ slightly between the two, so treat its tuned setting as unstable.
The other policies stayed under the target.

## Run it (Python 3.13)

    pip install -r requirements.txt
    python src/download.py     # about 700 MB, once
    python src/evaluate.py     # writes results/
    streamlit run app.py
    pytest

## Method

- Days 1-4 (10-13 May) train, day 5 tunes buffer and quantile, days 6-7 test.
- The quantile model uses recent lags, a 15-minute mean and spread, and time of day.
- One replica handles a tenth of the median training-period tokens per minute.

## Limits

- **Replica-hours and overload minutes are simple stand-ins for energy and
  latency.** No energy or latency is measured.
- Replica capacity is assumed, and input and output tokens count the same,
  although their serving costs differ.
- A replica count applies exactly when planned: no cooldown, failed starts or queue.
- One service (code), one week, only two test days, no confidence intervals.
- The same-overload table is read from test results, so it compares policies but
  is not a setting that could have been chosen in advance.
- Prophet forecasts a whole day ahead and ignores recent minutes, so it is not a
  like-for-like model comparison.

## Data

Azure LLM inference trace 2024 (code), from the
[Azure Public Dataset](https://github.com/Azure/AzurePublicDataset), licensed CC-BY.
Described in Stojkovic et al., *DynamoLLM*, HPCA 2025. The raw data is not included.
