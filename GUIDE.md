# Step by step

Do one step at a time. Each ends with a check.

## 1. Set up (Python 3.13)

Unzip, open a terminal in the folder, then:

    python -m venv .venv
    source .venv/bin/activate        # Windows: .venv\Scripts\activate
    pip install -r requirements.txt
    pytest

Check: 5 tests pass.

## 2. Load the data (src/download.py)

    python src/download.py

Check: 10080 minutes, 0 missing, 16803695 requests.
Understand: why keep a missing minute as a gap instead of filling in zero?

## 3. Forecast (src/forecast.py)

    python src/evaluate.py

Check: the first table matches the README.
Understand: what does `shift(horizon + k)` prevent?

## 4. Check the ranges (results/calibration.csv)

Compare `quantile` with `share_below_pct`. The 0.9 row should be near 90.
Understand: why can coverage be right overall but wrong at busy times?

## 5. Simulate scaling (src/scaling.py)

`results/chosen.csv` uses settings picked before the test days.
`results/matched.csv` compares policies at equal overload.
Understand: why is comparing cost at different overload levels unfair?

## 6. Dashboard (the capstone link)

    streamlit run app.py

Check: raising the quantile raises replica-hours and lowers overload.

## 7. Publish

    git init -b main
    git add .
    git commit -m "LLM traffic forecasting pilot"

Create an empty GitHub repository, then follow its lines for pushing an existing
repository. Check: the Actions tab shows a green run.

## 8. Make it yours

Change one thing, predict the result, then run it. Note both in the README.

- Break coverage down into busy and quiet minutes (a good first change).
- `python src/evaluate.py --horizon 1 --out results_h1`
- Try the conversation trace from the same release.

## Later

- Release or deployment metadata as a model input (your CI/CD idea). This trace
  has none, so it needs another data source.
- LSTM or ARIMA comparison, then a Kubernetes demo.
