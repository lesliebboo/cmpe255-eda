# Video script — Melbourne Daily Minimum Temperatures: EDA, Cleaning, Clustering, Anomaly Removal and AutoML

**Video:** Part 1, time series dataset — `timeseries-melbourne-temp/melbourne_temp_eda_automl.ipynb`
**Target length:** about 9–10 minutes. Plain spoken English; read naturally, don't rush the numbers.
**On screen:** the executed notebook, scrolling section by section as the narration goes.

---

## [0:00–0:45] Introduction

Hi, I'm Weihao Fu, and this is the second video for my CMPE-255 EDA
assignment. The first video covered the tabular dataset, Airbnb listings in New
York. This one does the same pipeline — EDA, cleaning, clustering, anomaly
removal, feature selection, and AutoML with `autoviml` — but for a time series:
daily minimum temperatures in Melbourne, Australia, from 1981 to 1990.

The task here is to predict tomorrow's minimum temperature from information
available today. The notebook is `melbourne_temp_eda_automl.ipynb`, fully
executed, with a markdown explanation at every step. The data are the classic
`daily-min-temperatures.csv`: 3,650 rows, two columns, date and temperature.

## [0:45–2:15] First look and EDA

Section 1 loads the file, parses the dates, and sets a datetime index. The
shape is 3,650 rows, the range is the 1st of January 1981 to the 31st of
December 1990, and there are no missing values. So far, so clean — but the
cleaning section will still find something, which is why you always check.

Section 2 is the exploratory analysis. The time series plot is the first
thing to look at: ten years of daily minima, and you can immediately see the
seasonal cycle — warm summers, cool winters — with a lot of day-to-day noise
on top. Melbourne is in the southern hemisphere, so summer is December to
February and winter is June to August.

The monthly bar charts make the seasonality precise: the coldest months
average around 8 degrees, the warmest around 14. The boxplots by month show
the same thing plus the spread — winter is not just colder, it is also more
variable. The distribution of temperature overall is roughly bell-shaped with
a mean near 11 degrees.

Then I look at persistence, which is the key question for forecasting: how
much does today tell you about tomorrow? The lag-1 autocorrelation is 0.775,
which is high — a warm night is usually followed by another warm night. The
lag scatter plots confirm it: the cloud of points hugs the diagonal for lag 1
and loosens as the lag grows. So lag features are going to be the backbone of
this model.

## [2:15–3:45] Cleaning and preprocessing

Section 3 is cleaning, and there are two things worth explaining. First, I
check the calendar: is it really one row per day, no duplicates, no gaps? The
answer is almost — two dates are missing from the file entirely, the 31st of
December 1984 and the 31st of December 1988. So I reindex to a full daily
calendar, which gives 3,652 rows, and fill those two missing days by linear
interpolation in time. Every observed value is untouched; only the two gaps
are filled.

Second, the features. I build lag features — temperature 1, 2, 3, 7 and 14 days
ago — and 7-day and 30-day rolling means. The important detail is that the
rolling means are computed on the series shifted by one day, so no future
information leaks into the target. The target itself is defined as the
temperature of the next day, and the rows that have no target are dropped.
That leaves a modelling frame of 3,621 rows.

I also add calendar features: year, month, day of year, and season. Those let
the model use the seasonal cycle directly.

## [3:45–5:30] Clustering and anomalies

Section 4 is clustering. Here I cluster months, not days: each month is
described by its mean, minimum, maximum and standard deviation of temperature,
and I run K-means on those monthly profiles. I try k from 2 to 8 with the elbow
curve and silhouette scores. The elbow bends at k equals 3, and the silhouette
is 0.405 — the second-highest after k equals 2, but k equals 2 would only split
warm versus cold, which tells us nothing new. So k equals 3.

The three clusters are easy to interpret: 58 cold winter months averaging 8.42
degrees; 23 hot, variable months averaging 14 degrees with a maximum of almost
22; and 39 mild-warm months averaging 13.69 degrees. In other words, the
clustering recovers the seasons from the data itself.

Section 5 is anomaly elimination. I use the IQR method on temperature: the
fences come out at minus 0.25 and 22.55 degrees. That flags 13 values, all hot
days in January, February, November and December. Here I make a deliberate
choice: I remove zero rows and instead winsorize — cap — those 13 values at
22.55 degrees. They are real heat days, not sensor errors, so deleting them
would throw away information. And the cold end needs the opposite care: winter
minima near zero degrees look extreme, but they are real Melbourne winter
values, so they stay. A rolling-median residual check flagged 41 days, but
those are genuine weather swings, and they were not removed either. The net
effect on the mean is tiny: 11.180 degrees before, 11.174 after.

## [5:30–8:00] Feature selection and AutoML

Section 6 is feature selection. I use SelectKBest with an F-test, fitted on
the training data only, and keep the top six features plus the seasonal
context: the temperature itself, the 30-day and 7-day rolling means, lags 1, 2
and 3, month, season, and day of year. autoviml's own selection then keeps
five of those: temperature, the 30-day rolling mean, day of year, season, and
month.

Section 7 is the AutoML step, and the one thing I have to stress is the
split. For time series you must not shuffle. I train on 1981 through 1988 —
2,892 rows — and test on 1989 and 1990 — 729 rows. A random split would leak
the future into the training set and give you a flattering, meaningless score.
I pass the training frame, the target name, and the test frame to `Auto_ViML`
— again, there is no `test_size` argument in this version, you do the split
yourself. I also pass only numeric features, so the pandas-3 string-dtype
problem from the Airbnb video does not arise here, and raw datetimes are never
passed in.

The result: the best model is a LinearSVR. On the 1989–1990 test set it scores
an RMSE of 2.231 degrees, an MAE of 1.756 degrees, and an R-squared of 0.705.
I recomputed those metrics independently with scikit-learn from autoviml's own
predictions.

And I compare against the dumbest possible baseline, which is the honest thing
to do with a time series: persistence — predict that tomorrow equals today.
That baseline scores an RMSE of 2.483 degrees. So the model beats persistence
by about 10 percent on RMSE. That is a real improvement, but it also shows how
much of the signal is just persistence — the lag-1 autocorrelation of 0.775
we saw in the EDA.

## [8:00–9:00] Conclusion

Section 8 wraps up. The temperature series is strongly seasonal and strongly
persistent; months cluster into three regimes that match the seasons; the only
anomalies are real heat days, which were capped rather than deleted; and a
linear model on lags and rolling means beats persistence by about 10 percent,
with an R-squared of about 0.70 on the last two years.

The limits: this is a purely statistical model on one station's daily minima.
It cannot anticipate weather fronts or extremes beyond what past temperatures
imply, and the winsorized heat values slightly understate the hottest days.

To reproduce this, clone the repo, put `daily-min-temperatures.csv` next to
the notebook, and run all cells. Both Part 1 notebooks are now done, and the
next step is Part 2 — exploratory analysis with agentic data-analysis tools.
Thanks for watching.

---

## Part 2 addendum — Agentic EDA with ai-data-science-team [~1:30]

*Record this after the Part 1 sections, with the Part 2 notebook open:
`part2-agentic-eda/ai_data_science_team_eda.ipynb`. On screen: the executed
notebook, scrolling section by section.*

Part 2 runs the same agent as the Airbnb video — `ai-data-science-team` from
slide 226 of the course deck, driven by llama3.2 running locally through
Ollama — on the Melbourne temperature series. And this is the video where the
agent's limits show up most clearly, so I will show them plainly.

The describe step agrees with Part 1 exactly: 3,650 days, mean 11.18 degrees,
standard deviation 4.07, range zero to 26.3. The explain step says there are no
missing values, zero percent in both columns — and that is true at the cell
level. But it is the agent's key miss: Part 1 found two missing calendar
dates, December 31st 1984 and December 31st 1988. Those days simply have no
row, so no describe or missing-data tool can see them. Only checking the date
index for gaps finds them, and the agent never does that.

The missing-data matrix on screen makes the same point visually: both columns
are solid from row 1 to row 3,650, zero white gaps. The plot is correct — and
it still cannot show a missing row.

Then the correlation funnel. It ran fine and produced a plot, but the plot is
3,654 rows of noise: the tool splits the Date column into one bin per day,
and every single day correlates about plus or minus 0.03 with temperature,
which means nothing. The only real bars are the temperature bins themselves.
For a two-column time series, a funnel is the wrong tool, and I am saying so
instead of reading out a result. The model's own summary, by the way, reports
the same invented numbers as the Airbnb run — 0.85, 0.78, 0.72 — which are
nowhere in the tool output. Do not quote them; read the saved table.

The Sweetviz report is saved as a standalone HTML file, about 579 kilobytes.
The conclusion for this dataset: the agent adds nothing beyond the describe
table. All the time-series work — the lags, the rolling means, the three
monthly clusters, the LinearSVR at RMSE 2.23 degrees — is Part 1, done by
hand, and Part 2 confirms why: some structure only shows up when you reason
about the index, not the cells.
