# Video script — Airbnb NYC Listings: EDA, Cleaning, Clustering, Anomaly Removal and AutoML

**Video:** Part 1, tabular dataset — `tabular-airbnb/airbnb_eda_automl.ipynb`
**Target length:** about 9–10 minutes. Plain spoken English; read naturally, don't rush the numbers.
**On screen:** the executed notebook, scrolling section by section as the narration goes.

---

## [0:00–0:45] Introduction

Hi, I'm Weihao Fu, and this is the first video for my CMPE-255 EDA assignment.
In this video I walk through the tabular dataset: Airbnb listings in New York
City. The goal is simple to say and a lot of work to do properly: explore the
data, clean it, find structure in it with clustering, remove anomalies, pick
the right features, and then predict the nightly price with AutoML — the
`autoviml` library.

Everything I show is in one executed notebook, `airbnb_eda_automl.ipynb`, and
every step has a markdown explanation, so you can follow along or re-run it
yourself. The data come from Inside Airbnb, the September 2026 snapshot for
New York City: just under 30,000 listings and 90 columns.

## [0:45–2:15] First look and EDA

Section 1 loads the file. Right away we see the shape: 29,918 rows, 90
columns. And the columns are a mix of everything — numbers like price and
number of bedrooms, categories like room type and neighbourhood, free text like
the listing name, latitude and longitude, and dates like last review. That mix
is exactly why this dataset was picked.

Section 2 is the exploratory analysis, and the first thing I look at is the
target itself: price. The distribution is heavily right-skewed. Most listings
sit between about 100 and 350 dollars a night, the median is around 180
dollars, but there is a long tail — a few listings go up to more than 30,000
dollars a night. That tells me two things already: I will probably want to
look at price on a log scale, and I will have to deal with extreme values
later.

Then I break price down by room type and by borough. Entire homes cost more
than private rooms, which cost more than shared rooms — no surprise there — and
Manhattan is the most expensive borough, then Brooklyn, then Queens. The
correlation heatmap shows what you would expect: price moves with the size of
the place — accommodates, bedrooms, beds — and with review scores.

Two more EDA plots matter. First, the map: a scatter of latitude and longitude
coloured by price, which shows the expensive listings clustering in Manhattan
and parts of Brooklyn. Second, the missing-value overview. This is where the
first real problem shows up: about 35 percent of listings have no price at
all. I come back to that in the cleaning section — it turns out to be
informative, not random.

## [2:15–4:15] Cleaning and preprocessing

Section 3 is the cleaning. First, price is stored as a string like
"164 dollars 55", so I strip the dollar sign and comma and convert it to a
number. Then I investigate the missing prices instead of just dropping them.
It turns out they are not random: 99.9 percent of the listings with zero days
of availability have no price, and the listings without a price average 18
reviews versus 42 for the ones with a price, and 69 available days versus 254.
So these are inactive or unbookable listings. That matters, because it means
the right thing is to drop them from modelling — the model describes the
active market — and the wrong thing would be to impute the target. I never
impute price.

I also drop 13 columns that are 100 percent empty in this snapshot. One of
them is `host_since`, which is a pity, because it means I cannot build a
host-age feature — the data simply is not there.

Then I engineer a few features: days since the last review, the age of the
listing, a flag for whether it has any reviews at all, the number of bathrooms
parsed out of the text field, and a count of amenities. For the remaining
missing values I use the median for numbers and the mode for categories, and
the notebook shows a before-and-after missing table so you can check that
nothing is left. I also encode the categorical variables and drop the
leakage columns — anything with the price already baked in, like the
price-quote fields and estimated revenue — plus raw dates, text, URLs and IDs.

After cleaning we have 19,406 listings with a price.

## [4:15–5:45] Clustering and anomalies

Section 4 is clustering. I run K-means on the scaled numeric features and I
try k from 2 to 8, looking at both the elbow curve and the silhouette score.
The answer is clearly k equals 2: the silhouette is 0.291, and for k equals 3
to 8 it drops to around 0.10 to 0.13. So the market splits into two groups.

Cluster 0 has about 3,100 listings: big places, 6.25 guests on average, 2.74
bedrooms, 84 percent entire homes, mean price about 597 dollars. Cluster 1
has about 16,300 listings: smaller places, 46 percent entire homes, mean
price about 256 dollars. So the two clusters are basically "large, expensive
entire homes" versus "everything else".

Section 5 is anomaly elimination. I use the IQR method on price: the first
quartile is about 104 dollars, the third is about 337, so the upper bound is
about 687 dollars. That removes 1,650 rows — 8.5 percent — and brings the
maximum price down from over 31,000 dollars to about 686. Then I run an
Isolation Forest, which removes 356 more rows. In total 2,006 rows, about 10
percent, are removed. The notebook shows a before-and-after histogram so you
can see the tail disappear. After this step we have 17,400 rows for modelling.

## [5:45–8:00] Feature selection and AutoML

Section 6 is feature selection. From 47 candidate features I use SelectKBest
with an F-test and keep the top 20: location, size, availability, reviews,
amenities, room type, borough, and property type.

Section 7 is the AutoML step, and this is where I want to explain two things
carefully, because they are easy to get wrong. First, the call itself: I split
the data 80/20 with a fixed random seed — 13,920 rows for training, 3,480 for
testing — and then call `Auto_ViML` with the training frame, the target name
`price`, and the test frame. There is no `test_size` argument in this version
of autoviml; you do the split yourself.

Second, the workarounds. This version of autoviml is from 2023 and the
environment is newer, so two things break. Pandas 3 stores text columns with a
`str` dtype that autoviml does not recognise as categorical — it crashes — so
before the call I cast every string column to `object` dtype. And I never pass
raw datetime columns to autoviml, because its datetime handling uses a pandas
feature that no longer exists; dates are engineered into numbers first. Both
workarounds are written out in the notebook.

The result: autoviml's best model is a weighted-average ensemble of five
regressors. On the test set it scores an RMSE of 95 dollars 61, an MAE of 65
dollars 75, and an R-squared of 0.568. The best single model it returns is a
LinearSVR, at RMSE 111 dollars 65 and R-squared 0.411. I recomputed all of
these metrics independently with scikit-learn from autoviml's own predictions,
so they are not just the numbers autoviml prints. For context, the test median
price is 163 dollars, so the best MAE is about 40 percent of the median price.

## [8:00–9:00] Conclusion

Section 8 wraps up. The market splits cleanly into large expensive homes and
smaller listings; the extreme prices are real but rare and had to go; and a
simple ensemble gets us to an R-squared of about 0.57 on nightly price — decent
for a first model, and honest about its limits.

The limits are worth stating: the model only describes listings that are
actually bookable, it knows nothing about photos, listing text, or demand
shocks like events and seasons, and the most expensive listings are still the
hardest to predict — you can see that in the actual-versus-predicted plot.

To reproduce this, clone the repo, put `listings.csv.gz` next to the
notebook, and run all cells. The next video does the same pipeline for a time
series — daily minimum temperatures in Melbourne. Thanks for watching.

---

## Part 2 addendum — Agentic EDA with ai-data-science-team [~1:45]

*Record this after the Part 1 sections, with the Part 2 notebook open:
`part2-agentic-eda/ai_data_science_team_eda.ipynb`. On screen: the executed
notebook, scrolling section by section.*

Part 2 of the assignment repeats the exploration with an AI agent instead of
by hand. The tool is `ai-data-science-team`, from slide 226 of the course
deck — an open-source library with an EDA Tools Agent. The agent is driven by
llama3.2, a small 3.2-billion-parameter model running locally through Ollama
on my own machine, so no cloud key and no data leaves the machine.

On screen is the run summary: 18 steps in about 19 minutes. The agent
described the dataset, explained it, visualized missing data, ran a
correlation funnel, and generated a Sweetviz report. The describe step agrees
with Part 1 exactly — 29,918 rows, 90 columns, price is a string with 10,512
values missing, and `instant_bookable` and `host_since` are completely empty.

Two things are worth showing honestly. First, the missing-data plots: the
agent called the tool four times and never returned the plots, so I called the
same tool directly — here is its matrix plot. The white stripes are the
thirteen fully empty columns, and the banded blocks are the review scores and
price quotes missing together, exactly as Part 1 found.

Second, the correlation funnel. It failed twice before it worked: the tool
needs complete rows, and one funnel column, `instant_bookable`, is 100 percent
missing, so dropping incomplete rows emptied the whole frame. The fix was to
drop that column, fill `reviews_per_month` with zero, and drop the remaining
incomplete rows — 19,406 priced rows down to 18,360. The real result, from the
saved table, not from the model's summary: listings in the highest price bin
tend to have longer minimum stays, correlation plus 0.39, and more guests,
plus 0.28, and longitude acts as a borough proxy. I am showing the table
because the model's own summary invented its numbers — 0.85, 0.78, 0.72 —
which appear nowhere in the tool output. That is the lesson of Part 2: the
tools are solid, the agent picks the right tool, but a small model's narration
has to be checked against the artifact every time.

The Sweetviz report is saved as a standalone HTML file, about 1.9 megabytes —
open it in a browser for the per-column distributions. And one boundary: this
agent does no modeling or clustering, so the autoviml ensemble from Part 1,
RMSE about 96 dollars, still stands on its own.
