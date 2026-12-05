"""
ISM2411 Capstone — Marketing Campaign Results Analysis
Author: Lojien Abdellatif
Date:   December 6th 2026

Business Questions:
  1. How much do November and December change spending and results, and is the holiday season actually more efficient?
  2. Is the TV budget worth spending that much on? How much does it contribute to the overall sales?
  3. What is the best campaign type per channel, and does the campaign type matter more than just the channel we pick?

AI Disclosure: I Used Claude to help with code
structure, debugging, and explaining pandas, as well as writing syntax and generating repetative code that I explained to it. I chose the questions and
wrote my own interpretation of the findings, as well as checking the AI for mistakes or things I wanted to change.
"""

import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

DATA_FILE = "data/capstone_marketing.csv"
os.makedirs("charts", exist_ok=True)
df = pd.read_csv(DATA_FILE)
print("Raw shape:", df.shape)
print(df.head())
df.info()
print(df.isnull().sum())

# ── 2. CLEAN ──────────────────────────────────────────────────
# clean up the data in the csv file.

# Standardize column names
# Reason: "Campaign Type" -> "campaign_type" so we can type df["campaign_type"] without mistakes, and so we can use the column names in code without spaces
df.columns = df.columns.str.lower().str.replace(" ", "_")

# Parse dates in three known formats, one at a time
# Reason: the column mixes 2025-01-05, 01/05/2025 (month first, verified against
# neighboring rows), and "January 8 2025"
raw_dates = df["date"]
parsed_dates = pd.to_datetime(raw_dates, format="%Y-%m-%d", errors="coerce")
parsed_dates = parsed_dates.fillna(pd.to_datetime(raw_dates, format="%m/%d/%Y", errors="coerce"))
parsed_dates = parsed_dates.fillna(pd.to_datetime(raw_dates, format="%B %d %Y", errors="coerce"))
df["date"] = parsed_dates

# Drop rows with no usable date (blank, TBD, pending, unknown, 00/00/0000)
# Reason: the holiday question needs the month, and a guessed date would corrupt it
rows_before = len(df)
df = df.dropna(subset=["date"])
print("Rows dropped for bad/missing date:", rows_before - len(df))

# Convert spend and revenue from text like "$1,575.60" to numbers
# Reason: pandas can't add or divide strings, so ROAS would not work without the conversion
for money_col in ["spend", "revenue"]:
    df[money_col] = df[money_col].str.replace("$", "", regex=False)
    df[money_col] = df[money_col].str.replace(",", "", regex=False).astype(float)

# NOTE: negative revenue rows are kept, not dropped
# Reason: the data dictionary says negative = refunds beat sales that day.
# That is real money lost that I need to show, and deleting it would make every channel look better than it is.

# Fix channel typos: trim spaces, lowercase, fix misspellings, then Title Case
# Reason: "paid serch", "Socail Media", "EMAIL" and " Email" would each show up
# as their own channel and split the real totals
df["channel"] = df["channel"].str.strip().str.lower()
df["channel"] = df["channel"].replace({"paid serch": "paid search", "socail media": "social media"})
df["channel"] = df["channel"].str.title()

# Fill missing region with "Unknown"
# Reason: region isn't in our questions, so we keep the rows instead of losing spend/revenue
df["region"] = df["region"].fillna("Unknown")

# Remove duplicates (after standardizing, so typo-variants of the same row are caught)
# Reason: duplicate rows double-count spend and revenue
df = df.drop_duplicates()

# Replace the 9999 placeholder in conversions with missing
# Reason: 9999 conversions on ~1,000-3,000 clicks is impossible, it's a typed placeholder
df.loc[df["conversions"] == 9999, "conversions"] = pd.NA
df["conversions"] = df["conversions"].astype(float)

# Fill missing conversions with the median for that channel
# Reason: only ~2% of rows, and channels differ hugely (Email ~100s, Display ~10s),
# so one overall median would be unfair
df["conversions"] = df["conversions"].fillna(
    df.groupby("channel")["conversions"].transform("median")
)

print("Clean shape:", df.shape)
print(df["channel"].value_counts())   # should show exactly 6 channels
print(df.isnull().sum())              # should be all zeros

# ── 3. DERIVED COLUMNS ────────────────────────────────────────
# Month number for the question about black friday (Q1)
df["month"] = df["date"].dt.month

# Label each row as holiday season (Nov-Dec) or the rest of the year
# Reason: Q1 compares holiday months against a normal month
df["season"] = df["month"].apply(lambda m: "Holiday (Nov-Dec)" if m >= 11 else "Rest of Year")

# Profit = revenue minus ad spend, in dollars
# Reason: ROAS is a ratio; profit shows the actual cash won or lost (used for TV in Q2)
df["profit"] = df["revenue"] - df["spend"]

# NOTE: i did not make a per-row ROAS or conversion-rate column.
# Reason: averaging row-level ratios gives small days the same weight as huge days.
# Correct way: sum revenue and spend first, then divide (done in each question below).

# ── 4. DESCRIPTIVE SUMMARY ───────────────────────────────────
print("Descriptive stats (clean):")
print(df.describe())

# Totals and ROAS by channel (ROAS = total revenue / total spend)
channel_summary = df.groupby("channel")[["spend", "revenue", "profit"]].sum()
channel_summary["roas"] = channel_summary["revenue"] / channel_summary["spend"]
print("\nChannel summary (sorted by ROAS):")
print(channel_summary.sort_values("roas", ascending=False).round(2))

# ── 5. BUSINESS QUESTION 1 ────────────────────────────────────
# Q1:  How much do November and December change spending and results, and is the holiday season actually more efficient?

# Total spend and revenue per month, then ROAS = total revenue / total spend
monthly = df.groupby("month")[["spend", "revenue"]].sum()
monthly["roas"] = monthly["revenue"] / monthly["spend"]
print("Monthly totals and ROAS:")
print(monthly.round(2))

# Compare the average holiday month (Nov-Dec) to the average normal month (Jan-Oct)
# Reason: comparing 2 holiday months to 10 normal months in raw totals would be unfair
normal_months = monthly.loc[1:10]
holiday_months = monthly.loc[[11, 12]]
spend_lift = holiday_months["spend"].mean() / normal_months["spend"].mean()
revenue_lift = holiday_months["revenue"].mean() / normal_months["revenue"].mean()
normal_roas = normal_months["revenue"].sum() / normal_months["spend"].sum()
holiday_roas = holiday_months["revenue"].sum() / holiday_months["spend"].sum()
print(f"Holiday spend is {spend_lift:.2f}x a normal month")
print(f"Holiday revenue is {revenue_lift:.2f}x a normal month")
print(f"ROAS: {normal_roas:.2f} (Jan-Oct) vs {holiday_roas:.2f} (Nov-Dec)")

# Chart: two line charts side by side (line = best chart type for change over time)
month_labels = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

# Left: spend and revenue in millions of dollars
ax1.plot(month_labels, monthly["spend"] / 1e6, marker="o", color="#c8979d", linewidth=2, label="Ad spend")
ax1.plot(month_labels, monthly["revenue"] / 1e6, marker="o", color="#b3daea", linewidth=2, label="Revenue")
ax1.axvspan(9.5, 11.5, color="gold", alpha=0.2, label="Holiday season")
ax1.set_title("Holiday months roughly double both spend and revenue")
ax1.set_xlabel("Month (2025)")
ax1.set_ylabel("Total dollars (millions USD)")
ax1.legend()

# Right: ROAS per month with a break-even line at 1.0
ax2.plot(month_labels, monthly["roas"], marker="o", color="#e3a4f4", linewidth=2)
ax2.axhline(1, color="red", linestyle="--", linewidth=1)
ax2.text(0, 1.02, "Break-even (ROAS = 1.0)", color="red", fontsize=9)
ax2.axvspan(9.5, 11.5, color="gold", alpha=0.2)
ax2.set_title("...but efficiency (ROAS) barely changes")
ax2.set_xlabel("Month (2025)")
ax2.set_ylabel("ROAS (revenue per $1 of ad spend)")
ax2.set_ylim(0, 2)

plt.tight_layout()
plt.savefig("charts/q1_holiday_lift.png", dpi=150)
plt.show()

# Finding: An average holiday month has 2.14x the spend and 2.20x the revenue of a
# regular month, but ROAS only moves from 1.41 to 1.46, so the holidays scale
# results up without making each dollar work much harder.
#the holiday season is a proportionally a scale up, the holidays are a safe time to spend this much on ads but its not a bargain. However, November beats December in revenue, so a reccomendation would be to shift some of the December budget to November so we can maximize revenue and clicks.

# ── 6. BUSINESS QUESTION 2 ────────────────────────────────────
# Q2: Is the TV budget worth spending that much on? How much does it contribute to the overall sales?

# Totals per channel, plus each channel's share of company spend and revenue
channel_summary = df.groupby("channel")[["spend", "revenue", "profit"]].sum()
channel_summary["roas"] = channel_summary["revenue"] / channel_summary["spend"]
channel_summary["spend_share"] = channel_summary["spend"] / channel_summary["spend"].sum() * 100
channel_summary["revenue_share"] = channel_summary["revenue"] / channel_summary["revenue"].sum() * 100
channel_summary = channel_summary.sort_values("roas", ascending=False)
print("Channel summary:")
print(channel_summary.round(2))

# What share of TV campaign-days actually made a profit?
tv_days = df[df["channel"] == "Television"]
share_profitable = (tv_days["profit"] > 0).mean() * 100
print(f"Only {share_profitable:.1f}% of Television campaign-days were profitable")

# Chart: left = ROAS per channel (bar, TV highlighted red), right = share of spend vs revenue
bar_colors = ["#dd82db" if ch == "Television" else "#8b2fa2" for ch in channel_summary.index]
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

# Left: horizontal bars sorted by ROAS, red dashed line = break-even
ax1.barh(channel_summary.index, channel_summary["roas"], color=bar_colors)
ax1.invert_yaxis()   # best channel on top
ax1.axvline(1, color="red", linestyle="--", linewidth=1)
ax1.set_title("Television returns about 54 cents per $1 spent")
ax1.set_xlabel("ROAS (revenue per $1 of ad spend)")
ax1.set_ylabel("Channel")
for i, v in enumerate(channel_summary["roas"]):
    ax1.text(v + 0.1, i, f"{v:.2f}", va="center", fontsize=9)

# Right: side by side bars of budget share vs revenue share
x = range(len(channel_summary))
width = 0.4
ax2.bar([i - width / 2 for i in x], channel_summary["spend_share"], width, color="#ffbce4", label="Share of ad spend")
ax2.bar([i + width / 2 for i in x], channel_summary["revenue_share"], width, color="#a7f0e2", label="Share of revenue")
ax2.set_xticks(list(x))
ax2.set_xticklabels(channel_summary.index, rotation=30, ha="right")
ax2.set_title("Television: 54% of the budget, 20% of the revenue")
ax2.set_xlabel("Channel")
ax2.set_ylabel("Share of company total (%)")
ax2.legend()

plt.tight_layout()
plt.savefig("charts/q2_tv_worth.png", dpi=150)
plt.show()

#Findings: According to the data, only 8.9% of Television campaign-days were profitable, and Television has the lowest ROAS of all channels at 0.54. It also has the highest spend share at 54% but only contributes 20% of the revenue. This suggests that the TV budget is not worth spending that much on, as it is not contributing significantly to overall sales and is not efficient compared to other channels.
# My reccomendation is not to completely cut TV budgest, but I would reccomend that we gradually focus the ad spend on 1) Email and 2) Paid Search , since they both have high ROAS with Email at 10.03 ROAS and Paid search at 4.13 ROAS, but not to move it all suddenly so we can keep our budget balanced and see if ROAS holds. 
# And combined, Email and Paid Search make up 56.27% of revenue share, which is a significant enough amount to shift our ad spend budget there. 

# ── 7. BUSINESS QUESTION 3 ────────────────────────────────────
# Q3: What is the best campaign type per channel, and does the campaign type matter more than just the channel we pick?

# re-did display order so the charts read best to worst
channel_order = ["Email", "Paid Search", "Social Media", "Display", "Influencer", "Television"]
type_order = ["Retargeting", "Product Launch", "Promotion", "Awareness"]

# Sum first, then divide, for each channel + campaign type pair
# Reason: so that big days aren't averaged with small days
pair = df.groupby(["channel", "campaign_type"])[["spend", "revenue", "clicks", "conversions"]].sum()
pair["roas"] = pair["revenue"] / pair["spend"]
pair["conversion_rate"] = pair["conversions"] / pair["clicks"] * 100   # % of clicks that buy
roas_grid = pair["roas"].unstack().loc[channel_order, type_order]
conv_grid = pair["conversion_rate"].unstack().loc[channel_order, type_order]
print("ROAS by channel and campaign type:")
print(roas_grid.round(2))
print("Conversion rate (%) by channel and campaign type:")
print(conv_grid.round(2))

# Does channel or campaign type matter more? Compare best-to-worst gaps.
channel_roas = df.groupby("channel")[["spend", "revenue"]].sum()
channel_roas = channel_roas["revenue"] / channel_roas["spend"]
type_roas = df.groupby("campaign_type")[["spend", "revenue"]].sum()
type_roas = type_roas["revenue"] / type_roas["spend"]
print(f"ROAS gap across channels: {channel_roas.max() / channel_roas.min():.1f}x")
print(f"ROAS gap across campaign types: {type_roas.max() / type_roas.min():.1f}x")

# Chart: small multiples, one bar chart per channel (best chart for comparing
# categories). Each panel has its own y-axis so Email's big numbers don't
# squash Television's small ones.
fig, axes = plt.subplots(2, 3, figsize=(14, 8))
bar_colors = ["#58aed2", "#f1b850", "#fa8ce6", "#9a8fff"]   # Retargeting highlighted in blue

for ax, channel in zip(axes.flatten(), channel_order):
    values = roas_grid.loc[channel]
    bars = ax.bar(type_order, values, color=bar_colors)
    ax.axhline(1, color="red", linestyle="--", linewidth=1)   # break-even line
    ax.set_title(channel, fontsize=12, fontweight="bold")
    ax.set_ylabel("ROAS (revenue per dollar spent)", fontsize=8)
    ax.set_ylim(0, values.max() * 1.18)   # headroom for the value labels
    ax.set_xticks(range(len(type_order)))
    ax.set_xticklabels(["Retargeting", "Product Launch", "Promotion", "Awareness"], fontsize=7.5)
    # White box behind each label so the red line doesn't cut through the number
    for bar, v in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, v + values.max() * 0.02, f"{v:.2f}",
                ha="center", fontsize=9, bbox=dict(facecolor="white", edgecolor="none", pad=1))

fig.suptitle("Retargeting (blue) is the best campaign type in all 6 channels\n"
             "Red dashed line = break-even (ROAS 1.0). Each chart has its own scale.", fontsize=13)
plt.tight_layout(rect=[0, 0, 1, 0.94])
plt.savefig("charts/q3_campaign_type.png", dpi=150)
plt.show()

# Findings: I found that Retargeting (which is basically calling people back to your products after they have already interacted with it)
# is the best campaign type in all 6 channels, and that the ROAS gap across channels is 18.6x, while the ROAS gap across campaign types is only 3.7x. This suggests that the channel you pick matters more than the campaign type you pick, but Retargeting is a consistently strong choice across all channels. My recommendation would be to focus on Retargeting campaigns, especially in high-performing channels like Email and Paid Search, to maximize efficiency and returns on ad spend.
# these findings also support the fact that TV still has the lowest ROAS, howver if we focus on retargeting campaigns in the TV channel, I think we could increase our ROAS and make our ad spend effecient. I would recommend that we test retargeting campaigns in the TV channel to see if we can improve its performance, while still focusing on high-performing channels like Email and Paid Search for our main ad spend.


# ── 8. SAVE CLEAN DATA ────────────────────────────────────────
df.to_csv("data/clean_data.csv", index=False)
print("Data cleaning, visualizations, and analysis complete. Clean data saved to data/clean_data.csv")
