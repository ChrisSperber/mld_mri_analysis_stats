"""Visualise the distribution of tract-wise ODI values.

Each point represents one subject-session observation.
The plot is intended to visualise extreme ODI values and support the search for strategies handling
the issue. Running the script is not required for the main analysis pipeline to run.

Requirements:
- b_extract_tract_measures.py ran
"""

# %%

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from mld_mri_stats.config import NOT_AVAILABLE
from mld_mri_stats.utils import Cols

SCRIPT_PATH = Path(__file__)
FEATURES_PATH = SCRIPT_PATH.with_name("b_extract_tract_measures.csv")
FIGURE_PATH = SCRIPT_PATH.with_suffix(".png")

# %%
# Load tract-wise features

df = pd.read_csv(
    FEATURES_PATH,
    sep=";",
    na_values=[NOT_AVAILABLE],
    dtype={
        Cols.SUBJECT_ID: str,
        Cols.SESSION_ID: str,
    },
)

tract_order = df["Tract"].unique().tolist()

# %%
# Plot ODI distributions

fig, ax = plt.subplots(figsize=(10, 8))

sns.stripplot(
    data=df,
    x="ODI",
    y="Tract",
    order=tract_order,
    jitter=0.2,
    size=4,
    alpha=0.65,
    ax=ax,
)

ax.set_xlim(0, 1)
ax.set_xticks([i / 10 for i in range(11)])
ax.set_xlabel("Median ODI")
ax.set_ylabel("")
ax.grid(axis="x", alpha=0.3)
ax.set_axisbelow(True)

fig.tight_layout()
fig.savefig(FIGURE_PATH, dpi=300)
plt.show()

# %%
