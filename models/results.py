import pandas as pd

from models.logestic import lr_results
from models.randomforest import rf_results
from models.xgboost import xgb_results

results_df = pd.DataFrame([
    lr_results,
    rf_results,
    xgb_results
])

print("\nMODEL COMPARISON\n")
print(results_df)

winner = results_df.loc[
    results_df["F1 Score"].idxmax()
]

print("\nBEST MODEL\n")
print(winner)