import os
import pandas as pd

CONSTANT_HOURS = 12.0

here = os.path.dirname(os.path.abspath(__file__))
test = pd.read_csv(os.path.join(here, "test.csv") if os.path.exists(os.path.join(here, "test.csv")) else "test.csv")
out = pd.DataFrame({"project_id": test["project_id"], "hours_spent": CONSTANT_HOURS})
for p in dict.fromkeys([os.path.join(here, "predictions.csv"), "predictions.csv"]):
    out.to_csv(p, index=False)
print(f"wrote {len(out)} rows of {CONSTANT_HOURS}")
