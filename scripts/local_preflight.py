"""Read-only preliminary resource and label audit, before experiment sizing."""
import hashlib
import json
import os
import time
import zipfile
from pathlib import Path

import pandas as pd

start = time.perf_counter()
rows = positives = purchase_positive = purchase_zero = purchase_missing = 0
categories = set()
with zipfile.ZipFile('archive.zip') as archive:
    with archive.open('amz_uk_processed_data.csv') as stream:
        for chunk in pd.read_csv(stream, usecols=['isBestSeller', 'categoryName', 'boughtInLastMonth'], chunksize=200_000):
            rows += len(chunk)
            positives += int(chunk.isBestSeller.sum())
            categories.update(chunk.categoryName.dropna().unique())
            purchase_positive += int((chunk.boughtInLastMonth > 0).sum())
            purchase_zero += int((chunk.boughtInLastMonth == 0).sum())
            purchase_missing += int(chunk.boughtInLastMonth.isna().sum())
result = dict(rows=rows, positives=positives, prevalence=positives/rows,
              categories=len(categories), purchase_positive=purchase_positive,
              purchase_zero=purchase_zero, purchase_missing=purchase_missing,
              seconds=time.perf_counter()-start, logical_cpus=os.cpu_count())
Path('results').mkdir(exist_ok=True)
Path('results/preliminary_audit.json').write_text(json.dumps(result, indent=2))
print(json.dumps(result, indent=2))
