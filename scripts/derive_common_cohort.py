"""Derive a nested label-independent cohort from the frozen full-family manifest."""
import json
import shutil
import sys
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from bestseller_discovery.data import stable_sample_family

source = Path('artifacts')
dest = source / 'common'
dest.mkdir(exist_ok=True)
fraction = 0.02
seed = 42
audit = json.loads((source / 'prepare_audit.json').read_text(encoding='utf-8'))
frames = []
for batch in pq.ParquetFile(source / 'subset.parquet').iter_batches():
    frame = batch.to_pandas()
    choices = {family:stable_sample_family(family, seed, fraction) for family in frame.family_id.unique()}
    frame = frame.loc[frame.family_id.map(choices)].copy()
    frame['selected'] = True
    frames.append(frame)
subset = pd.concat(frames, ignore_index=True)
subset.to_parquet(dest / 'subset.parquet', index=False)
purchases = pd.read_parquet(source / 'purchase_subset.parquet')
purchases.loc[purchases.asin.isin(subset.asin)].to_parquet(dest / 'purchase_subset.parquet', index=False)
audit.update(sample_fraction=fraction, sampled_rows=len(subset), sampled_positive_rows=int(subset.label.sum()),
             sampled_negative_rows=int((subset.label==0).sum()), sampled_positive_prevalence=float(subset.label.mean()),
             sampled_families=int(subset.family_id.nunique()), derived_from_frozen_manifest=str(source / 'full_manifest.parquet'))
audit['files']['subset'] = str(dest / 'subset.parquet')
audit['files']['purchase'] = str(dest / 'purchase_subset.parquet')
(dest / 'prepare_audit.json').write_text(json.dumps(audit,indent=2), encoding='utf-8')
shutil.copyfile(source / 'group_rules.json', dest / 'group_rules.json')
print(subset.groupby('split').label.agg(['count','sum','mean']).to_string())
