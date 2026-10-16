"""Full-schema audit independent of modeling, preserving the source archive."""
import json
import time
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

start = time.perf_counter()
counts = Counter()
categories = Counter()
positive_categories = Counter()
lengths = Counter()
purchase_values = Counter()
examples = {'positive': [], 'unbadged': []}
schema = None
with zipfile.ZipFile('archive.zip') as z, z.open('amz_uk_processed_data.csv') as f:
    for d in pd.read_csv(f, chunksize=100000):
        if schema is None:
            schema = {c: str(t) for c, t in d.dtypes.items()}
        counts['rows'] += len(d)
        counts['positives'] += int(d.isBestSeller.sum())
        for c in ['asin','title','imgUrl','isBestSeller','categoryName']:
            counts[c+'_missing'] += int(d[c].isna().sum())
        counts['image_invalid_url'] += int((~d.imgUrl.fillna('').str.match(r'^https?://')).sum())
        titles = d.title.fillna('')
        lengths.update(titles.str.len().tolist())
        categories.update(d.categoryName.fillna('__missing__'))
        positive_categories.update(d.loc[d.isBestSeller, 'categoryName'].fillna('__missing__'))
        purchase_values.update(d.boughtInLastMonth.dropna().tolist())
        for name, label in [('positive', True), ('unbadged', False)]:
            if len(examples[name]) < 5:
                examples[name].extend(d.loc[d.isBestSeller == label, ['asin','title','categoryName']].head(5-len(examples[name])).to_dict('records'))

def quantiles(counter):
    values = np.array(sorted(counter), dtype=float)
    cumulative = np.cumsum([counter[v] for v in values])
    return {str(q):float(values[min(np.searchsorted(cumulative, q*cumulative[-1]),len(values)-1)]) for q in [0,.25,.5,.75,.9,.95,.99,1]}

result = {'schema':schema,'counts':dict(counts),'title_char_quantiles':quantiles(lengths),
          'purchase_value_counts':dict(sorted(purchase_values.items())), 'purchase_quantiles':quantiles(purchase_values),
          'categories':[{'name':c,'rows':n,'positives':positive_categories[c],'prevalence':positive_categories[c]/n} for c,n in categories.most_common()],
          'examples':examples,'seconds':time.perf_counter()-start,
          'purchase_warning':'Zeros are ambiguous; >0 values are reported counts, possibly rounded or censored. Snapshot reliability is unverified.'}
Path('results/source_audit.json').write_text(json.dumps(result,indent=2,ensure_ascii=False), encoding='utf-8')
print(json.dumps({k:result[k] for k in ['schema','counts','title_char_quantiles','purchase_quantiles','seconds']},indent=2))
