"""Create a tiny SYNTHETIC integration fixture; its metrics have no scientific meaning."""
import csv
import hashlib
import io
import json
import zipfile
from pathlib import Path

root = Path('artifacts/smoke')
root.mkdir(parents=True, exist_ok=True)
stream = io.StringIO(newline='')
writer = csv.DictWriter(stream, fieldnames=['asin','title','imgUrl','isBestSeller','boughtInLastMonth','categoryName'])
writer.writeheader()
for family in range(160):
    token = hashlib.sha256(f'fixture-{family}'.encode()).hexdigest()[:12]
    category = 'Fixture kitchen' if family % 2 else 'Fixture outdoor'
    for variant in range(2):
        writer.writerow({'asin':f'S{family:07d}{variant:02d}',
                         'title':f'Orion {token} portable {category} accessory collection '+('blue small' if variant else 'red large'),
                         'imgUrl':'', 'isBestSeller':str(family % 4 == 0),
                         'boughtInLastMonth':'', 'categoryName':category})
with zipfile.ZipFile(root / 'source.zip', 'w', compression=zipfile.ZIP_DEFLATED) as archive:
    archive.writestr('fixture.csv', stream.getvalue())
config = json.loads(Path('configs/default.json').read_text(encoding='utf-8'))
config['source']['archive'] = 'artifacts/smoke/source.zip'
config['source']['member'] = 'fixture.csv'
config['output']['root'] = 'artifacts/smoke/run'
config['models']['cache_dir'] = 'artifacts/smoke/models'
config['models']['hf_home'] = 'artifacts/models'
config['data']['sample_fraction'] = 1.0
config['evaluation']['bootstrap_replicates'] = 10
config['evaluation']['category_calibration_queries'] = 128
config['evaluation']['tfidf_max_features'] = 2000
Path('configs/smoke.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
print('Created 320 synthetic listings in 160 intended families; configs/smoke.json.')
print('Smoke metrics are synthetic and MUST NOT enter REPORT.md main results.')
