"""Create resource-bounded, prespecified local runs without changing family assignments."""
import json
from pathlib import Path

base = json.loads(Path('configs/default.json').read_text(encoding='utf-8'))
main = json.loads(json.dumps(base))
main['models']['models'] = [m for m in main['models']['models'] if m['name'] == 'minilm']
main['models']['hf_home'] = 'artifacts/models'
main['models']['cache_dir'] = 'artifacts/models'
Path('configs/minilm.json').write_text(json.dumps(main, indent=2), encoding='utf-8')
common = json.loads(json.dumps(base))
common['output']['root'] = 'artifacts/common'
common['data']['sample_fraction'] = 0.02
common['models']['hf_home'] = 'artifacts/models'
common['models']['cache_dir'] = 'artifacts/common/models'
Path('configs/common.json').write_text(json.dumps(common, indent=2), encoding='utf-8')
print('Created configs/minilm.json (10%) and configs/common.json (2%, both encoders).')
