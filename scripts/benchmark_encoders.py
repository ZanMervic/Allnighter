"""Download pinned public weights and benchmark local CPU inference only."""
import json
import os
import time
import zipfile
from pathlib import Path

os.environ['HF_HOME'] = str(Path('artifacts/models').resolve())
os.environ['HF_HUB_DISABLE_SYMLINKS_WARNING'] = '1'
os.environ['HF_HUB_DISABLE_XET'] = '1'
import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer

torch.set_num_threads(8)
with zipfile.ZipFile('archive.zip') as z, z.open('amz_uk_processed_data.csv') as f:
    titles = pd.read_csv(f, usecols=['title'], nrows=512).title.fillna('').tolist()
specs = [
    ('minilm', 'sentence-transformers/all-MiniLM-L6-v2', '1110a243fdf4706b3f48f1d95db1a4f5529b4d41', 384),
    ('gemma', 'google/embeddinggemma-2', '914f7f89142e33e77833254d9c9b90c3cef7303b', 256),
]
results = {}
for name, model_id, revision, dim in specs:
    print('Loading', model_id, flush=True)
    start = time.perf_counter()
    try:
        kw = {'config_kwargs': {'vision_config': None, 'audio_config': None}} if name == 'gemma' else {}
        model = SentenceTransformer(model_id, revision=revision, device='cpu', model_kwargs={'torch_dtype': torch.float32}, **kw)
        model.eval()
        args = {'prompt_name': 'SentenceSimilarity'} if name == 'gemma' else {}
        with torch.inference_mode():
            model.encode(titles[:8], batch_size=8, truncate_dim=dim, normalize_embeddings=True, **args)
            t = time.perf_counter()
            vectors = model.encode(titles, batch_size=32, truncate_dim=dim, normalize_embeddings=True, **args)
        duration = time.perf_counter()-t
        assert np.isfinite(vectors).all()
        assert np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-4)
        results[name] = {'load_seconds': t-start, 'encode_seconds': duration, 'products_per_second': len(titles)/duration, 'dimension': dim, 'revision': revision}
        del model
    except Exception as exc:
        results[name] = {'error': repr(exc)}
    Path('results/encoder_benchmark.json').write_text(json.dumps(results, indent=2))
    print(json.dumps(results[name]), flush=True)
