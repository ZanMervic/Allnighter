"""Actual cached EmbeddingGemma CPU LoRA/save/reload check; synthetic, not science."""
import gc
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
os.environ['HF_HOME'] = str(ROOT/'artifacts/models')
os.environ['HF_HUB_DISABLE_SYMLINKS_WARNING'] = '1'
import numpy as np
import torch
from bestseller_discovery.config import load_config
from bestseller_discovery.embeddings import _load_sentence_transformer
from bestseller_discovery.training import attach_lora_adapter, encode_texts, load_lora_adapter, load_head_state, train_bce_head

torch.set_num_threads(8)
torch.manual_seed(42)
config = load_config(ROOT/'configs/default.json')
config['models']['device'] = 'cpu'
config['training'] = {'method':'lora_bce','max_steps':2,'max_epochs':2,'micro_batch_size':2,
 'gradient_accumulation_steps':1,'max_seq_length':32,'validation_interval_steps':1,
 'checkpoint_interval_steps':1,'positive_weight':1,'include_initial_checkpoint':False}
spec = dict(next(m for m in config['models']['models'] if m['name']=='embeddinggemma2'))
spec['max_seq_length'] = 32
model = _load_sentence_transformer(spec,config)
train = ['Portable rechargeable outdoor speaker '+w for w in ['alpha','beta','gamma','delta']]+['Kitchen stainless insulated travel cup '+w for w in ['alpha','beta','gamma','delta']]
labels = np.array([1,1,1,1,0,0,0,0])
validation = ['Portable waterproof music speaker red','Insulated stainless coffee cup green','Wireless outdoor loudspeaker small','Reusable kitchen travel mug blue']
validation_labels = np.array([1,0,1,0])
args = {'prompt_text':spec['prompt_text'],'dimension':256,'max_seq_length':32,'batch_size':4}
before = encode_texts(model,validation,**args)
attachment = attach_lora_adapter(model)
head = torch.nn.Linear(256,1)
run = ROOT/'runs'/('api-smoke-'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'))
result = train_bce_head(encoder=model,head=head,train_texts=train,train_labels=labels,
 train_ids=[f't{i}' for i in range(len(train))],train_families=[f'tf{i}' for i in range(len(train))],
 validation_texts=validation,validation_labels=validation_labels,
 validation_ids=[f'v{i}' for i in range(len(validation))],validation_families=[f'vf{i}' for i in range(len(validation))],
 model_spec=spec,config=config,run_dir=run)
del head,model
gc.collect()
reloaded = _load_sentence_transformer(spec,config)
load_lora_adapter(reloaded,run/'checkpoints/best/adapter',is_trainable=False)
head = torch.nn.Linear(256,1)
load_head_state(run/'checkpoints/best/head.safetensors',head)
after = encode_texts(reloaded,validation,**args)
delta = float(np.max(np.abs(after-before)))
assert delta > 1e-7, 'Selected smoke adapter did not change frozen vectors.'
assert np.allclose(np.linalg.norm(after,axis=1),1,atol=1e-5)
assert np.isfinite(after).all()
summary = {'synthetic_technical_only':True,'device':'cpu','attachment':attachment,
 'training':result,'max_adapted_vector_change':delta,'adapter_reload_verified':True,
 'unit_norms_verified':True,'run_dir':str(run)}
(ROOT/'results/training_api_smoke.json').write_text(json.dumps(summary,indent=2))
print(json.dumps(summary,indent=2),flush=True)
