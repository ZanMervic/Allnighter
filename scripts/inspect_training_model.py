"""Inspect pinned text encoder and verify a real PEFT forward/backward locally."""
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
os.environ['HF_HOME'] = str(Path('artifacts/models').resolve())
os.environ['HF_HUB_DISABLE_SYMLINKS_WARNING'] = '1'
import torch
from bestseller_discovery.config import load_config
from bestseller_discovery.embeddings import _load_sentence_transformer
from peft import LoraConfig, TaskType

torch.set_num_threads(8)
config = load_config('configs/default.json')
spec = next(s for s in config['models']['models'] if s['name'] == 'embeddinggemma2')
model = _load_sentence_transformer(spec, config)
model.max_seq_length = 32
targets = [name for name, module in model.named_modules() if isinstance(module, torch.nn.Linear) and name.split('.')[-1] in {'q_proj','v_proj'}]
print('TARGETS', targets[:4], 'COUNT', len(targets), flush=True)
model.add_adapter(LoraConfig(task_type=TaskType.FEATURE_EXTRACTION, r=8, lora_alpha=16, lora_dropout=.05, target_modules=['q_proj','v_proj']))
head = torch.nn.Linear(256, 1)
features = model.tokenize([spec['prompt_text']+'Portable blue speaker', spec['prompt_text']+'Kitchen stainless travel cup'])
model.train()
output = model(features)['sentence_embedding'][:, :256].float()
output = torch.nn.functional.normalize(output, dim=-1)
logits = head(output).squeeze(-1)
loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, torch.tensor([1.,0.]))
loss.backward()
trainable = [(n,p) for n,p in model.named_parameters() if p.requires_grad]
assert trainable and all('lora_' in n for n,p in trainable)
assert any(p.grad is not None and p.grad.abs().sum()>0 for n,p in trainable)
assert all(p.grad is None or torch.isfinite(p.grad).all() for n,p in trainable)
result = {'model_parameters':sum(p.numel() for p in model.parameters()), 'trainable_encoder_parameters':sum(p.numel() for n,p in trainable), 'target_modules':targets, 'loss':loss.item(), 'finite_gradients':True, 'head_gradient_norm':head.weight.grad.norm().item(), 'device':str(model.device)}
Path('results/training_model_probe.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result,indent=2),flush=True)
