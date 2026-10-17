"""Local environment, dataset and CUDA preflight without downloading model weights."""
from __future__ import annotations

import importlib.metadata
import os
import platform
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import Any

BASE_TEXT_PARAMETERS = 271_002_624


def hardware_preflight(config: dict[str, Any] | None = None, preset: dict[str, Any] | str | None = None) -> dict[str, Any]:
    """Return measured resources and explicitly marked weight-memory estimates.

    No dataset transformation, model download, authentication or driver changes occur.
    A CPU PyTorch wheel cannot establish whether an NVIDIA GPU exists in the OS.
    """
    import torch

    root = Path(__file__).resolve().parents[2]
    if config is None:
        from .config import load_config
        config = load_config(root / 'configs/default.json')
    settings = preset if isinstance(preset, dict) else {}
    training = settings.get('training', settings)
    budget = settings.get('run', settings)
    versions = {}
    for name in ('torch','torchvision','transformers','sentence-transformers','peft','accelerate','faiss-cpu','numpy','pandas','pyarrow','scikit-learn'):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    cuda = bool(torch.cuda.is_available())
    gpu = None
    if cuda:
        device = torch.cuda.current_device()
        props = torch.cuda.get_device_properties(device)
        free, total = torch.cuda.mem_get_info(device)
        gpu = {'name':props.name, 'device_index':device, 'total_vram_bytes':total,
               'available_vram_bytes':free, 'compute_capability':[props.major,props.minor]}
    bf16 = bool(cuda and torch.cuda.is_bf16_supported())
    dtype = 'bfloat16' if bf16 else 'float32'
    source = Path(os.environ.get('BESTSELLER_DATA') or config.get('source',{}).get('archive','archive.zip')).expanduser()
    if not source.is_absolute():
        source = root / source
    members = []
    data_error = None
    if source.is_file() and source.suffix.lower() == '.zip':
        try:
            with zipfile.ZipFile(source) as archive:
                members = [{'name':i.filename,'uncompressed_bytes':i.file_size} for i in archive.infolist() if not i.is_dir()]
        except zipfile.BadZipFile as exc:
            data_error = str(exc)
    output = Path(config.get('output',{}).get('root',root / 'artifacts'))
    if not output.is_absolute():
        output = root / output
    memory = None
    try:
        import psutil
        m = psutil.virtual_memory()
        memory = {'total_ram_bytes':m.total,'available_ram_bytes':m.available}
    except ImportError:
        pass
    revision = None
    git_dirty = None
    if shutil.which('git'):
        try:
            commit = subprocess.run(['git','rev-parse','HEAD'],cwd=root,capture_output=True,text=True,check=False,timeout=5)
            if commit.returncode == 0:
                revision = commit.stdout.strip()
                changes = subprocess.run(['git','status','--porcelain'],cwd=root,capture_output=True,text=True,check=False,timeout=5)
                if changes.returncode == 0:
                    git_dirty = bool(changes.stdout.strip())
        except (OSError,subprocess.TimeoutExpired):
            pass
    rank = int(training.get('lora_rank',training.get('rank',8)))
    dimension = int(training.get('embedding_dimension',training.get('dimension',256)))
    # This estimate is grounded in the verified pinned model's 48 q/v projections.
    adapter_estimate = 524_288 * rank // 8
    warnings = []
    if not cuda:
        warnings.append('CUDA is unavailable to this PyTorch environment. Long presets require CUDA unless explicitly overridden; CPU smoke only is recommended.')
    missing = [name for name,value in versions.items() if value is None]
    if missing:
        warnings.append('Missing dependencies: '+', '.join(missing))
    if not source.is_file():
        warnings.append('Dataset not found. Supply archive.zip or --data / BESTSELLER_DATA; synthetic smoke does not require the real catalog.')
    if not (output / 'subset.parquet').is_file():
        warnings.append('No prepared subset exists at this output root. Existing valid manifests will be reused; otherwise preparation is required.')
    return {
        'python':sys.version.split()[0], 'platform':platform.platform(), 'git_commit':revision,'git_dirty':git_dirty,
        'software_versions':versions, 'cuda_available':cuda, 'torch_cuda_version':torch.version.cuda,
        'bf16_supported':bf16,'selected_inference_training_precision':dtype,'gpu':gpu,
        'cpu_logical':os.cpu_count(),'memory':memory,'free_disk_bytes':shutil.disk_usage(root).free,
        'dataset':{'path':str(source.resolve()),'exists':source.is_file(),'bytes':source.stat().st_size if source.is_file() else None,'members':members,'error':data_error},
        'prepared':{'root':str(output.resolve()),'subset_exists':(output/'subset.parquet').is_file(),'full_manifest_exists':(output/'full_manifest.parquet').is_file(),'audit_exists':(output/'prepare_audit.json').is_file()},
        'model':{'identifier':'google/embeddinggemma-2','text_only':True,
                 'estimated_base_parameters':BASE_TEXT_PARAMETERS,
                 'estimated_base_weight_bytes':BASE_TEXT_PARAMETERS*(2 if bf16 else 4),
                 'estimated_trainable_parameters':adapter_estimate+dimension+1,
                 'parameter_count_is_estimate':True,
                 'estimate_scope':'Pinned text-only encoder plus rank-configured q/v LoRA and linear head; actual attachment/counts are verified on training startup. Excludes activations/optimizer/cache memory.'},
        'workload':{'preset':preset if isinstance(preset,str) else settings.get('name',settings.get('preset')),
                    'microbatch_size':training.get('micro_batch_size',training.get('microbatch_size',4)),
                    'gradient_accumulation':training.get('gradient_accumulation_steps',training.get('gradient_accumulation',8)),
                    'max_sequence_length':training.get('max_seq_length',96),
                    'runtime_target_seconds':budget.get('max_runtime_seconds',budget.get('runtime_seconds')),
                    'trainable_parameter_count_source':'Estimate here; measured counts in each training run.'},
        'ready_for_gpu_training':cuda and not missing and source.is_file() and data_error is None,
        'warnings':warnings,
    }
