"""Compare frozen parent, physical cut and native reader with gold support."""
import json
from pathlib import Path
import subprocess
import sys
import zipfile


def execute(*args):
    subprocess.run([sys.executable, "-u", *map(str, args)], check=True)


def unpack(archive, destination):
    with zipfile.ZipFile(archive) as z:
        if any(Path(n).is_absolute() or ".." in Path(n).parts for n in z.namelist()):
            raise ValueError("Unsafe archive")
        z.extractall(destination)


def main():
    import torch
    from huggingface_hub import HfApi, snapshot_download

    if not torch.cuda.is_available():
        raise RuntimeError("A GPU is required")
    masks = list(Path('/kaggle/input').rglob('study-Qwen2.5-3B-Instruct-541-format.json'))
    if len(masks) != 1:
        raise ValueError(f"Expected one source-mask report, found {masks}")
    result = json.loads(masks[0].read_text())
    if result['arms']['energy-1152']['removed_per_layer'] != 1152:
        raise ValueError("Unexpected source mask")
    root = Path('/tmp/oracle_run')
    unpack(root/'sgf-reader-input.zip', root/'bundle')
    unpack(root/'sgf-oracle-development.zip', root)
    model_id = 'Qwen/Qwen2.5-3B-Instruct'
    native_id = 'Qwen/Qwen2.5-1.5B-Instruct'
    # Old sweep reports did not capture a revision under Transformers 5.
    # Resolve once and share this exact snapshot across the parent and exporter.
    parent_revision = result['revision'] or HfApi().model_info(model_id).sha
    native_revision = HfApi().model_info(native_id).sha
    patterns = ['*.json', '*.safetensors', '*.model', '*.txt', '*.tiktoken', '*.jinja']
    parent = snapshot_download(model_id, revision=parent_revision, allow_patterns=patterns)
    native = snapshot_download(native_id, revision=native_revision, allow_patterns=patterns)
    out = Path('/kaggle/working')
    (out/'model-revisions.json').write_text(json.dumps({model_id: parent_revision,
                                                        native_id: native_revision,
                                                        'source_sweep_revision': result['revision'],
                                                        'source_sweep_revision_known': bool(result['revision'])}, indent=2))
    checkpoint = Path('/kaggle/temp/energy-oracle')
    execute(root/'export_cut.py', masks[0], 'energy', '1152', checkpoint, '--model', parent)
    for name, model in [('parent', parent), ('energy', checkpoint), ('native', native)]:
        answers = out/f'oracle-{name}-answers.json'
        common = ['--oracle', root/'joint_oracle_evidence.jsonl']
        execute(root/'reader_eval.py', root/'bundle', answers, '--model', model, *common)
        execute(root/'reader_eval.py', root/'bundle', out/f'oracle-{name}-scores.json',
                '--predictions', answers, *common)
    execute(root/'paired_audit.py', out/'oracle-parent-scores.json',
            out/'oracle-energy-scores.json', out/'oracle-energy-v-parent.json')
    execute(root/'paired_audit.py', out/'oracle-energy-scores.json',
            out/'oracle-native-scores.json', out/'oracle-native-v-energy.json')


if __name__ == '__main__':
    main()
