"""Run the parent and a physically sliced energy cut on the fixed SGF bundle."""
import json
from pathlib import Path
import subprocess
import sys
import zipfile


def execute(*args):
    subprocess.run([sys.executable, *map(str, args)], check=True)


def main():
    import torch
    assert torch.cuda.is_available()
    inputs = Path('/kaggle/input')
    masks = list(inputs.rglob('study-Qwen2.5-3B-Instruct-541-format.json'))
    bundles = list(inputs.rglob('sgf-reader-input.zip')) + list(Path('/tmp').glob('sgf-reader-input.zip'))
    assert len(masks) == len(bundles) == 1, (masks, bundles)
    result = json.loads(masks[0].read_text())
    assert result['arms']['energy-1152']['removed_per_layer'] == 1152
    root = Path('/kaggle/temp/sgf_bundle')
    root.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(bundles[0]) as archive:
        if any(Path(name).is_absolute() or '..' in Path(name).parts for name in archive.namelist()):
            raise ValueError('Unsafe bundle path')
        archive.extractall(root)
    here = Path(__file__).resolve().parent
    out = Path('/kaggle/working')
    model = 'Qwen/Qwen2.5-3B-Instruct'
    checkpoint = Path('/kaggle/temp/energy-cut')
    execute(here/'export_cut.py', masks[0], 'energy', '1152', checkpoint, '--model', model)
    for name, reader in [('parent', model), ('energy', checkpoint)]:
        answers = out/f'{name}-answers.json'
        execute(here/'reader_eval.py', root, answers, '--model', reader)
        execute(here/'reader_eval.py', root, out/f'{name}-scores.json', '--predictions', answers)


if __name__ == '__main__':
    main()
