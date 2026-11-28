"""Read plain/archived JSON and write new experiment records without overwriting evidence."""
from pathlib import Path
import gzip
import json
import numpy as np


def read(path):
    path = Path(path)
    if path.suffix != '.gz' and path.exists():
        return json.loads(path.read_text())
    archive = path if path.suffix == '.gz' else path.with_suffix(path.suffix + '.gz')
    with gzip.open(archive, 'rt', encoding='utf-8') as source:
        return json.load(source)


def write(path, obj):
    def native(value):
        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, np.ndarray):
            return value.tolist()
        raise TypeError(type(value).__name__)
    path = Path(path)
    if path.suffix == '.gz':
        target = gzip.open(path, 'xt', encoding='utf-8', compresslevel=3)
    else:
        target = path.open('x', encoding='utf-8')
    with target:
        json.dump(obj, target, ensure_ascii=False, indent=2, default=native)
        target.write('\n')
