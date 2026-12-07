import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import tensorflow as tf

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'sentiment_artifacts'
DEPLOYMENT = OUT / 'deployment'


def main():
    tf.config.set_visible_devices([], 'GPU')
    notebook = json.loads((ROOT / 'docs' / 'kazus_6_review_star_rating.ipynb').read_text(encoding='utf-8'))
    source = next(''.join(cell['source']) for cell in notebook['cells']
                  if cell['cell_type'] == 'code' and 'def export_for_web(' in ''.join(cell['source']))
    helpers = dict(np=np, os=os, shutil=shutil, json=json)
    exec(compile(source, 'notebook web conversion helpers', 'exec'), helpers)
    with tempfile.TemporaryDirectory(dir=OUT, prefix='tfjs_') as temporary:
        stage = Path(temporary)
        web = stage / 'web'
        try:
            convert = helpers['_load_web_converter']()
            convert(str(DEPLOYMENT / 'saved_model'), str(web))
            assert (web / 'model.json').is_file() and any(web.glob('*.bin'))
            config = json.loads((DEPLOYMENT / 'preprocessing.json').read_text(encoding='utf-8'))
            samples = json.loads((DEPLOYMENT / 'golden_examples.json').read_text(encoding='utf-8'))['heldout']
            config['model_format'] = 'graph model (model.json + .bin)'
            config['test_examples'] = {'input': [example['input_ids'] for example in samples],
                                       'output': [[example['expected_score']] for example in samples]}
            (web / 'preprocessing.json').write_text(json.dumps(config, ensure_ascii=False) + '\n', encoding='utf-8')
            shutil.copyfile(DEPLOYMENT / 'model.keras', stage / 'model.keras')
            shutil.copytree(DEPLOYMENT / 'saved_model', stage / 'saved_model')
            shutil.make_archive(str(OUT / 'notebook_tfjs_export'), 'zip', temporary)
            result = {'status': 'exported', 'archive': 'notebook_tfjs_export.zip',
                      'browser_inference_verified': False}
        except (AssertionError, ImportError, OSError, RuntimeError, ValueError, subprocess.SubprocessError) as error:
            result = {'status': 'failed', 'exception': type(error).__name__, 'reason': str(error),
                      'python_alternative': 'sentiment_python_deployment.zip'}
    (OUT / 'tfjs_export_status.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
