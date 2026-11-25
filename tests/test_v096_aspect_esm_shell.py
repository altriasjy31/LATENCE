"""Exercise task selection, native extraction, cache reuse and physical GPU mask."""
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path(os.environ.get('ESM_SOURCE_DIR', ROOT / 'esm_models'))
try:
    import torch
except ImportError:
    torch = None


@unittest.skipUnless(torch is not None and (SOURCE / 'model.py').is_file(), 'PyTorch and original esm_models source required')
class AspectESMShellTests(unittest.TestCase):
    def fixture(self, directory):
        root = Path(directory)
        scripts = root / 'scripts/nbs'
        scripts.mkdir(parents=True)
        for name in ['prepare_v096_aspect_esm.sh', 'prepare_esm_ids_v096.py', 'export_esm_penultimate_v096.py']:
            shutil.copy2(ROOT / 'scripts/nbs' / name, scripts / name)
        source = root / 'esm_models'
        source.mkdir()
        shutil.copy2(SOURCE / 'model.py', source / 'model.py')
        spec = importlib.util.spec_from_file_location('_native_model_for_aspect_shell', source / 'model.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        for task, aspect in [('mf', 'MFO'), ('cc', 'CCO')]:
            head = source / 'models/ZLPR_PTF1_GOF1' / aspect
            head.mkdir(parents=True)
            model = module.ESM2ResNet(aspect=aspect, layer_list=[5], embed_dim=2560,
                                     go_term_list=['GO:1', 'GO:2'], dropout=.1, add_res=False)
            model.save_config(head / 'seed1.pt')
            data = root / 'data' / task
            (data / 'features').mkdir(parents=True)
            (data / 'features/protein_registry.csv').write_text('protein_idx,protein_id,role,role_row_idx\n0,P1,core,0\n1,P2,weak,0\n')
            configdir = root / f'outputs/latence_nbs_experiments/v096/{task}_source'
            configdir.mkdir(parents=True)
            (configdir / 'resolved_config.json').write_text(json.dumps({'task': task, 'data': {'root': str(data)}}))
            inputdir = root / f'outputs/latence_nbs_eval/{task}_shared_full_task_top512_v096'
            inputdir.mkdir(parents=True)
            (inputdir / 'protein_ids.txt').write_text('T1\n')
        (source / 'settings.py').write_text("from pathlib import Path\nsettings_dict={'MODEL_CHECKPOINT_DIR': str(Path(__file__).resolve().parent/'models/ZLPR_PTF1_GOF1')}\n")
        raw = root / 'raw_cache'
        raw.mkdir()
        rng = np.random.default_rng(17)
        for pid in ['P1', 'P2', 'T1']:
            np.save(raw / (pid + '.npy'), {'mean': {i: rng.normal(size=2560).astype(np.float32) for i in [34, 35, 36]}})
        # The BP manifest is path hints only; no BP hidden-vector file exists.
        bp = root / 'outputs/latence_esm_v096/bp_penultimate'
        bp.mkdir(parents=True)
        (bp / 'manifest.json').write_text(json.dumps({'source_model_path': str(source / 'model.py'), 'plm_cache_dirs': [str(raw)], 'segments': [{'checkpoint': str(source / 'models/ZLPR_PTF1_GOF1/BPO/seed1.pt')}]}))
        return root

    def invoke(self, root, *args):
        env = os.environ.copy()
        env['PYTHON'] = sys.executable
        env['CUDA_VISIBLE_DEVICES'] = '7,8'  # Must be replaced, not indexed twice.
        return subprocess.run(['bash', str(root / 'scripts/nbs/prepare_v096_aspect_esm.sh'), *args],
                              cwd=root, env=env, capture_output=True, text=True)

    def test_mf_cc_native_heads_reuse_raw_and_idempotent_cache(self):
        with tempfile.TemporaryDirectory() as td:
            root = self.fixture(td)
            for task, aspect in [('mf', 'MFO'), ('cc', 'CCO')]:
                first = self.invoke(root, '--task', task, '--device', 'cpu')
                self.assertEqual(first.returncode, 0, first.stdout + first.stderr)
                out = root / f'outputs/latence_esm_v096/{task}_penultimate'
                manifest = json.loads((out / 'manifest.json').read_text())
                self.assertEqual(manifest['segments'][0]['aspect'], aspect)
                self.assertEqual(manifest['shape'], [3, 5])
                self.assertEqual(np.load(out / 'protein_ids.npy').tolist(), ['P1', 'P2', 'T1'])
                second = self.invoke(root, '--task', task, '--device', 'cpu')
                self.assertEqual(second.returncode, 0, second.stdout + second.stderr)
                self.assertIn('no re-extraction required', second.stdout)

    def test_directory_head_count_matches_bp_unless_explicit_selection(self):
        with tempfile.TemporaryDirectory() as td:
            root = self.fixture(td)
            bp_path = root / 'outputs/latence_esm_v096/bp_penultimate/manifest.json'
            bp = json.loads(bp_path.read_text())
            second = dict(bp['segments'][0])
            second['checkpoint'] = second['checkpoint'].replace('seed1.pt', 'seed2.pt')
            bp['segments'].append(second)
            bp_path.write_text(json.dumps(bp))
            result = self.invoke(root, '--task', 'mf', '--device', 'cpu')
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('BP export used 2', result.stderr)
            checkpoint = root / 'esm_models/models/ZLPR_PTF1_GOF1/MFO/seed1.pt'
            result = self.invoke(root, '--task', 'mf', '--device', 'cpu', '--checkpoint', str(checkpoint))
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn('explicitly selected 1 classifier head', result.stdout)

    def test_no_bp_dependency_when_paths_explicit(self):
        with tempfile.TemporaryDirectory() as td:
            root = self.fixture(td)
            (root / 'outputs/latence_esm_v096/bp_penultimate/manifest.json').unlink()
            result = self.invoke(root, '--task', 'mf', '--device', 'cpu',
                                 '--features-dir', str(root / 'raw_cache'))
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            manifest = json.loads((root / 'outputs/latence_esm_v096/mf_penultimate/manifest.json').read_text())
            self.assertEqual(manifest['segments'][0]['aspect'], 'MFO')

    def test_missing_raw_uses_fasta_and_original_plm_cli_then_exports(self):
        with tempfile.TemporaryDirectory() as td:
            root = self.fixture(td)
            (root / 'raw_cache/T1.npy').unlink()
            (root / 'sequences.fasta').write_text('>T1 description\nMAGS\n')
            (root / 'esm3b.pt').write_bytes(b'synthetic test placeholder')
            # API spy replaces only the costly 3B extraction, then the real
            # exporter and native MFO classifier execute on its new cache.
            (root / 'esm_models/plm.py').write_text("""import argparse, json, os
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser()
p.add_argument('fasta_file'); p.add_argument('workdir')
p.add_argument('--model_name'); p.add_argument('--model_path'); p.add_argument('--cache_dir')
p.add_argument('--repr_layers', nargs='+', type=int); p.add_argument('--include', nargs='+')
p.add_argument('--batch_size', type=int); p.add_argument('--save_dtype'); p.add_argument('--use_gpu', action='store_true')
a=p.parse_args()
assert a.repr_layers == [34,35,36] and a.include == ['mean'] and a.model_name == 'esm2_t36_3B_UR50D'
Path(__file__).with_name('plm_call.json').write_text(json.dumps({'args':vars(a), 'mask':os.environ['CUDA_VISIBLE_DEVICES']}))
for line in Path(a.fasta_file).read_text().splitlines():
 if line.startswith('>'):
  pid=line[1:].split()[0]
  np.save(Path(a.cache_dir)/(pid+'.npy'), {'mean':{i:np.ones(2560,dtype=np.float32) for i in a.repr_layers}})
""")
            result = self.invoke(root, '--task', 'mf', '--device', 'cpu',
                                 '--fasta', str(root / 'sequences.fasta'),
                                 '--esm-model-path', str(root / 'esm3b.pt'))
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            call = json.loads((root / 'esm_models/plm_call.json').read_text())
            self.assertEqual(call['mask'], '')
            self.assertFalse(call['args']['use_gpu'])
            self.assertTrue((root / 'outputs/latence_esm_v096/shared_raw/T1.npy').exists())
            self.assertTrue((root / 'outputs/latence_esm_v096/mf_penultimate/manifest.json').exists())

    def test_physical_gpu_maps_to_logical_zero_and_task_head(self):
        with tempfile.TemporaryDirectory() as td:
            root = self.fixture(td)
            (root / 'scripts/nbs/export_esm_penultimate_v096.py').write_text("import json, os, sys\nfrom pathlib import Path\nPath('export_call.json').write_text(json.dumps({'argv':sys.argv[1:], 'mask':os.environ['CUDA_VISIBLE_DEVICES']}))\nsys.exit(23)\n")
            result = self.invoke(root, '--task', 'cc', '--gpu', '3')
            self.assertNotEqual(result.returncode, 0)
            call = json.loads((root / 'export_call.json').read_text())
            self.assertEqual(call['mask'], '3')
            self.assertEqual(call['argv'][call['argv'].index('--device') + 1], 'cuda:0')
            self.assertEqual(call['argv'][call['argv'].index('--aspect') + 1], 'CCO')
            self.assertTrue(call['argv'][call['argv'].index('--checkpoint') + 1].endswith('/CCO/seed1.pt'))

    def test_missing_raw_retains_ids_and_wrong_task_fails(self):
        with tempfile.TemporaryDirectory() as td:
            root = self.fixture(td)
            (root / 'raw_cache/T1.npy').unlink()
            result = self.invoke(root, '--task', 'mf', '--device', 'cpu')
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('Supply --fasta', result.stderr)
            requests = list((root / 'outputs/latence_esm_v096').glob('.mf_esm_request-*/required_ids/missing_embedding_ids.txt'))
            self.assertEqual(len(requests), 1)
            self.assertEqual(requests[0].read_text(), 'T1\n')
            cc_config = root / 'outputs/latence_nbs_experiments/v096/cc_source/resolved_config.json'
            result = self.invoke(root, '--task', 'mf', '--config', str(cc_config), '--device', 'cpu')
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('differs from source config task', result.stderr)


if __name__ == '__main__':
    unittest.main()
