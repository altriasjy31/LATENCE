"""Check inferred target ind_test identities, missing sequences and BP ensemble order."""
import json
from pathlib import Path
import pickle
import shutil
import tempfile
import unittest

import numpy as np
import test_v096_aspect_esm_shell as shell_tests


@unittest.skipUnless(shell_tests.torch is not None and (shell_tests.SOURCE / 'model.py').is_file(),
                     'PyTorch and original esm_models source required')
class MetadataTests(unittest.TestCase):
    def test_infers_task_ids_and_sequences_without_evaluation_cache(self):
        with tempfile.TemporaryDirectory() as directory:
            fixture = shell_tests.AspectESMShellTests()
            root = fixture.fixture(directory)
            native = shell_tests.ROOT / 'scripts/nbs/prepare_nbs_ind_test_inputs.py'
            shutil.copy2(native, root / 'scripts/nbs' / native.name)
            shutil.rmtree(root / 'outputs/latence_nbs_eval/mf_shared_full_task_top512_v096')
            metadata = root / 'unidata.pkl'
            metadata.write_bytes(pickle.dumps({
                'ind_test': {'molecular_function': {'proteins': ['T1', 'P3'], 'sequences': ['MLE', 'MIDE']},
                             'biological_process': {'proteins': ['WRONG']}},
                'exp_train': {'molecular_function': {'proteins': ['P2'], 'sequences': ['SEA']}},
            }))
            (root / 'raw_cache/P2.npy').unlink()
            # The PLM fixture records only the requested new sequences.
            (root / 'esm_models/plm.py').write_text("""
import sys
from pathlib import Path
import numpy as np
argv = sys.argv[1:]
text = Path(argv[0]).read_text()
Path('missing_sequences.txt').write_text(text)
out = Path(argv[argv.index('--cache_dir') + 1])
for header in text.splitlines()[::2]:
    np.save(out / (header[1:] + '.npy'), {'mean': {i: np.ones(2560, np.float32) for i in (34,35,36)}})
""")
            model = root / 'esm3b.pt'
            model.touch()
            bp = root / 'outputs/latence_esm_v096/bp_penultimate/manifest.json'
            reference = json.loads(bp.read_text())
            reference['dtype'] = 'float32'
            reference['segments'].insert(0, {'checkpoint': reference['segments'][0]['checkpoint'].replace('seed1', 'seed2')})
            bp.write_text(json.dumps(reference))
            heads = root / 'esm_models/models/ZLPR_PTF1_GOF1/MFO'
            for name in ('seed2.pt', 'seed3.pt'):
                shutil.copy2(heads / 'seed1.pt', heads / name)
            result = fixture.invoke(root, '--task', 'mf', '--device', 'cpu', '--evaluation-metadata', str(metadata),
                                    '--esm-model-path', str(model))
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            out = root / 'outputs/latence_esm_v096/mf_penultimate'
            self.assertEqual((root / 'missing_sequences.txt').read_text(), '>P2\nSEA\n>P3\nMIDE\n')
            self.assertEqual(np.load(out / 'protein_ids.npy').tolist(), ['P1', 'P2', 'T1', 'P3'])
            manifest = json.loads((out / 'manifest.json').read_text())
            self.assertEqual(manifest['dtype'], 'float32')
            self.assertEqual([Path(s['checkpoint']).name for s in manifest['segments']], ['seed2.pt', 'seed1.pt'])
            source = json.loads((out / 'preparation.json').read_text())['request']['sources'][-1]
            self.assertEqual((source['kind'], source['path']), ('ind_test_metadata_ids', str(metadata)))

    def test_existing_input_and_raw_do_not_deserialize_shared_pickle(self):
        with tempfile.TemporaryDirectory() as directory:
            fixture = shell_tests.AspectESMShellTests()
            root = fixture.fixture(directory)
            metadata = root / 'unidata.pkl'
            metadata.write_bytes(b'intentionally not a pickle: no reason to load it')
            result = fixture.invoke(root, '--task', 'cc', '--device', 'cpu', '--evaluation-metadata', str(metadata),
                                    '--input-dir', str(root / 'outputs/latence_nbs_eval/cc_shared_full_task_top512_v096'))
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
