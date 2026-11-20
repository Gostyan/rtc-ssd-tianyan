"""Load the pinned upstream AASIST without its unused XLS-R/fairseq frontend."""
import ast
from pathlib import Path
import subprocess
import types

from .common import git_commit, sha256

BASELINE_COMMIT = 'bb68fcb57672439180b791c43f4496e924efc3c1'


def official_components(config):
    baseline = Path(config['baseline_dir']).resolve()
    if git_commit(baseline) != BASELINE_COMMIT:
        raise ValueError('Use the pinned official baseline commit')
    if subprocess.check_output(['git', '-C', str(baseline), 'status', '--porcelain'], text=True).strip():
        raise ValueError('The upstream checkout must be clean')
    path = baseline/'xlsr_aasist/model/model.py'
    if sha256(path) != config['aasist_source_sha256']:
        raise ValueError('Upstream AASIST source identity changed')
    tree = ast.parse(path.read_text(), filename=str(path))
    # Only the unused XLS-R wrapper needs fairseq. Preserve every backend class
    # and constructor statement; model.build injects the real w2v-BERT frontend.
    tree.body = [node for node in tree.body
                 if not (isinstance(node, ast.Import)
                         and any(alias.name == 'fairseq' for alias in node.names))]
    namespace = types.ModuleType('rtc_sdd_pinned_upstream_aasist')
    exec(compile(tree, str(path), 'exec'), namespace.__dict__)
    return namespace.Model, None
