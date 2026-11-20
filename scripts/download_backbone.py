"""Explicitly download the pinned public general model; never download detectors."""
import argparse
from huggingface_hub import snapshot_download

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--output-dir', required=True)
args = parser.parse_args()
snapshot_download(repo_id='facebook/w2v-bert-2.0',
                  revision='da985ba0987f70aaeb84a80f2851cfac8c697a7b',
                  local_dir=args.output_dir,
                  allow_patterns=['config.json', 'preprocessor_config.json', 'model.safetensors', 'README.md'])
