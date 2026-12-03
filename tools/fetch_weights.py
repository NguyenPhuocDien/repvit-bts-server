"""Download the pinned timm ImageNet weights into weights/hf_hub (exact HF cache layout of the release) and
verify SHA-256 against weights/WEIGHTS_PINS.json (= release MANIFEST). Public HF files, no token needed.
Offline alternative: --from <release payload>/weights (copy instead of download)."""
import hashlib
import json
import shutil
import sys
import urllib.request
from pathlib import Path

W = Path(__file__).resolve().parents[1] / 'weights'


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for c in iter(lambda: f.read(8 << 20), b''):
            h.update(c)
    return h.hexdigest()


def main():
    pins = json.loads((W / 'WEIGHTS_PINS.json').read_text())
    src = Path(sys.argv[sys.argv.index('--from') + 1]) if '--from' in sys.argv else None
    for rel, pin in pins.items():  # hf_hub/models--timm--<name>/snapshots/<rev>/model.safetensors
        dst = W / rel
        if dst.is_file() and sha(dst) == pin['sha256']:
            print('OK (present)', rel)
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        if src:
            shutil.copyfile(src / rel, dst)
        else:
            parts = Path(rel).parts
            repo = parts[1][len('models--'):].replace('--', '/')
            url = 'https://huggingface.co/{}/resolve/{}/{}'.format(repo, parts[3], parts[4])
            print('download', url)
            urllib.request.urlretrieve(url, str(dst) + '.part')
            Path(str(dst) + '.part').replace(dst)
        assert sha(dst) == pin['sha256'], 'SHA mismatch ' + rel
        print('OK', rel)


if __name__ == '__main__':
    main()
