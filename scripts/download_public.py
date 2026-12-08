"""Download immutable public source files; never fabricate successful downloads."""
import hashlib,json,urllib.request
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
REPO='Sumeetgpt/indian-transaction-categorization-synthetic'
REV='3d999ade82265b95f66db004f967cc3219009df6'
if __name__=='__main__':
    target=ROOT/'data';target.mkdir(exist_ok=True)
    manifest={'repository':REPO,'revision':REV,'source_kind':'public synthetic; no real financial records','files':{}}
    for source,dest in [('synthetic_indian_transactions.csv','public_transactions.csv'),('README.md','PUBLIC_DATASET_CARD.md')]:
        url=f'https://huggingface.co/datasets/{REPO}/resolve/{REV}/{source}'
        raw=urllib.request.urlopen(url,timeout=60).read()
        (target/dest).write_bytes(raw)
        manifest['files'][dest]={'url':url,'sha256':hashlib.sha256(raw).hexdigest(),'bytes':len(raw)}
    (target/'public_manifest.json').write_text(json.dumps(manifest,indent=2))
    print('Downloaded pinned public synthetic dataset and original dataset card')
