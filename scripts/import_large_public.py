"""Optional gated public dataset importer. Does not alter the validated baseline.
Approve access on HF first; set HF_TOKEN locally. Never paste tokens into code.
"""
import os,json,hashlib
from pathlib import Path

def main():
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq
    root=Path(__file__).resolve().parents[1]
    repo='mitulshah/transaction-categorization'
    revision='8597493f0aaa44c540c16458b18b17e4ada2f5cc'
    path=hf_hub_download(repo_id=repo,repo_type='dataset',revision=revision,
      filename='default/train/0000.parquet',token=os.getenv('HF_TOKEN'))
    source=pq.ParquetFile(path)
    rows=0
    target=root/'data/large_public_sample.csv'
    for batch in source.iter_batches(batch_size=10000):
        frame=batch.to_pandas()
        needed={'transaction_description','category','country','currency'}
        if not needed<=set(frame):raise ValueError('Unexpected source schema')
        frame.to_csv(target,index=False,mode='w' if rows==0 else 'a',header=rows==0)
        rows+=len(frame)
        if rows>=100000:break
    (root/'data/large_public_manifest.json').write_text(json.dumps({'repo':repo,'revision':revision,'sample_rows':rows,
      'sha256':hashlib.sha256(target.read_bytes()).hexdigest(),'note':'Mostly synthetic per source card; no amounts or anomaly ground truth'},indent=2))
    print(f'Imported {rows} rows for a separate future categorization experiment; baseline models unchanged.')
if __name__=='__main__':main()
