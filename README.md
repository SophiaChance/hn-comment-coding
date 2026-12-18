# IEOR 4526 Project — Hacker News comment coding with GraphFrames + LLMs

See `CHECKLIST.md` for progress.

## Notebooks
| Notebook | Steps | Writes |
|---|---|---|
| `01_data_graph.ipynb` | 1–5 | raw, vertices, edges, cc, tree |
| `02_sample_clean.ipynb` | 6–7 | picked, sample, comment_context |
| `03_llm_coding.ipynb` | 8–9 | coded_claude, coded_openai |
| `04_eval_analysis.ipynb` | 10–11 | coded + report |

All data lives in `gs://$BUCKET/project/` (the notebooks find the bucket from cluster metadata). Each notebook reads the previous one's parquet, so any notebook can restart on a fresh cluster.

## Setup names
Project/bucket/cluster names live in a gitignored `.env` (template: `.env.example`). Run `source .env` in each new terminal before the commands below.

## Cluster (adds anthropic + openai vs. the assignment cluster)
```bash
gcloud dataproc clusters create "$CLUSTER" --project="$PROJECT" --region="$REGION" --image-version=3.0-debian13 --master-machine-type=n4-standard-4 --master-boot-disk-size=100GB --master-boot-disk-type=hyperdisk-balanced --num-workers=2 --worker-machine-type=n4-standard-4 --worker-boot-disk-size=100GB --worker-boot-disk-type=hyperdisk-balanced --network=default --no-address --bucket="$BUCKET" --optional-components=JUPYTER --enable-component-gateway --max-idle=2h --max-age=6h --properties='^#^spark:spark.jars.packages=io.graphframes:graphframes-spark4_2.13:0.9.2#dataproc:pip.packages=graphframes-py==0.9.2,anthropic==2.14.0,openai==3.60.0'
```

**Delete the cluster when done, every session.** `--max-idle` never fires while a notebook kernel is open (it holds a YARN app), so `--max-age=6h` is the hard stop.
```bash
gcloud dataproc clusters delete "$CLUSTER" --region="$REGION" --project="$PROJECT" --quiet
```

## Shared library `hn_lib.py`
Config paths + all PDF-appendix code (BigQuery read, `clean`, step 7 join, `make_client`/`call_model`, step 11 graph). Every notebook's first cell does `sc.addPyFile(...)` + `from hn_lib import *`, which ships it to driver and workers.

Upload after every edit, then **restart the kernel**:
```bash
gcloud storage cp hn_lib.py "gs://$BUCKET/project/lib/hn_lib.py"
```

## Tunnel
```bash
gcloud compute ssh "$CLUSTER-m" --zone="$ZONE" --project="$PROJECT" --tunnel-through-iap -- -N -L 8123:localhost:8123
```
VS Code kernel → Existing Jupyter Server → `http://localhost:8123/gateway/default/jupyter/`

## Rule
API keys via `getpass` only. Never in a cell, never committed.
