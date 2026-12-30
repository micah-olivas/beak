# Python API

These examples use the server from `~/.beak/config.toml`. To use a different one, pass `host` and `user`.

## Run a job

`BeakSession` opens one SSH connection and shares it between job types.

```python
from beak.remote import BeakSession

bk = BeakSession()

job_id = bk.search.submit("query.fasta", database="uniref90", preset="broad")
bk.search.wait(job_id)
hits = bk.search.get_results(job_id)    # pandas DataFrame
```

Jobs keep running on the server if your connection drops or your laptop sleeps. `submit` and `wait` reconnect by themselves, and a dropped connection never starts a job twice.

`bk.taxonomy`, `bk.align`, and `bk.embeddings` also have `submit`, `wait`, and `get_results`. MMseqs2 parameters can be passed to `bk.search.submit` directly, such as `e=0.001` or `threads=8`.

Pfam scans return their results directly:

```python
for hit in bk.hmmer.scan("query.fasta"):
    print(hit["pfam_id"], hit["pfam_name"], hit["i_evalue"])
```

## Pipelines

A pipeline runs several steps as one remote job.

```python
pipe = bk.pipeline
pipe.search("query.fasta", database="uniref90", e=0.001)
pipe.taxonomy(database="uniref90")
pipe.align(threads=4)
pipe.tree(bootstrap=1000)

job_id = pipe.execute(job_name="my_analysis")
pipe.print_detailed_status(job_id)
```

Once the job has finished, download the output of any step by its number:

```python
alignment_path = pipe.get_step_results(job_id, step_number=3)
```

`bk.pipeline` returns a new, empty pipeline each time, so assign it to a variable before adding steps.

A step can depend on the number of search hits:

```python
pipe = bk.pipeline
pipe.search("query.fasta", database="uniref90")
pipe.if_min_hits(10).then("taxonomy", database="uniref90")
pipe.align()
```

If a step is skipped, the next one uses the output of the last step that ran. A tree is also skipped if its alignment was.
