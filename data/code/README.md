Code task data lives here.

Files:
- `raw/train-00000-of-00001.parquet`: original `ganler/code-r1-12k` training parquet from Hugging Face
- `raw/v0.1.4-00000-of-00001.parquet`: original `bigcode/bigcodebench` parquet from Hugging Face
- `train.parquet`: SEC/verl-compatible training parquet generated from Code-R1-12k
- `test.parquet`: SEC/verl-compatible validation parquet generated from BigCodeBench `v0.1.4`
- `bigcodebench_libs.txt`: unique import names declared by the benchmark

Provenance:
- Training set: `ganler/code-r1-12k`
- Validation set: `bigcode/bigcodebench`, version `v0.1.4`

Validation notes:
- The local reward path follows BigCodeBench's public unittest-style evaluator.
- BigCodeBench tasks may require third-party libraries beyond the base SEC environment. The raw import names are written to `bigcodebench_libs.txt` so the evaluation environment can be aligned before running the full benchmark.
