# Alpamayo-Robot

Alpamayo-Robot is a Python robotics and inference workspace for experimenting with the Alpamayo R1 package, physical AI datasets, and local or remote inference flows.

## Repository Structure

```text
alpamayo_r1/
  config.py                         Runtime configuration
  helper.py                         Shared helper utilities
  load_physical_aiavdataset.py      Dataset-loading utilities
  test_alpamayo_r1_inference.py     Alpamayo R1 inference test
  test_inference.py                 Local inference test
  test_inference_remote_client.py   Remote inference client test
  test_inference_remote_server.py   Remote inference server test
README.md                           Project overview
```

## Setup

Create a Python environment from the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -U pip
```

Install the package requirements used by your target inference workflow. If this repository is used inside a larger Alpamayo environment, install that environment's dependencies first.

## Running Tests

Use the test modules as executable examples:

```bash
python -m alpamayo_r1.test_inference
python -m alpamayo_r1.test_alpamayo_r1_inference
```

For remote inference, start the server in one terminal and run the client in another:

```bash
python -m alpamayo_r1.test_inference_remote_server
python -m alpamayo_r1.test_inference_remote_client
```

## Notes

The repository is structured as an experimentation workspace. Keep model weights, datasets, credentials, and generated artifacts out of Git unless they are intentionally small and safe to publish.
