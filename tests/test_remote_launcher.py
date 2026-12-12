"""A detached worker must inherit environment values only through its environment."""
import json
import subprocess
import sys

from tools import remote


def test_worker_environment_is_private(tmp_path, monkeypatch):
    token = "sample-value-for-worker"
    monkeypatch.setenv("LSS_TEST_PRIVATE", token)
    payload = dict(name="probe", gpu=False, cpu_threads=2, python_args=[
        "-c", "import os; print(os.environ['LSS_TEST_PRIVATE'], os.environ['OMP_NUM_THREADS'])"
    ])
    script = remote.SUBMIT.replace("__ROOT__", repr(str(tmp_path))).replace(
        "__PYTHON__", repr(sys.executable)).replace("__PAYLOAD__", repr(json.dumps(payload)))
    popen = subprocess.Popen
    children = []

    def capture(args, **kwargs):
        assert token not in " ".join(args)
        child = popen(args, **kwargs)
        children.append(child)
        return child

    monkeypatch.setattr(subprocess, "Popen", capture)
    exec(script, {})
    assert children[0].wait(timeout=20) == 0
    folder = tmp_path / "notebooks/results/remote_jobs/probe"
    assert (folder / "run.log").read_text().strip() == token + " 2"
    assert token not in (folder / "receipt.json").read_text()
    assert json.loads((folder / "completed.json").read_text())["exit_code"] == 0
