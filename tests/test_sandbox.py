from pathlib import Path

from scidiscovery.sandbox import DockerSandbox, check_code, parse_result

from .conftest import GOOD_CODE


def test_safe_code_passes():
    rep = check_code(GOOD_CODE)
    assert rep.ok, rep.violations


def test_blocked_imports_and_calls():
    for code in ("import subprocess\nprint('SCIDISCOVERY_RESULT: {}')",
                 "import socket\nprint('SCIDISCOVERY_RESULT: {}')",
                 "from urllib.request import urlopen\nprint('SCIDISCOVERY_RESULT: {}')",
                 "import os\nos.system('rm -rf /')\nprint('SCIDISCOVERY_RESULT: {}')",
                 "eval('1+1')\nprint('SCIDISCOVERY_RESULT: {}')",
                 "().__class__.__subclasses__()\nprint('SCIDISCOVERY_RESULT: {}')"):
        assert not check_code(code).ok, code


def test_network_dataset_rejected():
    rep = check_code("from sklearn.datasets import fetch_openml\nprint('SCIDISCOVERY_RESULT: {}')")
    assert not rep.ok and "no network" in rep.message()


def test_missing_marker_and_syntax_error():
    assert not check_code("print('hi')").ok
    assert "SyntaxError" in check_code("def (:").message()


def test_parse_result_last_marker_wins(tmp_path):
    out = 'noise\nSCIDISCOVERY_RESULT: {"a": 1}\nSCIDISCOVERY_RESULT: {"a": 2}\n'
    assert parse_result(out) == {"a": 2}
    assert parse_result("nothing") is None
    (tmp_path / "result.json").write_text('{"b": 3}')
    assert parse_result("nothing", tmp_path) == {"b": 3}


def test_docker_command_has_isolation_flags(tmp_path):
    sb = DockerSandbox(image="img:1", memory="1g", cpus=1, pids_limit=64, docker_bin="docker")
    cmd = sb.build_command("n1", tmp_path / "code", tmp_path / "out")
    joined = " ".join(cmd)
    for flag in ("--network none", "--read-only", "--cap-drop ALL", "--security-opt no-new-privileges",
                 "--memory 1g", "--memory-swap 1g", "--pids-limit 64", "--user 65534:65534", "--rm"):
        assert flag in joined, flag
    assert any(a.endswith(":/workspace/code:ro") for a in cmd)
    assert any(a.endswith(":/workspace/output:rw") for a in cmd)


def test_unavailable_docker_refuses_to_execute(tmp_path):
    sb = DockerSandbox(docker_bin=str(tmp_path / "no-such-docker"))
    res = sb.run(GOOD_CODE, tmp_path)
    assert res.status == "sandbox_unavailable"
    assert "NOT executed" in res.message
    assert not (tmp_path / "code" / "experiment.py").exists()


def test_unsafe_code_rejected_before_docker(tmp_path):
    sb = DockerSandbox(docker_bin=str(tmp_path / "no-such-docker"))
    res = sb.run("import subprocess\nprint('SCIDISCOVERY_RESULT: {}')", tmp_path)
    assert res.status == "rejected"


def test_dockerfile_exists():
    df = Path(__file__).resolve().parent.parent / "sandbox" / "Dockerfile"
    text = df.read_text()
    assert "USER 65534" in text and "scikit-learn" in text
