from maix_yolo_converter.env_utils import parse_conda_env_list, parse_docker_ps


def test_parse_conda_env_list():
    text = r"""
# conda environments:
base                  *  Q:\Miniconda3
joker                    Q:\Miniconda3\envs\joker
py311_env                Q:\Miniconda3\envs\py311_env
"""
    envs = parse_conda_env_list(text)
    assert [e.name for e in envs] == ["base", "joker", "py311_env"]
    assert envs[0].active is True
    assert envs[2].python.endswith(r"py311_env\python.exe")


def test_parse_docker_ps():
    text = "6340ac08939d|pulsar2|pulsar2:6.0|Up 3 minutes\n5a5d5b71bd03|my_tpu_env|sophgo/tpuc_dev:v3.2|Exited\n"
    containers = parse_docker_ps(text)
    assert containers[0].name == "pulsar2"
    assert containers[0].running is True
    assert containers[1].running is False
