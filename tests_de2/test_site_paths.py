"""DE2_PATH_MAP: stored paths keep the workstation's form; a container reads and writes through the map."""
import json

from data_engine import site_paths
from data_engine.dataset import Camera, Dataset, Part

MAP = r"C:\data_engine_data=/data_engine_data;G:\My Drive=/drive/mydrive;G:\My Drive\gpu-allocation=/drive/gpuq"


def test_unset_changes_nothing(monkeypatch):
    monkeypatch.delenv("DE2_PATH_MAP", raising=False)
    value = {"a": r"C:\data_engine_data\x", "b": ["G:\\My Drive\\v.mp4", 3]}
    assert site_paths.localize(value) == value
    assert site_paths.canonicalize(value) == value
    assert site_paths.local(r"C:\data_engine_data\x") == r"C:\data_engine_data\x"


def test_local_and_back(monkeypatch):
    monkeypatch.setenv("DE2_PATH_MAP", MAP)
    assert site_paths.local(r"C:\data_engine_data\_next\ws\source.json") == "/data_engine_data/_next/ws/source.json"
    assert site_paths.local(r"c:/DATA_ENGINE_DATA\ws") == "/data_engine_data/ws"
    assert site_paths.local(r"G:\My Drive\gpu-allocation\gpuq.py") == "/drive/gpuq/gpuq.py"  # longest prefix
    assert site_paths.local(r"G:\My Drive\FitnessData\a.mp4") == "/drive/mydrive/FitnessData/a.mp4"
    assert site_paths.local(r"C:\data_engine_data_other\x") == r"C:\data_engine_data_other\x"  # whole names only
    assert site_paths.local("felix-3") == "felix-3"
    assert site_paths.canonical("/data_engine_data/_next/ws") == r"C:\data_engine_data\_next\ws"
    assert site_paths.canonical("/drive/gpuq/gpuq.py") == r"G:\My Drive\gpu-allocation\gpuq.py"
    assert site_paths.canonical("/elsewhere/x") == "/elsewhere/x"
    for stored in (r"C:\data_engine_data\_next\ws\a.json", r"G:\My Drive\FitnessData\Reolink\c\1.mp4"):
        assert site_paths.canonical(site_paths.local(stored)) == stored


def test_dataset_round_trip(monkeypatch, tmp_path):
    monkeypatch.setenv("DE2_PATH_MAP", MAP)
    stored = r"G:\My Drive\FitnessData\Reolink\cam\1.mp4"
    path = tmp_path / "dataset.json"
    path.write_text(json.dumps(Dataset("s_1_2", "s", "1", "2", {"c": Camera(
        "c", None, 2048, 1536, 10.0, [Part(stored, 0, 5)])}).to_json()), encoding="utf-8")
    ds = Dataset.load(path)
    assert ds.cameras["c"].locate(0) == ("/drive/mydrive/FitnessData/Reolink/cam/1.mp4", 0)
    ds.save(path)
    assert json.loads(path.read_text(encoding="utf-8"))["cameras"]["c"]["parts"][0]["path"] == stored


def test_pipeline_json_round_trip(monkeypatch, tmp_path):
    from de2.pipeline.core import read_json, write_json
    monkeypatch.setenv("DE2_PATH_MAP", MAP)
    path = tmp_path / "m.json"
    write_json(path, {"store": "/data_engine_data/ws/detections/raw", "n": 1})
    assert json.loads(path.read_text(encoding="utf-8"))["store"] == r"C:\data_engine_data\ws\detections\raw"
    assert read_json(path) == {"store": "/data_engine_data/ws/detections/raw", "n": 1}


def test_gpu_job_lines_run_the_container_launcher(monkeypatch, tmp_path):
    """A pipeline in the container writes queue lines that gpuq runs on the GPU machine: the host's launcher of a GPU
    container (named as that machine names it), with the de2 command and the container's own data root. No
    interpreter or checkout of the workstation appears in them."""
    from de2.pipeline import gpu
    from de2.pipeline.core import Pipeline
    root = tmp_path / "data_engine_data" / "_next"
    root_text = str(root).replace(chr(92), "/")
    monkeypatch.setenv("DE2_PATH_MAP", rf"C:\data_engine_data={root_text.rsplit('/_next', 1)[0]}")
    monkeypatch.setattr(gpu, "LAUNCH", r"C:\services\hosts\h\de2-gpu.cmd")
    p = Pipeline("rec_20250101000000_20250101010000", root)
    value = gpu.job(p, "detect", 9, 30, "t", str(p.root))
    assert (rf'--cwd "C:\services\hosts\h" -- "C:\services\hosts\h\de2-gpu.cmd" gpu-stage '
            rf'rec_20250101000000_20250101010000 detect --data-root "{root.as_posix()}"') in value["run"]
    for text in (r'--repo "C:\services\hosts\h"', r'--cmd "\"C:\services\hosts\h\de2-gpu.cmd\" gpu-stage',
                 r'--data "C:\data_engine_data\_next\rec_', "--preemptible --resumable"):
        assert text in value["submit"], text
    assert "python.exe" not in value["submit"] + value["run"] and "-m de2" not in value["submit"] + value["run"]
    stored = json.loads(gpu.job_path(p, "detect").read_text(encoding="utf-8"))
    assert stored["marker"].startswith(r"C:\data_engine_data\_next\rec_")


def test_alignment_worker_gets_a_dataset_json_it_can_open(monkeypatch, tmp_path):
    """The alignment library reads dataset.json itself: under a path map it is handed a translated copy, never the
    stored file (whose video paths are the workstation's); without a map, the stored file."""
    from de2.pipeline import alignment
    from de2.pipeline.core import Pipeline
    p = Pipeline("rec_20250101000000_20250101010000", tmp_path)
    stored = {"cameras": {"c": {"parts": [{"path": r"G:\My Drive\FitnessData\videos\x\0.mp4", "count": 3}]}}}
    p.dataset_json.parent.mkdir(parents=True, exist_ok=True)
    p.dataset_json.write_text(json.dumps(stored), encoding="utf-8")
    monkeypatch.delenv("DE2_PATH_MAP", raising=False)
    assert alignment._dataset_json_here(p) == p.dataset_json
    monkeypatch.setenv("DE2_PATH_MAP", MAP)
    here = alignment._dataset_json_here(p)
    assert here != p.dataset_json and p.dir in here.parents
    assert json.loads(here.read_text(encoding="utf-8"))["cameras"]["c"]["parts"][0]["path"] \
        == "/drive/mydrive/FitnessData/videos/x/0.mp4"
    assert json.loads(p.dataset_json.read_text(encoding="utf-8")) == stored  # the stored file is untouched
