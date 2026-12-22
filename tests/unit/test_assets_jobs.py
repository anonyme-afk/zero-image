import time
import pytest
from PIL import Image
from zero_image.assets.store import AssetStore
from zero_image.jobs.manager import JobManager
from zero_image.engine.errors import AssetNotFoundError, JobNotFoundError


def test_asset_store_roundtrip(tmp_path):
    store = AssetStore(tmp_path / "out")
    img = Image.new("RGB", (32, 24), (200, 10, 10))
    rec = store.save_image(img, "png", {"prompt": "test"})
    assert rec["width"] == 32 and rec["height"] == 24
    assert store.get(rec["id"])["metadata"]["prompt"] == "test"
    loaded = store.load_image(rec["id"])
    assert loaded.size == (32, 24)
    assert len(store.list()) == 1
    with pytest.raises(AssetNotFoundError):
        store.get("../../etc/passwd")
    with pytest.raises(AssetNotFoundError):
        store.get("gen_0000000000000_deadbeef")


def test_job_manager_success_failure_cancel():
    jm = JobManager(max_workers=1)

    def ok(job, progress, cancel):
        progress({"step": 1})
        return {"value": 42}

    j = jm.submit("ok", {}, ok)
    done = jm.wait(j.id, timeout=10)
    assert done.status == "succeeded" and done.result == {"value": 42}

    def boom(job, progress, cancel):
        raise RuntimeError("nope")

    j2 = jm.submit("boom", {}, boom)
    assert jm.wait(j2.id, timeout=10).status == "failed"

    def slow(job, progress, cancel):
        for i in range(200):
            if cancel.is_set():
                from zero_image.engine.errors import JobCancelledError
                raise JobCancelledError("stop")
            time.sleep(0.01)
        return {}

    j3 = jm.submit("slow", {}, slow)
    time.sleep(0.05)
    jm.cancel(j3.id)
    assert jm.wait(j3.id, timeout=10).status == "cancelled"
    with pytest.raises(JobNotFoundError):
        jm.get("nope")
