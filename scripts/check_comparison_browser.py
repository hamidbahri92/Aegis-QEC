import hashlib
import json
import os
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from playwright.sync_api import sync_playwright

with TemporaryDirectory() as tmp, sync_playwright() as pw:
    b = pw.chromium.launch(executable_path=shutil.which("chromium"))
    p = b.new_page()
    p.set_default_timeout(12000)
    p.goto("http://127.0.0.1:8501")

    def click(s):
        p.get_by_text(s, exact=True).first.click()

    def save(s):
        with p.expect_download() as e:
            click(s)
        f = e.value
        f.save_as(Path(tmp) / f.suggested_filename)
        return Path(tmp) / f.suggested_filename

    click("Compare decoders")
    click("Include simulated detector samples and truth in a separate replay file")
    click("Run comparison")
    p.get_by_text("Candidate minus baseline", exact=False).first.wait_for()
    record = save("Download replay with samples")
    h = save("Download offline report")
    q = b.new_page()
    q.set_content(h.read_text())
    assert "Candidate minus baseline" in q.inner_text("body")
    click("Verify a replay")
    p.locator("input[type=file]").first.set_input_files(record)
    p.get_by_label("Expected SHA-256").fill(hashlib.sha256(record.read_bytes()).hexdigest())
    p.get_by_label("Expected SHA-256").press("Enter")
    click("Verify and replay")
    p.get_by_text("Sample hashes, predictions", exact=False).wait_for()
    if os.environ.get("AEGIS_TEST_QUALIFICATION") == "1":
        p.get_by_role("button", name="Measure replay", exact=True).press("Enter")
        p.get_by_text("Download all attempts", exact=True).wait_for(timeout=420000)
        report = json.loads(save("Download all attempts").read_bytes())
        assert len(report["pairs"]) == 12
        assert all(row["ok"] == 12 for row in report["counts"])
    click("Compare saved predictions")
    a = save("Baseline example")
    c = save("Candidate example")
    inputs = p.locator("input[type=file]")
    inputs.nth(0).set_input_files(a)
    inputs.nth(1).set_input_files(c)
    click("Check predictions")
    p.get_by_text("Baseline: Baseline", exact=False).wait_for()
    d = json.loads(c.read_text())
    d["shot_ids"] = [1, 0, 2]
    inputs.nth(1).set_input_files(
        {"name": "changed.json", "mimeType": "application/json", "buffer": json.dumps(d).encode()}
    )
    p.get_by_text("Previous run", exact=False).first.wait_for()
    click("Check predictions")
    p.get_by_text("Mismatch in shot_ids", exact=False).wait_for()
    assert "Baseline: Baseline" in p.inner_text("body")
    print("Browser passed")
    b.close()
