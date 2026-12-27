import io
import threading

import pytest
import requests
from PIL import Image

from knitsearch import web


@pytest.fixture
def address():
    app = web.server("unused", 0, guess=lambda image, model: [{"size": image.size}])
    threading.Thread(target=app.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{app.server_address[1]}"
    app.shutdown()
    app.server_close()


def test_page_and_photo(address):
    assert "sweater" in requests.get(address, timeout=5).text
    data = io.BytesIO()
    Image.new("RGB", (30, 40)).save(data, "PNG")
    r = requests.post(address + "/describe", data=data.getvalue(), timeout=5)
    assert r.json() == [{"size": [30, 40]}]


def test_bad_uploads_get_a_clear_error(address):
    r = requests.post(address + "/describe", data=b"not a photo", timeout=5)
    assert r.status_code == 400 and "photo" in r.json()["error"]
    assert requests.post(address + "/describe", timeout=5).status_code == 413
    assert requests.get(address + "/.env", timeout=5).status_code == 404
