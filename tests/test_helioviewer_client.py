from datetime import UTC, datetime

import pytest
import requests
from jp2_factory import make_fits, make_jp2

from solarsight.data.helioviewer import HelioviewerClient, HelioviewerFetchError
from solarsight.models.helioviewer import (
    GET_CLOSEST_IMAGE_URL,
    GET_JP2_HEADER_URL,
    GET_JP2_IMAGE_URL,
    HelioviewerRequest,
)

REQUEST = HelioviewerRequest(
    date=datetime(2012, 5, 15, 0, 0, 0, 340000, tzinfo=UTC), source_ids=(10, 11)
)


def make_response(status: int = 200, body: bytes = b"", content_type: str = "application/json"):
    response = requests.Response()
    response.status_code = status
    response._content = body
    response.headers["Content-Type"] = content_type
    response.encoding = "utf-8"
    return response


class FakeSession:
    def __init__(self, *outcomes):
        self.outcomes = list(outcomes)
        self.calls = []

    def get(self, url, params=None, timeout=None):
        self.calls.append((url, params, timeout))
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def test_closest_image_returns_validated_id():
    session = FakeSession(make_response(body=b'{"id": "25210063", "name": "AIA 171"}'))

    closest = HelioviewerClient(session=session).closest_image(REQUEST, 10)

    assert closest.id == 25210063
    url, params, timeout = session.calls[0]
    assert url == GET_CLOSEST_IMAGE_URL
    assert params == {"date": "2012-05-15T00:00:00.340Z", "sourceId": 10}
    assert timeout == (10, 120)


def test_jp2_header_parses_xml():
    xml_response = make_response(body=make_jp2(make_fits()), content_type="text/xml")
    session = FakeSession(xml_response)

    header = HelioviewerClient(session=session).jp2_header(25210063)

    assert header.wavelength_angstrom == 171
    assert session.calls[0][:2] == (GET_JP2_HEADER_URL, {"id": 25210063})


def test_jp2_image_returns_raw_bytes():
    jp2 = make_jp2(make_fits())
    session = FakeSession(make_response(body=jp2, content_type="image/jp2"))

    assert HelioviewerClient(session=session).jp2_image(REQUEST, 10) == jp2
    assert session.calls[0][0] == GET_JP2_IMAGE_URL


def test_json_server_error_keeps_message_and_status():
    body = b'{"error":"No data of the requested type () are currently available.","errno":10}'
    session = FakeSession(make_response(status=500, body=body))

    with pytest.raises(HelioviewerFetchError) as caught:
        HelioviewerClient(session=session).closest_image(REQUEST, 10)

    error = caught.value
    assert (error.endpoint, error.error_type, error.status_code) == ("getClosestImage", "http", 500)
    assert error.message == "No data of the requested type () are currently available."


def test_html_error_page_message_is_extracted():
    page = (
        b"<html><body><div>Error: Invalid date string. Please enter a date of the form "
        b"2003-10-06T00:00:00.000Z        </div></body></html>"
    )
    session = FakeSession(make_response(status=400, body=page, content_type="text/html"))

    with pytest.raises(HelioviewerFetchError) as caught:
        HelioviewerClient(session=session).jp2_image(REQUEST, 10)

    assert caught.value.status_code == 400
    assert caught.value.message.startswith("Invalid date string.")


def test_invalid_json_is_an_invalid_response():
    session = FakeSession(make_response(body=b"<html>not json</html>"))

    with pytest.raises(HelioviewerFetchError) as caught:
        HelioviewerClient(session=session).closest_image(REQUEST, 10)

    assert caught.value.error_type == "invalid_response"


def test_header_without_xml_is_an_invalid_response():
    session = FakeSession(make_response(body=b"nothing here", content_type="text/xml"))

    with pytest.raises(HelioviewerFetchError) as caught:
        HelioviewerClient(session=session).jp2_header(1)

    assert (caught.value.endpoint, caught.value.error_type) == ("getJP2Header", "invalid_response")


def test_connection_failure_is_a_network_error():
    session = FakeSession(requests.ConnectionError("connection refused"))

    with pytest.raises(HelioviewerFetchError) as caught:
        HelioviewerClient(session=session).closest_image(REQUEST, 10)

    assert caught.value.error_type == "network"
    assert caught.value.status_code is None


def test_default_session_retries_transient_statuses_but_not_500():
    session = HelioviewerClient().session
    retry = session.get_adapter("https://api.helioviewer.org/v2/").max_retries

    assert set(retry.status_forcelist) == {429, 502, 503, 504}
    assert retry.total == 5
    assert retry.respect_retry_after_header
    assert session.headers["User-Agent"] == "SolarSight/0.1.0"
