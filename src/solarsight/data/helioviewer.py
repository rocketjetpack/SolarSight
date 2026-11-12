"""
Provide a mechanism for fetching solar images from Helioviewer when provided
a date, time, observatory, instrument, and wavelength.
"""

import re
from typing import Literal

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from solarsight.models.helioviewer import (
    GET_CLOSEST_IMAGE_URL,
    GET_JP2_HEADER_URL,
    GET_JP2_IMAGE_URL,
    HelioviewerClosestImage,
    HelioviewerJP2Header,
    HelioviewerRequest,
)

USER_AGENT = "SolarSight/0.1.0"

# Transient statuses worth retrying. Helioviewer answers deterministic failures
# ("no data", "no image with id") with HTTP 500, so 500 is deliberately excluded.
RETRY_STATUSES = (429, 502, 503, 504)

Endpoint = Literal["getClosestImage", "getJP2Header", "getJP2Image"]
FetchErrorType = Literal["network", "http", "invalid_response"]


class HelioviewerFetchError(Exception):
    """A request to one Helioviewer endpoint failed."""

    def __init__(
        self,
        endpoint: Endpoint,
        error_type: FetchErrorType,
        message: str,
        status_code: int | None = None,
    ):
        super().__init__(f"{endpoint} {error_type} error: {message}")
        self.endpoint = endpoint
        self.error_type = error_type
        self.message = message
        self.status_code = status_code


def error_message(response: requests.Response) -> str:
    """Extract Helioviewer's message from a JSON or HTML error response."""
    if "json" in response.headers.get("Content-Type", ""):
        try:
            body = response.json()
        except ValueError:
            body = None
        if isinstance(body, dict) and "error" in body:
            return str(body["error"])

    match = re.search(r"Error:\s*(.+?)\s*<", response.text)
    return match.group(1) if match else response.text[:200]


def build_session() -> requests.Session:
    """A session that retries connection failures and transient statuses with backoff."""
    retry = Retry(
        total=5,
        backoff_factor=2,
        status_forcelist=RETRY_STATUSES,
        allowed_methods=frozenset({"GET"}),
        respect_retry_after_header=True,
        raise_on_status=False,
    )
    session = requests.Session()
    session.mount("https://", HTTPAdapter(max_retries=retry))
    session.headers["User-Agent"] = USER_AGENT
    return session


class HelioviewerClient:
    """Calls the three endpoints used to retrieve a JP2 image header-first.

    Every method returns a validated result or raises HelioviewerFetchError.
    """

    def __init__(
        self,
        session: requests.Session | None = None,
        timeout: tuple[float, float] = (10, 120),
    ):
        self.session = session or build_session()
        # (connect, read) timeouts in seconds.
        self.timeout = timeout

    def _get(self, endpoint: Endpoint, url: str, params: dict) -> requests.Response:
        try:
            response = self.session.get(url, params=params, timeout=self.timeout)
        except requests.RequestException as exc:
            raise HelioviewerFetchError(endpoint, "network", str(exc)) from exc

        if response.status_code != 200:
            raise HelioviewerFetchError(
                endpoint, "http", error_message(response), response.status_code
            )

        return response

    def closest_image(self, request: HelioviewerRequest, source_id: int) -> HelioviewerClosestImage:
        response = self._get(
            "getClosestImage", GET_CLOSEST_IMAGE_URL, request.params_for(source_id)
        )
        try:
            return HelioviewerClosestImage.model_validate(response.json())
        except ValueError as exc:
            # Invalid JSON or a response that fails validation.
            raise HelioviewerFetchError("getClosestImage", "invalid_response", str(exc)) from exc

    def jp2_header(self, image_id: int) -> HelioviewerJP2Header:
        response = self._get("getJP2Header", GET_JP2_HEADER_URL, {"id": image_id})
        try:
            return HelioviewerJP2Header.from_xml(response.content)
        except ValueError as exc:
            raise HelioviewerFetchError("getJP2Header", "invalid_response", str(exc)) from exc

    def jp2_image(self, request: HelioviewerRequest, source_id: int) -> bytes:
        """The raw JP2 bytes. Validate them with HelioviewerImage before use."""
        return self._get("getJP2Image", GET_JP2_IMAGE_URL, request.params_for(source_id)).content
