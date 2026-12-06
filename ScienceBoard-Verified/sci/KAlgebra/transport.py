"""Compatibility transport for the VM's legacy simple_http_server.

That server incorrectly parses partial TCP reads as complete HTTP requests.
In particular, sending headers before a small POST body produces two malformed
400 responses. Send each prepared instrumentation request in one socket write.
This is a client compatibility workaround, not a replacement for fixing the
server parser. All HTTP/payload failures still propagate to infrastructure skips.
"""
import http.client
import socket
from urllib.parse import urlsplit

import requests
from requests.structures import CaseInsensitiveDict


class KAlgebraAPIError(RuntimeError):
    """An unreadable application state must never be treated as a model error."""


def request(method, url, *, timeout, **kwargs):
    target = urlsplit(url)
    if target.scheme != "http" or not target.hostname:
        raise ValueError("KAlgebra instrumentation requires a direct HTTP URL")
    prepared = requests.Request(method, url, headers={"Connection": "close"}, **kwargs).prepare()
    body = prepared.body or b""
    if isinstance(body, str):
        body = body.encode("utf-8")
    if not isinstance(body, bytes):
        raise TypeError("KAlgebra instrumentation supports buffered request bodies only")
    if prepared.body is not None:
        prepared.headers["Content-Length"] = str(len(body))
    port = target.port or 80
    host = target.hostname if port == 80 else f"{target.hostname}:{port}"
    headers = [f"{prepared.method} {prepared.path_url} HTTP/1.1", f"Host: {host}"]
    headers.extend(f"{key}: {value}" for key, value in prepared.headers.items())
    wire = ("\r\n".join(headers) + "\r\n\r\n").encode("latin-1") + body
    try:
        with socket.create_connection((target.hostname, port), timeout=min(timeout, 10)) as connection:
            connection.settimeout(timeout)
            connection.sendall(wire)
            with http.client.HTTPResponse(connection) as incoming:
                incoming.begin()
                response = requests.Response()
                response.status_code = incoming.status
                response.reason = incoming.reason
                response.url = url
                response.request = prepared
                response.headers = CaseInsensitiveDict(incoming.getheaders())
                # Reject an HTTP error before reading its unframed body. The
                # broken 400 reply has no Content-Length and never closes.
                response.raise_for_status()
                response._content = incoming.read()
                response._content_consumed = True
                response.encoding = "utf-8"
                return response
    except (OSError, http.client.HTTPException, requests.RequestException) as error:
        raise KAlgebraAPIError(
            f"SCIENCEBOARD_KALGEBRA_INFRASTRUCTURE_ERROR: {method} {url}: "
            f"{type(error).__name__}: {error}"
        ) from error
