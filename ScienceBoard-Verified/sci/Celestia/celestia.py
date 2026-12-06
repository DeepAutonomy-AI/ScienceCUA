import sys
import os
import json
import socket
import subprocess

from typing import Dict, Any, Self
from urllib.parse import urlparse

import requests
from PIL import Image

sys.dont_write_bytecode = True
from ..base import Manager
from ..vm import VManager


class ManagerMixin:
    STARTUP_WAIT_TIME = 5

    def __init__(self, ip: str, port: int) -> None:
        # legality is not checked due to inner usage
        self.base_url = f"http://{ip}:{port}"
        self._get = lambda path: requests.get(
            self.base_url + path,
            timeout=Manager.HOMO_TIMEOUT
        )
        self._post = lambda path, **kwargs: requests.post(
            self.base_url + path,
            timeout=Manager.HOMO_TIMEOUT,
            **kwargs
        )

    def status_version(self) -> str:
        return self._get("/version").text

    def status_dump(self, query) -> Dict[str, Any]:
        # celestia-kai's HTTP server may dispatch the handler before the
        # request body arrives when headers and body are sent as separate
        # writes; parsing the empty body aborts the app. Send the whole
        # request atomically in a single write instead of using requests.
        parsed = urlparse(self.base_url)
        payload = json.dumps(query).encode()
        request = b"\r\n".join([
            b"POST /dump HTTP/1.1",
            f"Host: {parsed.hostname}:{parsed.port}".encode(),
            b"Content-Type: application/json",
            f"Content-Length: {len(payload)}".encode(),
            b"", b""
        ]) + payload

        with socket.create_connection(
            (parsed.hostname, parsed.port),
            timeout=Manager.HOMO_TIMEOUT
        ) as sock:
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            sock.sendall(request)

            response = b""
            while b"\r\n\r\n" not in response:
                chunk = sock.recv(65536)
                if not chunk:
                    break
                response += chunk

            header_blob, _, body = response.partition(b"\r\n\r\n")
            length = None
            for line in header_blob.decode("iso-8859-1").split("\r\n")[1:]:
                name, _, value = line.partition(":")
                if name.strip().lower() == "content-length":
                    length = int(value.strip())
            if length is not None:
                while len(body) < length:
                    chunk = sock.recv(65536)
                    if not chunk:
                        break
                    body += chunk
                body = body[:length]
            else:
                # no Content-Length: fall back to reading until close
                while True:
                    chunk = sock.recv(65536)
                    if not chunk:
                        break
                    body += chunk

        return json.loads(body.decode())


class RawManager(Manager, ManagerMixin):
    def __init__(
        self,
        bin_path: str,
        lib_path: str,
        version: str = "0.1",
        port: int = 8000
    ) -> None:
        super().__init__(version)

        assert port in range(1024, 65536)
        self.port = port

        # MRO: RawManager -> Manager -> ManagerMixin -> object
        super(Manager, self).__init__("localhost", port)

        assert os.path.isfile(bin_path)
        self.bin_path = bin_path

        assert os.path.isdir(lib_path)
        self.lib_path = lib_path

    def __call__(self, _) -> None:
        raise NotImplementedError

    def __enter__(self) -> Self:
        env = os.environ.copy()
        env["LD_LIBRARY_PATH"] = self.lib_path
        self.process = subprocess.Popen(
            [self.bin_path, str(self.port)],
            env=env,
            text=True
        )

        Manager.pause(self.STARTUP_WAIT_TIME)
        assert self.status_version() == self.version
        return super().__enter__()

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.process.kill()
        super().__exit__(exc_type, exc_value, traceback)

    def screenshot(self) -> Image.Image:
        raise NotImplementedError


class VMManager(VManager, ManagerMixin):
    def __init__(
        self,
        *args,
        port: int = 8000,
        **kwargs
    ) -> None:
        super().__init__(*args, **kwargs)

        assert port in range(1024, 65536)
        self.port = port

    def _post__enter__(self) -> None:
        # MRO: VMManager -> VManager -> Manager -> ManagerMixin -> object
        super(Manager, self).__init__(self.controller.vm_ip, self.port)

    def __enter__(self) -> Self:
        self = super().__enter__()
        self._post__enter__()
        return self
