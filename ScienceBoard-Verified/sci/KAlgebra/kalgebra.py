import sys
import os
import subprocess
import logging
import time

from typing import List, Dict, Union, Self

from PIL import Image

sys.dont_write_bytecode = True
from ..base import Manager
from ..vm import VManager
from .transport import KAlgebraAPIError, request
from .coordinates import cartesian_point_status, query_point_status


class ManagerMixin:
    def __init__(self, ip: str, port: int) -> None:
        # legality is not checked due to inner usage
        self.base_url = f"http://{ip}:{port}"
        self._get = lambda path: request("GET", self.base_url + path, timeout=Manager.HOMO_TIMEOUT)
        self._post = lambda path, **kwargs: request(
            "POST", self.base_url + path, timeout=Manager.HOMO_TIMEOUT, **kwargs
        )

    def _state_json(self, path, *, points=None, timeout=None):
        # Only read-only state queries are retried. Adding a function is never
        # blindly replayed after an ambiguous transport failure.
        for attempt in range(3):
            try:
                response = request(
                    "GET" if points is None else "POST", self.base_url + path,
                    timeout=Manager.HOMO_TIMEOUT if timeout is None else timeout,
                    **({} if points is None else {"json": points}),
                )
                payload = response.json()
                if path == "/vars":
                    if not isinstance(payload, dict):
                        raise ValueError("variable state is not an object")
                else:
                    if isinstance(payload, dict):
                        payload = [payload]
                    if not isinstance(payload, list) or not all(isinstance(row, dict) for row in payload):
                        raise ValueError("function state is not an array of objects")
                return payload
            except (KAlgebraAPIError, ValueError) as error:
                logging.getLogger(__name__).warning(
                    "SCIENCEBOARD_KALGEBRA_STATE_RETRY path=%s attempt=%s error=%s", path, attempt + 1, error
                )
                if attempt == 2:
                    raise KAlgebraAPIError(
                        f"SCIENCEBOARD_KALGEBRA_INFRASTRUCTURE_ERROR: cannot read {path} after 3 attempts: {error}"
                    ) from error
                time.sleep(0.2)

    def status_version(self) -> str:
        return self._get("/version").text

    def status_vars(self) -> Dict[str, str]:
        return self._state_json("/vars")

    def status_func(
        self,
        points: List[List[float]],
        dim: int = None,
        *,
        timeout: float = None,
        point_space: str = "native"
    ) -> List[Dict["str", Union[bool, str]]]:
        if point_space not in ("native", "cartesian"):
            raise ValueError(f"Unknown KAlgebra point space: {point_space!r}")
        if dim is None:
            dim = len(points[0])

        path = f"/func/{dim}d"
        if dim == 2 and point_space == "cartesian" and points:
            query = lambda converted: self._state_json(path, points=converted, timeout=timeout)
            rows = query_point_status(points, query([]), query)
            return cartesian_point_status(points, rows, query)
        return self._state_json(path, points=points, timeout=timeout)

    def operate_tab(self, index: int) -> bool:
        assert isinstance(index, int)
        assert index >= 0 and index < 4
        return self._post("/tab", json=index).text == "OK"

    def operate_func2d(self, expr: str) -> bool:
        return self._post("/add/2d", data=expr).text == "OK"

    def operate_func3d(self, expr: str) -> bool:
        return self._post("/add/3d", data=expr).text == "OK"

class RawManager(Manager, ManagerMixin):
    def __init__(
        self,
        bin_path: str,
        lib_path: str,
        version: str = "0.3",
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
            stdout=subprocess.PIPE,
            text=True
        )

        Manager.pause()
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
