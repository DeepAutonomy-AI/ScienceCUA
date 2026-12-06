import sys
import os
import json
import string
import base64
import time
import uuid
import warnings

from dataclasses import dataclass, field
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path

from typing import Optional, List, Dict, Callable
from typing import Literal, Any, ClassVar

import requests
from requests import Response
from PIL import Image

sys.dont_write_bytecode = True
from . import utils
from .override import *

ModelType = Literal["openai", "anthropic"]
RoleType = Literal["system", "user", "assistant"]

MODEL_API_TIMING_ENV = "SCIENCEBOARD_MODEL_API_TIMING_PATH"
MODEL_API_TIMING_SCHEMA_VERSION = 1


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _api_timing_summary_path(events_path: Path) -> Path:
    return events_path.with_suffix(".summary.json")


def _read_api_timing_events(events_path: Path) -> tuple[list[Dict[str, Any]], int]:
    events: list[Dict[str, Any]] = []
    malformed = 0
    if not events_path.is_file():
        return events, malformed
    with events_path.open("r", encoding="utf-8") as stream:
        for line in stream:
            stripped = line.strip()
            if not stripped:
                continue
            try:
                event = json.loads(stripped)
            except json.JSONDecodeError:
                malformed += 1
                continue
            if isinstance(event, dict):
                events.append(event)
            else:
                malformed += 1
    return events, malformed


def _write_api_timing_summary(events_path: Path) -> None:
    events, malformed = _read_api_timing_events(events_path)
    starts = {
        str(event.get("request_id")): event
        for event in events
        if event.get("event") == "request_started" and event.get("request_id")
    }
    finishes = {
        str(event.get("request_id")): event
        for event in events
        if event.get("event") == "request_finished" and event.get("request_id")
    }
    finished = list(finishes.values())
    successful = [
        event
        for event in finished
        if event.get("outcome") == "response"
        and isinstance(event.get("http_status"), int)
        and 200 <= event["http_status"] < 300
    ]
    http_errors = [
        event
        for event in finished
        if event.get("outcome") == "response"
        and not (
            isinstance(event.get("http_status"), int)
            and 200 <= event["http_status"] < 300
        )
    ]
    transport_errors = [
        event for event in finished if event.get("outcome") == "exception"
    ]

    def duration(events_: list[Dict[str, Any]]) -> float:
        return round(
            sum(float(event.get("duration_ms") or 0.0) for event in events_),
            3,
        )

    inference_duration_ms = duration(successful)
    all_attempt_duration_ms = duration(finished)
    summary = {
        "schema_version": MODEL_API_TIMING_SCHEMA_VERSION,
        "updated_at": _utc_now(),
        "events_path": str(events_path),
        "clock": "time.perf_counter_ns",
        "metric": "successful_api_response_duration_ms",
        "metric_definition": (
            "Client-observed monotonic time spent inside model HTTP requests "
            "that returned a 2xx response. This excludes VM startup, environment "
            "initialization, observations, GUI action execution, evaluator time, "
            "retry backoff, and failed API attempts."
        ),
        "requests_started": len(starts),
        "requests_finished": len(finished),
        "requests_succeeded": len(successful),
        "requests_http_error": len(http_errors),
        "requests_transport_error": len(transport_errors),
        "requests_in_flight": len(set(starts) - set(finishes)),
        "in_flight_request_ids": sorted(set(starts) - set(finishes)),
        "inference_duration_ms": inference_duration_ms,
        "api_attempt_duration_ms": all_attempt_duration_ms,
        "failed_api_attempt_duration_ms": duration(
            http_errors + transport_errors
        ),
        "malformed_event_lines": malformed,
    }
    summary_path = _api_timing_summary_path(events_path)
    temporary = summary_path.with_name(
        summary_path.name + f".{os.getpid()}.tmp"
    )
    temporary.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, summary_path)


def _append_api_timing_event(events_path: Path, event: Dict[str, Any]) -> None:
    events_path.parent.mkdir(parents=True, exist_ok=True)
    with events_path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(event, ensure_ascii=False, separators=(",", ":")))
        stream.write("\n")
        stream.flush()
    _write_api_timing_summary(events_path)


@dataclass
class Content:
    PLACEHOLDER: ClassVar[str] = "..."

    def _asdict(
        self,
        style: ModelType = "openai",
        hide_text: bool = False,
        hide_image: bool = False,
        **_
    ) -> Dict[str, Any]:
        return getattr(self, f"_{style}")(
            hide_text=hide_text,
            hide_image=hide_image
        )

    def __dict_factory_override__(self) -> Dict[str, Any]:
        return self._asdict()


@dataclass
class TextContent(Content):
    text: str
    args: Dict[str, str] = field(default_factory=lambda: {})

    # overwrite Content._asdict()
    # asdict(TextContent(...)) will also be redirected here
    def _asdict(
        self,
        hide_text: bool = False,
        use_format: bool = False,
        **_
    ) -> Dict[str, Any]:
        text = self.text
        if use_format:
            formatter = string.Formatter()
            slots = [key for _, key, _, _ in formatter.parse(self.text) if key]

            args = {key: (
                self.args[key]
                if key in self.args and not hide_text
                else Content.PLACEHOLDER
            ) for key in slots}
            text = self.text.format(**args)

        return {
            "type": "text",
            "text": text
        }


@dataclass
class ImageContent(Content):
    image: Image.Image

    @property
    def base64_png(self):
        self.image.save(buffered:=BytesIO(), format="PNG")
        return base64.b64encode(buffered.getvalue()).decode()

    def _openai(self, hide_image: bool = False, **_) -> Dict[str, Any]:
        return {
            "type": "image_url",
            "image_url": {
                "url": (
                    Content.PLACEHOLDER if hide_image \
                        else f"data:image/png;base64,{self.base64_png}"
                ),
                "detail": "high"
            }
        }

    def _anthropic(self, hide_image: bool = False, **_) -> Dict[str, Any]:
        return {
            "type": "image",
            "source": {
                "type": "base64",
                "media_type": "image/png",
                "data": Content.PLACEHOLDER if hide_image else self.base64_png
            }
        }

    def _gui_actor(self, hide_image: bool = False, **_) -> Dict[str, Any]:
        return {
            "image_base64": f"data:image/png;base64,{self.base64_png}"
        }


@dataclass
class Message:
    # message's style follows model_style
    style: ModelType
    role: RoleType
    content: List[Content]
    context_window: Optional[int] = None

    def _asdict(
        self,
        show_context: bool = False,
        hide_text: bool = False,
        hide_image: bool = False
    ) -> Dict[str, Any]:
        result = {
            "role": self.role,
            "content": [
                content._asdict(
                    style=self.style,
                    hide_text=hide_text,
                    hide_image=hide_image,
                    use_format=self.role=="user"
                )
                for content in self.content
            ]
        }

        if show_context and self.context_window is not None:
            result["context_window"] = self.context_window
        return result

    def __dict_factory_override__(self) -> Dict[str, Any]:
        return self._asdict()


@dataclass
class Model:
    model_style: ModelType
    base_url: str
    model_name: str
    api_key: Optional[str] = None
    proxy: Optional[str] = None
    version: Optional[str] = None
    max_tokens: Optional[int] = 1500
    top_p: Optional[float] = 0.9
    temperature: Optional[float] = 0.5,
    reason_effort: Optional[str] = None

    def _api_timing_path(self) -> Optional[Path]:
        value = os.getenv(MODEL_API_TIMING_ENV, "").strip()
        return Path(value).expanduser().resolve() if value else None

    def _record_api_timing_event(
        self,
        events_path: Path,
        event: Dict[str, Any],
    ) -> None:
        try:
            _append_api_timing_event(events_path, event)
        except OSError as error:
            if not getattr(self, "_api_timing_warning_emitted", False):
                warnings.warn(
                    f"Unable to write model API timing telemetry: {error}",
                    RuntimeWarning,
                    stacklevel=2,
                )
                self._api_timing_warning_emitted = True

    def _timed_request(
        self,
        transport: str,
        request: Callable[[], Response],
    ) -> Response:
        events_path = self._api_timing_path()
        if events_path is None:
            return request()

        request_id = str(uuid.uuid4())
        self._record_api_timing_event(
            events_path,
            {
                "schema_version": MODEL_API_TIMING_SCHEMA_VERSION,
                "timestamp": _utc_now(),
                "event": "request_started",
                "request_id": request_id,
                "transport": transport,
                "model": self.model_name,
                "reasoning_effort": self.reason_effort,
            },
        )
        started_ns = time.perf_counter_ns()
        try:
            response = request()
        except BaseException as error:
            duration_ms = (time.perf_counter_ns() - started_ns) / 1_000_000
            self._record_api_timing_event(
                events_path,
                {
                    "schema_version": MODEL_API_TIMING_SCHEMA_VERSION,
                    "timestamp": _utc_now(),
                    "event": "request_finished",
                    "request_id": request_id,
                    "transport": transport,
                    "model": self.model_name,
                    "reasoning_effort": self.reason_effort,
                    "outcome": "exception",
                    "exception_type": type(error).__name__,
                    "duration_ms": round(duration_ms, 3),
                },
            )
            raise

        duration_ms = (time.perf_counter_ns() - started_ns) / 1_000_000
        self._record_api_timing_event(
            events_path,
            {
                "schema_version": MODEL_API_TIMING_SCHEMA_VERSION,
                "timestamp": _utc_now(),
                "event": "request_finished",
                "request_id": request_id,
                "transport": transport,
                "model": self.model_name,
                "reasoning_effort": self.reason_effort,
                "outcome": "response",
                "http_status": response.status_code,
                "duration_ms": round(duration_ms, 3),
            },
        )
        return response

    def message(
        self,
        role: Literal["system", "user", "assistant"],
        content: List[Content] = []
    ) -> Message:
        return Message(style=self.model_style, role=role, content=content)

    @property
    def proxies(self) -> Dict:
        return None if self.proxy is None else {
            "http": self.proxy,
            "https": self.proxy
        }

    def _request_openai(self, messages: Dict, timeout: int) -> Response:
        headers = {
            "Content-Type": "application/json",
        }

        if self.api_key is not None:
            headers["Authorization"] = f"Bearer {self.api_key}"

        payload = {
            "model": self.model_name,
            "messages": messages,
            "max_tokens": self.max_tokens,
            "top_p": self.top_p,
            "temperature": self.temperature,
            "reasoning_effort": self.reason_effort
        }

        if self.max_tokens is None:    del payload["max_tokens"]
        if self.top_p is None:         del payload["top_p"]
        if self.temperature is None:   del payload["temperature"]
        if self.reason_effort is None: del payload["reasoning_effort"]

        def request() -> Response:
            if (
                self.model_name.startswith("grok-")
                and os.getenv("SCIENCEBOARD_GROK_STREAM_CHAT") == "1"
            ):
                streaming_payload = {**payload, "stream": True}
                with requests.post(
                    self.base_url,
                    headers=headers,
                    proxies=self.proxies,
                    json=streaming_payload,
                    stream=True,
                    timeout=timeout,
                ) as response:
                    if response.status_code != 200:
                        response.content
                        return response
                    chunks: list[str] = []
                    content_chars = 0
                    finished = False
                    for raw_line in response.iter_lines():
                        line = raw_line.decode("utf-8", errors="replace").strip()
                        if not line.startswith("data:"):
                            continue
                        data = line[5:].strip()
                        if data == "[DONE]":
                            break
                        event = json.loads(data)
                        if "error" in event:
                            raise requests.RequestException(str(event["error"]))
                        for choice in event.get("choices", []):
                            content = choice.get("delta", {}).get("content")
                            if isinstance(content, str):
                                content_chars += len(content)
                                if content_chars > 20000:
                                    raise requests.RequestException(
                                        "Streaming Grok output exceeded the action response limit"
                                    )
                                chunks.append(content)
                            if choice.get("finish_reason") is not None:
                                finished = True
                        if finished:
                            break
                    if not chunks:
                        raise requests.RequestException("Streaming Grok response had no content")
                    assembled = Response()
                    assembled.status_code = 200
                    assembled._content = json.dumps(
                        {"choices": [{"message": {"role": "assistant", "content": "".join(chunks)}}]}
                    ).encode("utf-8")
                    assembled.headers["Content-Type"] = "application/json"
                    return assembled
            return requests.post(
                self.base_url,
                headers=headers,
                proxies=self.proxies,
                json=payload,
                timeout=timeout,
            )

        return self._timed_request("openai", request)

    def _request_anthropic(self, messages: Dict, timeout: int) -> Response:
        assert self.api_key is not None
        assert self.version is not None
        headers = {
            "x-api-key": self.api_key,
            "anthropic-version": self.version,
            "content-type": "application/json"
        }

        payload = {
            "model": self.model_name,
            "max_tokens": self.max_tokens,
            "messages": messages,
            "temperature": self.temperature,
            "top_p": self.top_p
        }

        return self._timed_request(
            "anthropic",
            lambda: requests.post(
                self.base_url,
                headers=headers,
                proxies=self.proxies,
                json=payload,
                timeout=timeout
            ),
        )

    def _request_gui_actor(self, messages: Dict, timeout: int) -> Response:
        content = messages[1]["content"]
        index = 0 if content[0]["type"] == "text" else 1
        payload = {
            "instruction": content[index]["text"],
            "image_base64": content[index ^ 1]["image_base64"],
            "model_name_or_path": self.model_name
        }

        return self._timed_request(
            "gui_actor",
            lambda: requests.post(
                self.base_url,
                proxies=self.proxies,
                json=payload,
                verify=False,
                timeout=timeout
            ),
        )

    def __call__(self, messages: Dict, timeout: int) -> Response:
        return getattr(self, f"_request_{self.model_style}")(messages, timeout)

    @staticmethod
    def _access_openai(response: Response) -> Message:
        message = response.json()["choices"][0]["message"]
        return Message(
            style="openai",
            role=message["role"],
            content=[TextContent(message["content"])]
        )

    @staticmethod
    def _access_anthropic(response: Response) -> Message:
        message = response.json()
        return Message(
            style="anthropic",
            role=message["role"],
            content=[TextContent(message["content"][0]["text"])]
        )

    @staticmethod
    def _access_gui_actor(response: Response) -> Message:
        message = response.json()
        return Message(
            style="gui_actor",
            role="assistant",
            content=[TextContent(json.dumps(message["xy"]))]
        )

    @utils.error_factory(None)
    def access(self, response: Response, context_window: int) -> Message:
        message = getattr(Model, f"_access_{self.model_style}")(response)
        message.context_window = context_window
        return message
