from __future__ import annotations

import asyncio
import http
import logging
import time
import traceback
from collections.abc import Callable, Mapping
from contextlib import ExitStack
from typing import Any

import websockets.exceptions
import websockets.frames
import websockets.sync.client

from . import msgpack_numpy

logger = logging.getLogger(__name__)


class WebsocketPolicyClient:
    """Synchronous MsgPack/NumPy policy client shared by simulator evaluators."""

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int | None = None,
        *,
        api_key: str | None = None,
        retry_interval_s: float = 5.0,
        connect_timeout_s: float | None = None,
        inference_timeout_s: float | None = None,
    ) -> None:
        self._uri = host if host.startswith(("ws://", "wss://")) else f"ws://{host}"
        if port is not None:
            self._uri += f":{port}"
        self._api_key = api_key
        self._retry_interval_s = float(retry_interval_s)
        self._connect_timeout_s = connect_timeout_s
        self._inference_timeout_s = inference_timeout_s
        self._packer = msgpack_numpy.Packer()
        self._ws, self._metadata, self._session = self._wait_for_server()

    @property
    def metadata(self) -> dict[str, Any]:
        return dict(self._metadata)

    def _wait_for_server(self):
        logger.info("Waiting for policy server at %s", self._uri)
        started = time.monotonic()
        def remaining():
            if self._connect_timeout_s is None:
                return None
            return max(0.0, self._connect_timeout_s - (time.monotonic() - started))

        while True:
            try:
                headers = (
                    {"Authorization": f"Api-Key {self._api_key}"}
                    if self._api_key
                    else None
                )
                # Keep the context alive across requests. A failed handshake
                # must release the socket before retrying or propagating an error.
                with ExitStack() as session:
                    connection = session.enter_context(websockets.sync.client.connect(
                        self._uri,
                        compression=None,
                        max_size=None,
                        additional_headers=headers,
                        open_timeout=remaining() if self._connect_timeout_s is not None else 10,
                    ))
                    metadata = msgpack_numpy.unpackb(connection.recv(timeout=remaining()))
                    if not isinstance(metadata, dict):
                        raise TypeError("Policy server metadata must be a mapping")
                    return connection, metadata, session.pop_all()
            except (ConnectionRefusedError, OSError) as exc:
                if (
                    self._connect_timeout_s is not None
                    and time.monotonic() - started >= self._connect_timeout_s
                ):
                    raise TimeoutError(
                        f"Timed out connecting to policy server at {self._uri}"
                    ) from exc
                delay = remaining()
                time.sleep(self._retry_interval_s if delay is None else min(delay, self._retry_interval_s))

    def infer(self, observation: Mapping[str, Any]) -> dict[str, Any]:
        self._ws.send(self._packer.pack(dict(observation)))
        response = self._ws.recv(timeout=self._inference_timeout_s)
        if isinstance(response, str):
            raise RuntimeError(f"Error in inference server:\n{response}")
        result = msgpack_numpy.unpackb(response)
        if not isinstance(result, dict):
            raise TypeError("Policy server response must be a mapping")
        return result

    def close(self) -> None:
        if self._ws is not None:
            self._session.close()
            self._ws = None

    def __enter__(self) -> WebsocketPolicyClient:
        return self

    def __exit__(self, *_args: Any) -> None:
        self.close()


class WebsocketPolicyServer:
    """Serve a callable policy using the OpenPI-compatible websocket protocol."""

    def __init__(
        self,
        infer: Callable[[dict[str, Any]], dict[str, Any]],
        *,
        host: str = "0.0.0.0",
        port: int = 8000,
        metadata: Mapping[str, Any] | None = None,
    ) -> None:
        self._infer = infer
        self._host = host
        self._port = int(port)
        self._metadata = dict(metadata or {})

    def serve_forever(self) -> None:
        asyncio.run(self._run())

    async def _run(self) -> None:
        try:
            from websockets.asyncio import server as asyncio_server
        except ImportError as exc:
            raise RuntimeError(
                "WebsocketPolicyServer requires websockets>=14; the synchronous "
                "WebsocketPolicyClient remains compatible with websockets 12."
            ) from exc

        async with asyncio_server.serve(
            self._handler,
            self._host,
            self._port,
            compression=None,
            max_size=None,
            ping_interval=None,
            process_request=_health_check,
        ) as server:
            await server.serve_forever()

    async def _handler(self, websocket: Any) -> None:
        packer = msgpack_numpy.Packer()
        await websocket.send(packer.pack(self._metadata))
        previous_total_s: float | None = None
        while True:
            try:
                started = time.monotonic()
                observation = msgpack_numpy.unpackb(await websocket.recv())
                infer_started = time.monotonic()
                result = self._infer(observation)
                infer_s = time.monotonic() - infer_started
                result["server_timing"] = {"infer_ms": infer_s * 1000.0}
                if previous_total_s is not None:
                    result["server_timing"]["prev_total_ms"] = previous_total_s * 1000.0
                await websocket.send(packer.pack(result))
                previous_total_s = time.monotonic() - started
            except websockets.exceptions.ConnectionClosed:
                break
            except Exception:
                await websocket.send(traceback.format_exc())
                await websocket.close(
                    code=websockets.frames.CloseCode.INTERNAL_ERROR,
                    reason="Internal server error; traceback sent in previous frame.",
                )
                raise


def _health_check(connection, request):
    if request.path == "/healthz":
        return connection.respond(http.HTTPStatus.OK, "OK\n")
    return None
