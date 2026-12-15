# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""A TCP proxy that can freeze the connection to a storage server."""

import select
import socket
import threading


class FreezeProxy:
    """Forward bytes unchanged from 127.0.0.1:``port`` to ``upstream``.

    ``freeze`` stops forwarding in both directions; accepted connections stay
    open and send nothing, like a storage server that hangs. ``thaw`` resumes.
    Bytes are never rewritten, so a request signed for the proxy's Host stays
    valid.
    """

    def __init__(self, upstream: tuple[str, int]) -> None:
        self._upstream = upstream
        self._flowing = threading.Event()
        self._flowing.set()
        self._closed = threading.Event()
        self._lock = threading.Lock()
        self._sockets: set[socket.socket] = set()
        self._threads: list[threading.Thread] = []
        self._listener = socket.create_server(("127.0.0.1", 0))
        self.port = self._listener.getsockname()[1]
        self._spawn(self._accept)

    def freeze(self) -> None:
        self._flowing.clear()

    def thaw(self) -> None:
        self._flowing.set()

    def close(self) -> None:
        self._closed.set()
        self._flowing.set()
        with self._lock:
            sockets = tuple(self._sockets)
            threads = tuple(self._threads)
        for sock in sockets:
            _shutdown(sock)
        for thread in threads:
            thread.join(5)
        self._listener.close()

    def _spawn(self, target, *args) -> None:
        thread = threading.Thread(target=target, args=args, daemon=True)
        # Started under the lock, so close() never joins an unstarted thread.
        with self._lock:
            self._threads.append(thread)
            thread.start()

    def _track(self, sock: socket.socket) -> None:
        with self._lock:
            self._sockets.add(sock)

    def _wait_flowing(self) -> bool:
        while not self._flowing.wait(0.05):
            if self._closed.is_set():
                return False
        return not self._closed.is_set()

    def _accept(self) -> None:
        # Closing a listener does not wake a blocked accept, so poll instead.
        while not self._closed.is_set():
            try:
                ready, _, _ = select.select([self._listener], [], [], 0.05)
                if not ready:
                    continue
                client, _address = self._listener.accept()
            except (OSError, ValueError):
                return
            self._track(client)
            self._spawn(self._connect, client)

    def _connect(self, client: socket.socket) -> None:
        # A new connection made while frozen is held, not refused.
        if not self._wait_flowing():
            _shutdown(client)
            return
        try:
            server = socket.create_connection(self._upstream)
        except OSError:
            _shutdown(client)
            return
        self._track(server)
        self._spawn(self._pump, server, client)
        self._pump(client, server)

    def _pump(self, source: socket.socket, target: socket.socket) -> None:
        try:
            while self._wait_flowing():
                ready, _, _ = select.select([source], [], [], 0.05)
                if not ready:
                    continue
                data = source.recv(65536)
                if not data:
                    break
                # Bytes read just before a freeze wait for the thaw.
                if not self._wait_flowing():
                    break
                target.sendall(data)
        except (OSError, ValueError):
            # ValueError: the other direction closed this socket under select.
            pass
        _shutdown(source)
        _shutdown(target)


def _shutdown(sock: socket.socket) -> None:
    try:
        sock.shutdown(socket.SHUT_RDWR)
    except OSError:
        pass
    sock.close()
