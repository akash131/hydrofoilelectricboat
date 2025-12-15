"""
Real-time telemetry streaming.

This module provides real-time telemetry distribution
using pub/sub pattern.
"""

from dataclasses import dataclass
from typing import Optional, Dict, Any, List, Callable, Set
from threading import Lock, Thread
from queue import Queue, Empty
import json
import time
import socket

from hydrofoil.telemetry.logging import LogEntry


@dataclass
class TelemetryPacket:
    """Network telemetry packet."""

    sequence: int
    timestamp: float
    data: Dict[str, Any]

    def to_json(self) -> str:
        """Convert to JSON string."""
        return json.dumps({
            "seq": self.sequence,
            "ts": self.timestamp,
            "data": self.data,
        })

    @classmethod
    def from_json(cls, json_str: str) -> "TelemetryPacket":
        """Create from JSON string."""
        d = json.loads(json_str)
        return cls(
            sequence=d["seq"],
            timestamp=d["ts"],
            data=d["data"],
        )


class TelemetrySubscriber:
    """
    Subscriber interface for telemetry data.
    """

    def on_telemetry(self, entry: LogEntry) -> None:
        """Called when new telemetry is available."""
        pass

    def on_event(self, event_type: str, data: Dict[str, Any]) -> None:
        """Called when an event occurs."""
        pass

    def on_disconnect(self) -> None:
        """Called when telemetry stream disconnects."""
        pass


class TelemetryStreamer:
    """
    Real-time telemetry streamer.

    Distributes telemetry to multiple subscribers using
    a publisher-subscriber pattern.
    """

    def __init__(self, buffer_size: int = 100):
        """
        Initialize telemetry streamer.

        Args:
            buffer_size: Size of telemetry buffer
        """
        self._subscribers: Set[TelemetrySubscriber] = set()
        self._callbacks: List[Callable[[LogEntry], None]] = []
        self._event_callbacks: List[Callable[[str, Dict], None]] = []
        self._lock = Lock()
        self._sequence = 0
        self._last_entry: Optional[LogEntry] = None

        # Network streaming
        self._udp_socket: Optional[socket.socket] = None
        self._tcp_server: Optional[socket.socket] = None
        self._tcp_clients: List[socket.socket] = []
        self._streaming = False

        # Buffer for late subscribers
        self._buffer: List[LogEntry] = []
        self._buffer_size = buffer_size

    def subscribe(self, subscriber: TelemetrySubscriber) -> None:
        """Add a telemetry subscriber."""
        with self._lock:
            self._subscribers.add(subscriber)

    def unsubscribe(self, subscriber: TelemetrySubscriber) -> None:
        """Remove a telemetry subscriber."""
        with self._lock:
            self._subscribers.discard(subscriber)

    def add_callback(self, callback: Callable[[LogEntry], None]) -> None:
        """Add a callback function for telemetry."""
        with self._lock:
            self._callbacks.append(callback)

    def add_event_callback(self, callback: Callable[[str, Dict], None]) -> None:
        """Add a callback for events."""
        with self._lock:
            self._event_callbacks.append(callback)

    def publish(self, entry: LogEntry) -> None:
        """
        Publish telemetry to all subscribers.

        Args:
            entry: Telemetry entry
        """
        with self._lock:
            self._sequence += 1
            self._last_entry = entry

            # Buffer
            self._buffer.append(entry)
            if len(self._buffer) > self._buffer_size:
                self._buffer.pop(0)

            # Notify subscribers
            for subscriber in self._subscribers:
                try:
                    subscriber.on_telemetry(entry)
                except Exception:
                    pass

            # Callbacks
            for callback in self._callbacks:
                try:
                    callback(entry)
                except Exception:
                    pass

        # Network streaming
        if self._streaming:
            self._broadcast_telemetry(entry)

    def publish_event(self, event_type: str, data: Dict[str, Any]) -> None:
        """
        Publish an event to all subscribers.

        Args:
            event_type: Type of event
            data: Event data
        """
        with self._lock:
            for subscriber in self._subscribers:
                try:
                    subscriber.on_event(event_type, data)
                except Exception:
                    pass

            for callback in self._event_callbacks:
                try:
                    callback(event_type, data)
                except Exception:
                    pass

    def get_latest(self) -> Optional[LogEntry]:
        """Get most recent telemetry entry."""
        return self._last_entry

    def get_buffer(self) -> List[LogEntry]:
        """Get buffered entries."""
        with self._lock:
            return list(self._buffer)

    def start_udp_stream(self, host: str = "0.0.0.0", port: int = 5000) -> None:
        """
        Start UDP telemetry broadcast.

        Args:
            host: Broadcast address
            port: UDP port
        """
        self._udp_socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._udp_socket.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
        self._udp_target = (host, port)
        self._streaming = True

    def start_tcp_server(self, host: str = "0.0.0.0", port: int = 5001) -> None:
        """
        Start TCP telemetry server.

        Args:
            host: Server address
            port: TCP port
        """
        self._tcp_server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._tcp_server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._tcp_server.bind((host, port))
        self._tcp_server.listen(5)
        self._tcp_server.setblocking(False)
        self._streaming = True

        # Start accept thread
        Thread(target=self._accept_clients, daemon=True).start()

    def _accept_clients(self) -> None:
        """Accept TCP client connections."""
        while self._streaming and self._tcp_server:
            try:
                client, addr = self._tcp_server.accept()
                with self._lock:
                    self._tcp_clients.append(client)
            except BlockingIOError:
                time.sleep(0.1)
            except Exception:
                break

    def _broadcast_telemetry(self, entry: LogEntry) -> None:
        """Broadcast telemetry over network."""
        packet = TelemetryPacket(
            sequence=self._sequence,
            timestamp=entry.timestamp,
            data=entry.to_dict(),
        )
        message = packet.to_json().encode()

        # UDP broadcast
        if self._udp_socket:
            try:
                self._udp_socket.sendto(message, self._udp_target)
            except Exception:
                pass

        # TCP clients
        dead_clients = []
        for client in self._tcp_clients:
            try:
                client.send(message + b"\n")
            except Exception:
                dead_clients.append(client)

        for client in dead_clients:
            self._tcp_clients.remove(client)

    def stop_streaming(self) -> None:
        """Stop network streaming."""
        self._streaming = False

        if self._udp_socket:
            self._udp_socket.close()
            self._udp_socket = None

        if self._tcp_server:
            self._tcp_server.close()
            self._tcp_server = None

        for client in self._tcp_clients:
            client.close()
        self._tcp_clients.clear()

    def close(self) -> None:
        """Close streamer and notify subscribers."""
        self.stop_streaming()

        with self._lock:
            for subscriber in self._subscribers:
                try:
                    subscriber.on_disconnect()
                except Exception:
                    pass


class TelemetryClient:
    """
    Client for receiving telemetry streams.
    """

    def __init__(self):
        """Initialize telemetry client."""
        self._socket: Optional[socket.socket] = None
        self._running = False
        self._callback: Optional[Callable[[LogEntry], None]] = None
        self._buffer = ""

    def connect_udp(self, port: int = 5000) -> None:
        """
        Connect to UDP telemetry stream.

        Args:
            port: UDP port
        """
        self._socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._socket.bind(("", port))
        self._socket.settimeout(1.0)

    def connect_tcp(self, host: str, port: int = 5001) -> None:
        """
        Connect to TCP telemetry server.

        Args:
            host: Server hostname/IP
            port: TCP port
        """
        self._socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._socket.connect((host, port))
        self._socket.settimeout(1.0)

    def set_callback(self, callback: Callable[[LogEntry], None]) -> None:
        """Set callback for received telemetry."""
        self._callback = callback

    def start(self) -> None:
        """Start receiving telemetry."""
        self._running = True
        Thread(target=self._receive_loop, daemon=True).start()

    def _receive_loop(self) -> None:
        """Receive loop."""
        while self._running and self._socket:
            try:
                data = self._socket.recv(4096).decode()
                if not data:
                    break

                self._buffer += data

                # Process complete messages
                while "\n" in self._buffer:
                    line, self._buffer = self._buffer.split("\n", 1)
                    self._process_message(line)

            except socket.timeout:
                continue
            except Exception:
                break

    def _process_message(self, message: str) -> None:
        """Process received message."""
        try:
            packet = TelemetryPacket.from_json(message)
            entry = LogEntry(**packet.data)

            if self._callback:
                self._callback(entry)
        except Exception:
            pass

    def stop(self) -> None:
        """Stop receiving."""
        self._running = False
        if self._socket:
            self._socket.close()
            self._socket = None

    def get_latest(self) -> Optional[Dict[str, Any]]:
        """Get latest received telemetry."""
        # Implementation would store last received
        return None
