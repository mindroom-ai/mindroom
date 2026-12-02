"""Hold the pod's TCP API port across primary restarts and relay to its private Unix socket."""

from __future__ import annotations

import argparse
import asyncio
import signal
import socket
from functools import partial


async def _relay(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
    while data := await reader.read(64 * 1024):
        writer.write(data)
        await writer.drain()
    if writer.can_write_eof():
        writer.write_eof()


async def _close(writer: asyncio.StreamWriter) -> None:
    writer.close()
    try:
        async with asyncio.timeout(1):
            await writer.wait_closed()
    except OSError:
        pass
    finally:
        # A peer that stopped reading may keep a closing transport's buffer full.
        writer.transport.abort()


async def _forward(reader: asyncio.StreamReader, writer: asyncio.StreamWriter, *, uds: str) -> None:
    upstream = None
    try:
        client = writer.get_extra_info("socket")
        client.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        async with asyncio.timeout(5):
            upstream_reader, upstream = await asyncio.open_unix_connection(uds)
        try:
            async with asyncio.TaskGroup() as relays:
                relays.create_task(_relay(reader, upstream))
                relays.create_task(_relay(upstream_reader, writer))
        except* OSError:
            pass  # Either peer can disconnect mid-relay.
    except OSError:
        pass  # The TCP listener stays up even when the primary isn't listening.
    finally:
        if upstream is None:
            await _close(writer)
        else:
            await asyncio.gather(_close(writer), _close(upstream))


async def _run(host: str, port: int, uds: str) -> None:
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(sig, stop.set)
    # Never enable SO_REUSEPORT: the proxy must be the pod's only listener on this port.
    async with await asyncio.start_server(partial(_forward, uds=uds), host, port, reuse_address=True):
        await stop.wait()


def _main() -> None:
    """Run the port holder until signalled."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--listen-host", required=True)
    parser.add_argument("--listen-port", type=int, required=True)
    parser.add_argument("--uds", required=True)
    args = parser.parse_args()
    asyncio.run(_run(args.listen_host, args.listen_port, args.uds))


if __name__ == "__main__":
    _main()
