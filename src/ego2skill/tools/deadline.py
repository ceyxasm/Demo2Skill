"""Bound a stage's wall time, including native tools and detached model processes.

The worker runs in a separate process so a timeout can interrupt native code too.
Its descendants are collected with psutil: a Codex process starts its own process
group, so killing only the stage's process group would leave it running.
"""
import multiprocessing
import time
import traceback

import psutil

from .budget import Exhausted


class StageFailed(RuntimeError):
    pass


def _worker(connection, function, args):
    try:
        result = function(*args)
        connection.send(("result", result))
    except BaseException as exc:
        kind = "exhausted" if isinstance(exc, Exhausted) or getattr(exc, "kind", None) == "timeout" else "error"
        connection.send((kind, f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"))
    # Stay alive until the supervisor has collected the result and cleaned up
    # our descendants. Otherwise a detached tool could become an orphan first.
    try:
        connection.recv()
    except EOFError:
        pass


def _stop(worker):
    try:
        process = psutil.Process(worker.pid)
        process.suspend()
        children = process.children(recursive=True)
        for child in reversed(children):
            try:
                child.kill()
            except psutil.NoSuchProcess:
                pass
        process.kill()
    except psutil.NoSuchProcess:
        pass
    finally:
        worker.join(timeout=5)
        if worker.is_alive():
            worker.kill()
            worker.join()
        worker.close()


def call(function, args=(), *, seconds=0, label="stage"):
    """Call a stage; zero retains upstream's unlimited-time behavior.

    Demo2Skill already targets Unix (fcntl and process-group APIs). Fork also
    preserves the existing VideoRun object without inventing a second config
    format. Parent-side callers must not initialize CUDA before starting stages.
    """
    if seconds < 0:
        raise ValueError("Stage timeout cannot be negative")
    if not seconds:
        return function(*args)
    context = multiprocessing.get_context("fork")
    parent, child = context.Pipe()
    worker = context.Process(target=_worker, args=(child, function, args))
    started = time.monotonic()
    worker.start()
    child.close()
    try:
        while True:
            remaining = seconds - (time.monotonic() - started)
            if remaining <= 0:
                raise Exhausted(f"{label} time budget exhausted after {seconds:g} seconds")
            if parent.poll(min(remaining, 0.1)):
                try:
                    kind, value = parent.recv()
                except EOFError as exc:
                    raise StageFailed(f"{label} worker exited without a result") from exc
                if kind == "result":
                    return value
                if kind == "exhausted":
                    raise Exhausted(value)
                raise StageFailed(value)
            if not worker.is_alive():
                raise StageFailed(f"{label} worker exited with code {worker.exitcode}")
    finally:
        _stop(worker)
        parent.close()
