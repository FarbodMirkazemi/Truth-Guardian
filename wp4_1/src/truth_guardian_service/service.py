import asyncio
import logging
import queue
import threading
import time
from dataclasses import dataclass
from .model import ModelFailure

log = logging.getLogger('truth_guardian_service')

class ServiceError(Exception):
    def __init__(self, code, http_status=503, retryable=True):
        self.code, self.http_status, self.retryable = code, http_status, retryable
        super().__init__(code)

@dataclass
class Work:
    request: object
    analysis_id: str
    loop: object
    future: object
    cancelled: object
    enqueued: float

class InferenceService:
    """One native inference thread. Running PyTorch calls cannot be interrupted.

    Cancellation/timeout suppress delivery and skip queued jobs; a running job
    continues occupying the sole worker until it safely completes.
    """
    def __init__(self, settings, factory):
        self.settings, self.factory = settings, factory
        self.queue = queue.Queue(maxsize=settings.queue_capacity)
        self.stop_event = threading.Event()
        self.thread = None
        self.model = None
        self.state = 'starting'
        self.error_code = None
        self.busy = False
        self.completed = 0
        self.failed = 0
        self.init_seconds = None

    def start(self):
        if self.thread is not None:
            raise RuntimeError('Worker already started')
        self.thread = threading.Thread(target=self._run, name='truth-guardian-inference', daemon=True)
        self.thread.start()

    @staticmethod
    def deliver(work, value=None, error=None):
        def finish():
            if not work.future.done():
                if error is not None:
                    work.future.set_exception(error)
                else:
                    work.future.set_result(value)
        try:
            work.loop.call_soon_threadsafe(finish)
        except RuntimeError:
            pass  # Event loop already closed during shutdown; no text persisted.

    def _run(self):
        start = time.perf_counter()
        try:
            self.model = self.factory(self.settings)
            self.model.initialize()
            self.init_seconds = time.perf_counter() - start
            self.state = 'ready'
            while not self.stop_event.is_set():
                try:
                    work = self.queue.get(timeout=.05)
                except queue.Empty:
                    continue
                try:
                    if work.cancelled.is_set() or work.future.cancelled():
                        continue
                    if self.state != 'ready':
                        self.deliver(work, error=ServiceError(self.error_code or 'model_not_ready'))
                        continue
                    self.busy = True
                    wait = time.perf_counter() - work.enqueued
                    started = time.perf_counter()
                    result = self.model.analyze(work.request, work.analysis_id)
                    result.queue_wait_seconds = wait
                    self.completed += 1
                    log.info('analysis_complete id=%s status=%s seconds=%.3f queue_seconds=%.3f', work.analysis_id, result.status, time.perf_counter()-started, wait)
                    self.deliver(work, value=result)
                except Exception as exc:
                    self.failed += 1
                    code = exc.code if isinstance(exc, ModelFailure) else 'inference_failed'
                    if type(exc).__name__ == 'OutOfMemoryError':
                        code = 'device_out_of_memory'
                    if code in ['unexpected_device_fallback', 'artifact_integrity', 'policy_mismatch']:
                        self.state, self.error_code = 'failed', code
                    # Do not log request text, exception messages or local paths.
                    log.error('inference_error id=%s code=%s type=%s', work.analysis_id, code, type(exc).__name__)
                    self.deliver(work, error=ServiceError(code, 503 if code == 'device_out_of_memory' else 500))
                finally:
                    self.busy = False
                    self.queue.task_done()
                    work.request = None
                    work = None
                    result = None
        except Exception as exc:
            self.state = 'failed'
            self.error_code = exc.code if isinstance(exc, ModelFailure) else 'initialization_failed'
            log.error('initialization_error code=%s type=%s', self.error_code, type(exc).__name__)
        finally:
            if self.model is not None:
                try:
                    self.model.close()
                except Exception:
                    log.error('model_cleanup_failed')
            self.state = 'stopped' if self.stop_event.is_set() else self.state

    async def submit(self, request, analysis_id):
        if self.state != 'ready' or self.stop_event.is_set():
            raise ServiceError(self.error_code or 'model_not_ready')
        loop = asyncio.get_running_loop()
        future = loop.create_future()
        work = Work(request, analysis_id, loop, future, threading.Event(), time.perf_counter())
        try:
            self.queue.put_nowait(work)
        except queue.Full:
            raise ServiceError('queue_saturated', 429) from None
        try:
            return await asyncio.wait_for(future, timeout=self.settings.timeout_seconds)
        except asyncio.TimeoutError:
            work.cancelled.set()
            raise ServiceError('request_timeout', 504) from None
        except asyncio.CancelledError:
            work.cancelled.set()
            raise

    async def close(self):
        if self.stop_event.is_set() and (self.thread is None or not self.thread.is_alive()):
            self.state = 'stopped'
            return True
        self.state = 'stopping'
        self.stop_event.set()
        while True:
            try:
                work = self.queue.get_nowait()
            except queue.Empty:
                break
            work.cancelled.set()
            self.deliver(work, error=ServiceError('service_stopping'))
            self.queue.task_done()
        if self.thread:
            await asyncio.to_thread(self.thread.join, self.settings.timeout_seconds + 5)
            if self.thread.is_alive():
                log.error('shutdown_wait_exceeded_native_inference_still_running')
                return False
        return True

    def readiness(self):
        return {'state': self.state, 'ready': self.state == 'ready' and not self.stop_event.is_set(), 'busy': self.busy, 'queued': self.queue.qsize(), 'queue_capacity': self.settings.queue_capacity, 'device_requested': self.settings.device, 'device_actual': getattr(self.model, 'device', None), 'error_code': self.error_code, 'initialization_seconds': self.init_seconds, 'completed': self.completed, 'failed': self.failed, 'loaded_components': dict(getattr(self.model, 'loads', {}))}
