import asyncio
import json
import uuid
from contextlib import asynccontextmanager, suppress
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.exceptions import HTTPException as StarletteHTTPException
from .settings import Settings
from .schemas import AnalysisRequest, AnalysisResult, ErrorResponse, ErrorDetail, Health, Readiness, ModelMetadata, THRESHOLD
from .service import InferenceService, ServiceError
from .model import FrozenModel

MESSAGES = {
    'invalid_request': 'Request does not match the documented schema.',
    'input_too_large': 'Request exceeds the configured size limit.',
    'queue_saturated': 'Inference queue is full. Retry later.',
    'request_timeout': 'The request deadline expired; running native inference may still be finishing.',
    'model_not_ready': 'The model is not ready.',
    'device_unavailable': 'The configured device is unavailable.',
    'device_out_of_memory': 'The configured device has insufficient memory.',
    'service_stopping': 'Service is shutting down.',
}

def failure(analysis_id, code, status, retryable=False):
    return JSONResponse(status_code=status, content=ErrorResponse(analysis_id=analysis_id, error=ErrorDetail(code=code, message=MESSAGES.get(code, 'The operation could not be completed. Consult local diagnostics.'), retryable=retryable)).model_dump())

class BodyLimit:
    def __init__(self, app, limit):
        self.app, self.limit = app, limit

    async def __call__(self, scope, receive, send):
        if scope['type'] != 'http':
            return await self.app(scope, receive, send)
        # Buffer at most limit bytes before JSON parsing; includes chunked bodies.
        total, messages = 0, []
        while True:
            try:
                message = await asyncio.wait_for(receive(), timeout=10)
            except asyncio.TimeoutError:
                return await failure(uuid.uuid4().hex, 'body_timeout', 408)(scope, receive, send)
            if message['type'] == 'http.disconnect':
                return
            total += len(message.get('body', b''))
            if total > self.limit:
                return await failure(uuid.uuid4().hex, 'input_too_large', 413)(scope, receive, send)
            messages.append(message)
            if not message.get('more_body', False):
                break
        async def replay():
            if messages:
                return messages.pop(0)
            return await receive()
        await self.app(scope, replay, send)

def create_app(settings=None, factory=FrozenModel):
    settings = settings or Settings.environment()
    service = InferenceService(settings, factory)

    @asynccontextmanager
    async def lifespan(app):
        service.start()
        yield
        app.state.shutdown_clean = await service.close()

    app = FastAPI(title='Truth Guardian Frozen Inference', version='1.0.0', lifespan=lifespan)
    app.state.service, app.state.settings = service, settings
    app.add_middleware(BodyLimit, limit=settings.max_body_bytes)
    if settings.cors_origins:
        app.add_middleware(CORSMiddleware, allow_origins=settings.cors_origins, allow_credentials=False, allow_methods=['GET', 'POST'], allow_headers=['Content-Type'])
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=['127.0.0.1', 'localhost'])

    @app.exception_handler(RequestValidationError)
    async def invalid(request, exc):
        return failure(uuid.uuid4().hex, 'invalid_request', 422)

    @app.exception_handler(StarletteHTTPException)
    async def http_failure(request, exc):
        code = 'invalid_request' if exc.status_code == 400 else 'endpoint_not_found' if exc.status_code == 404 else 'method_not_allowed' if exc.status_code == 405 else 'http_error'
        response = failure(uuid.uuid4().hex, code, exc.status_code)
        if exc.headers and 'Allow' in exc.headers:
            response.headers['Allow'] = exc.headers['Allow']
        return response

    @app.exception_handler(ServiceError)
    async def service_failure(request, exc):
        return failure(uuid.uuid4().hex, exc.code, exc.http_status, exc.retryable)

    @app.exception_handler(Exception)
    async def unexpected(request, exc):
        return failure(uuid.uuid4().hex, 'internal_error', 500)

    @app.get('/api/v1/health', response_model=Health)
    async def health():
        return {'status': 'ok', 'service': 'truth-guardian', 'api_version': '1.0.0'}

    @app.get('/api/v1/ready', response_model=Readiness, responses={503: {'model': Readiness}})
    async def ready():
        state = Readiness.model_validate(service.readiness()).model_dump()
        return JSONResponse(status_code=200 if state['ready'] else 503, content=state)

    @app.get('/api/v1/model', response_model=ModelMetadata)
    async def metadata():
        return {'model_version': 'wp3.6_equal_weight_fusion', 'components': {'lettuce_large': .5, 'clean_hybrid': .5}, 'threshold': THRESHOLD, 'comparison': '>=', 'additional_fusion_calibration': False, 'score_semantics': 'Uncalibrated fusion index, not a validated probability.', 'model_fallback': 'Never automatic. WP3.1 remains a separately invoked archival Python fallback.', 'hardware_fallback': 'Never automatic for an explicitly selected device. auto resolves once at initialization and is reported in readiness.', 'offsets': 'Python code points and JavaScript UTF-16, both end exclusive.', 'independent_human_validation': False}

    @app.post('/api/v1/analyze', response_model=AnalysisResult, responses={code: {'model': ErrorResponse} for code in [413, 422, 429, 500, 503, 504]})
    async def analyze(payload: AnalysisRequest, request: Request):
        analysis_id = uuid.uuid4().hex
        if len(payload.question) + len(payload.response) + len(payload.context()) > settings.max_input_chars:
            return failure(analysis_id, 'input_too_large', 413)
        finished = asyncio.Event()
        async def disconnected():
            while not finished.is_set():
                if await request.is_disconnected():
                    return
                await asyncio.sleep(.1)
        task = asyncio.create_task(service.submit(payload, analysis_id))
        watcher = asyncio.create_task(disconnected())
        try:
            done, _ = await asyncio.wait([task, watcher], return_when=asyncio.FIRST_COMPLETED)
            if task in done:
                return task.result()
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task
            return failure(analysis_id, 'client_disconnected', 499)
        except ServiceError as exc:
            return failure(analysis_id, exc.code, exc.http_status, exc.retryable)
        finally:
            finished.set()
            watcher.cancel()
            if not task.done():
                task.cancel()
            # Some ASGI receive implementations suppress cancellation while
            # waiting for a response. Never block response delivery on them.
            await asyncio.wait([watcher], timeout=.2)

    return app
