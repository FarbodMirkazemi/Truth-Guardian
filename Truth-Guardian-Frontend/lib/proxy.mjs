// Server-only proxy: fixed operations and loopback target, never a user-supplied URL.
const allowed = new Set(['health', 'ready', 'model', 'analyze']);
function failure(code, message, status) {
  return Response.json({ status: 'failed', error: { code, message, retryable: status >= 500 } }, { status, headers: { 'Cache-Control': 'no-store' } });
}
export function backendURL(value = process.env.TG_BACKEND_URL || 'http://127.0.0.1:8766') {
  const url = new URL(value);
  if (url.protocol !== 'http:' || !['127.0.0.1', 'localhost'].includes(url.hostname) || url.username || url.password || url.pathname !== '/' || url.search || url.hash) throw new Error('Invalid local backend URL');
  return url.origin;
}
export async function proxy(request, operation, { fetcher = fetch, target, timeout = 130000 } = {}) {
  const url = new URL(request.url);
  if (!['127.0.0.1', 'localhost'].includes(url.hostname)) return failure('invalid_host', 'Only local requests are supported.', 403);
  // Next.js can normalize request.url to localhost while retaining the actual Host.
  // Compare Origin to a strictly validated local Host, never forwarded headers.
  const host = request.headers.get('host') || url.host;
  if (!/^(127\.0\.0\.1|localhost)(:\d{1,5})?$/.test(host)) return failure('invalid_host', 'Only local requests are supported.', 403);
  let localOrigin;
  try { localOrigin = new URL('http://' + host).origin; } catch { return failure('invalid_host', 'Invalid local host.', 403); }
  if (!allowed.has(operation)) return failure('not_found', 'Unknown operation.', 404);
  if (request.method !== (operation === 'analyze' ? 'POST' : 'GET')) return failure('method_not_allowed', 'Unsupported method.', 405);
  const origin = request.headers.get('origin');
  if ((origin && origin !== localOrigin) || request.headers.get('sec-fetch-site') === 'cross-site') return failure('invalid_origin', 'Only same-origin local requests are supported.', 403);
  let base;
  try { base = backendURL(target); } catch { return failure('invalid_configuration', 'The local backend configuration is invalid.', 503); }
  const timer = AbortSignal.timeout(timeout);
  const signal = AbortSignal.any([request.signal, timer]);
  try {
    let body;
    if (operation === 'analyze') {
      if (request.headers.get('content-type')?.split(';')[0].trim().toLowerCase() !== 'application/json') return failure('invalid_request', 'Send application/json.', 415);
      if (Number(request.headers.get('content-length')) > 524288) return failure('input_too_large', 'The request exceeds 512 KiB.', 413);
      const reader = request.body?.getReader(); const chunks = []; let size = 0;
      if (reader) {
        try {
          while (true) {
            let timerId;
            let abort;
            let chunk;
            try {
              signal.throwIfAborted();
              chunk = await Promise.race([reader.read(), new Promise((_, reject) => {
                timerId = setTimeout(() => reject(new Error('body_timeout')), 10000);
                timerId.unref?.();
                abort = () => reject(new Error('cancelled'));
                signal.addEventListener('abort', abort, { once: true });
              })]);
            } catch (error) {
              void reader.cancel().catch(() => {});
              throw error;
            } finally { clearTimeout(timerId); if (abort) signal.removeEventListener('abort', abort); }
            if (chunk.done) break;
            size += chunk.value.length;
            if (size > 524288) { void reader.cancel().catch(() => {}); return failure('input_too_large', 'The request exceeds 512 KiB.', 413); }
            chunks.push(chunk.value);
          }
        } finally { reader.releaseLock(); }
      }
      body = Buffer.concat(chunks);
    }
    const upstream = await fetcher(base + '/api/v1/' + operation, {
      method: request.method, body, signal, cache: 'no-store', redirect: 'error',
      headers: body === undefined ? {} : { 'Content-Type': 'application/json' },
    });
    const data = await upstream.json();
    return Response.json(data, { status: upstream.status, headers: { 'Cache-Control': 'no-store' } });
  } catch (error) {
    if (error.message === 'body_timeout') return failure('body_timeout', 'Request body read timed out.', 408);
    if (timer.aborted) return failure('request_timeout', 'The proxy deadline expired. Native inference may still be running.', 504);
    if (request.signal.aborted) return failure('cancelled', 'The client stopped waiting. Native inference may still be running.', 499);
    return failure('backend_unavailable', 'The local backend is unavailable or returned an invalid response.', 503);
  }
}
