export class ApiError extends Error {
  constructor(code, message, status = 0, retryable = false) {
    super(message); Object.assign(this, { code, status, retryable });
  }
}
const messages = {
  queue_saturated: 'The inference queue is full. Wait before trying again.',
  request_timeout: 'The request deadline expired. Native inference may still be running; check readiness before retrying.',
  model_not_ready: 'The model is initializing or unavailable. Your inputs are preserved.',
  device_out_of_memory: 'The selected device ran out of memory. No other model was substituted.',
};
export async function api(operation, { body, signal, fetcher = fetch, timeout = 135000 } = {}) {
  const timer = AbortSignal.timeout(timeout);
  try {
    const response = await fetcher('/api/guardian/' + operation, {
      method: body === undefined ? 'GET' : 'POST', cache: 'no-store',
      headers: body === undefined ? {} : { 'Content-Type': 'application/json' },
      body: body === undefined ? undefined : JSON.stringify(body),
      signal: signal ? AbortSignal.any([signal, timer]) : timer,
    });
    const data = await response.json().catch(() => null);
    if (!response.ok) {
      const code = data?.error?.code || (operation === 'ready' ? 'model_not_ready' : 'request_failed');
      throw new ApiError(code, messages[code] || data?.error?.message || 'The local backend could not complete this request.', response.status, data?.error?.retryable);
    }
    if (!data || typeof data !== 'object') throw new ApiError('invalid_response', 'The backend returned an invalid response.');
    return data;
  } catch (error) {
    if (error instanceof ApiError) throw error;
    if (signal?.aborted) throw new ApiError('cancelled', 'Stopped waiting. Native inference may still be running.');
    if (timer.aborted) throw new ApiError('request_timeout', messages.request_timeout);
    throw new ApiError('backend_unavailable', 'The local backend is unavailable. Check that it is running; your inputs are preserved.', 0, true);
  }
}
export function analysisRequest(values, references) {
  if (!values.question.trim() || !values.answer.trim()) throw new ApiError('invalid_request', 'Enter a question and an AI response to continue.');
  if (references.length > 20) throw new ApiError('invalid_request', 'At most 20 references are supported.');
  const documents = references.map(r => ({ doc_id: String(r.id), text: r.text }));
  if (new Set(documents.map(r => r.doc_id)).size !== documents.length) throw new ApiError('invalid_request', 'Reference identifiers must be unique.');
  const length = s => Array.from(s).length;
  if (length(values.question) > 10000 || length(values.answer) > 100000 || documents.some(r => length(r.text) > 100000) ||
      length(values.question) + length(values.answer) + length(documents.map(r => r.text).join('\n\n')) > 20000) {
    throw new ApiError('input_too_large', 'The default backend limit is 20,000 total Unicode characters, including references. Shorten the inputs.');
  }
  const body = { question: values.question, response: values.answer, reference_context: documents };
  if (new TextEncoder().encode(JSON.stringify(body)).length > 524288) throw new ApiError('input_too_large', 'The request exceeds the 512 KiB body limit.');
  return body;
}
