// The packaged server injects a random token into index.html and requires it
// on POST/DELETE. A dev build served by Vite has no meta tag, so the header is
// simply omitted there (the API runs API-only, same as before).
function apiHeaders(extra = {}) {
  const token = document.querySelector('meta[name="api-token"]')?.content
  return token ? { ...extra, 'X-API-Token': token } : extra
}

// Upload a PDF as raw bytes. The name travels in the query string, so the
// server needs no multipart parser (Python 3.14 no longer ships `cgi`).
//
// The server answers 202 with an indexing job, then embeds in a background
// thread; this function polls /api/upload/status and hands each snapshot to
// `onProgress`. Terminal states are `done`, `cancelled` and `error`.
export async function uploadPdf(file, { onProgress } = {}) {
  const response = await fetch(`/api/upload?name=${encodeURIComponent(file.name)}`, {
    method: 'POST',
    headers: apiHeaders({ 'Content-Type': 'application/pdf' }),
    body: file,
  })
  const payload = await response.json().catch(() => ({}))
  if (!response.ok) {
    throw new Error(payload.error || `the upload returned ${response.status}`)
  }
  let snapshot = payload
  onProgress?.(snapshot)
  const job = snapshot.job
  if (!job) throw new Error('the server did not return an upload job')

  while (snapshot.state === 'running') {
    await new Promise((resolve) => setTimeout(resolve, 300))
    const poll = await fetch(`/api/upload/status?job=${encodeURIComponent(job)}`)
    const next = await poll.json().catch(() => ({}))
    if (!poll.ok) {
      throw new Error(next.error || `the upload status returned ${poll.status}`)
    }
    snapshot = next
    onProgress?.(snapshot)
  }

  if (snapshot.state === 'done') return snapshot.result
  if (snapshot.state === 'cancelled') {
    const error = new Error('Indexing was cancelled.')
    error.cancelled = true
    throw error
  }
  throw new Error(snapshot.error || 'the upload failed')
}

// Poll any background job (upload or index rebuild) until it stops running.
export async function waitForJob(job, onProgress, interval = 400) {
  let snapshot = job
  onProgress?.(snapshot)
  while (snapshot.state === 'running') {
    await new Promise((resolve) => setTimeout(resolve, interval))
    const poll = await fetch(`/api/upload/status?job=${encodeURIComponent(job.job)}`)
    const next = await poll.json().catch(() => ({}))
    if (!poll.ok) {
      throw new Error(next.error || `the job status returned ${poll.status}`)
    }
    snapshot = next
    onProgress?.(snapshot)
  }
  if (snapshot.state === 'done') return snapshot.result
  if (snapshot.state === 'cancelled') {
    const error = new Error('The rebuild was cancelled.')
    error.cancelled = true
    throw error
  }
  throw new Error(snapshot.error || 'the rebuild failed')
}

export function startRebuild(kind) {
  return postJson('/api/index/rebuild', { kind })
}

// The rebuild that is still running on the server, if any. Lets Settings pick
// the progress display back up after switching tabs or reloading the window.
export async function fetchActiveRebuild() {
  const response = await fetch('/api/index/status')
  if (!response.ok) return null
  const payload = await response.json().catch(() => ({}))
  return payload?.job ? payload : null
}

export function deleteIndex(kind) {
  return postJson('/api/index/delete', { kind })
}

export async function cancelUpload(job) {
  const response = await fetch('/api/upload/cancel', {
    method: 'POST',
    headers: apiHeaders({ 'Content-Type': 'application/json' }),
    body: JSON.stringify({ job }),
  })
  const payload = await response.json().catch(() => ({}))
  if (!response.ok) {
    throw new Error(payload.error || `the cancel returned ${response.status}`)
  }
  return payload
}

export async function removePdf(docId) {
  const response = await fetch(`/api/documents?doc=${encodeURIComponent(docId)}`, {
    method: 'DELETE',
    headers: apiHeaders(),
  })
  const payload = await response.json().catch(() => ({}))
  if (!response.ok) {
    throw new Error(payload.error || `the removal returned ${response.status}`)
  }
  return payload
}

async function postJson(path, body = {}) {
  const response = await fetch(path, {
    method: 'POST',
    headers: apiHeaders({ 'Content-Type': 'application/json' }),
    body: JSON.stringify(body),
  })
  const payload = await response.json().catch(() => ({}))
  if (!response.ok) {
    throw new Error(payload.error || `the request returned ${response.status}`)
  }
  return payload
}

export async function fetchSettings() {
  const response = await fetch('/api/settings')
  const payload = await response.json().catch(() => ({}))
  if (!response.ok) {
    throw new Error(payload.error || `the settings returned ${response.status}`)
  }
  return payload
}

// The first-run probe. Same fields as POST /api/test, but a plain GET so the
// window can ask before the user changes anything.
export async function fetchSetup() {
  const response = await fetch('/api/setup')
  const payload = await response.json().catch(() => ({}))
  if (!response.ok) {
    throw new Error(payload.error || `the setup check returned ${response.status}`)
  }
  return payload
}

// Page-image encoder readiness: the configured or discovered interpreter,
// detected hardware compatibility and the built image index. `refresh` asks
// the server to probe again after installing packages or changing hardware.
export async function fetchVision(refresh = false) {
  const response = await fetch(`/api/vision${refresh ? '?refresh=1' : ''}`)
  const payload = await response.json().catch(() => ({}))
  if (!response.ok) {
    throw new Error(payload.error || `the vision check returned ${response.status}`)
  }
  return payload
}

export function saveSettings(changes) {
  return postJson('/api/settings', { changes })
}

export function testModels() {
  return postJson('/api/test')
}

export function openLogs() {
  return postJson('/api/logs/open')
}

// One streaming request. The server writes newline-delimited JSON and closes;
// `fetch` hands us the body as a byte stream, so we decode, split on newlines
// and hand each event to the caller as soon as it lands.
//
// `signal` is the Stop button's AbortController. Aborting closes the response,
// which the server sees as a broken pipe and treats as "stop generating"; the
// reader rejects with a DOMException named AbortError, which the caller checks.
export async function streamAsk({ question, doc, session, signal }, onEvent) {
  const response = await fetch('/api/ask', {
    method: 'POST',
    headers: apiHeaders({ 'Content-Type': 'application/json' }),
    body: JSON.stringify({ question, doc: doc || null, session }),
    signal,
  })

  if (!response.ok) {
    const detail = await response.text()
    throw new Error(`the API returned ${response.status}${detail ? `: ${detail}` : ''}`)
  }
  if (!response.body) throw new Error('this browser cannot read a streaming response')

  const reader = response.body.getReader()
  const decoder = new TextDecoder()
  let buffer = ''

  for (;;) {
    const { done, value } = await reader.read()
    if (done) break
    buffer += decoder.decode(value, { stream: true })

    let newline
    while ((newline = buffer.indexOf('\n')) >= 0) {
      const line = buffer.slice(0, newline).trim()
      buffer = buffer.slice(newline + 1)
      if (line) onEvent(JSON.parse(line))
    }
  }

  const tail = buffer.trim()
  if (tail) onEvent(JSON.parse(tail))
}
