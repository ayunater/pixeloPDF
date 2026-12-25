import { useEffect, useRef, useState } from 'react'
import {
  cancelUpload,
  deleteIndex,
  fetchActiveRebuild,
  fetchSettings,
  fetchVision,
  openLogs,
  saveSettings,
  startRebuild,
  testModels,
  waitForJob,
} from '../api'
import { Command } from './Copy'
import { Icon } from './Icons'

// Every model-route key can be changed from the window. Changing the embedding
// model is safe but explicit: search refuses vectors built with another model
// until the text index is rebuilt (the button below, or `pixeloPDF
// rebuild-text --force`). Changing the page-image model likewise needs a
// page-image index rebuild.
const EDITABLE = [
  'provider',
  'answer_model',
  'embed_model',
  'top_k',
  'hybrid',
  'base_url',
  'request_timeout',
  'vision_python',
  'vision_model',
  'vision_device',
  'vision_cache',
  'answer_route',
  'hosted_provider',
  'hosted_base_url',
  'hosted_model',
  'hosted_api_key',
]

const FALLBACK_PROVIDER = {
  id: 'lmstudio',
  label: 'LM Studio',
  base_url: 'http://127.0.0.1:1234/v1',
  embed_model: 'text-embedding-nomic-embed-text-v1.5',
  answer_model: 'qwen3.5-4b',
  section_hint: 'the local server both models use',
  test_title: 'Ask the local server which models are available',
  test_label: 'Test server',
  answer_hint: 'Use the model id from the server.',
  embed_hint: 'The saved vectors record the embedding model name; rebuild after changing it.',
  base_url_hint: 'Base URL of the local OpenAI-compatible server.',
  note: 'All model calls go to the local OpenAI-compatible server.',
}

const FALLBACK_HOSTED = {
  id: 'ollama_cloud',
  label: 'Ollama Cloud',
  base_url: 'https://ollama.com/v1',
  requires_api_key: true,
  answer_hint: 'Use an Ollama Cloud model id from https://ollama.com/api/tags.',
  base_url_hint: 'Base URL of the hosted OpenAI-compatible API.',
  key_hint: 'Paste an API key for this hosted route.',
  note: 'Only the answer prompt goes to the hosted route; embeddings stay local.',
}

const VISION_DEVICES = [
  ['auto', 'Auto (prefer GPU)'],
  ['xpu', 'Intel GPU (XPU)'],
  ['cuda', 'NVIDIA GPU (CUDA)'],
  ['cpu', 'CPU only'],
]

function pick(values) {
  return Object.fromEntries(EDITABLE.map((key) => [key, values[key] ?? '']))
}

function providerInfo(data, id) {
  const list = data?.providers || []
  return list.find((item) => item.id === id) || list[0] || FALLBACK_PROVIDER
}

function hostedProviderInfo(data, id) {
  const list = data?.hosted_providers || []
  return list.find((item) => item.id === id) || list[0] || FALLBACK_HOSTED
}

const REBUILD_STAGE_LABELS = {
  starting: 'Starting the rebuild',
  chunks: 'Reading PDFs and splitting text',
  embedding: 'Embedding text chunks',
  visual: 'Encoding page images',
}

// Turn the server's raw rebuild snapshot (stage name, progress counts and the
// current document/page message) into something readable while it runs.
function rebuildProgressInfo(job) {
  const stage = String(job?.stage || '')
  const message = String(job?.message || '').trim()
  const done = Number(job?.done || 0)
  const total = Number(job?.total || 0)
  const percent = Math.max(0, Math.min(100, Number(job?.percent || 0)))
  const loadingModel =
    stage === 'visual' && total > 0 && done === 0 && /^loading\b/i.test(message)
  let label = REBUILD_STAGE_LABELS[stage] || 'Rebuilding the index'
  let detail = message
  if (stage === 'starting') {
    detail = 'Preparing the index and checking which PDFs are available.'
  } else if (stage === 'chunks') {
    detail = message ? `Current PDF: ${message}` : 'Reading the PDFs.'
  } else if (stage === 'embedding') {
    detail = message || 'Encoding text chunks on this machine.'
  } else if (loadingModel) {
    label = 'Loading the image model'
    detail = `Loading ${message.replace(/^loading\s+/i, '')}. The first run can download the model (a few minutes); later runs load it from the local cache.`
  } else if (stage === 'visual') {
    detail = message ? `Current page: ${message}` : 'Rendering and encoding pages on this machine.'
  } else if (!detail) {
    detail = 'Working.'
  }
  let count = ''
  if (loadingModel) {
    count = `${total.toLocaleString()} page(s) queued`
  } else if (total > 0) {
    if (stage === 'chunks') {
      count = `${Math.min(done + 1, total).toLocaleString()} of ${total.toLocaleString()} PDFs`
    } else if (stage === 'visual') {
      count = `${done.toLocaleString()} of ${total.toLocaleString()} pages`
    } else {
      count = `${done.toLocaleString()} of ${total.toLocaleString()} chunks`
    }
  }
  const cancelling = Boolean(job?.cancelling)
  if (cancelling) {
    label = 'Stopping the rebuild'
    detail = 'Stopping after the current batch; the previous index stays in place.'
  }
  return {
    label,
    detail,
    count,
    percent,
    indeterminate: !cancelling && (stage === 'starting' || loadingModel || total <= 0),
  }
}

function RebuildProgress({ job, onCancel }) {
  const info = rebuildProgressInfo(job)
  return (
    <div className="uploadprogress rebuildprogress" role="status" aria-live="polite">
      <div className="uploadprogresshead">
        <strong>{job.name}</strong>
        <span>{info.indeterminate ? 'Working…' : `${info.percent}%`}</span>
      </div>
      <div
        className={`progressbar${info.indeterminate ? ' indeterminate' : ''}`}
        role="progressbar"
        aria-label={`${job.name} progress`}
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={info.indeterminate ? undefined : info.percent}
      >
        <span style={{ width: `${info.indeterminate ? 35 : info.percent}%` }} />
      </div>
      <div className="rebuildstage">
        <strong>{info.label}</strong>
        <span>{info.detail}</span>
      </div>
      <div className="uploadprogressfoot">
        <span>{info.count || (info.indeterminate ? 'This can take a few minutes.' : ' ')}</span>
        <button
          type="button"
          className="cancelupload"
          onClick={onCancel}
          disabled={job.cancelling || job.state !== 'running'}
        >
          {job.cancelling ? 'Cancelling…' : 'Cancel'}
        </button>
      </div>
    </div>
  )
}

function gpuNames(hardware) {
  return (hardware?.gpus || [])
    .map((gpu) => gpu?.name)
    .filter(Boolean)
    .slice(0, 3)
    .join(', ')
}

export default function Settings() {
  const [data, setData] = useState(null)
  const [form, setForm] = useState(null)
  const [vision, setVision] = useState(null)
  const [visionBusy, setVisionBusy] = useState(false)
  const [visionError, setVisionError] = useState('')
  const [job, setJob] = useState(null)
  const [jobBusy, setJobBusy] = useState(false)
  const [jobNote, setJobNote] = useState('')
  const [deleting, setDeleting] = useState('')
  const [confirmDelete, setConfirmDelete] = useState('')
  const [clearKey, setClearKey] = useState(false)
  const [saving, setSaving] = useState(false)
  const [testing, setTesting] = useState(false)
  const [test, setTest] = useState(null)
  const [note, setNote] = useState('')
  const [error, setError] = useState('')
  const resumedJob = useRef(false)

  useEffect(() => {
    let live = true
    fetchSettings()
      .then((payload) => {
        if (!live) return
        setData(payload)
        setForm(pick(payload.values))
      })
      .catch((failure) => {
        if (live) setError(String(failure.message || failure))
      })
    fetchVision()
      .then((payload) => {
        if (live) setVision(payload)
      })
      .catch((failure) => {
        if (live) setVisionError(String(failure.message || failure))
      })
    return () => {
      live = false
    }
  }, [])

  // A rebuild keeps running on the server while the user visits another page.
  // When Settings opens again, pick its live progress back up.
  useEffect(() => {
    if (resumedJob.current) return
    resumedJob.current = true
    let live = true
    fetchActiveRebuild()
      .then((active) => {
        if (!live || !active) return
        const kind = String(active.name || '').includes('text') ? 'text' : 'visual'
        watchRebuild(active, kind)
      })
      .catch(() => {})
    return () => {
      live = false
    }
  }, [])

  if (error && !data) {
    return (
      <div className="docspage">
        <header className="docshead">
          <div>
            <h1>Settings</h1>
          </div>
        </header>
        <div className="uploaderror">
          <strong>The settings could not be read.</strong>
          <span>{error}</span>
        </div>
      </div>
    )
  }

  if (!data || !form) {
    return (
      <div className="docspage">
        <header className="docshead">
          <div>
            <h1>Settings</h1>
          </div>
        </header>
        <p className="muted">Reading the saved settings…</p>
      </div>
    )
  }

  const info = providerInfo(data, form.provider)
  const hosted = hostedProviderInfo(data, form.hosted_provider)
  const hostedRoute = form.answer_route === 'hosted'
  const commands = data.commands || {
    text: 'pixeloPDF rebuild-text --force',
    visual: 'pixeloPDF rebuild-visual --force',
  }

  const changed = Object.fromEntries(
    EDITABLE.filter(
      (key) => key !== 'hosted_api_key' && form[key] !== data.values[key],
    ).map((key) => [key, form[key]]),
  )
  const newKey = Boolean(form.hosted_api_key)
  const clearingKey = clearKey && data.hosted_api_key_set
  if (newKey) changed.hosted_api_key = form.hosted_api_key
  else if (clearingKey) changed.hosted_api_key = ''
  const dirty = Object.keys(changed).length > 0

  const update = (key, value) => setForm((current) => ({ ...current, [key]: value }))

  const updateProvider = (id) => {
    setTest(null)
    setForm((current) => {
      const previous = providerInfo(data, current.provider)
      const next = providerInfo(data, id)
      const merged = { ...current, provider: id }
      // Move the defaults along when switching routes, but never overwrite a
      // custom base URL or model id the user typed.
      if (next.base_url && (!current.base_url || current.base_url === previous.base_url)) {
        merged.base_url = next.base_url
      }
      if (
        next.answer_model &&
        (!current.answer_model || current.answer_model === previous.answer_model)
      ) {
        merged.answer_model = next.answer_model
      }
      if (
        next.embed_model &&
        (!current.embed_model || current.embed_model === previous.embed_model)
      ) {
        merged.embed_model = next.embed_model
      }
      return merged
    })
  }

  const updateHostedProvider = (id) => {
    setTest(null)
    setForm((current) => {
      const previous = hostedProviderInfo(data, current.hosted_provider)
      const next = hostedProviderInfo(data, id)
      const merged = { ...current, hosted_provider: id }
      if (
        next.base_url &&
        (!current.hosted_base_url || current.hosted_base_url === previous.base_url)
      ) {
        merged.hosted_base_url = next.base_url
      }
      return merged
    })
  }

  const save = async (event) => {
    event.preventDefault()
    if (!dirty || saving) return
    setSaving(true)
    setError('')
    setNote('')
    try {
      const next = await saveSettings(changed)
      setData(next)
      setForm(pick(next.values))
      setClearKey(false)
      setTest(null)
      const notes = []
      if (changed.embed_model !== undefined) {
        notes.push(
          `Rebuild the text index with the Rebuild text index button below (or run: ${commands.text}) before asking questions with the new embedding model.`,
        )
      }
      if (changed.vision_model !== undefined) {
        notes.push(
          `The image model changed: existing page-image vectors are incompatible until you rebuild the page-image index with the Rebuild page-image index button below (or run: ${commands.visual}).`,
        )
      }
      if (changed.vision_python !== undefined) {
        notes.push('The page-image interpreter path was updated.')
      }
      if (changed.vision_cache !== undefined) {
        notes.push(
          'The image-model cache folder was updated; check whether the selected model is present below.',
        )
      }
      if (changed.answer_route !== undefined) {
        notes.push(
          changed.answer_route === 'hosted'
            ? 'Answers will use the hosted route; text and page-image embeddings still run on this machine.'
            : 'Answers will use the local model route on this machine.',
        )
      }
      if (newKey) notes.push('The hosted API key was saved and will not be shown again.')
      if (clearingKey) notes.push('The saved hosted API key was cleared.')
      notes.push('Changes apply to the next question; no restart is needed.')
      setNote(notes.join(' '))
      if (
        changed.vision_python !== undefined ||
        changed.vision_model !== undefined ||
        changed.vision_device !== undefined ||
        changed.vision_cache !== undefined
      ) {
        fetchVision()
          .then((payload) => {
            setVision(payload)
            setVisionError('')
          })
          .catch((failure) => setVisionError(String(failure.message || failure)))
      }
    } catch (failure) {
      setError(String(failure.message || failure))
    } finally {
      setSaving(false)
    }
  }

  const runTest = async () => {
    if (testing) return
    setTesting(true)
    setError('')
    setNote('')
    try {
      setTest(await testModels())
    } catch (failure) {
      setError(String(failure.message || failure))
    } finally {
      setTesting(false)
    }
  }

  const checkVision = async () => {
    if (visionBusy) return
    setVisionBusy(true)
    setVisionError('')
    try {
      setVision(await fetchVision(true))
    } catch (failure) {
      setVisionError(String(failure.message || failure))
    } finally {
      setVisionBusy(false)
    }
  }

  const refreshSettings = async () => {
    const next = await fetchSettings()
    setData(next)
    setForm(pick(next.values))
  }

  async function watchRebuild(started, kind) {
    setJobBusy(true)
    setJob(started)
    try {
      const result = await waitForJob(started, (snapshot) => setJob(snapshot))
      const skipped = [...(result.skipped || []), ...(result.failed || [])]
      const summary =
        kind === 'text'
          ? `Text index rebuilt: ${result.summary?.files ?? 0} document(s), ${result.summary?.chunks ?? 0} chunk(s) embedded with ${result.model}.`
          : `Page-image index rebuilt: ${result.documents?.length ?? 0} document(s), ${result.pages ?? 0} page(s) with ${result.model}.`
      const detail = skipped.length
        ? ` Skipped ${skipped.length}: ${skipped
            .slice(0, 2)
            .map((item) => `${item.doc_id || item.path} (${item.reason})`)
            .join('; ')}`
        : ''
      setJobNote(summary + detail)
      await refreshSettings()
      setVision(await fetchVision())
      setVisionError('')
    } catch (failure) {
      if (failure.cancelled) setJobNote('Rebuild cancelled; the previous index was kept.')
      else setError(String(failure.message || failure))
    } finally {
      setJobBusy(false)
      setJob(null)
    }
  }

  const runRebuild = async (kind) => {
    if (jobBusy) return
    setJobBusy(true)
    setJobNote('')
    setError('')
    setConfirmDelete('')
    try {
      const started = await startRebuild(kind)
      await watchRebuild(started, kind)
    } catch (failure) {
      setJobBusy(false)
      setError(String(failure.message || failure))
    }
  }

  const stopRebuild = async () => {
    if (!job?.job) return
    try {
      setJob(await cancelUpload(job.job))
    } catch (failure) {
      setError(String(failure.message || failure))
    }
  }

  const runDelete = async (kind) => {
    if (deleting || jobBusy) return
    setDeleting(kind)
    setJobNote('')
    setError('')
    setConfirmDelete('')
    try {
      const result = await deleteIndex(kind)
      const label =
        kind === 'text'
          ? 'text chunks and vectors'
          : kind === 'visual'
            ? 'page-image vectors'
            : 'app-owned image-model cache'
      const mb = result.freed_bytes
        ? ` (${(result.freed_bytes / (1024 * 1024)).toFixed(1)} MB freed)`
        : ''
      setJobNote(`Deleted ${label}${mb}.`)
      setVision(await fetchVision())
      setVisionError('')
      if (kind !== 'cache') await refreshSettings()
    } catch (failure) {
      setError(String(failure.message || failure))
    } finally {
      setDeleting('')
    }
  }

  const showLogs = async () => {
    setError('')
    try {
      const payload = await openLogs()
      setNote(`Log folder: ${payload.path}`)
    } catch (failure) {
      setError(String(failure.message || failure))
    }
  }

  return (
    <div className="docspage settingspage">
      <header className="docshead">
        <div>
          <h1>Settings</h1>
          <p>
            The answer model, retrieval depth, page-image encoder and answer route. Text and
            page-image embeddings always run on this machine. With hosted answers, only the answer
            prompt (retrieved pages plus your question) is sent to the hosted API. Saved values
            live in settings.json and are read again for every question.
          </p>
        </div>
        <button
          type="button"
          className="primary"
          onClick={runTest}
          disabled={testing}
          title={
            hostedRoute
              ? 'Check the hosted answer route and the local embedding server'
              : info.test_title
          }
        >
          {testing ? <span className="spinner light" /> : <Icon name="settings" size={16} />}
          {testing
            ? 'Testing…'
            : hostedRoute
              ? 'Test routes'
              : info.test_label}
        </button>
      </header>

      {error && (
        <div className="uploaderror">
          <strong>That request did not finish.</strong>
          <span>{error}</span>
        </div>
      )}

      {note && <p className="settingsnote">{note}</p>}
      {jobNote && <p className="settingsnote">{jobNote}</p>}

      {test && (
        <div className={`testbox${test.ok ? ' ok' : ' bad'}`}>
          <strong>{test.message}</strong>
          {test.answer && test.embedding && (
            <>
              <span>
                Answer ({test.answer.route === 'hosted' ? 'hosted' : 'local'} ·{' '}
                {test.answer.provider_label}):{' '}
                {test.answer.ok ? `ready · ${test.answer.model}` : test.answer.message}
              </span>
              <span>
                Embeddings (local · {test.embedding.provider_label}):{' '}
                {test.embedding.ok ? `ready · ${test.embedding.model}` : test.embedding.message}
              </span>
            </>
          )}
          {test.base_url && (
            <span>
              {test.base_url} · installed:{' '}
              {test.models.length ? test.models.join(', ') : 'none'}
            </span>
          )}
          {test.hint && <span>{test.hint}</span>}
        </div>
      )}

      <form className="settingsform" onSubmit={save}>
        <section className="docsection">
          <div className="docsectionhead">
            <h2>Answer route</h2>
            <span>where answers are generated</span>
          </div>
          <label className="field">
            <span>Answer model runs</span>
            <select
              value={hostedRoute ? 'hosted' : 'local'}
              onChange={(event) => {
                setTest(null)
                update('answer_route', event.target.value)
              }}
            >
              <option value="local">On this machine (local server)</option>
              <option value="hosted">Hosted API (answer only)</option>
            </select>
            <small>
              Embeddings never use the hosted route. Hosted sends only the answer prompt (retrieved
              pages and your question) to the hosted endpoint; text and page-image embeddings stay
              on this machine.
            </small>
          </label>
        </section>

        <section className="docsection">
          <div className="docsectionhead">
            <h2>Answer model</h2>
            <span>{hostedRoute ? 'hosted answer-only endpoint' : 'used for the reply only'}</span>
          </div>
          {hostedRoute ? (
            <>
              <label className="field">
                <span>Hosted provider</span>
                <select
                  value={form.hosted_provider}
                  onChange={(event) => updateHostedProvider(event.target.value)}
                >
                  {(data.hosted_providers || []).map((item) => (
                    <option key={item.id} value={item.id}>
                      {item.label}
                    </option>
                  ))}
                </select>
                <small>{hosted.note}</small>
              </label>
              <label className="field">
                <span>Hosted base URL</span>
                <input
                  type="url"
                  value={form.hosted_base_url}
                  onChange={(event) => update('hosted_base_url', event.target.value)}
                  spellCheck={false}
                />
                <small>{hosted.base_url_hint}</small>
              </label>
              <label className="field">
                <span>Hosted model name</span>
                <input
                  type="text"
                  value={form.hosted_model}
                  onChange={(event) => update('hosted_model', event.target.value)}
                  placeholder="gemma4:cloud"
                  spellCheck={false}
                />
                <small>{hosted.answer_hint}</small>
              </label>
              <label className="field">
                <span>API key</span>
                <input
                  type="password"
                  value={form.hosted_api_key}
                  onChange={(event) => {
                    setClearKey(false)
                    update('hosted_api_key', event.target.value)
                  }}
                  placeholder={
                    data.hosted_api_key_set
                      ? 'Saved on this machine — leave blank to keep'
                      : 'Paste the API key'
                  }
                  autoComplete="off"
                  spellCheck={false}
                />
                <small>
                  {hosted.key_hint}{' '}
                  {data.hosted_api_key_env
                    ? 'PIXELOPDF_HOSTED_API_KEY is set in the environment and overrides this field.'
                    : data.hosted_api_key_set
                      ? 'A key is saved on this machine and is never shown again. Saving a new value replaces it.'
                      : 'The key is stored in settings.json under your user data folder.'}
                </small>
              </label>
              {(data.hosted_api_key_set || clearKey) && !data.hosted_api_key_env && (
                <div className="visionactions">
                  {clearKey ? (
                    <>
                      <span className="muted">The saved key will be cleared when you save.</span>
                      <button
                        type="button"
                        className="askdoc"
                        onClick={() => setClearKey(false)}
                      >
                        Keep saved key
                      </button>
                    </>
                  ) : (
                    <button
                      type="button"
                      className="askdoc"
                      onClick={() => {
                        setClearKey(true)
                        update('hosted_api_key', '')
                      }}
                    >
                      Clear saved key
                    </button>
                  )}
                </div>
              )}
            </>
          ) : (
            <label className="field">
              <span>Model name</span>
              <input
                type="text"
                value={form.answer_model}
                onChange={(event) => update('answer_model', event.target.value)}
                spellCheck={false}
              />
              <small>
                {info.answer_hint} It is served by the local model server configured below.
              </small>
            </label>
          )}
        </section>

        <section className="docsection">
          <div className="docsectionhead">
            <h2>{info.label}</h2>
            <span>{hostedRoute ? 'local server for text embeddings' : info.section_hint}</span>
          </div>
          <label className="field">
            <span>Provider</span>
            <select value={form.provider} onChange={(event) => updateProvider(event.target.value)}>
              {(data.providers || []).map((provider) => (
                <option key={provider.id} value={provider.id}>
                  {provider.label}
                </option>
              ))}
            </select>
            <small>{info.note}</small>
          </label>
          <label className="field">
            <span>Base URL</span>
            <input
              type="url"
              value={form.base_url}
              onChange={(event) => update('base_url', event.target.value)}
              spellCheck={false}
            />
            <small>{info.base_url_hint}</small>
          </label>
          <div className="field">
            <label htmlFor="embed-model">Embedding model</label>
            <input
              id="embed-model"
              type="text"
              value={form.embed_model}
              onChange={(event) => update('embed_model', event.target.value)}
              spellCheck={false}
            />
            <small>
              {info.embed_hint} To change it safely, rebuild the text index in Index maintenance
              below, or use the command below (it works from any folder).
            </small>
            <Command text={commands.text} />
          </div>
        </section>

        <section className="docsection">
          <div className="docsectionhead">
            <h2>Retrieval</h2>
            <span>applies to the next question</span>
          </div>
          <div className="fieldrow">
            <label className="field">
              <span>Pages per question</span>
              <input
                type="number"
                min="1"
                max="10"
                value={form.top_k}
                onChange={(event) => update('top_k', Number(event.target.value))}
              />
              <small>Default 5, the value used in the Phase 1 scores.</small>
            </label>
            <label className="field">
              <span>Request timeout (seconds)</span>
              <input
                type="number"
                min="5"
                max="600"
                value={form.request_timeout}
                onChange={(event) => update('request_timeout', Number(event.target.value))}
              />
              <small>A cold 4B model can take a while for its first token.</small>
            </label>
          </div>
          <label className="toggle">
            <input
              type="checkbox"
              checked={form.hybrid}
              onChange={(event) => update('hybrid', event.target.checked)}
            />
            <span>
              <strong>Hybrid ranking</strong>
              <small>Cosine plus BM25, with the repeated-term gate (docs/hybrid-ranking.md).</small>
            </span>
          </label>
        </section>

        <section className="docsection">
          <div className="docsectionhead">
            <h2>Index maintenance</h2>
            <span>rebuild or clear the saved indexes</span>
          </div>
          <p className="settingshint">
            Rebuilds re-read the PDFs the app knows about (bundled documents and PDFs you added)
            and report any that were moved or removed. Both buttons work without a terminal; the
            same actions are also available as the commands below.
          </p>
          <div className="visionactions">
            <button
              type="button"
              className="askdoc"
              onClick={() => runRebuild('text')}
              disabled={jobBusy || Boolean(deleting)}
            >
              {jobBusy && job?.name?.includes('text') ? (
                <span className="spinner" />
              ) : (
                <Icon name="text" size={13} />
              )}
              Rebuild text index
            </button>
            <button
              type="button"
              className="askdoc"
              onClick={() => runRebuild('visual')}
              disabled={jobBusy || Boolean(deleting)}
            >
              {jobBusy && job?.name?.includes('page-image') ? (
                <span className="spinner" />
              ) : (
                <Icon name="image" size={13} />
              )}
              Rebuild page-image index
            </button>
          </div>
          <p className="settingshint">
            Same actions from any CMD or PowerShell folder:
          </p>
          <Command text={commands.text} />
          <Command text={commands.visual} />
          {job && (
            <RebuildProgress job={job} onCancel={stopRebuild} />
          )}
          {confirmDelete ? (
            <div className="visionactions">
              <span className="muted">
                {confirmDelete === 'text'
                  ? 'Delete the saved text chunks and vectors? Ask, upload and search stop working until you rebuild the text index.'
                  : confirmDelete === 'visual'
                    ? 'Delete the page-image vectors? Page-image search stops working until you rebuild them; text search stays intact.'
                    : 'Delete the app-owned image-model cache? The next page-image use downloads the model again.'}
              </span>
              <button
                type="button"
                className="askdoc"
                onClick={() => runDelete(confirmDelete)}
                disabled={Boolean(deleting) || jobBusy}
              >
                {deleting ? <span className="spinner" /> : null}
                {deleting ? 'Deleting…' : 'Confirm delete'}
              </button>
              <button
                type="button"
                className="askdoc"
                onClick={() => setConfirmDelete('')}
                disabled={Boolean(deleting)}
              >
                Cancel
              </button>
            </div>
          ) : (
            <div className="visionactions">
              <button
                type="button"
                className="askdoc"
                onClick={() => setConfirmDelete('text')}
                disabled={jobBusy || Boolean(deleting)}
              >
                Delete text index
              </button>
              <button
                type="button"
                className="askdoc"
                onClick={() => setConfirmDelete('visual')}
                disabled={jobBusy || Boolean(deleting)}
              >
                Delete page-image index
              </button>
              {!vision?.cache?.configured && (
                <button
                  type="button"
                  className="askdoc"
                  onClick={() => setConfirmDelete('cache')}
                  disabled={jobBusy || Boolean(deleting)}
                >
                  Delete image model cache
                </button>
              )}
            </div>
          )}
        </section>

        <section className="docsection">
          <div className="docsectionhead">
            <h2>Page-image retrieval</h2>
            <span>user-managed PyTorch · local only</span>
          </div>
          <p className="settingshint">
            Page images are encoded by a Python interpreter you manage, using your own PyTorch and
            sentence-transformers[image] install. The app does not bundle torch or the ColSmol
            weights.
          </p>
          {visionError && (
            <div className="visionbox unavailable">
              <strong>The page-image check did not finish.</strong>
              <span>{visionError}</span>
            </div>
          )}
          {vision ? (
            <>
              <div className={`visionbox ${vision.compatibility.level}`}>
                <strong>
                  {vision.available ? 'Page-image encoder ready' : 'Page-image encoder not ready'}
                </strong>
                <span>{vision.compatibility.message}</span>
                {vision.python && (
                  <span>
                    Interpreter: <code>{vision.python}</code>
                    {vision.interpreter?.recommended_device
                      ? ` · recommended ${vision.interpreter.recommended_device} (${vision.interpreter.recommended_dtype})`
                      : ''}
                  </span>
                )}
                {vision.compatibility.level !== 'ok' && (
                  <>
                    <span>
                      Detected hardware: {vision.compatibility.target}
                      {gpuNames(vision.hardware) ? ` · ${gpuNames(vision.hardware)}` : ''}. Choose
                      the matching PyTorch wheel at <code>{vision.compatibility.url}</code> and
                      install into that interpreter:
                    </span>
                    <Command text={vision.compatibility.torch_command} />
                    <Command text={vision.compatibility.packages_command} />
                  </>
                )}
              </div>
              {vision.cache && (
                <div
                  className={`visionbox${
                    vision.cache.error
                      ? ' warning'
                      : vision.cache.model_present
                        ? ' ok'
                        : ''
                  }`}
                >
                  <strong>Image model storage</strong>
                  <span>{vision.cache.error || vision.cache.detail}</span>
                  <span>
                    Cache folder: <code>{vision.cache.path}</code>
                  </span>
                  <span>
                    {vision.cache.configured
                      ? 'This is a folder you selected; the app reads it offline when the model is there and never deletes it.'
                      : 'This cache is owned by the app and can be deleted in Index maintenance; the next use downloads the model into it.'}
                  </span>
                </div>
              )}
              <div
                className={`visionbox${
                  vision.index.needs_rebuild ? ' warning' : vision.index.present ? ' ok' : ''
                }`}
              >
                <strong>Page-image index</strong>
                <span>{vision.index.detail}</span>
              </div>
            </>
          ) : (
            <p className="muted">Checking the interpreter and hardware…</p>
          )}
          <div className="visionactions">
            <button type="button" className="askdoc" onClick={checkVision} disabled={visionBusy}>
              {visionBusy ? <span className="spinner" /> : <Icon name="arrow" size={13} />}
              {visionBusy ? 'Checking…' : 'Check interpreter and hardware again'}
            </button>
          </div>
          <label className="field">
            <span>Python interpreter</span>
            <input
              type="text"
              value={form.vision_python}
              onChange={(event) => update('vision_python', event.target.value)}
              placeholder="Auto-detect (leave empty)"
              spellCheck={false}
            />
            <small>
              Full path to a python.exe that has your PyTorch build and
              sentence-transformers[image]. Leave empty to search the py launcher, PATH and common
              install folders. This status reflects the saved value.
            </small>
          </label>
          <div className="fieldrow">
            <label className="field">
              <span>Device</span>
              <select
                value={form.vision_device}
                onChange={(event) => update('vision_device', event.target.value)}
              >
                {VISION_DEVICES.map(([value, label]) => (
                  <option key={value} value={value}>
                    {label}
                  </option>
                ))}
              </select>
              <small>Auto prefers XPU, then CUDA, then CPU.</small>
            </label>
          </div>
          <div className="field">
            <label htmlFor="vision-model">Image model</label>
            <input
              id="vision-model"
              type="text"
              value={form.vision_model}
              onChange={(event) => update('vision_model', event.target.value)}
              spellCheck={false}
            />
            <small>
              ColSmol model used to encode page images and queries. Changing it makes existing
              page-image vectors incompatible: save the model, then rebuild the page-image index
              with the button above (or the command, which works from any folder).
            </small>
            <Command text={commands.visual} />
            <small>
              For a different model, the command also accepts <code>--model &lt;id&gt;</code> (for
              example <code>--model vidore/colSmol-256M</code>). The id must match a model your
              vision Python can load from the image-model cache.
            </small>
          </div>
          <label className="field">
            <span>Image model cache folder</span>
            <input
              type="text"
              value={form.vision_cache}
              onChange={(event) => update('vision_cache', event.target.value)}
              placeholder={vision?.cache?.path || 'App-owned cache (leave empty)'}
              spellCheck={false}
            />
            <small>
              Point this at a Hugging Face cache home (the folder containing <code>hub</code>) or
              directly at its <code>hub</code> folder, wherever you keep the model. Leave empty to
              use the app-owned cache under your user data folder. The worker reads the folder
              offline when {vision?.model || 'the selected model'} is present.
            </small>
          </label>
        </section>

        <div className="settingsactions">
          <button type="submit" className="primary" disabled={!dirty || saving}>
            {saving ? <span className="spinner light" /> : null}
            {saving ? 'Saving…' : dirty ? 'Save changes' : 'Saved'}
          </button>
          <button type="button" className="askdoc" onClick={showLogs}>
            <Icon name="documents" size={14} />
            Open log folder
          </button>
        </div>
      </form>

      {data.overridden.length > 0 && (
        <p className="settingshint">
          Environment variables currently override: <code>{data.overridden.join(', ')}</code>. A
          saved value will not take effect for those keys until the variable is removed.
        </p>
      )}

      <footer className="settingsfoot">
        <span>
          settings <code>{data.settings_file}</code>
        </span>
        <span>
          log <code>{data.log_file}</code>
        </span>
      </footer>
    </div>
  )
}
