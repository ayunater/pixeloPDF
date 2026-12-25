import { useCallback, useEffect, useRef, useState } from 'react'
import { cancelUpload, removePdf, fetchSetup, streamAsk, uploadPdf } from './api'
import Nav from './components/Nav'
import EmptyState from './components/EmptyState'
import Conversation from './components/Conversation'
import Composer from './components/Composer'
import PagePane from './components/PagePane'
import Documents from './components/Documents'
import Settings from './components/Settings'
import SetupCheck from './components/SetupCheck'
import History from './components/History'
import { clearHistory, loadHistory, removeConversation, saveConversation } from './history'
import { applyTheme, loadTheme, nextTheme } from './theme'

const IDLE = { text: 'Ready.', hint: 'on-device', tone: 'idle' }

function hintFor(scope) {
  return scope ? `scope · ${scope}` : 'all documents'
}

const RECENT_KEY = 'pixelopdf.recent'
const RECENT_MAX = 8

// After Stop, the server keeps the session locked until the model produces its
// next piece (or finishes), so a new question can be refused for ~12 s. Poll
// the lock rather than show "already answering" as a failure.
const STOP_WAIT_MS = 1500
const STOP_WAIT_TRIES = 20

function sleepUnlessAborted(signal, ms) {
  return new Promise((resolve) => {
    const finish = () => {
      clearTimeout(timer)
      signal.removeEventListener('abort', finish)
      resolve()
    }
    const timer = setTimeout(finish, ms)
    signal.addEventListener('abort', finish, { once: true })
  })
}

function loadRecent() {
  try {
    const list = JSON.parse(localStorage.getItem(RECENT_KEY) || '[]')
    return Array.isArray(list) ? list.slice(0, RECENT_MAX) : []
  } catch {
    return []
  }
}

function saveRecent(list) {
  try {
    localStorage.setItem(RECENT_KEY, JSON.stringify(list))
  } catch {
    // storage can be unavailable; the list then lives for this window only
  }
}

function newSessionId() {
  return crypto.randomUUID()
}

async function fetchDocuments() {
  const response = await fetch('/api/documents')
  if (!response.ok) throw new Error(`/api/documents returned ${response.status}`)
  return response.json()
}

export default function App() {
  const [route, setRoute] = useState('ask')
  const [documents, setDocuments] = useState([])
  const [suggestions, setSuggestions] = useState([])
  const [scope, setScope] = useState('')
  const [draft, setDraft] = useState('')
  const [turns, setTurns] = useState([])
  const [page, setPage] = useState(null)
  const [busy, setBusy] = useState(false)
  const [status, setStatus] = useState(IDLE)
  const [bootError, setBootError] = useState(null)
  const [focusToken, setFocusToken] = useState(0)
  const [now, setNow] = useState(0)
  const [upload, setUpload] = useState(null)
  const [uploadError, setUploadError] = useState(null)
  const [uploadNotice, setUploadNotice] = useState(null)
  const uploading = upload !== null
  const [removing, setRemoving] = useState('')
  const [recent, setRecent] = useState(loadRecent)
  const [theme, setTheme] = useState(loadTheme)
  const [setup, setSetup] = useState(null)
  const [checkingSetup, setCheckingSetup] = useState(false)
  const [history, setHistory] = useState(loadHistory)

  const session = useRef(newSessionId())
  const startedAt = useRef(0)
  const scroller = useRef(null)
  const stick = useRef(true)
  const filePicker = useRef(null)
  const inflight = useRef(null)

  // -- load what the index holds ------------------------------------------

  useEffect(() => {
    let alive = true

    fetchDocuments()
      .then((docs) => {
        if (alive) setDocuments(docs)
      })
      .catch((error) => {
        if (alive) setBootError(String(error.message || error))
      })

    fetch('/api/suggestions')
      .then((response) => (response.ok ? response.json() : []))
      .then((items) => {
        if (alive) setSuggestions(items)
      })
      .catch(() => {})

    return () => {
      alive = false
    }
  }, [])

  // A half-second tick while a question runs, so the elapsed counter moves
  // even when the model pauses between pieces.
  useEffect(() => {
    if (!busy) return undefined
    const timer = setInterval(() => setNow(performance.now()), 500)
    return () => clearInterval(timer)
  }, [busy])

  // First-run check, once per window. The index is readable without LM Studio, so
  // a failure does not block the app; it is reported above the question box.
  const checkSetup = useCallback(async () => {
    setCheckingSetup(true)
    try {
      setSetup(await fetchSetup())
    } catch (error) {
      setSetup({
        ok: false,
        message: `the setup check failed: ${String(error.message || error)}`,
        missing: [],
        hint: '',
      })
    } finally {
      setCheckingSetup(false)
    }
  }, [])

  useEffect(() => {
    checkSetup()
  }, [checkSetup])

  // Save the conversation whenever an answer lands. The entry id is the
  // session id, so three turns replace one row instead of adding three.
  useEffect(() => {
    const last = turns[turns.length - 1]
    if (busy || !last || last.streaming || last.error || last.stopped || !last.text) return
    setHistory(saveConversation({ id: session.current, scope, turns }))
  }, [busy, turns, scope])

  useEffect(() => {
    if (route !== 'ask' || !stick.current) return
    const element = scroller.current
    if (element) element.scrollTop = element.scrollHeight
  }, [turns, route])

  const onScroll = () => {
    const element = scroller.current
    if (!element) return
    stick.current =
      element.scrollHeight - element.scrollTop - element.clientHeight < 80
  }

  // -- asking --------------------------------------------------------------

  const ask = useCallback(
    async (question) => {
      const text = question.trim()
      if (!text || busy) return

      const id = newSessionId()
      const started = performance.now()

      setRecent((previous) => {
        const next = [
          { question: text, doc: scope || '', at: Date.now() },
          ...previous.filter((item) => !(item.question === text && item.doc === (scope || ''))),
        ].slice(0, RECENT_MAX)
        saveRecent(next)
        return next
      })

      setDraft('')
      setBusy(true)
      setRoute('ask')
      setStatus({ text: 'Streaming…', hint: hintFor(scope), tone: 'idle' })
      const control = new AbortController()
      inflight.current = control
      setTurns((previous) => [
        ...previous,
        {
          id,
          question: text,
          text: '',
          sources: [],
          model: null,
          streaming: true,
          error: null,
        },
      ])
      startedAt.current = started
      setNow(started)
      stick.current = true

      const update = (change) =>
        setTurns((previous) =>
          previous.map((turn) => (turn.id === id ? change(turn) : turn)),
        )

      // A stopped request keeps the server's per-session lock until the model
      // notices the closed socket, which can be its next piece (about 12 s on
      // this machine). A question asked inside that window comes back "already
      // answering", so wait for the lock instead of reporting a failure.
      let aborted = false
      let waited = 0

      const handleEvent = (event) => {
        if (event.type === 'piece') {
          update((turn) => ({ ...turn, text: turn.text + event.text }))
          return
        }

        if (event.type === 'answer') {
          const seconds = (performance.now() - started) / 1000
          const count = event.sources?.length ?? 0
          const cited = event.sources?.filter((source) => source.cited).length ?? 0
          const first =
            event.sources?.find((source) => source.cited) || event.sources?.[0]
          update((turn) => ({
            ...turn,
            text: event.text || turn.text,
            model: event.model,
            sources: event.sources ?? [],
            streaming: false,
          }))
          setPage(first ? { doc: first.doc_id, page: first.page } : null)
          setStatus({
            text: `${event.model} · ${seconds.toFixed(1)} s · ${
              count === 0
                ? 'no sources'
                : cited > 0
                  ? `${cited}/${count} cited`
                  : 'no citations'
            }`,
            hint: hintFor(scope),
            tone: 'ok',
          })
          return
        }

        if (event.type === 'page') {
          update((turn) => ({
            ...turn,
            sources: turn.sources.map((source) =>
              source.doc_id === event.doc_id && source.page === event.page
                ? { ...source, rendered: true }
                : source,
            ),
          }))
          return
        }

        if (event.type === 'error') {
          update((turn) => ({
            ...turn,
            streaming: false,
            error: event.message || 'the question failed',
          }))
          setStatus({ text: 'The question failed.', hint: hintFor(scope), tone: 'error' })
        }
      }

      try {
        for (;;) {
          let refused = false
          try {
            await streamAsk(
              {
                question: text,
                doc: scope || null,
                session: session.current,
                signal: control.signal,
              },
              (event) => {
                if (
                  event.type === 'error' &&
                  /already answering/i.test(event.message || '')
                ) {
                  refused = true
                  return
                }
                handleEvent(event)
              },
            )
          } catch (error) {
            if (error?.name === 'AbortError') {
              aborted = true
              break
            }
            update((turn) => ({
              ...turn,
              streaming: false,
              error: String(error.message || error),
            }))
            setStatus({ text: 'The API did not answer.', hint: hintFor(scope), tone: 'error' })
            break
          }

          if (!refused) break

          waited += 1
          if (waited > STOP_WAIT_TRIES) {
            update((turn) => ({
              ...turn,
              streaming: false,
              error:
                'The stopped question is still finishing on this machine. Ask again in a moment.',
            }))
            setStatus({
              text: 'The stopped answer is still running.',
              hint: hintFor(scope),
              tone: 'error',
            })
            break
          }

          setStatus({
            text: `Waiting for the stopped answer to finish… ${((waited * STOP_WAIT_MS) / 1000).toFixed(0)} s`,
            hint: hintFor(scope),
            tone: 'idle',
          })
          await sleepUnlessAborted(control.signal, STOP_WAIT_MS)
          if (control.signal.aborted) {
            aborted = true
            break
          }
        }

        if (aborted) {
          // Stop closes the socket, so no answer event can follow. Keep what
          // was painted and mark it stopped; a half answer is not saved.
          update((turn) =>
            turn.streaming ? { ...turn, streaming: false, stopped: true } : turn,
          )
          setStatus({
            text: 'Stopped. The partial answer is not saved; ask again to get citations.',
            hint: hintFor(scope),
            tone: 'idle',
          })
        }
      } finally {
        inflight.current = null
        setBusy(false)
      }
    },
    [busy, scope],
  )

  // The Stop button, and Escape while a question runs. Aborting is the only way
  // to end a stream: the server sees the closed socket and cancels the model.
  const stop = useCallback(() => {
    inflight.current?.abort()
  }, [])

  useEffect(() => {
    if (!busy) return undefined
    const onKey = (event) => {
      if (event.key === 'Escape') stop()
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [busy, stop])

  // -- the rest of the shell ----------------------------------------------

  const clear = () => {
    if (busy) return
    session.current = newSessionId()
    setTurns([])
    setPage(null)
    setDraft('')
    setStatus({ ...IDLE, text: 'New conversation.' })
  }

  const pickSuggestion = (suggestion) => {
    setScope(suggestion.doc_id)
    setDraft(suggestion.question)
    setRoute('ask')
    setFocusToken((token) => token + 1)
  }

  const cycleTheme = useCallback(() => {
    const next = nextTheme(theme)
    applyTheme(next, true)
    setTheme(next)
  }, [theme])

  // T switches theme, the same key the desktop app uses; typing in a field is left alone.
  useEffect(() => {
    const onKey = (event) => {
      if (event.ctrlKey || event.metaKey || event.altKey) return
      const target = event.target
      if (target && (/^(INPUT|TEXTAREA|SELECT)$/.test(target.tagName) || target.isContentEditable)) return
      if ((event.key || '').toLowerCase() === 't') cycleTheme()
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [cycleTheme])

  const pickRecent = (item) => {
    setScope(item.doc || '')
    setDraft(item.question)
    setRoute('ask')
    setFocusToken((token) => token + 1)
  }

  const scopeTo = (docId) => {
    setScope(docId)
    setRoute('ask')
    setFocusToken((token) => token + 1)
  }

  const startNew = () => {
    clear()
    setRoute('ask')
  }

  // Opening a saved conversation keeps its session id, so a follow-up can
  // reuse the context the server still holds; if the API has restarted, the
  // same id simply starts a fresh server-side session.
  const openHistory = (entry) => {
    if (busy) return
    session.current = entry.id || newSessionId()
    setTurns(
      entry.turns.map((turn, index) => ({
        ...turn,
        id: `${entry.id}-${index}`,
        streaming: false,
      })),
    )
    setScope(entry.scope || '')
    const cited = entry.turns.flatMap((turn) => turn.sources).find((source) => source.cited)
    setPage(cited ? { doc: cited.doc_id, page: cited.page } : null)
    setRoute('ask')
    stick.current = true
    setStatus({
      text: 'Reopened a saved conversation.',
      hint: hintFor(entry.scope),
      tone: 'ok',
    })
  }

  const deleteHistory = (entry) => setHistory(removeConversation(entry.id))

  const wipeHistory = () => {
    if (!window.confirm('Delete every saved conversation?')) return
    setHistory(clearHistory())
  }

  // -- uploading a PDF -----------------------------------------------------

  const indexLabel = (snapshot) => {
    if (snapshot.state === 'sending') return 'Sending the PDF to the local API…'
    if (snapshot.cancelling) return 'Cancelling after the current batch…'
    const name = snapshot.name || 'the PDF'
    const text = snapshot.phases?.text
    const image = snapshot.phases?.image
    const describe = (phase, what) => {
      if (!phase) return `${what} queued`
      if (phase.state === 'done') return `${what} done (${phase.total})`
      if (phase.state === 'running') {
        return phase.total > 0
          ? `${what} ${phase.done}/${phase.total}`
          : `${what} working`
      }
      if (phase.state === 'pending') return `${what} queued`
      if (phase.state === 'skipped') return `${what} skipped`
      return `${what} ${phase.state}`
    }
    return `Embedding ${name}… ${describe(text, 'text')} · ${describe(image, 'images')}`
  }

  const addPdf = useCallback(
    async (file) => {
      if (!file || uploading) return
      setRoute('documents')
      setUploadError(null)
      setUploadNotice(null)
      setUpload({ name: file.name, state: 'sending', percent: 0, done: 0, total: 0 })
      setStatus({
        text: `Embedding ${file.name}…`,
        hint: 'sending the PDF to the local API',
        tone: 'idle',
      })
      try {
        const added = await uploadPdf(file, {
          onProgress: (snapshot) => {
            setUpload(snapshot)
            setStatus({
              text: indexLabel(snapshot),
              hint:
                snapshot.stage === 'visual'
                  ? 'text embedded · encoding page images on this machine'
                  : 'chunking and embedding text on this machine',
              tone: 'idle',
            })
          },
        })
        setDocuments(await fetchDocuments())
        setScope(added.id)
        setRoute('documents')
        const visualSkipped = Boolean(added.visual?.unavailable)
        setStatus({
          text: `${added.id} added · ${added.pages} pages`,
          hint: visualSkipped
            ? `${added.chunks} text chunks · page images skipped: no vision Python is ready · text-only search works · demo library kept`
            : `${added.chunks} text chunks · ${added.pages} page images embedded · demo library kept`,
          tone: 'ok',
        })
      } catch (error) {
        if (error?.cancelled) {
          setUploadNotice('Indexing cancelled. Nothing was added.')
          setStatus({
            text: 'Indexing cancelled.',
            hint: 'nothing was added · the demo library is unchanged',
            tone: 'idle',
          })
        } else {
          setUploadError(String(error.message || error))
          setRoute('documents')
          setStatus({ text: 'The PDF was not added.', hint: 'see Documents', tone: 'error' })
        }
      } finally {
        setUpload(null)
      }
    },
    [uploading],
  )

  const stopUpload = useCallback(async () => {
    if (!upload?.job || upload.cancelling) return
    setUpload((previous) =>
      previous ? { ...previous, cancelling: true } : previous,
    )
    setStatus({
      text: 'Cancelling after the current batch…',
      hint: 'the PDF is removed when indexing stops',
      tone: 'idle',
    })
    try {
      await cancelUpload(upload.job)
    } catch (error) {
      setUploadError(String(error.message || error))
      setUpload((previous) =>
        previous ? { ...previous, cancelling: false } : previous,
      )
    }
  }, [upload])

  const choosePdf = () => {
    if (!uploading) filePicker.current?.click()
  }

  const onPicked = (event) => {
    const file = event.target.files?.[0]
    event.target.value = ''
    if (file) addPdf(file)
  }

  // Removing a PDF drops its chunks and its saved copy. Start a new chat after
  // it, because the old turns may cite a page that no longer has a file.
  const removeDocument = useCallback(
    async (docId) => {
      if (removing || uploading || busy) return
      if (!window.confirm(`Remove ${docId} from the index?`)) return
      setRemoving(docId)
      setUploadError(null)
      try {
        await removePdf(docId)
        setDocuments(await fetchDocuments())
        if (scope === docId) setScope('')
        clear()
        setRoute('documents')
        setStatus({
          text: `${docId} removed.`,
          hint: 'the demo library is unchanged',
          tone: 'ok',
        })
      } catch (error) {
        setUploadError(String(error.message || error))
        setRoute('documents')
        setStatus({ text: 'The PDF was not removed.', hint: 'see Documents', tone: 'error' })
      } finally {
        setRemoving('')
      }
    },
    [removing, uploading, busy, scope],
  )

  const streamingStatus = busy
    ? {
        text: `Streaming… ${((now - startedAt.current) / 1000).toFixed(1)} s`,
        hint: hintFor(scope),
        tone: 'idle',
      }
    : status

  return (
    <div className="app">
      <input
        ref={filePicker}
        className="filepicker"
        type="file"
        accept="application/pdf,.pdf"
        onChange={onPicked}
        hidden
      />

      <div className="shell">
        <Nav
          route={route}
          onRoute={setRoute}
          documents={documents}
          scope={scope}
          onDocument={scopeTo}
          onNew={startNew}
          onAddPdf={choosePdf}
          uploading={uploading}
          theme={theme}
          onTheme={cycleTheme}
          providerLabel={setup?.provider_short || setup?.provider_label || 'LM Studio'}
        />

        <main className="main">
        <div className="scroll" ref={scroller} onScroll={onScroll}>
          <SetupCheck
            setup={setup}
            checking={checkingSetup}
            onRecheck={checkSetup}
            onDismiss={() => setSetup(null)}
          />
          {route === 'ask' &&
            (turns.length === 0 ? (
              <EmptyState
                documents={documents}
                suggestions={suggestions}
                onSuggestion={pickSuggestion}
                recent={recent}
                onRecent={pickRecent}
                onAddPdf={choosePdf}
                uploading={uploading}
                error={bootError}
              />
            ) : (
              <Conversation turns={turns} page={page} onCite={setPage} />
            ))}

          {route === 'documents' && (
            <Documents
              documents={documents}
              uploading={uploading}
              upload={upload}
              removing={removing}
              error={uploadError}
              notice={uploadNotice}
              onAddPdf={choosePdf}
              onCancelUpload={stopUpload}
              onAsk={scopeTo}
              onRemove={removeDocument}
            />
          )}

          {route === 'history' && (
            <History
              items={history}
              onOpen={openHistory}
              onDelete={deleteHistory}
              onClear={wipeHistory}
            />
          )}

          {route === 'settings' && <Settings />}
        </div>

        {route === 'ask' && (
          <Composer
            value={draft}
            onChange={setDraft}
            onSend={ask}
            onStop={stop}
            onClear={clear}
            busy={busy}
            scope={scope}
            onScope={setScope}
            documents={documents}
            status={streamingStatus}
            focusToken={focusToken}
          />
        )}
      </main>

        <PagePane page={page} />
      </div>
    </div>
  )
}
