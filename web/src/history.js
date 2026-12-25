// Saved conversations live in this browser's localStorage, not on the server.
//
// A turn keeps its text and source metadata (marker, document, page, cited,
// score) but no image bytes: a thumbnail is a URL from /api/page, so a history
// entry stays a few kilobytes and a hundred of them cannot fill the quota.
//
// The entry id is the session id. Saving the same conversation again replaces
// its entry instead of adding a second one, so a three-turn chat is one row.
const KEY = 'pixelopdf.history'
const MAX = 20

function read() {
  try {
    const raw = JSON.parse(localStorage.getItem(KEY) || '[]')
    return Array.isArray(raw) ? raw : []
  } catch {
    return []
  }
}

function normalise(entry) {
  const turns = Array.isArray(entry.turns) ? entry.turns : []
  return {
    id: String(entry.id || ''),
    at: Number(entry.at) || 0,
    scope: String(entry.scope || ''),
    turns: turns
      .filter((turn) => turn && turn.question)
      .map((turn) => ({
        question: String(turn.question),
        text: String(turn.text || ''),
        model: turn.model || null,
        error: turn.error || null,
        sources: Array.isArray(turn.sources)
          ? turn.sources.map((source) => ({
              marker: Number(source.marker) || 0,
              doc_id: String(source.doc_id || ''),
              page: Number(source.page) || 0,
              cited: Boolean(source.cited),
              score: Number(source.score) || 0,
              thumb: source.thumb || '',
              rendered: Boolean(source.rendered),
            }))
          : [],
      })),
  }
}

export function loadHistory() {
  return read()
    .map(normalise)
    .filter((entry) => entry.id && entry.turns.length > 0)
    .sort((a, b) => b.at - a.at)
}

function write(list) {
  try {
    localStorage.setItem(KEY, JSON.stringify(list.slice(0, MAX)))
  } catch {
    // Quota or a disabled store: the open conversation still works, it just
    // will not be listed after a reload.
  }
  return loadHistory()
}

export function saveConversation({ id, scope, turns }) {
  const list = read().filter((entry) => entry.id !== id)
  list.unshift({
    id,
    at: Date.now(),
    scope: scope || '',
    // A stopped turn is a half answer with no citations; it stays in the open
    // conversation but is not saved, so History only shows answered questions.
    turns: turns
      .filter((turn) => !turn.stopped)
      .map(({ question, text, model, error, sources }) => ({
        question,
        text,
        model,
        error,
        sources: (sources || []).map(({ thumb, ...rest }) => ({
          ...rest,
          thumb: thumb || '',
        })),
      })),
  })
  return write(list)
}

export function removeConversation(id) {
  return write(read().filter((entry) => entry.id !== id))
}

export function clearHistory() {
  return write([])
}
