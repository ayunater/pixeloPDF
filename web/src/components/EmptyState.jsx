import { Icon } from './Icons'

const TAG_ICON = { definition: 'text', figure: 'image', table: 'table' }

function timeAgo(then) {
  const seconds = Math.max(0, Math.round((Date.now() - then) / 1000))
  if (seconds < 60) return 'just now'
  const minutes = Math.round(seconds / 60)
  if (minutes < 60) return `${minutes} min ago`
  const hours = Math.round(minutes / 60)
  if (hours < 24) return `${hours} h ago`
  const days = Math.round(hours / 24)
  return days === 1 ? 'yesterday' : `${days} days ago`
}

export default function EmptyState({
  documents,
  suggestions,
  onSuggestion,
  recent = [],
  onRecent,
  onAddPdf,
  uploading = false,
  error,
}) {
  const shown = documents.slice(0, 3)
  const rest = documents.length - shown.length
  const pages = documents.reduce((total, doc) => total + (doc.pages || 0), 0)

  return (
    <div className="empty">
      <header className="hello">
        <h1>
          <span className="mark">Ask your PDFs</span>
        </h1>
        <p className="lede">What do you want to find?</p>
        <p className="statusline">
          <i aria-hidden="true" />
          <span>on-device</span>
          <span>{documents.length} {documents.length === 1 ? 'document' : 'documents'}</span>
          <span>{pages.toLocaleString()} pages</span>
        </p>
      </header>

      {error && (
        <div className="booterror">
          <strong>The Python API is not answering.</strong>
          <span>{error}</span>
          <span>Restart pixelopdf, or open the log folder from Settings to see why.</span>
        </div>
      )}

      <div className="bento">
        <section className="doccard" data-title="indexed documents">
          <div className="dochead">
            <span className="cardicon">
              <Icon name="documents" size={16} />
            </span>
            <h2>Indexed documents</h2>
            <span className="count">{documents.length}</span>
            <button
              type="button"
              className="docadd"
              onClick={onAddPdf}
              disabled={uploading}
              title={uploading ? 'Embedding text and page images…' : 'Add your own PDF'}
              aria-label="Add your own PDF"
            >
              {uploading ? <span className="spinner" /> : <Icon name="plus" size={14} />}
            </button>
          </div>

          {documents.length === 0 ? (
            <p className="docempty">Nothing indexed yet. Build the index before asking.</p>
          ) : (
            <ul className="doclist">
              {shown.map((doc) => (
                <li key={doc.id}>
                  <span className="docname">{doc.id}</span>
                  <span className="pages">{doc.pages} pp</span>
                </li>
              ))}
            </ul>
          )}

          <div className="docstats">
            <div>
              <strong>{pages.toLocaleString()}</strong>
              <span>pages searchable</span>
            </div>
            <div>
              <strong>{documents.length}</strong>
              <span>PDFs in scope</span>
            </div>
            {rest > 0 && <span className="more">+{rest} more</span>}
          </div>
        </section>

        {suggestions.map((item) => (
          <button
            key={item.tag}
            type="button"
            className="sugg"
            data-title={item.tag}
            onClick={() => onSuggestion(item)}
            title={`Scope to ${item.doc_id} and fill the question`}
          >
            <span className="sugghead">
              <span className="suggicon">
                <Icon name={TAG_ICON[item.tag] || 'sparkle'} size={15} />
              </span>
              <span className="tag">{item.tag}</span>
            </span>
            <span className="suggq">{item.question}</span>
            <span className="from">
              <span>{item.doc_id}</span>
              <Icon name="arrow" size={14} />
            </span>
          </button>
        ))}

        {suggestions.length === 0 && (
          <div className="sugg suggempty">
            Sample questions come from <code>data/questions.jsonl</code>; they appear here once
            the sheet is present.
          </div>
        )}

        <section className="recent" aria-label="Recent questions" data-title="recent questions">
          <div className="recenthead">
            <span className="recenticon">
              <Icon name="history" size={15} />
            </span>
            <h2>Recent questions</h2>
            <span className="recentcount">{recent.length}</span>
          </div>

          {recent.length === 0 ? (
            <p className="recentempty">
              Questions you ask will show up here, so you can run one again.
            </p>
          ) : (
            <ul className="recentlist">
              {recent.map((item) => (
                <li key={`${item.doc}|${item.question}`}>
                  <button type="button" className="recentrow" onClick={() => onRecent(item)}>
                    <span className={`recentdot${item.doc ? ' scoped' : ''}`} aria-hidden="true" />
                    <span className="recentq">{item.question}</span>
                    <span className="recentpill">{item.doc || 'all documents'}</span>
                    <span className="recentpill soft">{timeAgo(item.at)}</span>
                  </button>
                </li>
              ))}
            </ul>
          )}
        </section>
      </div>
    </div>
  )
}
