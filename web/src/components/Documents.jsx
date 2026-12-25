import { Icon } from './Icons'

const PENDING_PHASE = { state: 'pending', done: 0, total: 0, percent: 0 }

function phaseFor(upload, key) {
  return upload?.phases?.[key] || PENDING_PHASE
}

function phaseDetail(phase, key, total) {
  const count = (value) => value.toLocaleString()
  if (phase.state === 'failed') return 'Stopped before finishing'
  if (phase.state === 'cancelled') return 'Stopped; nothing was added'
  if (phase.state === 'pending') {
    return key === 'text'
      ? 'Waiting for the PDF to be chunked'
      : 'Waiting for text embedding to finish'
  }
  if (phase.state === 'running') {
    if (phase.total > 0) {
      return key === 'text'
        ? `${count(phase.done)} of ${count(phase.total)} text chunks embedded on this machine`
        : `${count(phase.done)} of ${count(phase.total)} page images embedded on this machine`
    }
    return key === 'text'
      ? 'Embedding text chunks on this machine…'
      : 'Embedding page images on this machine…'
  }
  if (key === 'text') {
    return phase.total > 0
      ? `${count(phase.total)} text chunks embedded`
      : 'Text embedding finished'
  }
  return phase.total > 0
    ? `${count(phase.total)} page images embedded`
    : 'Image embedding finished'
}

function phaseBadge(phase) {
  if (phase.state === 'done') return 'Done'
  if (phase.state === 'running') {
    return phase.total > 0 ? `${phase.percent}%` : 'Working…'
  }
  if (phase.state === 'failed') return 'Failed'
  if (phase.state === 'cancelled') return 'Stopped'
  return 'Queued'
}

function uploadStage(upload) {
  if (!upload) return ''
  if (upload.state === 'sending') return 'Sending the PDF to the local API…'
  if (upload.cancelling) {
    return 'Stopping after the current embedding batch; the saved copy will be removed.'
  }
  if (upload.stage === 'reading') return 'Reading and chunking the PDF…'
  return 'Text and image embeddings are built on this machine.'
}

function uploadButtonLabel(upload) {
  if (!upload) return 'Add PDF'
  if (upload.state === 'sending') return 'Sending PDF…'
  if (upload.cancelling) return 'Stopping…'
  const text = phaseFor(upload, 'text')
  const image = phaseFor(upload, 'image')
  if (image.state === 'running') return 'Embedding images…'
  if (text.state === 'running') return 'Embedding text…'
  return 'Embedding PDF…'
}

function PhaseRow({ phaseKey, label, icon, phase }) {
  const state = phase.state || 'pending'
  return (
    <li className={`embedphase ${state}`} data-phase={phaseKey}>
      <span className="embedphaseicon" aria-hidden="true">
        <Icon name={icon} size={16} />
      </span>
      <span className="embedphasebody">
        <span className="embedphasehead">
          <strong>{label}</strong>
          <span className="embedphasestate">
            {state === 'running' && <span className="spinner" />}
            {phaseBadge(phase)}
          </span>
        </span>
        <span className="embedphasedetail">{phaseDetail(phase, phaseKey)}</span>
      </span>
    </li>
  )
}

export default function Documents({
  documents,
  uploading,
  upload,
  removing,
  error,
  notice,
  onAddPdf,
  onCancelUpload,
  onAsk,
  onRemove,
}) {
  const demo = documents.filter((doc) => doc.demo)
  const mine = documents.filter((doc) => !doc.demo)
  const buttonLabel = uploadButtonLabel(uploading ? upload : null)

  return (
    <div className="docspage">
      <header className="docshead">
        <div>
          <h1>Documents</h1>
          <p>
            Add a PDF of your own or ask the demo library that ships with the app. Uploads are
            indexed on this machine and sit beside the demo files — nothing is replaced.
          </p>
        </div>
        <button type="button" className="primary" onClick={onAddPdf} disabled={uploading}>
          {uploading ? <span className="spinner light" /> : <Icon name="plus" size={16} />}
          {uploading ? buttonLabel : 'Add PDF'}
        </button>
      </header>

      {uploading && upload && (
        <div className="uploadprogress" role="status" aria-live="polite">
          <div className="uploadprogresshead">
            <strong>{upload.name || 'PDF'}</strong>
            <span>{upload.cancelling ? 'stopping' : 'on this machine'}</span>
          </div>
          <ol className="embedphases" aria-label="Embedding stages">
            <PhaseRow
              phaseKey="text"
              label="Text embedding"
              icon="text"
              phase={phaseFor(upload, 'text')}
            />
            <PhaseRow
              phaseKey="image"
              label="Image embedding"
              icon="image"
              phase={phaseFor(upload, 'image')}
            />
          </ol>
          <div className="uploadprogressfoot">
            <span>{uploadStage(upload)}</span>
            <button
              type="button"
              className="cancelupload"
              onClick={onCancelUpload}
              disabled={!upload.job || upload.cancelling}
            >
              {upload.cancelling ? 'Cancelling…' : 'Cancel'}
            </button>
          </div>
        </div>
      )}

      {error && (
        <div className="uploaderror">
          <strong>The PDF was not added.</strong>
          <span>{error}</span>
        </div>
      )}

      {notice && !error && !uploading && (
        <div className="uploadnotice" role="status">
          {notice}
        </div>
      )}

      <section className="docsection">
        <div className="docsectionhead">
          <h2>Your PDFs</h2>
          <span>{mine.length ? `${mine.length} added` : 'None yet'}</span>
        </div>

        {mine.length > 0 && (
          <div className="docrows">
            {mine.map((doc) => (
              <DocRow
                key={doc.id}
                doc={doc}
                onAsk={onAsk}
                onRemove={onRemove}
                removing={removing === doc.id}
              />
            ))}
          </div>
        )}

        <button
          type="button"
          className={`dropzone${mine.length ? ' small' : ''}`}
          onClick={onAddPdf}
          disabled={uploading}
        >
          {uploading ? <span className="spinner" /> : <Icon name="plus" size={18} />}
          <strong>{uploading ? buttonLabel : 'Add a PDF'}</strong>
          {!uploading && (
            <span>
              Chunked and embedded on this machine. The demo library keeps working and can still
              be asked on its own.
            </span>
          )}
        </button>
      </section>

      <section className="docsection">
        <div className="docsectionhead">
          <h2>Demo library</h2>
          <span>{demo.length} PDFs · bundled with the app · always available</span>
        </div>
        <div className="docrows">
          {demo.map((doc) => (
            <DocRow key={doc.id} doc={doc} onAsk={onAsk} />
          ))}
          {demo.length === 0 && (
            <p className="docnone">
              No demo documents are indexed yet. Rebuild the text index from Settings ? Index
              maintenance (or run <code>pixeloPDF rebuild-text --force</code>).
            </p>
          )}
        </div>
      </section>
    </div>
  )
}

function DocRow({ doc, onAsk, onRemove, removing }) {
  return (
    <div className="docrow">
      <span className="docrowicon">
        <Icon name="documents" size={17} />
      </span>
      <span className="docrowtext">
        <strong>{doc.id}</strong>
        <span>
          {doc.pages.toLocaleString()} {doc.pages === 1 ? 'page' : 'pages'} ·{' '}
          {doc.demo ? 'demo' : 'added by you'}
        </span>
      </span>
      <button type="button" className="askdoc" onClick={() => onAsk(doc.id)}>
        Ask
        <Icon name="arrow" size={13} />
      </button>
      {onRemove && (
        <button
          type="button"
          className="removedoc"
          onClick={() => onRemove(doc.id)}
          disabled={removing}
          title={`Remove ${doc.id} from the index`}
          aria-label={`Remove ${doc.id}`}
        >
          {removing ? <span className="spinner" /> : <Icon name="close" size={14} />}
        </button>
      )}
    </div>
  )
}
