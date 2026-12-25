import { Icon } from './Icons'
import Logo from './Logo'

const ITEMS = [
  { key: 'ask', label: 'Ask' },
  { key: 'documents', label: 'Documents' },
  { key: 'history', label: 'History' },
  { key: 'settings', label: 'Settings' },
]

export default function Nav({
  route,
  onRoute,
  documents,
  scope,
  onDocument,
  onNew,
  onAddPdf,
  uploading,
  theme,
  onTheme,
  providerLabel = 'LM Studio',
}) {
  // Keep the scoped document visible: otherwise a scope set from a suggestion
  // can point at a PDF that the four-row list does not show.
  const ordered = scope
    ? [...documents].sort((a, b) => (a.id === scope ? -1 : b.id === scope ? 1 : 0))
    : documents
  const shown = ordered.slice(0, 4)
  const rest = documents.length - shown.length
  const pages = documents.reduce((total, doc) => total + (doc.pages || 0), 0)

  return (
    <nav className="nav" aria-label="Sections">
      <div className="brand">
        <span className="logomark" aria-hidden="true">
          <Logo size={32} />
        </span>
        <span className="brandtext">
          <strong>pixeloPDF</strong>
          <span>local PDF assistant</span>
        </span>
      </div>

      <button type="button" className="newchat" onClick={onNew}>
        <span className="newchatmark">
          <Icon name="plus" size={15} />
        </span>
        New chat
      </button>

      <p className="navlabel">Workspace</p>
      <div className="navlist">
        {ITEMS.map((item) => (
          <button
            key={item.key}
            type="button"
            className={`navitem${route === item.key ? ' active' : ''}`}
            aria-current={route === item.key ? 'page' : undefined}
            onClick={() => onRoute(item.key)}
          >
            <span>{item.label}</span>
            <Icon name={item.key} size={17} />
          </button>
        ))}
      </div>

      <div className="navlabel row">
        <span>Indexed</span>
        <button
          type="button"
          className="navadd"
          onClick={onAddPdf}
          disabled={uploading}
          title={uploading ? 'Embedding text and page images…' : 'Add a PDF'}
          aria-label="Add a PDF"
        >
          {uploading ? <span className="spinner" /> : <Icon name="plus" size={13} />}
        </button>
      </div>
      <div className="navdocs">
        {shown.map((doc) => (
          <button
            key={doc.id}
            type="button"
            className={`navdoc${scope === doc.id ? ' active' : ''}`}
            onClick={() => onDocument(doc.id)}
            title={`Ask only this document: ${doc.id}`}
          >
            <span className="navdocname">{doc.id}</span>
            <span className="navdocpages">{doc.pages}</span>
          </button>
        ))}
        {rest > 0 && <span className="navmore">+{rest} more in the index</span>}
        {documents.length === 0 && <span className="navmore">Nothing indexed yet</span>}
      </div>

      <button
        type="button"
        className="themechip"
        onClick={onTheme}
        title="Switch theme (press T)"
        aria-label={`Theme: ${theme}. Switch theme`}
      >
        <span>
          theme <b>{theme}</b>
        </span>
        <kbd>T</kbd>
      </button>

      <div className="navcard" data-title="status">
        <div className="navcardhead">
          <span className="dot" />
          <span>on-device</span>
          <span className="navcardtag">{providerLabel}</span>
        </div>
        <strong>
          {documents.length} {documents.length === 1 ? 'document' : 'documents'} indexed
        </strong>
        <span className="navcardsub">{pages.toLocaleString()} pages · nothing leaves this machine</span>
      </div>
    </nav>
  )
}
