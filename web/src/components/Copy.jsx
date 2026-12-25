// Commands shown in the window are copied with one click. The desktop shell
// runs pywebview with text selection enabled, but a button is faster and works
// even when the clipboard API is unavailable. Loopback HTTP is usually a secure
// context; the hidden-textarea fallback covers WebView2 or plain-http refusals.
import { useEffect, useRef, useState } from 'react'

export async function copyText(text) {
  if (navigator.clipboard && window.isSecureContext) {
    try {
      await navigator.clipboard.writeText(text)
      return true
    } catch {
      // fall through to the hidden-textarea path
    }
  }
  const area = document.createElement('textarea')
  area.value = text
  area.setAttribute('readonly', '')
  area.style.position = 'fixed'
  area.style.top = '-1000px'
  area.style.left = '-1000px'
  document.body.appendChild(area)
  area.select()
  let ok = false
  try {
    ok = document.execCommand('copy')
  } catch {
    ok = false
  }
  document.body.removeChild(area)
  return ok
}

export function CopyButton({ text, compact = false }) {
  const [state, setState] = useState('idle')
  const timer = useRef(null)

  useEffect(() => () => clearTimeout(timer.current), [])

  async function copy() {
    const ok = await copyText(text)
    setState(ok ? 'copied' : 'failed')
    clearTimeout(timer.current)
    timer.current = setTimeout(() => setState('idle'), 1800)
  }

  const label = state === 'copied' ? 'Copied' : state === 'failed' ? 'Failed' : 'Copy'
  return (
    <button
      type="button"
      className={`copybutton${compact ? ' compact' : ''}${state !== 'idle' ? ` ${state}` : ''}`}
      onClick={copy}
      aria-label={state === 'copied' ? 'Copied' : state === 'failed' ? 'Copy failed' : 'Copy command'}
      title={
        state === 'failed'
          ? 'Could not copy. Select the command and press Ctrl+C.'
          : state === 'copied'
            ? 'Copied to clipboard'
            : 'Copy command'
      }
    >
      {label}
    </button>
  )
}

export function Command({ text, className = '' }) {
  return (
    <div className={`commandrow${className ? ` ${className}` : ''}`}>
      <code className="cmd">{text}</code>
      <CopyButton text={text} />
    </div>
  )
}

export function InlineCommand({ text, children }) {
  return (
    <span className="inlinecommand">
      <code>{children || text}</code>
      <CopyButton text={text} compact />
    </span>
  )
}
