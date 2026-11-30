// Compact, readable credit line. Keeps the whole notice (credit, change notice, licence and source)
// and turns "Licence: <url>" / "Source: <url>" into real links. Nothing is truncated.
const URL_PART = /((?:Licen[cs]e|Source):\s*)(https?:\/\/[^\s]+)/gi

export function attributionParts(text: string): Array<{ text: string; href?: string }> {
  const parts: Array<{ text: string; href?: string }> = []
  let last = 0
  for (const match of text.matchAll(URL_PART)) {
    const index = match.index ?? 0
    if (index > last) parts.push({ text: text.slice(last, index) })
    const href = match[2].replace(/[.,;)]+$/, '')
    if (/^https:\/\//i.test(href)) parts.push({ text: match[1].replace(/:\s*$/, ''), href })
    else parts.push({ text: match[0] })
    last = index + match[0].length
  }
  if (last < text.length) parts.push({ text: text.slice(last) })
  return parts
}

export function SourceAttribution({ text, className = '' }: { text: string; className?: string }) {
  const parts = attributionParts(text)
  return (
    <p className={`text-xs leading-5 text-neutral-600 [overflow-wrap:anywhere] ${className}`}>
      <span className="font-semibold">Credit: </span>
      {parts.map((part, i) => part.href
        ? <span key={i}>[<a href={part.href} target="_blank" rel="noopener noreferrer" className="font-semibold text-primary-700 underline underline-offset-2">{part.text}</a>] </span>
        : <span key={i}>{part.text.trim()}{' '}</span>)}
    </p>
  )
}
