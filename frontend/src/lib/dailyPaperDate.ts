// A daily paper is due on its publication date in India, not in UTC and not in
// the visitor's timezone. Everything public is gated on this one function so a
// paper cannot be read, listed or indexed before its day.
export function todayInIndia(now: Date = new Date()): string {
  return new Intl.DateTimeFormat('en-CA', {
    timeZone: 'Asia/Kolkata',
    year: 'numeric',
    month: '2-digit',
    day: '2-digit',
  }).format(now)
}

export function isDueOn(date: string, today: string = todayInIndia()): boolean {
  return date <= today
}
