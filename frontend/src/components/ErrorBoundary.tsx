import { Component, ErrorInfo, ReactNode } from 'react'

interface Props {
  children: ReactNode
}

interface State {
  hasError: boolean
  error?: Error
  errorInfo?: ErrorInfo
}

// A deploy replaces the hashed chunks. A page loaded just before it can ask for
// a chunk that no longer exists, and the import fails with one of these. That is
// a stale page, not a broken one, so it gets one reload rather than an error.
const CHUNK_RETRY_KEY = 'evater.chunk-retry'

export function isChunkLoadError(error: Error): boolean {
  const message = `${error.name}: ${error.message}`
  return /Failed to fetch dynamically imported module|Importing a module script failed|error loading dynamically imported module|Loading chunk [A-Za-z0-9_-]+ failed|Loading CSS chunk|is not a valid JavaScript MIME type/i.test(
    message,
  )
}

export class ErrorBoundary extends Component<Props, State> {
  constructor(props: Props) {
    super(props)
    this.state = { hasError: false }
  }

  static getDerivedStateFromError(error: Error): State {
    return { hasError: true, error }
  }

  componentDidMount() {
    // The page rendered, so any earlier retry has done its job.
    try {
      window.sessionStorage.removeItem(CHUNK_RETRY_KEY)
    } catch {
      // Storage can be unavailable; the retry guard simply will not persist.
    }
  }

  componentDidCatch(error: Error, errorInfo: ErrorInfo) {
    console.error('Error caught by boundary:', error, errorInfo)

    if (isChunkLoadError(error)) {
      let alreadyRetried = false
      try {
        alreadyRetried = window.sessionStorage.getItem(CHUNK_RETRY_KEY) === '1'
        if (!alreadyRetried) window.sessionStorage.setItem(CHUNK_RETRY_KEY, '1')
      } catch {
        // Without storage we cannot tell a retry from a first failure, so we do
        // not reload: a loop is worse than one dead page.
        alreadyRetried = true
      }
      if (!alreadyRetried) {
        window.location.reload()
        return
      }
    }

    this.setState({ error, errorInfo })
  }

  render() {
    if (this.state.hasError) {
      return (
        <div className="min-h-screen bg-cream flex items-center justify-center p-4">
          <div className="max-w-md w-full bg-white rounded-lg shadow-lg p-6 text-center">
            <div className="w-16 h-16 bg-red-100 rounded-full flex items-center justify-center mx-auto mb-4">
              <svg className="w-8 h-8 text-red-600" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M12 9v2m0 4h.01m-6.938 4h13.856c1.54 0 2.502-1.667 1.732-2.5L13.732 4c-.77-.833-1.732-.833-2.5 0L4.268 18.5c-.77.833.192 2.5 1.732 2.5z" />
              </svg>
            </div>
            <h2 className="text-xl font-bold text-dark mb-2">Something went wrong</h2>
            <p className="text-neutral-600 mb-4">
              The application encountered an error. Please refresh the page or try again later.
            </p>
            <button
              onClick={() => window.location.reload()}
              className="bg-primary-500 text-white px-4 py-2 rounded-lg hover:bg-primary-600 transition-colors"
            >
              Refresh Page
            </button>
            {import.meta.env.DEV && this.state.error && (
              <details className="mt-4 text-left">
                <summary className="cursor-pointer text-sm text-neutral-500">Error Details</summary>
                <pre className="mt-2 text-xs bg-neutral-100 p-2 rounded overflow-auto">
                  {this.state.error.toString()}
                  {this.state.errorInfo?.componentStack}
                </pre>
              </details>
            )}
          </div>
        </div>
      )
    }

    return this.props.children
  }
}
