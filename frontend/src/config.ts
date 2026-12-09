const apiBaseUrl = (import.meta.env.VITE_API_BASE_URL || 'http://localhost:8000').replace(/\/+$/, '')

export const config = {
  apiBaseUrl,
  // http -> ws, https -> wss
  wsUrl: `${apiBaseUrl.replace(/^http/, 'ws')}/api/ws/live`,
}
