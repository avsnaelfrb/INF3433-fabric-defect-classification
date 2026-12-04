<script setup lang="ts">
import { computed, onBeforeUnmount, onMounted, reactive, ref } from 'vue'
import { config } from './config'

type Label = string | null
type ConnectionState = 'idle' | 'connecting' | 'connected' | 'disconnected'

const FRAME_INTERVAL_MS = 250
const WS_RETRY_MS = 2000
const SEND_TIMEOUT_MS = 3000
const ROI_RATIO = 0.6
const JPEG_QUALITY = 0.8

const videoEl = ref<HTMLVideoElement | null>(null)
const running = ref(false)
const starting = ref(false)
const connection = ref<ConnectionState>('idle')
const modelLoaded = ref<boolean | null>(null)
const healthPending = ref(false)
const cameraError = ref('')
const backendError = ref('')

const overlay = reactive({ left: 0, top: 0, size: 0 })
const result = reactive<{
  label: Label
  smoothedLabel: Label
  processingMs: number | null
  timestamp: string | null
}>({
  label: null,
  smoothedLabel: null,
  processingMs: null,
  timestamp: null,
})

const canvas = document.createElement('canvas')
let stream: MediaStream | null = null
let socket: WebSocket | null = null
let frameTimer: number | undefined
let retryTimer: number | undefined
let sendTimer: number | undefined
let inFlight = false
let startToken = 0
let resizeObserver: ResizeObserver | null = null

const warning = computed(() =>
  modelLoaded.value === false ? 'Model belum tersedia. Jalankan training di backend.' : '',
)

const connectionText = computed(() => {
  switch (connection.value) {
    case 'connecting':
      return 'Menghubungkan…'
    case 'connected':
      return 'Terhubung'
    case 'disconnected':
      return 'Terputus, mencoba lagi…'
    default:
      return 'Tidak aktif'
  }
})

const modelText = computed(() => {
  if (healthPending.value) return 'Memeriksa…'
  if (modelLoaded.value === null) return 'Tidak diketahui'
  return modelLoaded.value ? 'Tersedia' : 'Tidak tersedia'
})

const updatedAt = computed(() => {
  if (!result.timestamp) return '—'
  const date = new Date(result.timestamp)
  return Number.isNaN(date.getTime()) ? result.timestamp : date.toLocaleTimeString('id-ID', { hour12: false })
})

function labelText(label: Label) {
  if (!label) return '—'
  return label
    .split('_')
    .filter(Boolean)
    .map((part) => part.charAt(0).toUpperCase() + part.slice(1))
    .join(' ')
}

const resultClass = computed(() => {
  if (!result.smoothedLabel) return 'idle'
  return result.smoothedLabel === 'normal' ? 'normal' : 'defective'
})

function updateOverlay() {
  const video = videoEl.value
  if (!video) return
  const width = video.clientWidth
  const height = video.clientHeight
  const size = Math.round(ROI_RATIO * Math.min(width, height))
  overlay.size = size
  overlay.left = Math.round((width - size) / 2)
  overlay.top = Math.round((height - size) / 2)
}

function describeCameraError(err: unknown) {
  const name = err instanceof DOMException ? err.name : ''
  switch (name) {
    case 'NotAllowedError':
    case 'SecurityError':
      return 'Izin kamera ditolak. Izinkan akses kamera di browser lalu coba lagi.'
    case 'NotFoundError':
    case 'DevicesNotFoundError':
      return 'Kamera tidak ditemukan. Pastikan kamera terhubung.'
    case 'NotReadableError':
    case 'TrackStartError':
      return 'Kamera tidak dapat dibuka. Mungkin sedang dipakai aplikasi lain.'
    case 'OverconstrainedError':
      return 'Kamera tidak mendukung resolusi yang diminta (640x480).'
    default:
      return `Gagal mengakses kamera${err instanceof Error && err.message ? `: ${err.message}` : '.'}`
  }
}

function stopTracks() {
  stream?.getTracks().forEach((track) => track.stop())
  stream = null
}

function resetResult() {
  result.label = null
  result.smoothedLabel = null
  result.processingMs = null
  result.timestamp = null
}

function clearSendTimer() {
  if (sendTimer !== undefined) {
    clearTimeout(sendTimer)
    sendTimer = undefined
  }
}

function scheduleReconnect() {
  if (!running.value) return
  if (retryTimer !== undefined) clearTimeout(retryTimer)
  retryTimer = window.setTimeout(connect, WS_RETRY_MS)
}

function connect() {
  if (!running.value) return
  connection.value = 'connecting'

  let ws: WebSocket
  try {
    ws = new WebSocket(config.wsUrl)
  } catch {
    connection.value = 'disconnected'
    scheduleReconnect()
    return
  }
  socket = ws

  ws.onopen = () => {
    if (socket !== ws) return
    connection.value = 'connected'
  }
  ws.onmessage = (event) => {
    if (socket === ws) handleMessage(event.data)
  }
  ws.onclose = () => {
    if (socket !== ws) return
    socket = null
    inFlight = false
    clearSendTimer()
    if (!running.value) return
    connection.value = 'disconnected'
    scheduleReconnect()
  }
  ws.onerror = () => {
    // Browser tidak memberi detail; onclose akan menangani status dan retry.
  }
}

function handleMessage(data: unknown) {
  if (typeof data !== 'string') return
  let msg: unknown
  try {
    msg = JSON.parse(data)
  } catch {
    return
  }
  if (typeof msg !== 'object' || msg === null || !('type' in msg)) return
  const message = msg as Record<string, unknown>

  inFlight = false
  clearSendTimer()

  if (message.type === 'prediction') {
    const label = message.label
    const smoothed = message.smoothed_label
    result.label = typeof label === 'string' && label ? label : null
    result.smoothedLabel = typeof smoothed === 'string' && smoothed ? smoothed : null
    result.processingMs = typeof message.processing_ms === 'number' ? message.processing_ms : null
    result.timestamp = typeof message.timestamp === 'string' ? message.timestamp : new Date().toISOString()
    if (typeof message.model_available === 'boolean') modelLoaded.value = message.model_available
    if (message.error === 'model_not_loaded') {
      modelLoaded.value = false
    } else if (typeof message.error === 'string') {
      backendError.value = message.error
    }
  } else if (message.type === 'error') {
    const error = typeof message.error === 'string' ? message.error : 'Terjadi kesalahan pada backend.'
    if (error === 'model_not_loaded') {
      modelLoaded.value = false
    } else {
      backendError.value = error
    }
  }
  // Tipe pesan lain diabaikan.
}

function captureFrame() {
  if (!running.value || inFlight) return
  const video = videoEl.value
  if (!video || video.readyState < HTMLMediaElement.HAVE_CURRENT_DATA) return
  const width = video.videoWidth
  const height = video.videoHeight
  if (!width || !height) return
  const ws = socket
  if (!ws || ws.readyState !== WebSocket.OPEN) return

  const size = Math.round(ROI_RATIO * Math.min(width, height))
  if (size <= 0) return
  const sx = Math.round((width - size) / 2)
  const sy = Math.round((height - size) / 2)

  canvas.width = size
  canvas.height = size
  const ctx = canvas.getContext('2d')
  if (!ctx) return
  // Mirror the crop so the sent pixels match the mirrored preview.
  ctx.save()
  ctx.translate(size, 0)
  ctx.scale(-1, 1)
  ctx.drawImage(video, sx, sy, size, size, 0, 0, size, size)
  ctx.restore()

  inFlight = true
  canvas.toBlob(
    (blob) => {
      if (!blob) {
        inFlight = false
        return
      }
      const active = socket
      if (!running.value || !active || active !== ws || active.readyState !== WebSocket.OPEN) {
        inFlight = false
        return
      }
      active.send(blob)
      // Jangan biarkan satu balasan yang hilang menghentikan pengiriman selamanya.
      clearSendTimer()
      sendTimer = window.setTimeout(() => {
        inFlight = false
      }, SEND_TIMEOUT_MS)
    },
    'image/jpeg',
    JPEG_QUALITY,
  )
}

async function checkHealth() {
  healthPending.value = true
  try {
    const response = await fetch(`${config.apiBaseUrl}/api/health`)
    if (!response.ok) throw new Error(`HTTP ${response.status}`)
    const data: unknown = await response.json()
    if (typeof data === 'object' && data !== null && 'model_loaded' in data) {
      modelLoaded.value = (data as { model_loaded: unknown }).model_loaded === true
    }
    backendError.value = ''
  } catch {
    modelLoaded.value = null
    backendError.value = `Backend tidak dapat dihubungi di ${config.apiBaseUrl}.`
  } finally {
    healthPending.value = false
  }
}

async function start() {
  if (running.value || starting.value) return
  const token = ++startToken
  starting.value = true
  cameraError.value = ''
  backendError.value = ''
  resetResult()

  if (!window.isSecureContext || !navigator.mediaDevices?.getUserMedia) {
    cameraError.value = 'Kamera memerlukan secure context: buka lewat https:// atau http://localhost.'
    starting.value = false
    return
  }

  try {
    const media = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 640 }, height: { ideal: 480 } },
      audio: false,
    })
    if (token !== startToken) {
      media.getTracks().forEach((track) => track.stop())
      return
    }

    stream = media
    const video = videoEl.value
    if (!video) {
      stopTracks()
      return
    }
    video.srcObject = media
    try {
      await video.play()
    } catch (err) {
      if (token !== startToken) return
      cameraError.value = describeCameraError(err)
      stopTracks()
      video.srcObject = null
      return
    }
    if (token !== startToken) return

    running.value = true
    updateOverlay()
    connect()
    void checkHealth()
    frameTimer = window.setInterval(captureFrame, FRAME_INTERVAL_MS)
  } catch (err) {
    if (token !== startToken) return
    cameraError.value = describeCameraError(err)
  } finally {
    if (token === startToken) starting.value = false
  }
}

function stop() {
  startToken++
  starting.value = false
  running.value = false

  if (frameTimer !== undefined) {
    clearInterval(frameTimer)
    frameTimer = undefined
  }
  if (retryTimer !== undefined) {
    clearTimeout(retryTimer)
    retryTimer = undefined
  }
  clearSendTimer()
  inFlight = false

  if (socket) {
    const ws = socket
    socket = null
    ws.onopen = null
    ws.onmessage = null
    ws.onclose = null
    ws.onerror = null
    ws.close()
  }
  connection.value = 'idle'

  stopTracks()
  if (videoEl.value) videoEl.value.srcObject = null
  overlay.size = 0
}

onMounted(() => {
  if (videoEl.value) {
    resizeObserver = new ResizeObserver(updateOverlay)
    resizeObserver.observe(videoEl.value)
  }
})

onBeforeUnmount(() => {
  stop()
  resizeObserver?.disconnect()
  resizeObserver = null
})
</script>

<template>
  <main class="page">
    <header class="header">
      <div>
        <h1>Monitoring Cacat Kain</h1>
        <p class="subtitle">Deteksi pola permukaan kain secara langsung dari kamera.</p>
      </div>
      <div class="actions">
        <button class="primary" :disabled="running || starting" @click="start">
          {{ starting ? 'Menyalakan…' : 'Mulai Kamera' }}
        </button>
        <button :disabled="!running" @click="stop">Hentikan Kamera</button>
      </div>
    </header>

    <div class="status-row" aria-label="Status sistem">
      <span class="chip" :class="running ? 'ok' : 'idle'">
        Kamera: {{ running ? 'Aktif' : 'Tidak aktif' }}
      </span>
      <span
        class="chip"
        :class="{
          ok: connection === 'connected',
          warn: connection === 'connecting',
          error: connection === 'disconnected',
          idle: connection === 'idle',
        }"
      >
        WebSocket: {{ connectionText }}
      </span>
      <span
        class="chip"
        :class="{
          ok: modelLoaded === true,
          error: modelLoaded === false,
          warn: healthPending,
          idle: modelLoaded === null && !healthPending,
        }"
      >
        Model: {{ modelText }}
      </span>
    </div>

    <p v-if="cameraError" class="alert error" role="alert">{{ cameraError }}</p>
    <p v-if="warning" class="alert warn" role="status">{{ warning }}</p>
    <p v-if="backendError" class="alert error" role="alert">{{ backendError }}</p>

    <div class="content">
      <div class="stage" :class="{ active: running }">
        <video
          ref="videoEl"
          class="video"
          autoplay
          playsinline
          muted
          aria-label="Pratinjau kamera"
          @loadedmetadata="updateOverlay"
        />
        <div
          v-if="running && overlay.size"
          class="roi"
          :style="{
            left: `${overlay.left}px`,
            top: `${overlay.top}px`,
            width: `${overlay.size}px`,
            height: `${overlay.size}px`,
          }"
        />
        <p v-if="!running" class="placeholder">
          {{ starting ? 'Menyalakan kamera…' : 'Kamera belum aktif. Tekan "Mulai Kamera".' }}
        </p>
      </div>

      <aside class="panel">
        <div class="detection" :class="resultClass">
          <span class="caption">Hasil prediksi (smoothed)</span>
          <strong>{{ labelText(result.smoothedLabel) }}</strong>
        </div>

        <dl class="stats">
          <div>
            <dt>Label mentah</dt>
            <dd>{{ labelText(result.label) }}</dd>
          </div>
          <div>
            <dt>Waktu proses</dt>
            <dd>{{ result.processingMs === null ? '—' : `${result.processingMs.toFixed(1)} ms` }}</dd>
          </div>
          <div>
            <dt>Pembaruan terakhir</dt>
            <dd>{{ updatedAt }}</dd>
          </div>
        </dl>

        <p class="hint">
          Kotak ROI di tengah dikirim ke model. Label bukan probabilitas; SVM tidak menghasilkan skor
          keyakinan yang terkalibrasi.
        </p>
      </aside>
    </div>
  </main>
</template>
