import { useState, useRef, useEffect } from 'react'

/**
 * AudioRecorder component
 * Props:
 *   autoStopSeconds  — if set, auto-stops recording after N seconds and shows countdown
 *   onRecordingComplete(blob) — called when recording finishes
 */
export default function AudioRecorder({ autoStopSeconds, onRecordingComplete }) {
  const [state, setState] = useState('idle') // idle | recording | done
  const [countdown, setCountdown] = useState(autoStopSeconds || 0)
  const [elapsed, setElapsed] = useState(0)
  const mediaRecorderRef = useRef(null)
  const chunksRef = useRef([])
  const timerRef = useRef(null)

  useEffect(() => {
    return () => clearInterval(timerRef.current)
  }, [])

  async function startRecording() {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true })
    const recorder = new MediaRecorder(stream, { mimeType: 'audio/webm;codecs=opus' })
    mediaRecorderRef.current = recorder
    chunksRef.current = []

    recorder.ondataavailable = (e) => {
      if (e.data.size > 0) chunksRef.current.push(e.data)
    }

    recorder.onstop = () => {
      stream.getTracks().forEach((t) => t.stop())
      const blob = new Blob(chunksRef.current, { type: 'audio/webm' })
      setState('done')
      onRecordingComplete(blob)
    }

    recorder.start(100)
    setState('recording')

    if (autoStopSeconds) {
      setCountdown(autoStopSeconds)
      let remaining = autoStopSeconds
      timerRef.current = setInterval(() => {
        remaining -= 1
        setCountdown(remaining)
        if (remaining <= 0) {
          clearInterval(timerRef.current)
          recorder.stop()
        }
      }, 1000)
    } else {
      setElapsed(0)
      timerRef.current = setInterval(() => {
        setElapsed((prev) => prev + 1)
      }, 1000)
    }
  }

  function stopRecording() {
    clearInterval(timerRef.current)
    mediaRecorderRef.current?.stop()
  }

  function reset() {
    setState('idle')
    setCountdown(autoStopSeconds || 0)
    setElapsed(0)
  }

  return (
    <div className="recorder">
      {state === 'idle' && (
        <button className="btn btn-primary" onClick={startRecording}>
          Start Recording
        </button>
      )}

      {state === 'recording' && (
        <div className="recorder-active">
          <div className="recording-indicator">
            <span className="dot" /> Recording...
          </div>
          {autoStopSeconds ? (
            <div className="timer">Auto-stopping in {countdown}s</div>
          ) : (
            <div className="timer">Elapsed: {formatTime(elapsed)}</div>
          )}
          {!autoStopSeconds && (
            <button className="btn btn-danger" onClick={stopRecording}>
              Stop Recording
            </button>
          )}
        </div>
      )}

      {state === 'done' && (
        <div className="recorder-done">
          <span className="check">Recording complete</span>
          <button className="btn btn-secondary" onClick={reset}>
            Re-record
          </button>
        </div>
      )}
    </div>
  )
}

function formatTime(seconds) {
  const m = Math.floor(seconds / 60).toString().padStart(2, '0')
  const s = (seconds % 60).toString().padStart(2, '0')
  return `${m}:${s}`
}
