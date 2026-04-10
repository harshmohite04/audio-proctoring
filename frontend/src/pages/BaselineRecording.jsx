import { useState, useRef } from 'react'
import { useNavigate } from 'react-router-dom'
import AudioRecorder from '../components/AudioRecorder'
import { uploadBaseline } from '../api/client'

export default function BaselineRecording() {
  const [mode, setMode] = useState('choose') // choose | record | upload
  const [status, setStatus] = useState('idle') // idle | uploading | done | error
  const [error, setError] = useState(null)
  const [profileId, setProfileId] = useState(null)
  const [filename, setFilename] = useState(null)
  const fileInputRef = useRef(null)
  const navigate = useNavigate()

  async function handleAudio(blob) {
    setStatus('uploading')
    setError(null)
    try {
      const data = await uploadBaseline(blob)
      setProfileId(data.profile_id)
      setFilename(data.filename || (blob instanceof File ? blob.name : 'recorded-baseline.webm'))
      setStatus('done')
    } catch (err) {
      setError(err.message)
      setStatus('error')
    }
  }

  function handleFileChange(e) {
    const file = e.target.files[0]
    if (file) handleAudio(file)
  }

  function reset() {
    setStatus('idle')
    setError(null)
    setMode('choose')
    setFilename(null)
    if (fileInputRef.current) fileInputRef.current.value = ''
  }

  return (
    <div className="page">
      <div className="page-header">
        <div className="step-badge">Step 1 of 2</div>
        <h1>Baseline Audio</h1>
        <p className="subtitle">
          Provide a 10-second audio sample of your voice. This builds your voice profile
          for comparison during the session.
        </p>
      </div>

      <div className="card-box">
        {status === 'idle' && (
          <>
            {mode === 'choose' && (
              <div className="mode-choice">
                <h2>How would you like to provide baseline audio?</h2>
                <div className="mode-buttons">
                  <button className="btn btn-primary" onClick={() => setMode('record')}>
                    Record Live (10s)
                  </button>
                  <button className="btn btn-secondary" onClick={() => setMode('upload')}>
                    Upload Audio File
                  </button>
                </div>
              </div>
            )}

            {mode === 'record' && (
              <div>
                <h2>Record 10-second Baseline</h2>
                <p>Speak a few sentences naturally. Recording stops automatically.</p>
                <AudioRecorder autoStopSeconds={10} onRecordingComplete={handleAudio} />
                <button className="btn btn-ghost" style={{ marginTop: '1rem' }} onClick={() => setMode('choose')}>
                  Back
                </button>
              </div>
            )}

            {mode === 'upload' && (
              <div>
                <h2>Upload Baseline Audio</h2>
                <p>Upload a clear audio file of your voice (WAV, MP3, WebM, OGG). At least 5-10 seconds recommended.</p>
                <input
                  ref={fileInputRef}
                  type="file"
                  accept="audio/*"
                  style={{ display: 'none' }}
                  onChange={handleFileChange}
                />
                <div style={{ display: 'flex', gap: '0.75rem', flexWrap: 'wrap' }}>
                  <button className="btn btn-primary" onClick={() => fileInputRef.current.click()}>
                    Choose File
                  </button>
                  <button className="btn btn-ghost" onClick={() => setMode('choose')}>
                    Back
                  </button>
                </div>
              </div>
            )}
          </>
        )}

        {status === 'uploading' && (
          <div className="loading">
            <div className="spinner" />
            <p>Processing baseline audio...</p>
          </div>
        )}

        {status === 'error' && (
          <div className="error-box">
            <p>Error: {error}</p>
            <button className="btn btn-secondary" onClick={reset}>
              Try Again
            </button>
          </div>
        )}

        {status === 'done' && (
          <div className="success-box">
            <p>Baseline captured successfully!</p>
            {filename && <p className="profile-id">File: <code>{filename}</code></p>}
            <p className="profile-id">Profile ID: <code>{profileId}</code></p>
            <div style={{ display: 'flex', gap: '0.75rem', flexWrap: 'wrap' }}>
              <button className="btn btn-primary" onClick={() => navigate('/session', { state: { profileId } })}>
                Proceed to Session Analysis
              </button>
              <button className="btn btn-ghost" onClick={reset}>
                Re-record
              </button>
            </div>
          </div>
        )}
      </div>

      <div className="tips">
        <h3>Tips for a good baseline</h3>
        <ul>
          <li>Use a quiet room with minimal background noise</li>
          <li>Speak naturally for at least 5-10 seconds</li>
          <li>Use the same microphone you'll use during the exam</li>
          <li>Avoid music or TV in the background</li>
        </ul>
      </div>
    </div>
  )
}
