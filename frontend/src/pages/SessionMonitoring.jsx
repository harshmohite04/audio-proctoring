import { useState, useRef } from 'react'
import { useLocation, useNavigate } from 'react-router-dom'
import AudioRecorder from '../components/AudioRecorder'
import ResultsDisplay from '../components/ResultsDisplay'
import { uploadSession, uploadSessionWithAgent } from '../api/client'

export default function SessionMonitoring() {
  const location = useLocation()
  const navigate = useNavigate()
  const profileId = location.state?.profileId

  const [mode, setMode] = useState('choose') // choose | record | upload
  const [status, setStatus] = useState('idle') // idle | analyzing | done | error
  const [error, setError] = useState(null)
  const [result, setResult] = useState(null)
  const [sessionFilename, setSessionFilename] = useState(null)
  const [transcriptFile, setTranscriptFile] = useState(null)
  const [removeAgent, setRemoveAgent] = useState(false)
  const fileInputRef = useRef(null)
  const transcriptInputRef = useRef(null)

  if (!profileId) {
    return (
      <div className="page">
        <div className="error-box">
          <p>No baseline profile found. Please complete Step 1 first.</p>
          <button className="btn btn-primary" onClick={() => navigate('/')}>
            Go to Baseline Recording
          </button>
        </div>
      </div>
    )
  }

  async function analyze(audioBlob) {
    setStatus('analyzing')
    setError(null)
    setSessionFilename(audioBlob instanceof File ? audioBlob.name : 'recorded-session.webm')
    try {
      let data
      if (transcriptFile) {
        data = await uploadSessionWithAgent(profileId, audioBlob, transcriptFile, 'fast', removeAgent)
      } else {
        data = await uploadSession(profileId, audioBlob)
      }
      setResult(data)
      setStatus('done')
    } catch (err) {
      setError(err.message)
      setStatus('error')
    }
  }

  function handleFileUpload(e) {
    const file = e.target.files[0]
    if (file) analyze(file)
  }

  function handleTranscriptUpload(e) {
    const file = e.target.files[0]
    if (file) setTranscriptFile(file)
  }

  function reset() {
    setStatus('idle')
    setResult(null)
    setError(null)
    setMode('choose')
    setSessionFilename(null)
    setTranscriptFile(null)
    setRemoveAgent(false)
  }

  return (
    <div className="page">
      <div className="page-header">
        <div className="step-badge">Step 2 of 2</div>
        <h1>Session Analysis</h1>
        <p className="subtitle">
          Upload or record the exam session audio. The system will detect all speakers
          and verify them against your baseline.
        </p>
      </div>

      {status === 'idle' && (
        <div className="card-box">
          <p className="profile-id">
            Using profile: <code>{profileId}</code>
          </p>

          {/* Transcript upload (optional) */}
          <div className="transcript-upload">
            <div className="transcript-header">
              <span className="transcript-label">Agent Transcript (optional)</span>
              {transcriptFile && (
                <span className="transcript-file-name">{transcriptFile.name}</span>
              )}
            </div>
            <p style={{ color: 'var(--text-muted)', fontSize: '0.85rem', margin: '0.25rem 0 0.75rem' }}>
              Upload a Retell AI transcript JSON to enable agent (Tara) voice detection.
            </p>
            <input
              ref={transcriptInputRef}
              type="file"
              accept=".json"
              style={{ display: 'none' }}
              onChange={handleTranscriptUpload}
            />
            <button
              className={`btn ${transcriptFile ? 'btn-secondary' : 'btn-ghost'}`}
              onClick={() => transcriptInputRef.current.click()}
              style={{ marginBottom: '1.25rem' }}
            >
              {transcriptFile ? 'Change Transcript' : 'Upload Transcript JSON'}
            </button>
            {transcriptFile && (
              <button
                className="btn btn-ghost"
                onClick={() => setTranscriptFile(null)}
                style={{ marginBottom: '1.25rem', marginLeft: '0.5rem' }}
              >
                Remove
              </button>
            )}
            {transcriptFile && (
              <label className="checkbox-label" style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', fontSize: '0.85rem', cursor: 'pointer' }}>
                <input
                  type="checkbox"
                  checked={removeAgent}
                  onChange={(e) => setRemoveAgent(e.target.checked)}
                  style={{ accentColor: '#b04ff7', width: '16px', height: '16px' }}
                />
                <span>Remove agent voice before analysis</span>
                <span style={{ color: 'var(--text-muted)', fontSize: '0.75rem' }}>
                  (cuts out agent audio, maps timestamps back to original)
                </span>
              </label>
            )}
          </div>

          {mode === 'choose' && (
            <div className="mode-choice">
              <h2>How would you like to provide the session audio?</h2>
              <div className="mode-buttons">
                <button className="btn btn-primary" onClick={() => setMode('upload')}>
                  Upload Audio File
                </button>
                <button className="btn btn-secondary" onClick={() => setMode('record')}>
                  Record Live
                </button>
              </div>
            </div>
          )}

          {mode === 'upload' && (
            <div>
              <h2>Upload Session Audio</h2>
              <p>Supported formats: WAV, MP3, WebM, OGG, M4A</p>
              <input
                ref={fileInputRef}
                type="file"
                accept="audio/*"
                style={{ display: 'none' }}
                onChange={handleFileUpload}
              />
              <button className="btn btn-primary" onClick={() => fileInputRef.current.click()}>
                Choose File
              </button>
              <button className="btn btn-ghost" onClick={() => setMode('choose')}>
                Back
              </button>
            </div>
          )}

          {mode === 'record' && (
            <div>
              <h2>Record Session Audio</h2>
              <p>Click <strong>Start Recording</strong> to begin. Stop when the session is complete.</p>
              <AudioRecorder onRecordingComplete={analyze} />
              <button className="btn btn-ghost" onClick={() => setMode('choose')}>
                Back
              </button>
            </div>
          )}
        </div>
      )}

      {status === 'analyzing' && (
        <div className="card-box">
          <div className="loading">
            <div className="spinner" />
            <p>Analyzing session audio{transcriptFile ? (removeAgent ? ' (removing agent + detecting Tara)' : ' with agent detection') : ''}...</p>
            <p className="hint">This may take a few minutes for long recordings.</p>
          </div>
        </div>
      )}

      {status === 'error' && (
        <div className="card-box">
          <div className="error-box">
            <p>Error: {error}</p>
            <button className="btn btn-secondary" onClick={reset}>
              Try Again
            </button>
          </div>
        </div>
      )}

      {status === 'done' && result && (
        <div>
          {sessionFilename && (
            <div className="card-box" style={{ marginBottom: '1rem', padding: '0.75rem 1rem' }}>
              <span style={{ color: 'var(--muted)', fontSize: '0.85rem' }}>Session file: </span>
              <code style={{ fontSize: '0.85rem' }}>{result.filename || sessionFilename}</code>
            </div>
          )}
          <ResultsDisplay result={result} sessionId={result.session_id} />
          <div className="actions">
            <button className="btn btn-secondary" onClick={reset}>
              Analyze Another Session
            </button>
            <button className="btn btn-ghost" onClick={() => navigate('/')}>
              New Baseline
            </button>
          </div>
        </div>
      )}
    </div>
  )
}
