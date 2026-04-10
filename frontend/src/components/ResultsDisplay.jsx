import { useState, useRef } from 'react'
import Timeline from './Timeline'

export default function ResultsDisplay({ result, sessionId }) {
  const { total_speakers_detected, total_duration_seconds, baseline_speaker_label, speakers, flagged_segments, confidence_threshold = 55, agent_baseline_available, processing_time_seconds = 0 } = result
  const [expandedSpeaker, setExpandedSpeaker] = useState(null)
  const [expandedBreakdown, setExpandedBreakdown] = useState(null)

  const baselineMatched = speakers.find((s) => s.is_baseline_match)
  const unknownSpeakers = speakers.filter((s) => !s.is_baseline_match && !s.is_agent_match && !s.is_background)
  const taraSpeakers = speakers.filter((s) => s.is_agent_match)
  const backgroundSpeaker = speakers.find((s) => s.is_background)

  function confidenceColor(score) {
    if (score >= confidence_threshold) return '#22c55e'
    if (score >= confidence_threshold * 0.7) return '#f59e0b'
    return '#ef4444'
  }

  return (
    <div className="results">
      {/* Summary cards */}
      <div className="summary-cards">
        <div className="card">
          <div className="card-value">{total_speakers_detected}</div>
          <div className="card-label">Speakers Detected</div>
        </div>
        <div className={`card ${baselineMatched ? 'card-success' : 'card-danger'}`}>
          <div className="card-value">{baselineMatched ? 'Verified' : 'Not Found'}</div>
          <div className="card-label">Baseline Speaker</div>
        </div>
        <div className={`card ${unknownSpeakers.length > 0 ? 'card-danger' : 'card-success'}`}>
          <div className="card-value">{unknownSpeakers.length}</div>
          <div className="card-label">Unknown Speakers</div>
        </div>
        {taraSpeakers.length > 0 && (
          <div className="card card-tara">
            <div className="card-value">{taraSpeakers.length}</div>
            <div className="card-label">Agent (Tara) Detected</div>
          </div>
        )}
        <div className="card">
          <div className="card-value">{formatTime(total_duration_seconds)}</div>
          <div className="card-label">Session Duration</div>
        </div>
        {processing_time_seconds > 0 && (
          <div className="card">
            <div className="card-value">{processing_time_seconds.toFixed(1)}s</div>
            <div className="card-label">Processing Time</div>
          </div>
        )}
        {baselineMatched && (
          <div className={`card ${baselineMatched.confidence_score >= confidence_threshold ? 'card-success' : 'card-danger'}`}>
            <div className="card-value" style={{ color: confidenceColor(baselineMatched.confidence_score) }}>
              {baselineMatched.confidence_score.toFixed(1)}
            </div>
            <div className="card-label">Baseline Confidence</div>
          </div>
        )}
      </div>

      {/* Timeline */}
      <Timeline speakers={speakers} totalDuration={total_duration_seconds} />

      {/* Speaker details */}
      <div className="section">
        <h3>Speaker Details</h3>
        <div className="speaker-cards">
          {speakers.map((s) => {
            const cardClass = s.is_baseline_match ? 'speaker-card-match' : s.is_agent_match ? 'speaker-card-tara' : s.is_background ? 'speaker-card-bg' : 'speaker-card-flag'
            return (
              <div key={s.label} className={`speaker-card ${cardClass}`}>
                <div className="speaker-card-header">
                  <div className="speaker-card-title">
                    <strong>{s.label}</strong>
                    {s.label === baseline_speaker_label && <span className="badge badge-you">you</span>}
                    {s.is_agent_match ? (
                      <span className="badge badge-tara">tara (agent)</span>
                    ) : s.is_background ? (
                      <span className="badge badge-bg">silence / noise</span>
                    ) : (
                      <span className={`badge ${s.is_baseline_match ? 'badge-match' : 'badge-unknown'}`}>
                        {s.is_baseline_match ? 'Baseline' : 'Unknown'}
                      </span>
                    )}
                  </div>
                  <div className="speaker-card-meta">
                    <span>{formatTime(s.total_speaking_seconds)} speaking</span>
                    <span>{s.segments.length} segment{s.segments.length !== 1 ? 's' : ''}</span>
                    <span>
                      <span className="sim-dot" style={{ backgroundColor: confidenceColor(s.confidence_score) }} />
                      {s.confidence_score.toFixed(1)}% confidence
                    </span>
                    {s.is_agent_match && s.agent_confidence_score > 0 && (
                      <span style={{ color: '#b04ff7' }}>
                        Agent match: {s.agent_confidence_score.toFixed(1)}%
                      </span>
                    )}
                  </div>
                </div>

                {/* Feature breakdown accordion */}
                {s.feature_breakdown && s.feature_breakdown.length > 0 && (
                  <div className="feature-breakdown">
                    <button
                      className="btn btn-ghost segments-toggle"
                      onClick={() => setExpandedBreakdown(expandedBreakdown === s.label ? null : s.label)}
                    >
                      {expandedBreakdown === s.label ? 'Hide' : 'Show'} Feature Breakdown
                    </button>
                    {expandedBreakdown === s.label && (
                      <table className="segments-table" style={{ marginTop: '8px' }}>
                        <thead>
                          <tr>
                            <th>Feature</th>
                            <th>Similarity</th>
                            <th>Weight</th>
                            <th>Contribution</th>
                          </tr>
                        </thead>
                        <tbody>
                          {s.feature_breakdown.map((f) => (
                            <tr key={f.feature}>
                              <td style={{ textTransform: 'capitalize' }}>{f.feature.replace('_', ' ')}</td>
                              <td>
                                <div className="sim-bar-container">
                                  <div
                                    className="sim-bar"
                                    style={{
                                      width: `${Math.max(0, f.similarity * 100)}%`,
                                      backgroundColor: f.similarity >= 0.6 ? '#22c55e' : f.similarity >= 0.3 ? '#f59e0b' : '#ef4444',
                                    }}
                                  />
                                  <span>{(f.similarity * 100).toFixed(1)}%</span>
                                </div>
                              </td>
                              <td>{(f.weight * 100).toFixed(0)}%</td>
                              <td>{f.weighted_contribution.toFixed(1)}</td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    )}
                  </div>
                )}

                {/* Full speaker audio */}
                {sessionId && (
                  <div className="speaker-audio">
                    <div className="audio-label">Full audio — {s.label}</div>
                    <AudioPlayer src={`/api/audio/${sessionId}/${encodeURIComponent(s.label)}`} />
                    <a href={`/api/audio/${sessionId}/${encodeURIComponent(s.label)}`} download={`${s.label}.wav`} className="download-link">
                      Download WAV
                    </a>
                  </div>
                )}

                {/* Segments toggle */}
                <button
                  className="btn btn-ghost segments-toggle"
                  onClick={() => setExpandedSpeaker(expandedSpeaker === s.label ? null : s.label)}
                >
                  {expandedSpeaker === s.label ? 'Hide' : 'Show'} {s.segments.length} segment{s.segments.length !== 1 ? 's' : ''}
                </button>

                {/* Segments table */}
                {expandedSpeaker === s.label && (
                  <div className="segments-table-wrap">
                    <table className="segments-table">
                      <thead>
                        <tr>
                          <th>#</th>
                          <th>Start</th>
                          <th>End</th>
                          <th>Duration</th>
                          {s.segments.some(seg => seg.original_start != null) && <th>Original Time</th>}
                          {s.is_background && <th>RMS</th>}
                          {!s.is_background && <th>Confidence</th>}
                          <th>Status</th>
                          <th>Audio</th>
                        </tr>
                      </thead>
                      <tbody>
                        {s.segments.map((seg, i) => {
                          const duration = seg.end - seg.start
                          const isIgnorable = seg.can_be_ignored
                          return (
                            <tr
                              key={i}
                              className={`${seg.confidence_score >= confidence_threshold ? 'seg-match' : 'seg-flag'} ${isIgnorable ? 'can-be-ignored' : ''}`}
                            >
                              <td>{i + 1}</td>
                              <td>{formatTime(seg.start)}</td>
                              <td>{formatTime(seg.end)}</td>
                              <td>{formatTime(duration)}</td>
                              {s.segments.some(seg => seg.original_start != null) && (
                                <td className="original-time">
                                  {seg.original_start != null
                                    ? `${formatTime(seg.original_start)} – ${formatTime(seg.original_end)}`
                                    : '—'}
                                </td>
                              )}
                              {s.is_background ? (
                                <td>
                                  <span className="rms-value">{seg.rms != null ? seg.rms.toFixed(6) : '—'}</span>
                                </td>
                              ) : (
                                <td>
                                  <div className="sim-bar-container">
                                    <div
                                      className="sim-bar"
                                      style={{
                                        width: `${Math.max(0, seg.confidence_score)}%`,
                                        backgroundColor: confidenceColor(seg.confidence_score),
                                      }}
                                    />
                                    <span>{seg.confidence_score.toFixed(1)}%</span>
                                  </div>
                                </td>
                              )}
                              <td>
                                {isIgnorable && <span className="badge badge-ignore">can ignore</span>}
                              </td>
                              <td>
                                {sessionId ? (
                                  <AudioPlayer
                                    src={`/api/audio/${sessionId}/${encodeURIComponent(s.label)}/seg/${seg.index ?? i}`}
                                    compact
                                  />
                                ) : '—'}
                              </td>
                            </tr>
                          )
                        })}
                      </tbody>
                    </table>
                  </div>
                )}
              </div>
            )
          })}
        </div>
      </div>

      {/* Flagged segments */}
      {flagged_segments.length > 0 && (
        <div className="section">
          <h3>Flagged Segments</h3>
          <div className="flagged-list">
            {flagged_segments.map((seg, i) => {
              const isIgnorable = seg.can_be_ignored
              const isTara = seg.speaker === 'tara'
              return (
                <div key={i} className={`flagged-item ${isIgnorable ? 'flag-ignored' : ''} ${isTara ? 'flag-tara' : ''}`}>
                  <span className="flag-time">{formatTime(seg.start)} – {formatTime(seg.end)}</span>
                  {seg.original_start != null && (
                    <span className="original-time">
                      (original: {formatTime(seg.original_start)} – {formatTime(seg.original_end)})
                    </span>
                  )}
                  <span className={`flag-speaker ${isTara ? 'flag-speaker-tara' : ''}`}>{seg.speaker}</span>
                  <span className="flag-reason">{seg.reason}</span>
                  {isIgnorable && <span className="badge badge-ignore">can ignore</span>}
                </div>
              )
            })}
          </div>
        </div>
      )}

      {flagged_segments.length === 0 && (
        <div className="no-flags">No suspicious activity detected.</div>
      )}
    </div>
  )
}

function formatTime(seconds) {
  const m = Math.floor(seconds / 60).toString().padStart(2, '0')
  const s = Math.floor(seconds % 60).toString().padStart(2, '0')
  return `${m}:${s}`
}

function AudioPlayer({ src, compact = false }) {
  const audioRef = useRef(null)
  const scrubbingRef = useRef(false)
  const [playing, setPlaying] = useState(false)
  const [currentTime, setCurrentTime] = useState(0)
  const [duration, setDuration] = useState(0)

  function toggle() {
    const a = audioRef.current
    if (!a) return
    if (playing) { a.pause() } else { a.play() }
  }

  function skip(sec) {
    const a = audioRef.current
    if (!a) return
    a.currentTime = Math.max(0, Math.min(a.duration || 0, a.currentTime + sec))
  }

  function handleScrubChange(e) {
    const val = Number(e.target.value)
    setCurrentTime(val)
    if (audioRef.current) audioRef.current.currentTime = val
  }

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '4px', minWidth: compact ? '220px' : '100%' }}>
      <audio
        ref={audioRef}
        src={src}
        preload="metadata"
        onPlay={() => setPlaying(true)}
        onPause={() => setPlaying(false)}
        onEnded={() => { setPlaying(false); setCurrentTime(0) }}
        onTimeUpdate={() => { if (!scrubbingRef.current) setCurrentTime(audioRef.current?.currentTime || 0) }}
        onLoadedMetadata={() => setDuration(audioRef.current?.duration || 0)}
      />
      {/* Scrub bar */}
      <input
        type="range"
        min={0}
        max={duration || 0}
        step={0.1}
        value={currentTime}
        onMouseDown={() => { scrubbingRef.current = true }}
        onMouseUp={() => { scrubbingRef.current = false }}
        onTouchStart={() => { scrubbingRef.current = true }}
        onTouchEnd={() => { scrubbingRef.current = false }}
        onChange={handleScrubChange}
        style={{ width: '100%', accentColor: 'var(--primary)', cursor: 'pointer' }}
      />
      {/* Controls row */}
      <div style={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
        <button onClick={() => skip(-10)} title="Back 10s" style={btnStyle}>‹10s</button>
        <button onClick={toggle} title={playing ? 'Pause' : 'Play'} style={{ ...btnStyle, minWidth: '36px' }}>
          {playing ? '⏸' : '▶'}
        </button>
        <button onClick={() => skip(10)} title="Forward 10s" style={btnStyle}>10s›</button>
        <span style={{ fontSize: '0.75rem', color: 'var(--text-muted)', marginLeft: '4px' }}>
          {fmtSec(currentTime)} / {fmtSec(duration)}
        </span>
      </div>
    </div>
  )
}

const btnStyle = {
  fontSize: '0.75rem',
  padding: '2px 6px',
  borderRadius: '4px',
  border: '1px solid var(--border)',
  background: 'var(--surface2)',
  color: 'var(--text)',
  cursor: 'pointer',
}

function fmtSec(s) {
  if (!s || isNaN(s)) return '0:00'
  const m = Math.floor(s / 60)
  const sec = Math.floor(s % 60).toString().padStart(2, '0')
  return `${m}:${sec}`
}
