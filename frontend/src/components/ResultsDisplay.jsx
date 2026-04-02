import { useState } from 'react'
import Timeline from './Timeline'

export default function ResultsDisplay({ result, sessionId }) {
  const { total_speakers_detected, total_duration_seconds, baseline_speaker_label, speakers, flagged_segments } = result
  const [expandedSpeaker, setExpandedSpeaker] = useState(null)

  const baselineMatched = speakers.find((s) => s.is_baseline_match)
  const unknownSpeakers = speakers.filter((s) => !s.is_baseline_match)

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
        <div className="card">
          <div className="card-value">{formatTime(total_duration_seconds)}</div>
          <div className="card-label">Session Duration</div>
        </div>
      </div>

      {/* Timeline */}
      <Timeline speakers={speakers} totalDuration={total_duration_seconds} />

      {/* Speaker details */}
      <div className="section">
        <h3>Speaker Details</h3>
        <div className="speaker-cards">
          {speakers.map((s) => (
            <div key={s.label} className={`speaker-card ${s.is_baseline_match ? 'speaker-card-match' : 'speaker-card-flag'}`}>
              <div className="speaker-card-header">
                <div className="speaker-card-title">
                  <strong>{s.label}</strong>
                  {s.label === baseline_speaker_label && <span className="badge badge-you">you</span>}
                  <span className={`badge ${s.is_baseline_match ? 'badge-match' : 'badge-unknown'}`}>
                    {s.is_baseline_match ? '✅ Baseline' : '⚠️ Unknown'}
                  </span>
                </div>
                <div className="speaker-card-meta">
                  <span>{formatTime(s.total_speaking_seconds)} speaking</span>
                  <span>{s.segments.length} segment{s.segments.length !== 1 ? 's' : ''}</span>
                  <span>
                    <span className="sim-dot" style={{ backgroundColor: s.is_baseline_match ? '#22c55e' : '#ef4444' }} />
                    {(s.similarity_score * 100).toFixed(1)}% avg match
                  </span>
                </div>
              </div>

              {/* Full speaker audio */}
              {sessionId && (
                <div className="speaker-audio">
                  <div className="audio-label">Full audio — {s.label}</div>
                  <audio controls preload="none" src={`/api/audio/${sessionId}/${encodeURIComponent(s.label)}`} style={{ width: '100%' }} />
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
                        <th>Match Score</th>
                        <th>Audio</th>
                      </tr>
                    </thead>
                    <tbody>
                      {s.segments.map((seg, i) => (
                        <tr key={i} className={seg.similarity_score >= 0.35 ? 'seg-match' : 'seg-flag'}>
                          <td>{i + 1}</td>
                          <td>{formatTime(seg.start)}</td>
                          <td>{formatTime(seg.end)}</td>
                          <td>{formatTime(seg.end - seg.start)}</td>
                          <td>
                            <div className="sim-bar-container">
                              <div
                                className="sim-bar"
                                style={{
                                  width: `${Math.max(0, seg.similarity_score * 100)}%`,
                                  backgroundColor: seg.similarity_score >= 0.35 ? '#22c55e' : '#ef4444',
                                }}
                              />
                              <span>{(seg.similarity_score * 100).toFixed(1)}%</span>
                            </div>
                          </td>
                          <td>
                            {sessionId ? (
                              <audio
                                controls
                                preload="none"
                                src={`/api/audio/${sessionId}/${encodeURIComponent(s.label)}/seg/${seg.index ?? i}`}
                                style={{ height: '28px', width: '180px' }}
                              />
                            ) : '—'}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </div>
          ))}
        </div>
      </div>

      {/* Flagged segments */}
      {flagged_segments.length > 0 && (
        <div className="section">
          <h3>Flagged Segments</h3>
          <div className="flagged-list">
            {flagged_segments.map((seg, i) => (
              <div key={i} className="flagged-item">
                <span className="flag-time">{formatTime(seg.start)} – {formatTime(seg.end)}</span>
                <span className="flag-speaker">{seg.speaker}</span>
                <span className="flag-reason">{seg.reason}</span>
              </div>
            ))}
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
