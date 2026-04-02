/**
 * Visual timeline showing speaker segments.
 * Props:
 *   speakers — array of SpeakerInfo objects
 *   totalDuration — total session duration in seconds
 */
const COLORS = ['#4f86f7', '#f74f4f', '#4ff79a', '#f7c34f', '#b04ff7', '#f74fb0']

export default function Timeline({ speakers, totalDuration }) {
  if (!totalDuration || !speakers.length) return null

  return (
    <div className="timeline-container">
      <h3>Speaker Timeline</h3>
      <div className="timeline-axis">
        <span>0:00</span>
        <span>{formatTime(totalDuration)}</span>
      </div>
      <div className="timeline-tracks">
        {speakers.map((speaker, idx) => (
          <div key={speaker.label} className="timeline-row">
            <div
              className="timeline-label"
              style={{ color: COLORS[idx % COLORS.length] }}
            >
              {speaker.label}
              {speaker.is_baseline_match ? ' (you)' : ' ⚠'}
            </div>
            <div className="timeline-bar-bg">
              {speaker.segments.map((seg, si) => {
                const left = (seg.start / totalDuration) * 100
                const width = ((seg.end - seg.start) / totalDuration) * 100
                return (
                  <div
                    key={si}
                    className="timeline-segment"
                    style={{
                      left: `${left}%`,
                      width: `${Math.max(width, 0.3)}%`,
                      backgroundColor: COLORS[idx % COLORS.length],
                      opacity: speaker.is_baseline_match ? 0.85 : 0.95,
                      border: speaker.is_baseline_match ? 'none' : '2px solid #ff0000',
                    }}
                    title={`${speaker.label}: ${seg.start.toFixed(1)}s – ${seg.end.toFixed(1)}s`}
                  />
                )
              })}
            </div>
          </div>
        ))}
      </div>
    </div>
  )
}

function formatTime(seconds) {
  const m = Math.floor(seconds / 60).toString().padStart(2, '0')
  const s = Math.floor(seconds % 60).toString().padStart(2, '0')
  return `${m}:${s}`
}
