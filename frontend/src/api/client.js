const BASE = '/api'

export async function uploadBaseline(blob) {
  const form = new FormData()
  form.append('audio', blob, 'baseline.webm')
  const res = await fetch(`${BASE}/baseline`, { method: 'POST', body: form })
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }))
    throw new Error(err.detail || 'Failed to upload baseline')
  }
  return res.json()
}

export async function uploadSession(profileId, audioBlob, mode = 'fast') {
  const form = new FormData()
  const filename = audioBlob instanceof File ? audioBlob.name : 'session.webm'
  form.append('audio', audioBlob, filename)
  const res = await fetch(`${BASE}/session/${profileId}?mode=${mode}`, { method: 'POST', body: form })
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }))
    throw new Error(err.detail || 'Failed to analyze session')
  }
  return res.json()
}
