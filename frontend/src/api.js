// Thin wrappers around the FastAPI backend. All geometry is in the backend's
// "scene frame": millimetres, RAS orientation (x Right, y Anterior, z Superior).

const BASE = import.meta.env.VITE_API_URL || ''

async function request(path, options = {}) {
  const res = await fetch(`${BASE}${path}`, {
    headers: options.body && !(options.body instanceof FormData) ? { 'Content-Type': 'application/json' } : {},
    ...options,
  })
  if (!res.ok) {
    let detail = `${res.status} ${res.statusText}`
    try {
      const body = await res.json()
      detail = typeof body.detail === 'string' ? body.detail : JSON.stringify(body.detail ?? body)
    } catch { /* not JSON */ }
    throw new Error(detail)
  }
  const type = res.headers.get('content-type') || ''
  return type.includes('application/json') ? res.json() : res.blob()
}

const post = (path, body) => request(path, { method: 'POST', body: JSON.stringify(body ?? {}) })

export const api = {
  health: () => request('/api/health'),
  listCases: () => request('/api/cases'),
  getCase: (id) => request(`/api/cases/${id}`),
  createDemo: (params) => post('/api/cases/demo', params),
  deleteCase: (id) => request(`/api/cases/${id}`, { method: 'DELETE' }),
  segment: (id) => post(`/api/cases/${id}/segment`),
  segmentationStatus: () => request('/api/cases/models/segmentation'),
  upload: (form) => request('/api/cases/upload', { method: 'POST', body: form }),
  hemodynamics: (id, body) => post(`/api/cases/${id}/hemodynamics`, body),
  growth: (id, body) => post(`/api/cases/${id}/growth`, body),
  patchCheck: (id, points) => post(`/api/cases/${id}/patch/check`, { points }),
  riskStatus: () => request('/api/risk/status'),
  risk: (id, body) => post(`/api/cases/${id}/risk`, body),
  exportModel: (id, body) => post(`/api/cases/${id}/export`, body),
  meshUrl: (id, key) => `${BASE}/api/cases/${id}/meshes/${key}.glb`,
  sliceUrl: (id, axis, index) => `${BASE}/api/cases/${id}/slice/${axis}/${index}.png`,
  sliceGeometry: (id, axis, index) => request(`/api/cases/${id}/slice/${axis}/${index}`),
}

export function wsUrl(path) {
  const base = BASE || window.location.origin
  return base.replace(/^http/, 'ws') + path
}
