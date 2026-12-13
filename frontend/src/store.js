// Global app state (zustand). Components read slices with useStore(s => s.x).
import { create } from 'zustand'

export const useStore = create((set, get) => ({
  // --- case -------------------------------------------------------------------
  cases: [],
  caseData: null,          // summary from GET /api/cases/:id
  localMesh: null,         // { url, name, ext } when viewing a mesh file without a case
  error: null,
  busy: null,              // short text while a request runs

  // --- view --------------------------------------------------------------------
  familyView: false,       // simplified explanation mode for parents
  colorMode: 'anatomy',    // 'anatomy' | 'oxygen'
  visible: {},             // structure key -> bool
  opacity: {},             // structure key -> 0..1
  clip: { enabled: false, axis: 'coronal', offset: 0 },
  slice: { enabled: false, axis: 'axial', index: 0 },
  showFlow: true,
  flowPhase: 'repaired',   // which flow field the particles show

  // --- tools -------------------------------------------------------------------
  tool: 'orbit',           // 'orbit' | 'patch' | 'annotate'
  draft: [],               // points of the patch being drawn (scene mm)
  patches: [],             // committed patches: [{ id, points, check }]
  annotations: [],         // [{ id, point, text, from }]
  pendingAnnotation: null, // point waiting for text

  // --- results -----------------------------------------------------------------
  hemo: null,
  growth: null,
  growthAge: null,

  // --- conference --------------------------------------------------------------
  room: null,
  participants: [],
  remotePointers: {},
  remoteCamera: null,
  followCamera: false,
  me: null,

  // --- actions -----------------------------------------------------------------
  set: (partial) => set(partial),
  setError: (error) => set({ error: error ? String(error.message || error) : null }),

  openCase: (caseData) => {
    const visible = {}
    const opacity = {}
    for (const m of caseData.meshes) {
      visible[m.key] = true
      opacity[m.key] = m.derived ? 0.9 : ['LA', 'RA', 'SVC', 'IVC'].includes(m.key) ? 0.55 : 0.85
    }
    set({
      caseData, localMesh: null, visible, opacity, patches: [], draft: [], hemo: null,
      growth: null, growthAge: null, annotations: [], tool: 'orbit',
      slice: { ...get().slice, index: Math.floor((caseData.meta.shape?.[2] ?? 2) / 2) },
    })
  },

  toggle: (key) => set((s) => ({ visible: { ...s.visible, [key]: !s.visible[key] } })),
  setOpacity: (key, v) => set((s) => ({ opacity: { ...s.opacity, [key]: v } })),

  addDraftPoint: (p) => set((s) => ({ draft: [...s.draft, p] })),
  undoDraftPoint: () => set((s) => ({ draft: s.draft.slice(0, -1) })),
  clearDraft: () => set({ draft: [] }),
  commitDraft: () => {
    const { draft, patches } = get()
    if (draft.length < 3) return null
    const patch = { id: crypto.randomUUID().slice(0, 8), points: draft, check: null }
    set({ patches: [...patches, patch], draft: [] })
    return patch
  },
  removePatch: (id) => set((s) => ({ patches: s.patches.filter((p) => p.id !== id) })),
  setPatchCheck: (id, check) =>
    set((s) => ({ patches: s.patches.map((p) => (p.id === id ? { ...p, check } : p)) })),
}))
