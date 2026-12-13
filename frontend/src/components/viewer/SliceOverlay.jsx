// The original scan slice, placed exactly where it sits inside the 3D model, so the
// segmentation can be checked against the image ("show your work").
import { useEffect, useMemo, useState } from 'react'
import * as THREE from 'three'
import { api } from '../../api'
import { useStore } from '../../store'

export default function SliceOverlay({ caseId }) {
  const slice = useStore((s) => s.slice)
  const [geo, setGeo] = useState(null)
  const [texture, setTexture] = useState(null)

  useEffect(() => {
    if (!slice.enabled) return
    let cancelled = false
    const timer = setTimeout(async () => {
      try {
        const g = await api.sliceGeometry(caseId, slice.axis, slice.index)
        new THREE.TextureLoader().load(api.sliceUrl(caseId, slice.axis, slice.index), (t) => {
          if (cancelled) return
          t.colorSpace = THREE.SRGBColorSpace
          setTexture((old) => { old?.dispose(); return t })
          setGeo(g)
        })
      } catch { /* slice outside range: ignore */ }
    }, 60) // debounce slider drags
    return () => { cancelled = true; clearTimeout(timer) }
  }, [caseId, slice.enabled, slice.axis, slice.index])

  const geometry = useMemo(() => {
    if (!geo) return null
    const [a, b, c, d] = geo.corners_mm
    const g = new THREE.BufferGeometry()
    g.setAttribute('position', new THREE.Float32BufferAttribute([...a, ...b, ...c, ...d], 3))
    g.setAttribute('uv', new THREE.Float32BufferAttribute([0, 0, 1, 0, 1, 1, 0, 1], 2))
    g.setIndex([0, 1, 2, 0, 2, 3])
    return g
  }, [geo])

  if (!slice.enabled || !geometry || !texture) return null
  return (
    <mesh geometry={geometry} renderOrder={3}>
      <meshBasicMaterial map={texture} side={THREE.DoubleSide} transparent opacity={0.92} toneMapped={false} />
    </mesh>
  )
}
