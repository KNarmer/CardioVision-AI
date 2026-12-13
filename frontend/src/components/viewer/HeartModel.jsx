// One GLB per structure, coloured by anatomy or by oxygenation, with clipping.
import { useBounds, useGLTF } from '@react-three/drei'
import { Suspense, useEffect, useMemo } from 'react'
import * as THREE from 'three'
import { api } from '../../api'
import { useStore } from '../../store'

const OXY = '#c4473f'     // oxygenated pathway
const DEOXY = '#4467b8'   // deoxygenated pathway

function StructureMesh({ caseId, item, structure, clipPlanes, onPick, pickable }) {
  const { scene } = useGLTF(api.meshUrl(caseId, item.key))
  const visible = useStore((s) => s.visible[item.key] ?? true)
  const opacity = useStore((s) => s.opacity[item.key] ?? 1)
  const colorMode = useStore((s) => s.colorMode)

  const color = useMemo(() => {
    if (item.derived || !structure) return structure?.color ?? '#ffffff'
    if (colorMode === 'oxygen') return structure.oxygenated ? OXY : DEOXY
    return structure.color
  }, [item, structure, colorMode])

  const geometry = useMemo(() => {
    let g = null
    scene.traverse((o) => { if (!g && o.isMesh) g = o.geometry })
    return g
  }, [scene])

  const material = useMemo(() => {
    const derived = item.derived
    return new THREE.MeshPhysicalMaterial({
      color,
      roughness: derived ? 0.4 : 0.55,
      clearcoat: derived ? 0 : 0.35,
      clearcoatRoughness: 0.5,
      sheen: derived ? 0 : 0.4,
      sheenColor: new THREE.Color('#ffd9d0'),
      transparent: opacity < 0.999,
      opacity,
      depthWrite: opacity > 0.6,
      side: THREE.DoubleSide,
      emissive: item.key === 'CONDUCTION_ZONE' ? new THREE.Color(color) : new THREE.Color('#000000'),
      emissiveIntensity: item.key === 'CONDUCTION_ZONE' ? 0.6 : 0,
      clippingPlanes: derived ? [] : clipPlanes,
    })
  }, [color, opacity, clipPlanes, item])

  if (!geometry) return null
  return (
    <mesh
      geometry={geometry}
      material={material}
      visible={visible}
      renderOrder={item.derived ? 2 : 1}
      name={item.key}
      onClick={pickable && visible ? (e) => onPick(e, item.key) : undefined}
    />
  )
}

function FitWhenLoaded() {
  // Rendered after every mesh has loaded (same Suspense boundary), so the camera
  // frames the whole heart rather than whatever arrived first.
  const bounds = useBounds()
  useEffect(() => { bounds.refresh().clip().fit() }, [bounds])
  return null
}

export default function HeartModel({ caseData, clipPlanes, onPick, pickable }) {
  const byKey = useMemo(
    () => Object.fromEntries(caseData.structures.map((s) => [s.key, s])),
    [caseData.structures],
  )
  // Anatomy first, overlays last so they draw on top.
  const items = [...caseData.meshes].sort((a, b) => Number(a.derived) - Number(b.derived))
  return (
    <Suspense fallback={null}>
      {items.map((item) => (
        <StructureMesh
          key={item.key}
          caseId={caseData.meta.id}
          item={item}
          structure={byKey[item.key]}
          clipPlanes={clipPlanes}
          onPick={onPick}
          pickable={pickable && !item.derived}
        />
      ))}
      <FitWhenLoaded />
    </Suspense>
  )
}
