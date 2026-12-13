// The 3D workbench: heart model, slice overlay, patches, flow, notes, clipping.
import { Bounds, OrbitControls } from '@react-three/drei'
import { Canvas, useThree } from '@react-three/fiber'
import { Suspense, useEffect, useMemo, useRef } from 'react'
import * as THREE from 'three'
import { CLIP_AXES, RAS_TO_WORLD } from '../../frame'
import { useStore } from '../../store'
import Annotations from './Annotations'
import FlowParticles from './FlowParticles'
import HeartModel from './HeartModel'
import LocalMesh from './LocalMesh'
import PatchLayer from './PatchLayer'
import SliceOverlay from './SliceOverlay'

function useClipPlanes() {
  const clip = useStore((s) => s.clip)
  return useMemo(() => {
    if (!clip.enabled) return []
    const n = new THREE.Vector3(...CLIP_AXES[clip.axis].normal)
    return [new THREE.Plane(n, clip.offset)]
  }, [clip])
}

function CameraSync({ onCamera }) {
  // Applies a remote presenter's camera when "follow" is on.
  const { camera, controls } = useThree()
  const remote = useStore((s) => s.remoteCamera)
  const follow = useStore((s) => s.followCamera)
  useEffect(() => {
    if (!follow || !remote?.position || !controls) return
    camera.position.set(...remote.position)
    controls.target.set(...remote.target)
    controls.update()
  }, [remote, follow, camera, controls])
  useEffect(() => {
    if (!controls || !onCamera) return
    let last = 0
    const handler = () => {
      const now = performance.now()
      if (now - last < 120) return
      last = now
      onCamera({ position: camera.position.toArray(), target: controls.target.toArray() })
    }
    controls.addEventListener('change', handler)
    return () => controls.removeEventListener('change', handler)
  }, [controls, camera, onCamera])
  return null
}

function CaseScene({ caseData, onCamera, sendPointer }) {
  const rootRef = useRef()
  const nativeRef = useRef()
  const clipPlanes = useClipPlanes()
  const tool = useStore((s) => s.tool)
  const hemo = useStore((s) => s.hemo)
  const showFlow = useStore((s) => s.showFlow)
  const flowPhase = useStore((s) => s.flowPhase)
  const growth = useStore((s) => s.growth)
  const familyView = useStore((s) => s.familyView)
  const growthScale = growth?.native_linear_scale ?? 1

  const toScene = (worldPoint) => {
    // World -> backend scene frame (mm, RAS), undoing the growth scale on native tissue.
    const local = nativeRef.current.worldToLocal(worldPoint.clone())
    return local.toArray().map((v) => Math.round(v * 100) / 100)
  }

  const onPick = (e) => {
    if (e.delta > 4) return // that was a drag (orbit), not a click
    e.stopPropagation()
    const p = toScene(e.point)
    const st = useStore.getState()
    if (st.tool === 'patch') {
      if (growthScale !== 1) {
        st.setError('Reset the growth preview to today before drawing a patch.')
        return
      }
      st.addDraftPoint(p)
    } else if (st.tool === 'annotate') {
      st.set({ pendingAnnotation: p })
    } else {
      sendPointer?.(p)
    }
  }

  const flowPaths = hemo?.available ? hemo.flow_paths?.[flowPhase] : null

  return (
    <group ref={rootRef} quaternion={RAS_TO_WORLD}>
      <group ref={nativeRef} scale={growthScale}>
        <HeartModel caseData={caseData} clipPlanes={clipPlanes} onPick={onPick} pickable={tool !== 'none'} />
        <SliceOverlay caseId={caseData.meta.id} />
        {showFlow && flowPaths && !familyView && <FlowParticles paths={flowPaths} />}
        <Annotations />
      </group>
      {/* Patches keep their size while the heart grows around them. */}
      <PatchLayer growthScale={growthScale} />
    </group>
  )
}

export default function Viewer({ onCamera, sendPointer }) {
  const caseData = useStore((s) => s.caseData)
  const localMesh = useStore((s) => s.localMesh)
  const tool = useStore((s) => s.tool)
  const clipPlanes = useClipPlanes()
  const extent = caseData?.meta?.extent_mm ?? [80, 80, 80]
  const distance = Math.max(...extent) * 1.6

  return (
    <Canvas
      className={`viewport tool-${tool}`}
      camera={{ position: [0, 0, distance], fov: 35, near: 1, far: distance * 10 }}
      gl={{ antialias: true, localClippingEnabled: true, preserveDrawingBuffer: true }}
      onCreated={({ gl }) => { gl.localClippingEnabled = true }}
      dpr={[1, 2]}
    >
      <color attach="background" args={['#0e2622']} />
      <hemisphereLight args={['#f1f5f0', '#173b36', 0.9]} />
      <directionalLight position={[60, 120, 140]} intensity={1.6} />
      <directionalLight position={[-120, -40, -80]} intensity={0.5} color="#b9c8ff" />
      <Suspense fallback={null}>
        {caseData && (
          <Bounds fit clip observe margin={1.1} key={caseData.meta.id}>
            <CaseScene caseData={caseData} onCamera={onCamera} sendPointer={sendPointer} />
          </Bounds>
        )}
        {!caseData && localMesh && (
          <Bounds fit clip observe margin={1.2} key={localMesh.url}>
            <LocalMesh url={localMesh.url} ext={localMesh.ext} clipPlanes={clipPlanes} />
          </Bounds>
        )}
      </Suspense>
      <OrbitControls makeDefault enableDamping dampingFactor={0.12} />
      <CameraSync onCamera={onCamera} />
    </Canvas>
  )
}
