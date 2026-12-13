// View a mesh file from disk (e.g. an STL from the 3D Heart Library) with no backend.
import { Center } from '@react-three/drei'
import { useLoader } from '@react-three/fiber'
import * as THREE from 'three'
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js'
import { OBJLoader } from 'three/examples/jsm/loaders/OBJLoader.js'
import { STLLoader } from 'three/examples/jsm/loaders/STLLoader.js'

const LOADERS = { stl: STLLoader, obj: OBJLoader, glb: GLTFLoader, gltf: GLTFLoader }

export default function LocalMesh({ url, ext, clipPlanes }) {
  const result = useLoader(LOADERS[ext], url)
  const material = new THREE.MeshPhysicalMaterial({
    color: '#c9574d', roughness: 0.55, clearcoat: 0.3, side: THREE.DoubleSide, clippingPlanes: clipPlanes,
  })
  let object
  if (result.isBufferGeometry) {
    result.computeVertexNormals()
    object = <mesh geometry={result} material={material} />
  } else {
    const scene = result.scene ?? result
    scene.traverse((o) => { if (o.isMesh) o.material = material })
    object = <primitive object={scene} />
  }
  return <Center>{object}</Center>
}
