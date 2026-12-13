import React from 'react'
import { createRoot } from 'react-dom/client'
import '@fontsource/atkinson-hyperlegible-next/400.css'
import '@fontsource/atkinson-hyperlegible-next/600.css'
import '@fontsource/atkinson-hyperlegible-next/700.css'
import './styles.css'
import App from './App.jsx'
import { useStore } from './store'

// Dev only: inspect/drive state from the browser console (window.cv.getState()).
if (import.meta.env.DEV) window.cv = useStore

createRoot(document.getElementById('root')).render(
  <React.StrictMode>
    <App />
  </React.StrictMode>,
)
