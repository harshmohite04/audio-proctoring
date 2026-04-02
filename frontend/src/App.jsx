import { Routes, Route, Link, useLocation } from 'react-router-dom'
import BaselineRecording from './pages/BaselineRecording'
import SessionMonitoring from './pages/SessionMonitoring'
import './styles/index.css'

export default function App() {
  const location = useLocation()

  return (
    <div className="app">
      <header className="header">
        <div className="header-inner">
          <Link to="/" className="logo">Audio Proctoring</Link>
          <nav className="nav">
            <Link to="/" className={location.pathname === '/' ? 'nav-link active' : 'nav-link'}>
              1. Baseline
            </Link>
            <Link to="/session" className={location.pathname === '/session' ? 'nav-link active' : 'nav-link'}>
              2. Session
            </Link>
          </nav>
        </div>
      </header>
      <main className="main">
        <Routes>
          <Route path="/" element={<BaselineRecording />} />
          <Route path="/session" element={<SessionMonitoring />} />
        </Routes>
      </main>
    </div>
  )
}
