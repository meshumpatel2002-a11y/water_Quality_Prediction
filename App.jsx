import React, { useEffect, useState } from 'react'
import { Droplets, Menu } from 'lucide-react'
import { apiClient } from './api/client'
import Sidebar from './components/Sidebar'
import AboutProjectPage from './pages/AboutProjectPage'
import DataAnalysisPage from './pages/DataAnalysisPage'
import HomeDashboard from './pages/HomeDashboard'
import ModelPerformancePage from './pages/ModelPerformancePage'
import PredictionPage from './pages/PredictionPage'

export default function App() {
  const [activePage, setActivePage] = useState('dashboard')
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false)

  const [dashboardState, setDashboardState] = useState({
    data: null,
    loading: true,
    error: '',
  })
  const [analysisState, setAnalysisState] = useState({
    data: null,
    loading: true,
    error: '',
  })
  const [modelsState, setModelsState] = useState({
    data: null,
    loading: true,
    error: '',
  })

  useEffect(() => {
    apiClient
      .getDashboard()
      .then((data) => setDashboardState({ data, loading: false, error: '' }))
      .catch((err) => setDashboardState({ data: null, loading: false, error: err.message }))

    apiClient
      .getAnalysis()
      .then((data) => setAnalysisState({ data, loading: false, error: '' }))
      .catch((err) => setAnalysisState({ data: null, loading: false, error: err.message }))

    apiClient
      .getModels()
      .then((data) => setModelsState({ data, loading: false, error: '' }))
      .catch((err) => setModelsState({ data: null, loading: false, error: err.message }))
  }, [])

  return (
    <div className="app-shell">
      <Sidebar
        activePage={activePage}
        onSelectPage={setActivePage}
        isOpen={mobileMenuOpen}
        onClose={() => setMobileMenuOpen(false)}
      />

      <div className="main-wrapper">
        <header className="mobile-topbar">
          <div style={{ display: 'flex', alignItems: 'center', gap: 10, fontWeight: 700 }}>
            <Droplets size={20} color="#0284c7" />
            <span>Water Quality Prediction</span>
          </div>
          <button
            type="button"
            className="menu-toggle"
            onClick={() => setMobileMenuOpen(true)}
            aria-label="Open menu"
          >
            <Menu size={18} />
            <span>Menu</span>
          </button>
        </header>

        <main className="main-content">
          {activePage === 'dashboard' && (
            <HomeDashboard
              data={dashboardState.data}
              loading={dashboardState.loading}
              error={dashboardState.error}
              onNavigate={setActivePage}
            />
          )}
          {activePage === 'predict' && (
            <PredictionPage featureSpecs={dashboardState.data?.feature_specs} />
          )}
          {activePage === 'analysis' && (
            <DataAnalysisPage
              data={analysisState.data}
              loading={analysisState.loading}
              error={analysisState.error}
            />
          )}
          {activePage === 'models' && (
            <ModelPerformancePage
              data={modelsState.data}
              loading={modelsState.loading}
              error={modelsState.error}
            />
          )}
          {activePage === 'about' && <AboutProjectPage />}
        </main>
      </div>
    </div>
  )
}
