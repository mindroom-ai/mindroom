'use client'

import { createContext, useContext, useEffect, useState } from 'react'

type Mode = 'light' | 'dark' | 'system'

type DarkModeContextType = {
  isDarkMode: boolean
  mode: Mode
  setMode: (mode: Mode) => void
}

const DarkModeContext = createContext<DarkModeContextType | undefined>(undefined)

export function DarkModeProvider({ children }: { children: React.ReactNode }) {
  const [mode, setMode] = useState<Mode | null>(null)
  const [isDarkMode, setIsDarkMode] = useState(false)

  useEffect(() => {
    const savedMode = localStorage.getItem('darkMode')
    setMode(savedMode === 'light' || savedMode === 'dark' ? savedMode : 'system')
  }, [])

  useEffect(() => {
    if (mode === null) return

    const mediaQuery = mode === 'system' ? window.matchMedia('(prefers-color-scheme: dark)') : null
    const updateDarkMode = () => {
      const shouldBeDark = mode === 'dark' || mediaQuery?.matches === true
      setIsDarkMode(shouldBeDark)
      document.documentElement.classList.toggle('dark', shouldBeDark)
    }

    updateDarkMode()
    mediaQuery?.addEventListener('change', updateDarkMode)
    return () => mediaQuery?.removeEventListener('change', updateDarkMode)
  }, [mode])

  const handleSetMode = (newMode: Mode) => {
    setMode(newMode)
    localStorage.setItem('darkMode', newMode)
  }

  return (
    <DarkModeContext.Provider value={{ isDarkMode, mode: mode ?? 'system', setMode: handleSetMode }}>
      {children}
    </DarkModeContext.Provider>
  )
}

export function useDarkMode() {
  const context = useContext(DarkModeContext)
  if (context === undefined) {
    throw new Error('useDarkMode must be used within a DarkModeProvider')
  }
  return context
}
