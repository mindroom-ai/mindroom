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
    let savedMode
    try {
      savedMode = localStorage.getItem('darkMode')
    } catch {
      // Storage can be unavailable in private or restricted browsing contexts.
    }
    setMode(savedMode === 'light' || savedMode === 'dark' ? savedMode : 'system')
  }, [])

  useEffect(() => {
    if (mode === null) return

    const updateDarkMode = () => {
      let shouldBeDark = false

      if (mode === 'dark') {
        shouldBeDark = true
      } else if (mode === 'light') {
        shouldBeDark = false
      } else {
        // System mode - check system preference
        shouldBeDark = window.matchMedia('(prefers-color-scheme: dark)').matches
      }

      setIsDarkMode(shouldBeDark)

      // Apply/remove dark class on html element
      if (shouldBeDark) {
        document.documentElement.classList.add('dark')
      } else {
        document.documentElement.classList.remove('dark')
      }
    }

    updateDarkMode()

    // Listen for system theme changes when in system mode
    if (mode === 'system') {
      const mediaQuery = window.matchMedia('(prefers-color-scheme: dark)')
      mediaQuery.addEventListener('change', updateDarkMode)
      return () => mediaQuery.removeEventListener('change', updateDarkMode)
    }
  }, [mode])

  const handleSetMode = (newMode: Mode) => {
    setMode(newMode)
    try {
      localStorage.setItem('darkMode', newMode)
    } catch {
      // The choice still applies for this visit.
    }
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
