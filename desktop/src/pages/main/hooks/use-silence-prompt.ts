import { listen } from '@tauri-apps/api/event'
import { useEffect, useRef } from 'react'
import { toast } from 'sonner'
import { notify } from '~/lib/notify'
import { m } from '~/paraglide/messages.js'

/** A `record_level` peak at or below this counts as silence (same bar as the record meter). */
export const SILENCE_LEVEL = 0.03
/** How long a recording must stay silent before the user is asked whether to stop it. */
export const SILENCE_PROMPT_MS = 60_000
const CHECK_INTERVAL_MS = 1_000
const TOAST_ID = 'recording-silence'

/**
 * While a recording runs, a minute without sound asks whether to stop it: a toast with "Stop
 * recording", plus a desktop notification when the window is in the background. Sound coming
 * back withdraws the question; keeping the recording waits for another full minute of silence.
 */
export function useSilencePrompt(active: boolean, stop: () => void) {
	const stopRef = useRef(stop)
	stopRef.current = stop

	useEffect(() => {
		if (!active) return
		let lastSound = Date.now()
		let prompted = false
		const reset = () => {
			prompted = false
			lastSound = Date.now()
		}

		const unlisten = listen<number>('record_level', ({ payload }) => {
			if (typeof payload !== 'number' || !(payload > SILENCE_LEVEL)) return
			lastSound = Date.now()
			if (prompted) {
				prompted = false
				toast.dismiss(TOAST_ID)
			}
		})

		const timer = window.setInterval(() => {
			if (prompted || Date.now() - lastSound < SILENCE_PROMPT_MS) return
			prompted = true
			toast(m.silencePromptTitle(), {
				id: TOAST_ID,
				description: m.silencePromptBody(),
				duration: Number.POSITIVE_INFINITY,
				position: 'bottom-center',
				action: { label: m.stopRecording(), onClick: () => stopRef.current() },
				cancel: { label: m.keepRecording(), onClick: reset },
				onDismiss: reset,
			})
			if (!document.hasFocus()) void notify(m.silencePromptTitle(), m.silencePromptBody())
		}, CHECK_INTERVAL_MS)

		return () => {
			window.clearInterval(timer)
			void unlisten.then((fn) => fn())
			toast.dismiss(TOAST_ID)
		}
	}, [active])
}
