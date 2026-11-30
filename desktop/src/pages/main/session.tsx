import { invoke } from '@tauri-apps/api/core'
import { listen, type UnlistenFn } from '@tauri-apps/api/event'
import * as dialog from '@tauri-apps/plugin-dialog'
import { createContext, useCallback, useContext, useEffect, useMemo, useRef, useState, type ReactNode } from 'react'
import { useNavigate } from 'react-router-dom'
import { toast } from 'sonner'
import { m } from '~/paraglide/messages.js'
import * as config from '~/lib/config'
import { pathToNamedPath } from '~/lib/fs'
import { cleanupPartialDownloads, listInstalledModels, type InstalledModel } from '~/lib/model'
import { KEEP_AWAKE, stopKeepAwake } from '~/lib/keep-awake'
import { autoProjectName } from '~/lib/project-name'
import { discardPrivateAudio, isPrivateAudioPath } from '~/lib/privacy'
import { notifyTranscriptsChanged, saveTranscript, TRANSCRIPT_VERSION, type TranscriptRecord } from '~/lib/transcripts-store'
import type { NamedPath, ProjectSource } from '~/lib/types'
import { useConfirmExit } from '~/lib/use-confirm-exit'
import { hotkeyRecordingActive } from '~/providers/hotkey'
import { useRecordingShortcut } from '~/providers/recording-shortcut'
import { ErrorModalContext } from '~/providers/error-modal'
import { usePreferenceProvider, type Preference } from '~/providers/preference'
import { useAudioDownload } from '~/pages/home/hooks/use-audio-download'
import { useRecording } from '~/pages/home/hooks/use-recording'
import { useDropTarget } from './hooks/use-drop-target'
import { useAutoTitle, type Titles } from './hooks/use-auto-title'
import { useSummaries, type Summaries } from './hooks/use-summaries'
import { useTranscribeQueue, type TranscribeQueue } from './hooks/use-transcribe-queue'
import { useLiveRecordingProject } from './hooks/use-live-recording-project'
import { useSilencePrompt } from './hooks/use-silence-prompt'

export type SessionMode = 'idle' | 'working' | 'done'
export type IdlePanel = 'none' | 'record' | 'link'

type Recording = ReturnType<typeof useRecording>
type AudioDownload = ReturnType<typeof useAudioDownload>

export interface Session {
	mode: SessionMode
	queue: TranscribeQueue
	/** AI summaries of finished transcripts (settings → Summarize). */
	summaries: Summaries
	/** AI titles: written after transcription, and on request from a project's menu. */
	titles: Titles
	preference: Preference
	dragging: boolean
	panel: IdlePanel
	setPanel: (panel: IdlePanel) => void
	recording: Recording
	recordElapsed: number
	link: AudioDownload
	collectingFolder: boolean
	browse: () => Promise<void>
	startNew: () => void
}

const SessionContext = createContext<Session | null>(null)

export function useSession() {
	const session = useContext(SessionContext)
	if (!session) throw new Error('useSession must be used inside <SessionProvider>')
	return session
}

const mediaExtensions = [...config.audioExtensions, ...config.videoExtensions]

export function SessionProvider({ children }: { children: ReactNode }) {
	const navigate = useNavigate()
	const preference = usePreferenceProvider()
	const recordingShortcut = useRecordingShortcut()
	const { setState: setErrorModal } = useContext(ErrorModalContext)
	const queue = useTranscribeQueue()
	const summaries = useSummaries(queue)
	const titles = useAutoTitle(queue)
	const [panel, setPanel] = useState<IdlePanel>('none')
	const [collectingFolder, setCollectingFolder] = useState(false)
	const [recordElapsed, setRecordElapsed] = useState(0)

	const enqueueRef = useRef(queue.enqueue)
	useEffect(() => {
		enqueueRef.current = queue.enqueue
	}, [queue.enqueue])
	const recordingCompletionRef = useRef({
		hydrate: queue.hydrate,
		transcribeJob: queue.transcribeJob,
		preference,
	})
	useEffect(() => {
		recordingCompletionRef.current = { hydrate: queue.hydrate, transcribeJob: queue.transcribeJob, preference }
	}, [preference, queue.hydrate, queue.transcribeJob])

	const enqueuePaths = useCallback(
		async (paths: string[], source: ProjectSource) => {
			const files: NamedPath[] = []
			for (const item of paths) {
				// A picked or dropped path may be a folder — detect and expand to its media files.
				const isMediaFile = mediaExtensions.some((ext) => item.toLowerCase().endsWith(`.${ext.toLowerCase()}`))
				if (isMediaFile) {
					files.push({ ...(await pathToNamedPath(item)), source })
					continue
				}
				setCollectingFolder(true)
				try {
					const expanded = await invoke<string[]>('glob_files', {
						folder: item,
						patterns: mediaExtensions,
						recursive: preference.advancedTranscribeOptions.includeSubFolders,
					})
					for (const path of expanded) files.push({ ...(await pathToNamedPath(path)), source })
				} catch {
					files.push({ ...(await pathToNamedPath(item)), source })
				} finally {
					setCollectingFolder(false)
				}
			}
			if (files.length) enqueueRef.current(files)
		},
		[preference.advancedTranscribeOptions.includeSubFolders],
	)

	const dragging = useDropTarget(
		useCallback(
			(paths: string[]) => {
				setPanel('none')
				void enqueuePaths(paths, 'file')
			},
			[enqueuePaths],
		),
	)

	/** Downloaded files remain explicitly URL-sourced after they land on disk. */
	const transcribeDownloads = useCallback(
		async (paths: string[]) => {
			await enqueuePaths(paths, 'url')
		},
		[enqueuePaths],
	)

	const completeLiveRecording = useLiveRecordingProject(queue, () => setPanel('none'))
	const manualRecording = useRecording(() => setPanel('record'), completeLiveRecording)
	const isLiveActiveRef = useRef(manualRecording.isLiveActive)
	isLiveActiveRef.current = manualRecording.isLiveActive
	const recording = useMemo(
		() => ({ ...manualRecording, isRecording: manualRecording.isRecording || recordingShortcut.isShortcutRecording }),
		[manualRecording, recordingShortcut.isShortcutRecording],
	)
	const link = useAudioDownload(transcribeDownloads)

	useEffect(() => {
		recordingShortcut.setNormalRecordingActive(recording.isRecording)
		return () => recordingShortcut.setNormalRecordingActive(false)
	}, [recording.isRecording, recordingShortcut.setNormalRecordingActive])

	// While a stopped recording is still being saved the global shortcut neither stops nor starts.
	useEffect(() => {
		recordingShortcut.setRecordingBusy(recording.isSaving)
		return () => recordingShortcut.setRecordingBusy(false)
	}, [recording.isSaving, recordingShortcut.setRecordingBusy])

	useEffect(() => {
		if (recordingShortcut.isShortcutRecording) setPanel('record')
	}, [recordingShortcut.isShortcutRecording])

	const liveStartedAt = recording.isLiveRecording ? recording.live?.startedAt : null
	const liveStoppedAt = recording.isLiveRecording ? recording.live?.stoppedAt : null
	useEffect(() => {
		// Saving freezes the clock at the moment of stop.
		if (recording.isSaving) return
		if (!recording.isRecording || (recording.isLiveRecording && !liveStartedAt)) {
			setRecordElapsed(0)
			return
		}
		const startedAt = liveStartedAt ?? Date.now()
		const tick = () => setRecordElapsed(Math.max(0, Math.floor(((liveStoppedAt ?? Date.now()) - startedAt) / 1000)))
		tick()
		if (liveStoppedAt) return
		const timer = window.setInterval(tick, 500)
		return () => window.clearInterval(timer)
	}, [recording.isRecording, recording.isSaving, recording.isLiveRecording, liveStartedAt, liveStoppedAt])

	// A recording left running after the room went quiet: offer to stop it after a silent minute.
	const capturing = recording.isRecording && !recording.isSaving && !(recording.isLiveRecording && (!liveStartedAt || liveStoppedAt))
	useSilencePrompt(capturing, recording.stopRecord)

	// Every disk/private stop (button, global shortcut, meeting prompt) is announced by the backend
	// once accepted; the panel shows "saving" from then until record_finish/record_error is handled.
	useEffect(() => {
		const unlisten: Promise<UnlistenFn> = listen('record_stopping', () => {
			if (hotkeyRecordingActive || isLiveActiveRef.current()) return
			recording.setIsSaving(true)
		})
		return () => {
			unlisten.then((fn) => fn())
		}
	}, [recording.setIsSaving])

	// A recording becomes a durable project first. Transcription is an optional second step which
	// updates that same project, so a failed/disabled transcription never costs the user the audio.
	useEffect(() => {
		const unlisten: Promise<UnlistenFn> = listen<{ path: string; name: string; warning?: string }>('record_finish', async ({ payload }) => {
			if (hotkeyRecordingActive || isLiveActiveRef.current()) return
			recording.setIsSaving(true)
			try {
				await completeRecording(payload)
			} catch (error) {
				console.error('failed to complete recording:', error)
				toast.error(m.error(), { description: String(error), position: 'bottom-center' })
			} finally {
				// Nothing else released the hold startRecord took once a disk recording succeeded.
				void stopKeepAwake(KEEP_AWAKE.record)
				recording.setIsRecording(false)
				recording.setIsSaving(false)
				setPanel('none')
			}
		})
		/** Save the finished recording as a project, then optionally transcribe it. */
		async function completeRecording(payload: { path: string; name: string; warning?: string }) {
			if (payload.warning) toast.warning(m.recordingRecoveredWarning(), { description: payload.warning, position: 'bottom-center' })

			const { preference: current, hydrate, transcribeJob } = recordingCompletionRef.current
			const name = autoProjectName(payload.name, 'record')
			const createdAt = new Date()
			const privateAudio = isPrivateAudioPath(payload.path)
			const saved =
				privateAudio && !current.saveTranscripts
					? null
					: await saveTranscript({
							name,
							sourcePath: payload.path,
							projectsPath: current.projectsPath,
							folder: current.transcriptFolder,
							moveSourceMedia: true,
							noAudioStorage: current.noAudioStorage,
							segments: [],
							language: current.modelOptions.lang,
							modelPath: current.modelPath,
							createdAt,
						})
			if (!saved && (!privateAudio || current.saveTranscripts)) {
				const message = privateAudio
					? 'Failed to save recording project; the recording remains in memory.'
					: `Failed to save recording project; the recording remains at ${payload.path}`
				console.error(message)
				toast.error(m.error(), { description: message, position: 'bottom-center' })
				if (!privateAudio) return
			}

			const record: TranscriptRecord = {
				version: TRANSCRIPT_VERSION,
				name,
				sourcePath: privateAudio ? payload.path : saved!.mediaPath,
				createdAt: createdAt.toISOString(),
				language: current.modelOptions.lang,
				modelPath: current.modelPath,
				segments: [],
			}
			const jobId = hydrate(record, saved?.recordPath ?? '', privateAudio ? payload.path : saved?.mediaPath, 'record')
			if (saved) notifyTranscriptsChanged()
			if (current.autoTranscribeAfterRecording && jobId) transcribeJob(jobId)
			if (!jobId && privateAudio) await discardPrivateAudio(payload.path)
		}
		return () => {
			unlisten.then((fn) => fn())
		}
	}, [recording.setIsRecording, recording.setIsSaving])

	useEffect(() => {
		const unlisten: Promise<UnlistenFn> = listen<string | { message?: string }>('record_error', ({ payload }) => {
			if (hotkeyRecordingActive || isLiveActiveRef.current()) return
			const message = typeof payload === 'string' ? payload : payload?.message || m.error()
			void stopKeepAwake(KEEP_AWAKE.record)
			recording.setIsRecording(false)
			recording.setIsSaving(false)
			setPanel('none')
			toast.error(m.error(), { description: message, position: 'bottom-center' })
			setErrorModal?.({ log: message, open: true })
		})
		return () => {
			unlisten.then((fn) => fn())
		}
	}, [recording.setIsRecording, recording.setIsSaving, setErrorModal])

	const browse = useCallback(async () => {
		/**
		 * One picker for both: macOS' open panel takes files and folders together, so the native
		 * command handles it there. Everywhere else it returns null and the plugin dialog (files
		 * only) stands in — folders still arrive by drag and drop.
		 */
		let picked: string[] | null = null
		try {
			picked = await invoke<string[] | null>('pick_media_paths', { extensions: mediaExtensions })
		} catch (error) {
			console.warn('native picker unavailable:', error)
		}
		if (!picked) {
			const selected = await dialog.open({ multiple: true, filters: [{ name: 'Audio or Video files', extensions: mediaExtensions }] })
			if (!selected) return
			picked = Array.isArray(selected) ? selected : [selected]
		}
		if (!picked.length) return
		setPanel('none')
		await enqueuePaths(picked, 'file')
	}, [enqueuePaths])

	const startNew = useCallback(() => {
		if (recording.isLiveActive()) return
		queue.reset()
		recording.clearLive()
		setPanel('none')
	}, [queue, recording.clearLive, recording.isLiveActive])

	// Same guards the old home page ran on mount.
	useEffect(() => {
		async function checkIfCrashedRecently() {
			try {
				if (await invoke<boolean>('is_crashed_recently')) {
					dialog.message(m.crashedRecently())
					await invoke('rename_crash_file')
				}
			} catch (error) {
				console.error(error)
			}
		}

		/** A truncated or corrupt file is not a model, so say so instead of letting server fail on it. */
		function reportCorruptModels(corrupt: InstalledModel[]) {
			for (const model of corrupt) {
				console.error(`corrupt model file ${model.path}: ${model.reason}`)
				toast.error(m.modelFileCorrupt(), {
					description: m.modelFileCorruptDescription({ name: model.name }),
					action: {
						label: m.reDownload(),
						// Re-downloading writes over the broken file rather than beside it.
						onClick: () => navigate('/setup', { state: { replacePath: model.path } }),
					},
				})
			}
		}

		async function checkModelExists() {
			try {
				const modelsFolder = await invoke<string>('get_models_folder')
				// Partial downloads cannot be resumed, so a leftover `.part` is only wasted space.
				await cleanupPartialDownloads(modelsFolder)
				const installed = await listInstalledModels(modelsFolder)
				const models = installed.filter((model) => model.valid)
				reportCorruptModels(installed.filter((model) => !model.valid))
				if (models.length === 0) {
					preference.setModelPath(null)
					if (!preference.skippedSetup) navigate('/setup')
					return
				}
				if (!preference.modelPath || !models.some((model) => model.path === preference.modelPath)) {
					preference.setModelPath(models[0].path)
				}
			} catch (error) {
				console.error(error)
				navigate('/setup')
			}
		}

		// The window is not shown from here: whether it starts visible, hidden (launch at login) or
		// behind other apps (after an update) is decided once, where it is created (setup.rs).
		void checkIfCrashedRecently()
		void checkModelExists()
	}, [])

	// Results persist the moment they exist, so closing only warns when something would
	// actually be lost: a run in flight, or finished results that never reached disk
	// (saving disabled or failed).
	const hasUnsavedResults = queue.jobs.some((job) => job.status === 'done' && !job.savedPath && (!job.hydrated || (job.source === 'record' && !job.path)))
	const hasLiveError = recording.live?.phase === 'error'
	const hasLiveText = !!recording.live?.segments.length || !!recording.live?.partial
	useConfirmExit(preference.closeToTray, queue.running || hasUnsavedResults || recording.isLiveRecording || (hasLiveError && hasLiveText))

	// Nothing selected is the start screen, even while a run goes on in the background.
	const mode: SessionMode =
		recording.isLiveRecording || !queue.selectedJob ? 'idle' : queue.running || queue.jobs.some((job) => job.status === 'queued') ? 'working' : 'done'

	const value = useMemo<Session>(
		() => ({
			mode,
			queue,
			summaries,
			titles,
			preference,
			dragging,
			panel,
			setPanel,
			recording,
			recordElapsed,
			link,
			collectingFolder,
			browse,
			startNew,
		}),
		[mode, queue, summaries, titles, preference, dragging, panel, recording, recordElapsed, link, collectingFolder, browse, startNew],
	)

	return <SessionContext.Provider value={value}>{children}</SessionContext.Provider>
}
