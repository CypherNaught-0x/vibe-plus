// @vitest-environment jsdom

import { act, cleanup, renderHook } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { SILENCE_PROMPT_MS, useSilencePrompt } from './use-silence-prompt'

type Toast = { action: { onClick: () => void }; cancel: { onClick: () => void } }
const mocks = vi.hoisted(() => ({
	level: null as ((event: { payload: number }) => void) | null,
	toast: Object.assign(vi.fn(), { dismiss: vi.fn() }),
	notify: vi.fn(),
}))
vi.mock('@tauri-apps/api/event', () => ({
	listen: vi.fn(async (_name: string, handler: (event: { payload: number }) => void) => {
		mocks.level = handler
		return () => {
			mocks.level = null
		}
	}),
}))
vi.mock('sonner', () => ({ toast: mocks.toast }))
vi.mock('~/lib/notify', () => ({ notify: mocks.notify }))
vi.mock('~/paraglide/messages.js', () => ({ m: new Proxy({}, { get: (_target, key) => () => String(key) }) }))

beforeEach(() => {
	vi.useFakeTimers()
	vi.clearAllMocks()
})
afterEach(() => {
	cleanup()
	vi.useRealTimers()
})

function lastToast() {
	const calls = mocks.toast.mock.calls
	return calls[calls.length - 1][1] as Toast
}

describe('silence prompt', () => {
	it('asks after a silent minute and stops on request', async () => {
		const stop = vi.fn()
		renderHook(() => useSilencePrompt(true, stop))
		await act(async () => {})
		act(() => mocks.level?.({ payload: 0.01 }))
		act(() => vi.advanceTimersByTime(SILENCE_PROMPT_MS - 2_000))
		expect(mocks.toast).not.toHaveBeenCalled()
		act(() => vi.advanceTimersByTime(3_000))
		expect(mocks.toast).toHaveBeenCalledOnce()
		lastToast().action.onClick()
		expect(stop).toHaveBeenCalledOnce()
	})

	it('withdraws the question when sound returns, and waits a full minute again after "keep"', async () => {
		renderHook(() => useSilencePrompt(true, vi.fn()))
		await act(async () => {})
		act(() => vi.advanceTimersByTime(SILENCE_PROMPT_MS + 1_000))
		expect(mocks.toast).toHaveBeenCalledOnce()
		act(() => mocks.level?.({ payload: 0.4 }))
		expect(mocks.toast.dismiss).toHaveBeenCalled()

		act(() => vi.advanceTimersByTime(SILENCE_PROMPT_MS + 1_000))
		expect(mocks.toast).toHaveBeenCalledTimes(2)
		act(() => lastToast().cancel.onClick())
		act(() => vi.advanceTimersByTime(SILENCE_PROMPT_MS - 2_000))
		expect(mocks.toast).toHaveBeenCalledTimes(2)
		act(() => vi.advanceTimersByTime(3_000))
		expect(mocks.toast).toHaveBeenCalledTimes(3)
	})

	it('stays quiet while no recording runs, and sound keeps it from asking', async () => {
		const { rerender } = renderHook(({ active }) => useSilencePrompt(active, vi.fn()), { initialProps: { active: false } })
		act(() => vi.advanceTimersByTime(SILENCE_PROMPT_MS * 2))
		expect(mocks.toast).not.toHaveBeenCalled()
		rerender({ active: true })
		await act(async () => {})
		for (let second = 0; second < 90; second += 10) {
			act(() => mocks.level?.({ payload: 0.2 }))
			act(() => vi.advanceTimersByTime(10_000))
		}
		expect(mocks.toast).not.toHaveBeenCalled()
	})
})
