import test from 'node:test'
import assert from 'node:assert/strict'
import {
  money,
  numericFields,
  parseOverview,
  percentile,
  sloRate,
  total,
  visibleTraces,
} from '../src/data.ts'

test('windowed traces use UTC timestamp order without mutating history', () => {
  const traces = [
    { id: 'first', created_at: '2026-01-01T00:30:00Z' },
    { id: 'later', created_at: '2026-01-01T01:00:00Z' },
    { id: 'old', created_at: '2025-12-31T16:00:00Z' },
  ]
  assert.deepEqual(
    visibleTraces(traces, 1, Date.parse('2026-01-01T01:10:00Z')).map(
      (r) => r.id,
    ),
    ['later', 'first'],
  )
  assert.equal(traces[0].id, 'first')
})
test('missing telemetry remains unknown and zero is measured', () => {
  assert.equal(total([undefined, null]), null)
  assert.equal(percentile([null, 0, 7, 21], 0.95), 21)
  assert.equal(money(0), '$0.00')
  assert.equal(money(null), '—')
  assert.deepEqual(
    numericFields({ usd: '0', output_tokens: '256', tool_calls: '' }),
    { usd: 0, output_tokens: 256 },
  )
})
test('SLO accounting includes failed requests and honors recorded outcomes', () => {
  assert.equal(
    sloRate([
      { id: 'ok', slo_met: true },
      { id: 'err', status: 'error', latency_ms: 3, deadline_ms: 50 },
      { id: 'missing' },
    ]),
    0.5,
  )
  assert.equal(sloRate([]), null)
})
test('an invalid gateway response is reported as an error', () => {
  assert.throws(() => parseOverview({}), /unrecognized overview/)
  assert.deepEqual(
    parseOverview({ models: [], traces: [], mode: 'mock' }).traces,
    [],
  )
})
