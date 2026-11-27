import { test } from 'node:test'
import assert from 'node:assert/strict'
import { spawn } from 'node:child_process'
import { access, mkdtemp, rm } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { setTimeout as delay } from 'node:timers/promises'
import { chromium } from 'playwright'

const root = fileURLToPath(new URL('../../', import.meta.url))
test(
  'production console routes requests, inspects candidates, runs workflows and navigates on mobile',
  { timeout: 90000 },
  async (t) => {
    await access(join(root, 'dashboard/dist/index.html'))
    const dir = await mkdtemp(join(tmpdir(), 'inferopt-console-'))
    t.after(() => rm(dir, { recursive: true, force: true }))
    const python =
      process.env.INFEROPT_TEST_PYTHON ?? join(root, '.venv/bin/python')
    const server = spawn(
      python,
      [
        '-m',
        'uvicorn',
        'inferopt.app:app',
        '--host',
        '127.0.0.1',
        '--port',
        '0',
      ],
      {
        cwd: root,
        env: {
          ...process.env,
          INFEROPT_PROVIDER: 'mock',
          PYTHON_DOTENV_DISABLED: '1',
          INFEROPT_DB: join(dir, 'test.db'),
          INFEROPT_API_KEY: 'browser-test-key',
          INFEROPT_CLIENT_KEYS: '{}',
          REDIS_URL: '',
          INFEROPT_BGE_PATH: '',
        },
        stdio: ['ignore', 'ignore', 'pipe'],
      },
    )
    let log = '',
      spawnError = ''
    server.stderr.on('data', (buf) => {
      log += String(buf)
    })
    server.on('error', (err) => {
      spawnError = err.message
    })
    t.after(async () => {
      if (server.exitCode === null && !spawnError) {
        const exited = new Promise((resolve) => server.once('exit', resolve))
        server.kill()
        await exited
      }
    })
    for (
      let attempt = 0;
      attempt < 100 &&
      !log.includes('Uvicorn running on') &&
      !spawnError &&
      server.exitCode === null;
      attempt++
    )
      await delay(100)
    const origin = log.match(
      /Uvicorn running on (http:\/\/127\.0\.0\.1:\d+)/,
    )?.[1]
    assert.ok(origin, spawnError || log)
    const browser = await chromium.launch(
      process.env.PLAYWRIGHT_CHANNEL
        ? { channel: process.env.PLAYWRIGHT_CHANNEL }
        : {},
    )
    t.after(() => browser.close())
    const page = await browser.newPage({
      viewport: { width: 1440, height: 1000 },
    })
    const jsErrors = []
    page.on('pageerror', (err) => jsErrors.push(err.message))
    await page.goto(origin)
    await page.getByRole('button', { name: 'Connection settings' }).click()
    await page.getByLabel('Gateway access token').fill('browser-test-key')
    await page.getByLabel('Refresh interval').selectOption('0')
    await page.getByRole('button', { name: 'Save settings' }).click()
    await page.getByText('Connected', { exact: true }).waitFor()
    assert.match(
      await page.locator('.metric').first().innerText(),
      /Requests\s+0/,
    )
    assert.equal(
      await page.evaluate(() =>
        JSON.stringify(localStorage).includes('browser-test-key'),
      ),
      false,
    )
    await page.getByRole('link', { name: 'Run inference' }).click()
    await page
      .getByLabel('Prompt', { exact: true })
      .fill('Explain workflow budgets.')
    await page.getByLabel('Allow caching for this immutable prompt').check()
    await page.getByRole('button', { name: 'Run inference' }).click()
    await page.getByRole('button', { name: 'Inspect trace' }).click()
    await page.getByRole('button', { name: 'Compare candidates' }).click()
    await page.getByRole('heading', { name: 'Pareto frontier' }).waitFor()
    await page.getByLabel('Horizontal axis').selectOption('usd')
    await page.getByLabel('Frontier only').check()
    assert.ok((await page.locator('.pareto [role="button"]').count()) > 0)
    await page.getByRole('link', { name: 'Workflows', exact: true }).click()
    await page.getByRole('button', { name: 'Run workflow' }).click()
    await page.getByRole('heading', { name: 'Final report' }).waitFor()
    assert.equal(await page.locator('.stage-list > details').count(), 6)
    await page
      .getByRole('link', { name: 'Cache & budgets', exact: true })
      .click()
    await page.getByRole('heading', { name: 'Workflow budgets' }).waitFor()
    assert.ok((await page.locator('.ledger-item').count()) >= 8)
    await page.getByRole('link', { name: 'Overview', exact: true }).click()
    await page.locator('.latency-svg').waitFor()
    if (process.env.INFEROPT_UI_SCREENSHOT_DIR)
      await page.screenshot({
        path: join(
          process.env.INFEROPT_UI_SCREENSHOT_DIR,
          'overview-desktop.png',
        ),
        fullPage: true,
      })
    await page.setViewportSize({ width: 390, height: 844 })
    await page.getByRole('button', { name: 'Open navigation' }).click()
    await page
      .getByRole('link', { name: 'Request traces', exact: true })
      .click()
    await page.getByLabel('Search traces').fill('does-not-match-any-record')
    await page.getByText('No matching requests').waitFor()
    const overflow = await page.evaluate(() =>
      document.documentElement.scrollWidth > innerWidth
        ? [...document.querySelectorAll('*')].map(el => [el.tagName, String(el.className), Math.round(el.getBoundingClientRect().right)])
            .filter(([, , right]) => right > innerWidth + 1).slice(0, 20)
        : [],
    )
    assert.deepEqual(overflow, [])
    await page.getByRole('button', { name: 'Open navigation' }).click()
    await page.getByRole('link', { name: 'System health', exact: true }).click()
    await page.getByText('Healthy', { exact: true }).first().waitFor()
    await page.getByRole('button', { name: 'Open navigation' }).click()
    await page.getByRole('link', { name: 'Overview', exact: true }).click()
    await page.locator('.latency-svg').waitFor()
    if (process.env.INFEROPT_UI_SCREENSHOT_DIR)
      await page.screenshot({
        path: join(
          process.env.INFEROPT_UI_SCREENSHOT_DIR,
          'overview-mobile.png',
        ),
        fullPage: true,
      })
    assert.deepEqual(jsErrors, [])
  },
)
