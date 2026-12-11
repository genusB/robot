"""Manual QA of the hand page's Camera control flow, with the fake tracker and a hand simulator.

Run with these running (robot access disabled):
    .venv\\Scripts\\python.exe -m g1_control.sim.inspire_hand      (or mujoco_g1 --hands: its right hand)
    .venv\\Scripts\\python.exe -m g1_control.tests.fake_tracker      (instead of the WiLoR tracker)
    .venv\\Scripts\\python.exe -m g1_control.server
    .venv\\Scripts\\python.exe -m g1_control.tests.camera_browser_check
"""
from pathlib import Path

from playwright.sync_api import expect, sync_playwright

URL = 'http://127.0.0.1:8765'
OUTPUT = Path(__file__).resolve().parents[1] / 'docs'
PEACE = [80, 120, 950, 980, 400, 300]          # the fake tracker's peace sign


def main():
    with sync_playwright() as p:
        browser = p.chromium.launch(channel='msedge', headless=True)
        page = browser.new_page(viewport={'width': 1500, 'height': 1250})
        errors = []
        page.on('pageerror', lambda error: errors.append(str(error)))
        hand = lambda: page.request.get(URL + '/api/hand/status').json()
        tracked = lambda: page.request.get(URL + '/api/hand/tracker/status').json()['tracking']['values']
        # Test hook of the fake tracker itself (not relayed by the console): make the end gesture.
        pose = lambda name: page.request.post('http://127.0.0.1:8769/control', data={'pose': name}, headers={'X-G1-Sim': '1'})

        def wait(predicate, what, seconds=8):
            for _ in range(int(seconds * 10)):
                if predicate():
                    return
                page.wait_for_timeout(100)
            raise AssertionError('Timed out waiting for ' + what)

        page.goto(URL)
        assert page.request.get(URL + '/api/status').json()['allow_robot'] is False
        pose('normal')
        page.locator('[data-tab=hand]').click()
        expect(page.locator('#trackerBadge')).to_have_text('TRACKING', timeout=8000)
        expect(page.locator('#streamStart')).to_be_disabled()           # no hand connected yet
        if hand()['connected']:
            page.locator('#handDisconnect').click()
        page.locator('#handConnect').click()
        page.locator('#handEnable').click()
        expect(page.locator('#streamStart')).to_be_enabled()
        page.locator('#calibOpen').click(); page.locator('#calibFist').click()
        expect(page.locator('#calibState')).to_have_text('CALIBRATED')
        expect(page.locator('#trackerValue3')).not_to_have_text('—')

        # Start control: 3, 2, 1 on the preview, nothing sent meanwhile, then the hand follows.
        page.locator('#streamStart').click()
        expect(page.locator('#streamCountdown')).to_have_text('3', timeout=2000)
        writes = lambda: (hand().get('stream') or {}).get('writes', 0)
        page.wait_for_timeout(1000)
        assert writes() == 0, 'poses were sent during the countdown'
        expect(page.locator('#streamCountdown')).to_have_text('1', timeout=2500)
        wait(lambda: (hand().get('stream') or {}).get('state') == 'streaming', 'streaming after the countdown', 4)
        page.wait_for_timeout(1500)
        state = hand()
        target, now = state['state']['angle_set'], tracked()
        assert state['stream']['writes'] > 5, state['stream']
        assert max(abs(a - b) for a, b in zip(target, now)) < 150, (target, now)
        expect(page.locator('#streamEnd')).to_be_enabled()
        page.locator('#handCamera').screenshot(path=str(OUTPUT / 'hand-camera.png'))

        # End control button.
        page.locator('#streamEnd').click()
        wait(lambda: hand().get('stream') is None, 'stop on End control', 2)
        page.wait_for_timeout(600)                                      # let the hand's state poll catch up
        frozen = hand()['state']['angle_set']
        page.wait_for_timeout(600)
        assert hand()['state']['angle_set'] == frozen, 'the hand kept following after End control'

        # End gesture: peace signs with both hands for a second. The hand must not copy them.
        page.locator('#streamStart').click()
        wait(lambda: (hand().get('stream') or {}).get('state') == 'streaming', 'streaming again', 6)
        page.wait_for_timeout(500)
        pose('peace')
        expect(page.locator('#streamCountdown')).to_contain_text('Ending', timeout=2000)
        wait(lambda: hand().get('stream') is None, 'stop on the end gesture', 4)
        assert 'End gesture' in hand()['stream_last']['reason'], hand()['stream_last']
        assert hand()['state']['angle_set'] != PEACE, 'the hand copied the end gesture'
        expect(page.locator('#streamStart')).to_be_enabled(timeout=3000)
        pose('normal')

        # Esc ends control; so does losing window focus.
        page.locator('#streamStart').click()
        wait(lambda: hand().get('stream') is not None, 'started for Esc')
        page.keyboard.press('Escape')
        wait(lambda: hand().get('stream') is None, 'stop on Escape', 2)
        page.locator('#streamStart').click()
        wait(lambda: hand().get('stream') is not None, 'started for blur')
        page.evaluate("window.dispatchEvent(new Event('blur'))")
        wait(lambda: hand().get('stream') is None and hand()['owner'] is None, 'release on blur', 3)

        # Record: the scripted hand moves, so steps appear in the builder (needs control enabled again).
        page.locator('#handEnable').click()
        page.locator('#handClearSteps').click()
        page.locator('#recordToggle').click()
        page.wait_for_timeout(3000)
        page.locator('#recordToggle').click()
        recorded = page.locator('#handSteps tr').count()
        assert 3 <= recorded <= 60, recorded
        page.set_viewport_size({'width': 390, 'height': 844})
        page.wait_for_timeout(300)
        assert page.evaluate('document.documentElement.scrollWidth <= window.innerWidth'), 'Mobile layout overflow'
        page.set_viewport_size({'width': 1500, 'height': 1250})
        page.locator('#handDisconnect').click()
        assert not errors, errors
        browser.close()
        print(f'Camera QA passed: tracker status, calibration, 3-2-1 countdown with nothing sent, the hand following, '
              f'End control, end gesture (hand frozen, not copying it), Esc, release on blur, recording ({recorded} steps), '
              f'mobile layout; no JS errors.')


if __name__ == '__main__':
    main()
