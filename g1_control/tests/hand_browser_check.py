"""Manual QA of the Dexterous hand page in Microsoft Edge against the hand simulator.

Run with both running, robot access disabled:
    .venv\\Scripts\\python.exe -m g1_control.sim.inspire_hand
    .venv\\Scripts\\python.exe -m g1_control.server
    .venv\\Scripts\\python.exe -m g1_control.tests.hand_browser_check
Screenshots go to g1_control/docs/.
"""
from pathlib import Path

from playwright.sync_api import expect, sync_playwright

URL = 'http://127.0.0.1:8765'
OUTPUT = Path(__file__).resolve().parents[1] / 'docs'


def main():
    with sync_playwright() as p:
        browser = p.chromium.launch(channel='msedge', headless=True)
        page = browser.new_page(viewport={'width': 1500, 'height': 1250})
        errors = []
        page.on('pageerror', lambda error: errors.append(str(error)))
        status = lambda: page.request.get(URL + '/api/hand/status').json()
        sim = lambda: page.request.get(URL + '/api/hand/sim/status').json()

        def wait(predicate, what, seconds=10):
            for _ in range(int(seconds * 10)):
                if predicate():
                    return
                page.wait_for_timeout(100)
            raise AssertionError('Timed out waiting for ' + what)

        def angles():
            return status()['state'].get('angle_act')

        page.goto(URL)
        assert page.request.get(URL + '/api/status').json()['allow_robot'] is False, 'Run this with robot access disabled.'
        page.locator('[data-tab=hand]').click()
        expect(page.locator('#handSim')).to_be_visible(timeout=10000)
        page.locator('#handSimReset').click()
        if status()['connected']:
            page.locator('#handDisconnect').click()
        page.locator('#handConnect').click()
        expect(page.locator('#handBadge')).to_have_text('SIMULATOR')
        expect(page.locator('#hand .hand-play[data-movement=fist]')).to_be_disabled()
        page.locator('#handEnable').click()
        expect(page.locator('#handEnable')).to_contain_text('Disable hand control')

        # Predefined gesture: staged fist.
        page.locator('#hand .hand-play[data-movement=fist]').click()
        wait(lambda: status()['player'] is None and angles()[:4] == [0, 0, 0, 0] and angles()[5] < 40, 'fist', 8)
        page.screenshot(path=str(OUTPUT / 'hand-desktop.png'), full_page=True)
        # Custom pose from the sliders, with "Keep" on the thumb.
        page.locator('#hand .hand-play[data-movement=open]').click()
        wait(lambda: status()['player'] is None and min(angles()) > 950, 'open', 6)
        page.locator('#handPose3').fill('300')
        page.locator('#handKeep4').check(); page.locator('#handKeep5').check()
        page.locator('#handSend').click()
        wait(lambda: abs(angles()[3] - 300) < 30, 'index to 300')
        assert status()['state']['angle_set'][4:] == [-1, -1], status()['state']['angle_set']
        # Build, save and play a two-step custom movement.
        page.locator('#handAddStep').click()
        page.locator('#handKeep4').uncheck(); page.locator('#handKeep5').uncheck()
        page.locator('#handPose3').fill('1000')
        page.locator('#handAddStep').click()
        expect(page.locator('#handSteps tr')).to_have_count(2)
        page.locator('#handName').fill('QA index tap')
        page.locator('#handSave').click()
        expect(page.locator('#hand').get_by_role('button', name='QA index tap')).to_be_visible()
        page.locator('#hand').get_by_role('button', name='QA index tap').click()
        wait(lambda: status()['player'] is not None, 'custom playback start', 3)
        wait(lambda: status()['player'] is None and angles()[3] > 950, 'custom playback end', 8)
        # Grasp with the ball: force-limited fingers.
        page.locator('#handObject').select_option('ball')
        wait(lambda: sim()['service']['object'] == 'ball', 'ball placed')
        page.locator('#handForce').fill('400')
        page.locator('#hand').get_by_role('button', name='Grasp and release').click()
        wait(lambda: 3 in (status()['state'].get('status') or []), 'a force-limited finger', 6)
        wait(lambda: max(v['max'] for v in status()['tactile'].values()) > 0, 'tactile contact', 3)  # pads read every 0.5 s
        page.locator('#handSim').screenshot(path=str(OUTPUT / 'hand-sim-grasp.png'))
        # Stop holds; Esc too.
        page.locator('#handStop').click()
        wait(lambda: status()['player'] is None, 'stop')
        page.locator('#handObject').select_option('none')
        # Out-of-range values are refused by the server before reaching the hand.
        bad = page.request.post(URL + '/api/hand/command', headers={'X-Control-Token': page.evaluate('config.token'), 'Content-Type': 'application/json'},
                                data={'owner': 'x' * 12, 'generation': 'g', 'angles': [1200, 0, 0, 0, 0, 0]})
        assert bad.status == 409, bad.status
        # Leaving the page releases control; blur too.
        page.locator('[data-tab=operate]').click()
        wait(lambda: status()['owner'] is None, 'release on leaving the page')
        page.locator('[data-tab=hand]').click()
        page.locator('#handEnable').click()
        expect(page.locator('#handEnable')).to_contain_text('Disable hand control')
        page.evaluate("window.dispatchEvent(new Event('blur'))")
        wait(lambda: status()['owner'] is None, 'release on blur')
        page.set_viewport_size({'width': 390, 'height': 844})
        page.screenshot(path=str(OUTPUT / 'hand-mobile.png'), full_page=True)
        assert page.evaluate('document.documentElement.scrollWidth <= window.innerWidth'), 'Mobile layout overflow'
        # Clean up the saved QA movement and disconnect.
        page.set_viewport_size({'width': 1500, 'height': 1250})
        page.locator('.hand-preset', has_text='QA index tap').get_by_role('button', name='Delete').click()
        expect(page.locator('#hand').get_by_role('button', name='QA index tap')).to_have_count(0)
        page.locator('#handDisconnect').click()
        expect(page.locator('#handBadge')).to_have_text('OFFLINE')
        assert not errors, errors
        browser.close()
        print('Hand QA passed: connect, enable, staged fist, slider pose with Keep, custom movement save/play/delete, '
              'force-limited grasp with tactile, stop, range refusal, release on page change and blur, mobile layout; no JS errors.')


if __name__ == '__main__':
    main()
