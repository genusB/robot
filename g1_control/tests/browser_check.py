"""Manual QA of the console in Microsoft Edge against the MuJoCo simulator. Needs: pip install playwright.

Run with both running, robot access disabled:
    .venv\\Scripts\\python.exe -m g1_control.sim.mujoco_g1
    .venv\\Scripts\\python.exe -m g1_control.server
    .venv\\Scripts\\python.exe -m g1_control.tests.browser_check
It resets the simulated robot, walks the manual's start-up sequence through the UI, drives, plays a
gesture, and checks the safety behaviour. Screenshots go to g1_control/docs/.
"""
from pathlib import Path

from playwright.sync_api import expect, sync_playwright

URL = 'http://127.0.0.1:8765'
OUTPUT = Path(__file__).resolve().parents[1] / 'docs'


def main():
    with sync_playwright() as p:
        browser = p.chromium.launch(channel='msedge', headless=True)
        page = browser.new_page(viewport={'width': 1500, 'height': 1100})
        errors = []
        page.on('pageerror', lambda error: errors.append(str(error)))
        status = lambda: page.request.get(URL + '/api/status').json()
        sim = lambda: page.request.get(URL + '/api/sim/status').json()

        def wait(predicate, what, seconds=10):
            for _ in range(int(seconds * 10)):
                if predicate():
                    return
                page.wait_for_timeout(100)
            raise AssertionError('Timed out waiting for ' + what)

        def confirm():
            expect(page.locator('#confirmDialog')).to_be_visible()
            page.locator('#confirmAccept').click()

        page.goto(URL)
        assert status()['allow_robot'] is False, 'This QA must run with robot access disabled.'
        assert page.locator('#connectionMode option').all_inner_texts() == ['Simulator · DDS (MuJoCo / Isaac Lab)', 'Live · G1 EDU']
        expect(page.locator('#simPanel')).to_be_visible(timeout=10000)
        page.locator('#simRobotReset').click(); confirm()
        wait(lambda: sim()['service']['fsm'] == 0 and sim()['band']['enabled'], 'reset to Zero Torque Mode')

        page.locator('#connectButton').click()
        expect(page.locator('#modeBadge')).to_have_text('SIMULATOR')
        expect(page.locator('#fsmValue')).to_have_text('Zero Torque Mode')
        page.locator('#armButton').click()
        expect(page.locator('#driveBadge')).to_have_text('NEEDS MAIN OPERATION CONTROL')
        expect(page.locator('#driveFocus [data-drive=forward]')).to_be_disabled()
        steps = page.locator('#startupSteps > li')
        expect(steps.nth(0)).to_have_class('current')
        expect(steps.nth(3).get_by_role('button')).to_be_disabled()            # Main Operation Control
        expect(page.get_by_role('button', name='Wave Hand')).to_be_disabled()

        # Start-up as in the manual: Damping Mode -> Lock Stand -> feet down -> Main Operation Control.
        steps.nth(0).get_by_role('button').click()                               # no dialog from Zero Torque
        expect(page.locator('#fsmValue')).to_have_text('Damping Mode')
        expect(steps.nth(1)).to_have_class('current')
        steps.nth(1).get_by_role('button').click(); confirm()
        expect(page.locator('#fsmValue')).to_have_text('Lock Stand')
        page.wait_for_timeout(4500)
        expect(steps.nth(2)).to_have_class('current')
        steps.nth(2).get_by_role('button').click()                               # Lower to floor
        wait(lambda: sim()['service']['feet_load'] >= 0.3, 'feet on the floor')
        expect(steps.nth(3)).to_have_class('current', timeout=3000)
        steps.nth(3).get_by_role('button').click(); confirm()
        expect(page.locator('#fsmValue')).to_have_text('Main Operation Control')
        expect(steps.nth(4)).to_have_class('current', timeout=3000)
        steps.nth(4).get_by_role('button').click()                               # Release band
        expect(steps.nth(5)).to_have_class('current', timeout=3000)
        expect(page.locator('#driveBadge')).to_have_text('ARMED')
        page.wait_for_timeout(2000)
        assert sim()['service']['balance'] == 'stand' and sim()['pelvis_z'] > 0.7, sim()

        # Hold to walk, release to stop.
        forward = page.locator('#driveFocus [data-drive=forward]'); forward.hover(); page.mouse.down()
        wait(lambda: status()['velocity'][0] > 0, 'forward velocity')
        page.wait_for_timeout(2500)
        page.mouse.up()
        wait(lambda: status()['velocity'] == [0, 0, 0], 'zero velocity')
        page.wait_for_timeout(1500)
        after = sim()
        assert after['service']['walking'] or after['service']['balance'] == 'stand'
        assert after['pelvis_z'] > 0.65, 'the robot fell'
        page.screenshot(path=str(OUTPUT / 'console-desktop.png'), full_page=True)
        # Keyboard deadman: W alone does not move; Space+W does.
        page.locator('#driveFocus').focus()
        page.keyboard.down('w'); page.wait_for_timeout(250)
        assert status()['velocity'] == [0, 0, 0]
        page.keyboard.down('Space')
        wait(lambda: status()['velocity'][0] > 0, 'keyboard velocity')
        page.keyboard.up('Space'); page.keyboard.up('w')
        wait(lambda: status()['velocity'] == [0, 0, 0], 'keyboard release')
        # A caution dialog can be cancelled without changing the mode.
        page.get_by_role('button', name='Squat Switch').click()
        expect(page.locator('#confirmDialog')).to_be_visible()
        page.get_by_role('button', name='Cancel', exact=True).click()
        assert status()['fsm'] == 500
        page.wait_for_timeout(2000)
        page.get_by_role('button', name='Wave Hand').click()
        expect(page.locator('#notice')).to_contain_text('Wave Hand: acknowledged')
        wait(lambda: sim()['service']['gesture'] == 'Wave Hand', 'wave gesture', 6)
        page.locator('#simPanel').screenshot(path=str(OUTPUT / 'console-sim-view.png'))
        page.locator('#driveFocus').focus(); page.keyboard.press('Escape')
        expect(page.locator('#driveBadge')).to_have_text('LOCKED')
        assert status()['armed'] is False
        # Window blur and heartbeat loss are treated as loss of authority.
        page.locator('#armButton').click(); expect(page.locator('#driveBadge')).to_have_text('ARMED')
        page.evaluate("window.dispatchEvent(new Event('blur'))")
        wait(lambda: not status()['armed'], 'disarm on blur')
        page.locator('#armButton').click(); expect(page.locator('#driveBadge')).to_have_text('ARMED')
        page.route('**/api/drive', lambda route: route.abort())
        wait(lambda: not status()['armed'], 'disarm on heartbeat loss')
        page.unroute('**/api/drive')
        page.locator('[data-tab=reference]').click()
        expect(page.locator('#reference')).to_be_visible()
        assert page.locator('#referenceRows tr').count() == 32
        page.locator('[data-tab=setup]').click()
        expect(page.get_by_role('heading', name='A direct connection to your robot.')).to_be_visible()
        page.locator('[data-tab=operate]').click()
        page.set_viewport_size({'width': 390, 'height': 844})
        page.screenshot(path=str(OUTPUT / 'console-mobile.png'), full_page=True)
        assert page.evaluate('document.documentElement.scrollWidth <= window.innerWidth'), 'Mobile layout overflow'
        assert not errors, errors
        page.locator('#disconnectButton').click()
        expect(page.locator('#modeBadge')).to_have_text('OFFLINE')
        browser.close()
        print('Browser QA passed: start-up sequence through the UI, band release, hold-to-walk, keyboard deadman, '
              'dialog cancel, gesture, Escape, blur, heartbeat loss, tabs, mobile layout; no JS errors.')


if __name__ == '__main__':
    main()
