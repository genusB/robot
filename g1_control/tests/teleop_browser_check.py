"""Manual QA of camera teleoperation on the Robot + hands page, with the fake tracker's scripted person.

Run with these running (robot access disabled):
    .venv\\Scripts\\python.exe -m g1_control.sim.mujoco_g1 --hands
    .venv\\Scripts\\python.exe -m g1_control.tests.fake_tracker      (instead of the real tracker)
    .venv\\Scripts\\python.exe -m g1_control.server
    .venv\\Scripts\\python.exe -m g1_control.tests.teleop_browser_check

The fake tracker publishes body landmarks made from known G1 arm angles ("truth"); the check compares
the simulated robot's arm joints with them after Start control's countdown, then checks the ways control
ends: End control, the end gesture (peace signs with both hands; the fake tracker makes them on request)
and Esc.
"""
from pathlib import Path

from playwright.sync_api import expect, sync_playwright

URL = 'http://127.0.0.1:8765'
OUTPUT = Path(__file__).resolve().parents[1] / 'docs'
ARM = {'left': slice(0, 4), 'right': slice(7, 11)}       # shoulder pitch, roll, yaw, elbow in arms_q


def main():
    with sync_playwright() as p:
        browser = p.chromium.launch(channel='msedge', headless=True)
        page = browser.new_page(viewport={'width': 1500, 'height': 1250})
        errors = []
        page.on('pageerror', lambda error: errors.append(str(error)))
        api = lambda path: page.request.get(URL + path).json()
        sim = lambda: api('/api/sim/status')

        def wait(predicate, what, seconds=10):
            for _ in range(int(seconds * 10)):
                try:
                    if predicate():
                        return
                except KeyError:
                    pass
                page.wait_for_timeout(100)
            raise AssertionError('Timed out waiting for ' + what)

        def press(locator):
            locator.click()
            page.wait_for_timeout(300)
            if page.locator('#confirmDialog').evaluate('d => d.open'):
                page.locator('#confirmAccept').click()

        page.goto(URL)
        assert api('/api/status')['allow_robot'] is False
        page.locator('[data-tab=full]').click()
        expect(page.locator('#fullBadge')).to_have_text('SIMULATION', timeout=8000)
        expect(page.locator('#teleopBadge')).to_have_text('TRACKING', timeout=8000)
        expect(page.locator('#teleopSeen')).to_contain_text('✓ BODY')
        expect(page.locator('#teleopMirror')).to_be_checked()               # a mirror image by default
        page.locator('#teleopMirror').uncheck()                             # this check follows your sides as they are
        page.locator('#fullRobotReset').click(); page.locator('#confirmAccept').click()
        wait(lambda: sim()['service']['fsm'] == 0, 'reset')
        expect(page.locator('#teleopStart')).to_be_disabled()              # not armed yet
        pose = lambda name: page.request.post('http://127.0.0.1:8769/control', data={'pose': name}, headers={'X-G1-Sim': '1'})
        pose('normal')

        def slide(element_id, value):                                  # set a stability slider like a user would
            page.locator(element_id).evaluate('(el, v) => { el.value = v; el.dispatchEvent(new Event("input")); }', value)

        def settings_are(interval, smoothing):
            wanted = {'interval_deg': interval, 'smoothing_s': smoothing, 'hand_interval': 40, 'arm_depth': 1}
            return lambda: {k: api('/api/teleop/status')['settings'][k] for k in wanted} == wanted

        def motion(seconds=4.0):
            """Mean change of the shoulder and elbow angles per 0.1 s while the person stands still."""
            import numpy as np
            rows = []
            for _ in range(int(seconds * 10)):
                robot = sim()
                if 'service' in robot:
                    rows.append([robot['service']['arms_q'][i] for i in (0, 1, 2, 3, 7, 8, 9, 10)])
                page.wait_for_timeout(100)
            return float(np.abs(np.diff(np.array(rows), axis=0)).mean())

        def drive_and(measure):
            page.locator('#teleopStart').click()
            wait(lambda: api('/api/teleop/status').get('state') == 'streaming', 'streaming', 8)
            page.wait_for_timeout(1500)
            result = measure()
            page.locator('#teleopEnd').click()
            wait(lambda: not api('/api/teleop/status')['running'], 'stopped', 4)
            return result

        page.locator('#fullConnect').click()
        expect(page.locator('#fullConnect')).to_have_text('Armed', timeout=10000)
        steps = page.locator('#fullSteps li')
        press(steps.nth(0).locator('button')); wait(lambda: sim()['service']['fsm'] == 1, 'Damping Mode')
        press(steps.nth(1).locator('button')); wait(lambda: sim()['service']['fsm'] == 4, 'Lock Stand')
        page.wait_for_timeout(4500)
        press(steps.nth(2).locator('button')); page.wait_for_timeout(2000)
        press(steps.nth(3).locator('button')); wait(lambda: sim()['service']['fsm'] == 500, 'Main Operation Control')
        page.wait_for_timeout(1500)
        press(steps.nth(4).locator('button')); wait(lambda: not sim()['band']['enabled'], 'band released')
        page.wait_for_timeout(2000)
        for side in ('left', 'right'):
            if page.locator(f'#fullHandConnect_{side}').inner_text() == 'Disconnect':
                page.locator(f'#fullHandConnect_{side}').click()
                expect(page.locator(f'#fullHandConnect_{side}')).to_have_text('Connect', timeout=5000)
            page.locator(f'#fullHandConnect_{side}').click()
            expect(page.locator(f'#fullHandBadge_{side}')).to_have_text('SIMULATOR', timeout=8000)
            page.locator(f'#fullHandEnable_{side}').click()
            expect(page.locator(f'#fullHandBadge_{side}')).to_have_text('ENABLED', timeout=5000)

        # Stabilisation: a still person with webcam-like jitter. Off, the robot's arms shake; at the default
        # interval and smoothing (set with the sliders) they hold still.
        pose('noisy')
        slide('#teleopInterval', 0); slide('#teleopSmoothing', 0)
        wait(settings_are(0.0, 0.0), 'stability off')
        shake_off = drive_and(motion)
        slide('#teleopInterval', 10); slide('#teleopSmoothing', 0.25)
        expect(page.locator('#teleopIntervalLabel')).to_have_text('10°')
        wait(settings_are(10.0, 0.25), 'default stability')
        shake_on = drive_and(motion)
        assert shake_on < shake_off / 4 and shake_on < 0.01, (shake_off, shake_on)
        pose('normal')

        # Following accuracy of the retargeting itself: stability off for this part.
        slide('#teleopInterval', 0); slide('#teleopSmoothing', 0)
        wait(settings_are(0.0, 0.0), 'stability off for accuracy')

        # Start control: 3, 2, 1 with nothing sent, then the arms ramp in and follow the scripted person.
        page.locator('#teleopStart').click()
        expect(page.locator('#fullCountdown')).to_have_text('3', timeout=2000)
        page.wait_for_timeout(1200)
        assert api('/api/teleop/status').get('state') == 'countdown' and sim()['service']['arm_sdk'] == 0
        assert all((api(f'/api/hand/status?side={s}').get('stream') or {}).get('writes', 1) == 0 for s in ('left', 'right'))
        wait(lambda: api('/api/teleop/status').get('state') == 'streaming', 'streaming at full weight', 6)
        page.wait_for_timeout(1500)
        worst, samples = 0.0, 0
        for _ in range(30):                                                # 3 s of comparisons
            robot = sim()
            if 'service' not in robot:                                     # a status poll that timed out under load
                page.wait_for_timeout(100); continue
            truth, arms = api('/api/hand/tracker/status')['truth'], robot['service']['arms_q']
            for side in ('left', 'right'):
                worst = max(worst, max(abs(a - b) for a, b in zip(arms[ARM[side]], truth[side])))
            samples += 1
            page.wait_for_timeout(100)
        status = api('/api/teleop/status')
        assert status['weight'] == 1 and status['seen'] == ['left', 'right'], status
        assert worst < 0.3, f'robot arms {worst:.2f} rad from the tracked arms'
        for side in ('left', 'right'):
            hand = api(f'/api/hand/status?side={side}')
            assert (hand.get('stream') or {}).get('writes', 0) > 5, (side, hand.get('stream'))
        assert sim()['pelvis_z'] > 0.7, 'the robot fell'
        page.locator('#full').screenshot(path=str(OUTPUT / 'robot-hands-teleop.png'))

        # End control: the weight ramps back to 0 and the motion service has the arms again.
        page.locator('#teleopEnd').click()
        wait(lambda: not api('/api/teleop/status')['running'], 'teleop stopped', 4)
        wait(lambda: sim()['service']['arm_sdk'] == 0, 'arm weight back to 0', 3)
        assert all(api(f'/api/hand/status?side={s}').get('stream') is None for s in ('left', 'right'))

        # End gesture: while held, arms and hands freeze; after a second control is handed back.
        page.locator('#teleopStart').click()
        wait(lambda: api('/api/teleop/status').get('state') == 'streaming', 'streaming again', 7)
        pose('peace')
        wait(lambda: api('/api/teleop/status').get('state', '').startswith('ending'), 'gesture recognised', 3)
        expect(page.locator('#fullCountdown')).to_contain_text('Ending', timeout=2000)
        arms_now = lambda: next(r['service']['arms_q'] for r in iter(sim, None) if 'service' in r)
        held = arms_now()
        page.wait_for_timeout(400)
        assert max(abs(a - b) for a, b in zip(held, arms_now())) < 0.08, 'arms kept moving during the gesture'
        assert all(api(f'/api/hand/status?side={s}')['state']['angle_set'] != [80, 120, 950, 980, 400, 300] for s in ('left', 'right'))
        wait(lambda: not api('/api/teleop/status')['running'], 'stopped by the gesture', 4)
        assert api('/api/teleop/status')['last']['reason'] == 'End gesture'
        wait(lambda: sim()['service']['arm_sdk'] == 0, 'arm weight back to 0 after the gesture', 3)
        pose('normal')

        # Esc ends control too (and stops and disarms the robot, as always).
        page.locator('#teleopStart').click()
        wait(lambda: api('/api/teleop/status').get('running'), 'started for Esc', 4)
        page.keyboard.press('Escape')
        wait(lambda: not api('/api/teleop/status')['running'], 'stop on Esc', 4)
        assert sim()['pelvis_z'] > 0.7, 'the robot fell'
        slide('#teleopInterval', 10); slide('#teleopSmoothing', 0.25)   # leave the console at the defaults
        wait(settings_are(10.0, 0.25), 'defaults restored')
        assert not errors, errors
        browser.close()
        print(f'Teleop QA passed: tracker card, drive enabled only when armed in Main Operation Control, arms followed the '
              f'tracked arms within {worst:.2f} rad over {samples} samples, both hands streamed, End control ramped the weight '
              f'to 0; countdown with nothing sent, End control, end gesture (frozen, then handed back) and Esc; a still, '
              f'jittery person moved the arms {shake_off:.3f} rad per 0.1 s with stability off and {shake_on:.4f} with the default '
              f'interval and smoothing; no JS errors.')


if __name__ == '__main__':
    main()
