"""Manual QA of walking with your body and the torso's twist (camera teleoperation, Robot + hands page),
with the fake tracker's scripted whole person: stand, come closer, march, turn, step back, step aside,
then End control.

Runs on its own test stack so a console you are using is not disturbed (robot access disabled):
    .venv\\Scripts\\python.exe -m g1_control.sim.mujoco_g1 --domain 2 --view-port 8786
    .venv\\Scripts\\python.exe -m g1_control.tests.fake_tracker --port 8779
    .venv\\Scripts\\python.exe -m g1_control.server --port 8785 --sim-domain 2 --sim-view-port 8786 --hand-view-port 8787 --tracker-port 8779
    .venv\\Scripts\\python.exe -m g1_control.tests.legs_browser_check [console port] [tracker port]

Checks the walking velocity sent for each pose, and the robot's position, heading and waist in the
simulator loosely: coming closer and marching walk it forward, turning your shoulders turns its waist
(limited while walking) and the robot, stepping back walks it backward, stepping to your left sidesteps it to its
left, and standing on your spot stops it; arms follow at the same time; it does not fall; End control
stops it. (Unitree's walking policy in this
simulator tracks small sideways and backward commands loosely, and more so with the arms driven:
0.15 m/s sideways moved it about 0.06-0.09 m/s sideways with some backward drift.)
"""
import math
import sys
from pathlib import Path

from playwright.sync_api import expect, sync_playwright

PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8785
TRACKER = int(sys.argv[2]) if len(sys.argv) > 2 else 8779
URL = f'http://127.0.0.1:{PORT}'
OUTPUT = Path(__file__).resolve().parents[1] / 'docs'


def main():
    with sync_playwright() as p:
        browser = p.chromium.launch(channel='msedge', headless=True)
        page = browser.new_page(viewport={'width': 1500, 'height': 1250})
        errors = []
        page.on('pageerror', lambda error: errors.append(str(error)))
        api = lambda path: page.request.get(URL + path).json()

        def sim():
            for _ in range(20):                                     # a status poll can time out under load
                s = api('/api/sim/status')
                if 'pelvis' in s and 'service' in s:
                    return s
                page.wait_for_timeout(100)
            raise AssertionError('no simulator status')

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

        pose = lambda name: page.request.post(f'http://127.0.0.1:{TRACKER}/control', data={'pose': name}, headers={'X-G1-Sim': '1'})
        legs = lambda: api('/api/teleop/status').get('legs') or {}
        sent = {}

        def moved(name, seconds):
            """Hold a pose for `seconds`; returns how far the robot moved in its own frame at the start
            (forward m, left m) and how much it turned (degrees)."""
            a = sim()['pelvis']
            pose(name)
            page.wait_for_timeout(int(seconds * 1000))
            if legs().get('velocity') is not None:                 # (none once control has ended)
                sent[name] = legs()['velocity']
            b = sim()['pelvis']
            dx, dy, heading = b['x'] - a['x'], b['y'] - a['y'], math.radians(a['yaw'])
            forward = dx * math.cos(heading) + dy * math.sin(heading)
            left = -dx * math.sin(heading) + dy * math.cos(heading)
            turn = (b['yaw'] - a['yaw'] + 180) % 360 - 180
            return round(forward, 3), round(left, 3), round(turn, 1)

        page.goto(URL)
        assert api('/api/status')['allow_robot'] is False
        page.locator('[data-tab=full]').click()
        expect(page.locator('#fullBadge')).to_have_text('SIMULATION', timeout=8000)
        expect(page.locator('#teleopBadge')).to_have_text('TRACKING', timeout=8000)
        pose('stand')
        page.locator('#fullRobotReset').click(); page.locator('#confirmAccept').click()
        wait(lambda: sim()['service']['fsm'] == 0, 'reset')

        # The help appears with the option.
        expect(page.locator('#teleopLegsHelp')).to_be_hidden()
        page.locator('#teleopLegs').check()
        expect(page.locator('#teleopLegsHelp')).to_be_visible()
        expect(page.locator('#teleopLegsHelp')).to_contain_text('Lean or move towards the camera')
        assert page.locator('#teleopTorso').is_checked()
        expect(page.locator('#teleopMirror')).to_be_checked()               # a mirror image by default
        page.locator('#teleopMirror').uncheck()                             # this check follows your sides as they are
        for side in ('Left', 'Right'):                              # no hand simulator in this stack
            page.locator(f'#teleop{side}').uncheck()

        page.locator('#fullConnect').click()
        expect(page.locator('#fullConnect')).to_have_text('Armed', timeout=10000)
        steps = page.locator('#fullSteps li')
        press(steps.nth(0).locator('button')); wait(lambda: sim()['service']['fsm'] == 1, 'Damping Mode')
        press(steps.nth(1).locator('button')); wait(lambda: sim()['service']['fsm'] == 4, 'Lock Stand')
        page.wait_for_timeout(4500)

        # Lock Stand: the legs option is refused (walking needs Main Operation Control).
        page.locator('#teleopStart').click()
        wait(lambda: 'Main Operation Control' in page.locator('#notice').inner_text(), 'legs refused in Lock Stand', 4)
        assert not api('/api/teleop/status')['running']

        press(steps.nth(2).locator('button')); page.wait_for_timeout(2000)
        press(steps.nth(3).locator('button')); wait(lambda: sim()['service']['fsm'] == 500, 'Main Operation Control')
        page.wait_for_timeout(1500)
        press(steps.nth(4).locator('button')); wait(lambda: not sim()['band']['enabled'], 'band released')
        page.wait_for_timeout(3000)

        # Start control: the spot is taken in the countdown's last second.
        page.locator('#teleopStart').click()
        wait(lambda: api('/api/teleop/status').get('state') == 'streaming', 'streaming', 8)
        assert legs().get('calibrated'), legs()
        page.wait_for_timeout(1000)
        still = moved('stand', 2.0)
        assert abs(still[0]) < 0.08 and abs(still[1]) < 0.08 and abs(still[2]) < 5, ('standing on the spot moved it', still)
        assert legs()['velocity'] == [0, 0, 0], legs()
        assert abs(sim()['waist_yaw']) < 4, sim()['waist_yaw']

        closer = moved('closer', 5.0)
        assert 0.15 < sent['closer'][0] < 0.3 and sent['closer'][1:] == [0, 0], sent
        assert closer[0] > 0.4, ('coming closer did not walk it forward', closer)
        moved('stand', 2.5)
        assert legs()['velocity'] == [0, 0, 0], legs()

        march = moved('march', 5.0)
        status = api('/api/teleop/status')
        assert 'marching' in status['legs']['note'] and status['legs']['velocity'][0] > 0.2, status['legs']
        expect(page.locator('#teleopState')).to_contain_text('walk: marching')
        expect(page.locator('#teleopState')).to_contain_text('forward')
        page.locator('#full').screenshot(path=str(OUTPUT / 'robot-hands-legs.png'))
        assert march[0] > 0.5, ('marching did not walk it forward', march)
        stop = moved('stand', 2.5)
        assert legs()['velocity'] == [0, 0, 0], legs()
        settle = moved('stand', 1.5)
        assert abs(settle[0]) < 0.1, ('it kept walking after you stopped marching', stop, settle)

        pose('turn')
        page.wait_for_timeout(800)
        waist = sim()['waist_yaw']
        assert 10 < waist < 17, ('the waist did not follow the twist (14 degrees at most while walking)', waist)
        expect(page.locator('#teleopState')).to_contain_text('limited while walking')
        turn = moved('turn', 4.0)
        assert sent['turn'][:2] == [0, 0] and 0.15 < sent['turn'][2] < 0.25, sent
        assert turn[2] > 15, ('turning your shoulders left did not turn it left', turn)
        moved('stand', 2.0)
        assert abs(sim()['waist_yaw']) < 6, ('the waist did not come back', sim()['waist_yaw'])
        back = moved('back', 5.0)
        assert -0.15 <= sent['back'][0] < -0.1 and sent['back'][1:] == [0, 0], sent
        assert back[0] < -0.25, ('stepping back did not walk it backward', back)
        moved('stand', 2.0)
        side = moved('left', 5.0)
        assert sent['left'][0] == 0 and 0.1 < sent['left'][1] <= 0.15 and sent['left'][2] == 0, sent
        assert side[1] > 0.15, ('stepping to your left did not sidestep it left', side)
        moved('stand', 2.0)
        assert sim()['pelvis_z'] > 0.7, 'the robot fell'
        assert api('/api/teleop/status')['weight'] == 1, 'the arms were not driven at the same time'

        # End control: camera walking ends, and the robot stops even if you keep marching.
        pose('march')
        page.wait_for_timeout(2500)
        page.locator('#teleopEnd').click()
        wait(lambda: not api('/api/teleop/status')['running'], 'stopped', 4)
        assert api('/api/status')['camera_walk'] is False
        page.wait_for_timeout(1500)
        after = moved('march', 2.0)
        assert abs(after[0]) < 0.1, ('it walked after End control', after)
        assert sim()['pelvis_z'] > 0.7, 'the robot fell'
        pose('stand')
        assert not errors, errors
        browser.close()
        print(f'Body walking QA passed. Sent: {sent}. Moved (robot frame, forward/left m, turn deg): standing {still}; '
              f'coming closer 5 s {closer}; marching 5 s {march}, then stopped {settle}; waist {waist} deg for a 30 deg twist while walking (limited); '
              f'turning 4 s {turn}; stepping back 5 s {back}; stepping left 5 s {side}; arms driven at full weight '
              f'meanwhile; refused in Lock Stand; End control stopped it ({after} while still marching); no fall, no JS errors.')


if __name__ == '__main__':
    main()
