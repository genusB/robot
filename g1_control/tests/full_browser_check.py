"""Manual QA of the Robot + hands page against the simulated G1 with both hands.

Run with these running (robot access disabled):
    .venv\\Scripts\\python.exe -m g1_control.sim.mujoco_g1 --hands
    .venv\\Scripts\\python.exe -m g1_control.server
    .venv\\Scripts\\python.exe -m g1_control.tests.full_browser_check
"""
from pathlib import Path

from playwright.sync_api import expect, sync_playwright

URL = 'http://127.0.0.1:8765'   # the page's hand ports are fixed (6000/6001), so this runs against the normal ports
OUTPUT = Path(__file__).resolve().parents[1] / 'docs'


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
                except KeyError:  # a status poll that missed the simulator: try again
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
        page.locator('#fullRobotReset').click(); page.locator('#confirmAccept').click()
        wait(lambda: sim()['service']['fsm'] == 0, 'reset to Zero Torque')

        # Robot: connect and arm from this page, then the manual's start-up sequence.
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
        page.wait_for_timeout(2500)
        assert sim()['pelvis_z'] > 0.7, sim()['pelvis_z']

        # Hands: connect and enable both, play a preset on each.
        for side in ('left', 'right'):
            if page.locator(f'#fullHandConnect_{side}').inner_text() == 'Disconnect':   # left over from an earlier run
                page.locator(f'#fullHandConnect_{side}').click()
                expect(page.locator(f'#fullHandConnect_{side}')).to_have_text('Connect', timeout=5000)
            page.locator(f'#fullHandConnect_{side}').click()
            expect(page.locator(f'#fullHandBadge_{side}')).to_have_text('SIMULATOR', timeout=8000)
            page.locator(f'#fullHandEnable_{side}').click()
            expect(page.locator(f'#fullHandBadge_{side}')).to_have_text('ENABLED', timeout=5000)
        page.locator('.full-preset[data-side=left][data-movement=point]').click()
        wait(lambda: api('/api/hand/status?side=left')['state'].get('angle_act', [0] * 6)[3] > 900
             and api('/api/hand/status?side=left')['state']['angle_act'][0] < 100, 'left hand pointing', 8)
        page.locator('.full-preset[data-side=left][data-movement=open]').click()

        # Hand objects over: the hand closes with the Wrap grip and keeps them.
        page.locator('[data-view=hands]').click()
        for obj, side in (('can', 'right'), ('bar', 'left')):
            page.locator('#fullGiveObject').select_option(obj); page.locator('#fullGiveSide').select_option(side)
            page.locator('#fullGive').click()
            wait(lambda: (sim()['objects']['objects'][obj].get('touching') == side
                          and not sim()['objects']['objects'][obj]['floating']), f'{obj} gripped by the {side} hand', 8)
        page.wait_for_timeout(2500)
        objects = sim()['objects']['objects']
        assert objects['can']['touching'] == 'right' and objects['bar']['touching'] == 'left', objects
        page.locator('#full').screenshot(path=str(OUTPUT / 'robot-hands-page.png'))

        # Walk forward while carrying them: hold W on this page's pad.
        start = sim()['objects']['objects']['can']['pos']
        button = page.locator('#fullDrive [data-drive=forward]')
        button.hover(); page.mouse.down(); page.wait_for_timeout(3000); page.mouse.up()
        page.wait_for_timeout(1500)
        state = sim()
        moved = ((state['objects']['objects']['can']['pos'][0] - start[0]) ** 2 + (state['objects']['objects']['can']['pos'][1] - start[1]) ** 2) ** 0.5
        assert moved > 0.2 and state['pelvis_z'] > 0.7, (moved, state['pelvis_z'])
        assert state['objects']['objects']['can']['touching'] == 'right', state['objects']['objects']['can']

        # Open the right hand: the can drops.
        page.locator('.full-preset[data-side=right][data-movement=open]').click()
        wait(lambda: sim()['objects']['objects']['can']['pos'][2] < 0.1, 'can on the floor', 6)

        # Objects: Reset scene (table, tray, cup, grab handle), add one, remove one, the table follows the robot.
        placed = lambda: {n for n, o in sim()['objects']['objects'].items() if o['placed']}
        page.locator('#fullScene').click()
        wait(lambda: sim()['objects']['table'] and placed() == {'tray', 'cup', 'handle'}, 'scene reset')
        page.locator('[data-view=table]').click()
        page.wait_for_timeout(1500)
        objects = sim()['objects']['objects']
        assert all(0.73 < objects[n]['pos'][2] < 0.8 for n in ('tray', 'cup', 'handle')), objects
        page.locator('[data-objects=\'{"action":"add","object":"cube"}\']').click()
        wait(lambda: 'cube' in placed(), 'cube added')
        expect(page.locator('#fullObjects')).to_contain_text('Cup, 8 x 10 cm: on the table')
        page.locator('#fullObjects li', has_text='5 cm cube').get_by_role('button', name='Remove').click()
        wait(lambda: 'cube' not in placed(), 'cube removed')
        page.wait_for_timeout(1000)
        page.locator('#fullView').screenshot(path=str(OUTPUT / 'robot-hands-table.png'))
        button.hover(); page.mouse.down(); page.wait_for_timeout(1500); page.mouse.up()     # walk on
        page.wait_for_timeout(1500)
        page.locator('[data-objects=\'{"action":"add","object":"table"}\']').click()
        wait(lambda: 'Table moved' in sim()['objects']['event'], 'table moved with the robot')
        page.wait_for_timeout(1500)
        objects = sim()['objects']['objects']
        assert all(0.73 < objects[n]['pos'][2] < 0.8 for n in ('tray', 'cup', 'handle')), objects
        page.locator('#fullClear').click(); wait(lambda: not sim()['objects']['table'] and not placed(), 'all removed')
        page.locator('#fullScene').click(); wait(lambda: placed() == {'tray', 'cup', 'handle'}, 'scene again')
        page.locator('#fullObjects li', has_text='Table, 0.74 m high').get_by_role('button', name='Remove').click()
        wait(lambda: not sim()['objects']['table'], 'table removed')
        page.locator('#fullClear').click(); wait(lambda: not placed(), 'cleared')

        # Leaving the page releases both hands; mobile layout fits.
        page.locator('[data-tab=operate]').click()
        wait(lambda: all(api(f'/api/hand/status?side={s}')['owner'] is None for s in ('left', 'right')), 'hands released', 4)
        page.locator('[data-tab=full]').click()
        page.set_viewport_size({'width': 390, 'height': 844}); page.wait_for_timeout(400)
        assert page.evaluate('document.documentElement.scrollWidth <= window.innerWidth'), 'Mobile layout overflow'
        page.set_viewport_size({'width': 1500, 'height': 1250})
        for side in ('left', 'right'):
            page.locator(f'#fullHandConnect_{side}').click()
        page.keyboard.press('Escape')
        assert not errors, errors
        browser.close()
        print(f'Robot + hands QA passed: start-up from the page, both hands enabled and posed, can and bar handed over '
              f'and gripped, carried {moved:.2f} m while walking, dropped on opening, scene reset / add / remove / '
              f'table moved with its objects / remove all, released on leaving, '
              f'mobile layout; no JS errors.')


if __name__ == '__main__':
    main()
