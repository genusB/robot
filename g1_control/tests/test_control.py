import json
import math
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from unittest.mock import patch

from g1_control.catalog import ACTIONS, ENTRY, FSM_NAMES, MOTION_MODES
from g1_control.controller import Controller, ControlError, DRIVE_SECONDS, LEASE_SECONDS
from g1_control.server import make_handler
from g1_control.tests.fake_sdk import FakeSDK
from g1_control.transport import parse_action_ids, validate_interface


class Clock:
    value = 100.
    def __call__(self): return self.value


def connect_robot(controller, sdk):
    """Connect in robot mode (physical checks apply) to an in-process fake motion service."""
    with patch('g1_control.controller.RobotSDK', return_value=sdk):
        controller.connect('robot', '192.168.123.222')


class ControlTests(unittest.TestCase):
    def setUp(self):
        self.clock = Clock()
        self.c = Controller(allow_robot=True, clock=self.clock)
        self.sdk = FakeSDK(fsm=500)
        connect_robot(self.c, self.sdk)
        self.checks = dict(clear=True, support=True, normal=True)

    def arm(self):
        return self.c.arm('browser-one', self.checks)['generation']

    def test_connect_only_reads(self):
        self.assertTrue(all(name in ('GetFsmId','GetActionList') for name,_ in self.sdk.calls))
        self.assertFalse(self.c.armed)

    def test_live_disabled_by_default(self):
        with self.assertRaisesRegex(ControlError, 'disabled'): Controller().connect('robot','192.168.123.200')

    def test_demo_mode_is_gone(self):
        with self.assertRaisesRegex(ControlError, 'simulator or the robot'): Controller().connect('demo')

    def test_physical_checks_required(self):
        for checks in ({}, None, dict(clear=1,support=True,normal=True)):
            with self.assertRaises(ControlError): self.c.arm('browser-one', checks)

    def test_no_drive_before_arm(self):
        with self.assertRaises(ControlError): self.c.drive('browser-one',None,1,[.1,0,0])

    def test_velocity_is_finite_duration(self):
        token=self.arm(); self.c.drive('browser-one',token,1,[.1,0,.2])
        self.assertEqual(self.sdk.calls[-1], ('SetVelocity',(.1,0,.2,DRIVE_SECONDS)))

    def test_lease_expiry_stops_and_disarms(self):
        token=self.arm(); self.c.drive('browser-one',token,1,[.1,0,0])
        self.clock.value += LEASE_SECONDS + .01; self.c.tick()
        self.assertFalse(self.c.armed)
        self.assertEqual(self.sdk.calls[-1], ('SetVelocity',(0.,0.,0.,DRIVE_SECONDS)))

    def test_old_arm_generation_cannot_move(self):
        old=self.arm(); self.c.stop(); new=self.arm()
        self.assertNotEqual(old,new)
        with self.assertRaises(ControlError): self.c.drive('browser-one',old,3,[.1,0,0])

    def test_owner_exclusive(self):
        token=self.arm()
        with self.assertRaises(ControlError): self.c.arm('browser-two',self.checks)
        with self.assertRaises(ControlError): self.c.drive('browser-two',token,1,[.1,0,0])

    def test_late_movement_cannot_override_newer_zero(self):
        token=self.arm(); self.c.drive('browser-one',token,2,[0,0,0])
        with self.assertRaisesRegex(ControlError,'Stale'): self.c.drive('browser-one',token,1,[.1,0,0])
        self.assertEqual(self.c.velocity,[0,0,0])

    def test_invalid_and_overspeed_inputs(self):
        token=self.arm()
        for values in ([math.nan,0,0],[math.inf,0,0],[True,0,0],[.3,.3,0],[0,0,.5],[0,0],['.1',0,0]):
            with self.assertRaises(ControlError): self.c.drive('browser-one',token,1,values)

    def test_sdk_failure_disarms_and_reports_error(self):
        token=self.arm(); self.sdk.fail='SetVelocity'
        with self.assertRaisesRegex(ControlError,'3104'): self.c.drive('browser-one',token,1,[.1,0,0])
        self.assertFalse(self.c.armed); self.assertFalse(self.c.connected)

    def test_stop_failure_not_reported_as_success(self):
        self.arm(); self.sdk.fail='SetVelocity'
        result=self.c.stop()
        self.assertFalse(result['stop_acknowledged']); self.assertTrue(result['error'])

    def test_protection_requires_confirmation_and_keeps_control(self):
        token=self.arm()
        with self.assertRaises(ControlError): self.c.action('browser-one',token,'damp')
        self.c.action('browser-one',token,'damp',True)
        self.assertEqual(self.sdk.calls[-2],('SetFsmId',(1,)))
        self.assertTrue(self.c.armed)            # Damping is step one of the start-up sequence.
        self.assertEqual(self.c.fsm, 1)          # Polled right after the mode switch.
        self.c.action('browser-one',token,'zero',True)
        self.assertEqual(self.c.fsm, 0)

    def test_arms_require_advertised_id(self):
        token=self.arm(); self.c.arm_ids={17}
        with self.assertRaises(ControlError): self.c.action('browser-one',token,'arm_19')
        self.c.action('browser-one',token,'arm_17')
        self.assertEqual(self.sdk.calls[-1],('ExecuteAction',(17,)))

    def test_no_arbitrary_command(self):
        token=self.arm()
        with self.assertRaises(ControlError): self.c.action('browser-one',token,'SetFsmId(999)')

    def test_primitives_preserve_rpc_return_codes(self):
        # Upstream convenience wrappers discard results; our catalog avoids them.
        forbidden={'Damp','Start','Move','StopMove','WaveHand','HighStand','LowStand','ZeroTorque','Squat2StandUp'}
        self.assertFalse(forbidden & {action.method for action in ACTIONS.values()})

    def test_arm_discovery_unknown_schema_is_disabled(self):
        self.assertEqual(parse_action_ids({'unknown':'clap'}), set())
        self.assertEqual(parse_action_ids({'actions':[{'id':17},{'action_id':19}]}),{17,19})

    def test_connection_loss_disarms(self):
        self.arm(); self.sdk.fail='GetFsmId'; self.clock.value+=1.01; self.c.tick()
        self.assertFalse(self.c.armed); self.assertFalse(self.c.connected)

    def test_interface_must_be_local_and_up(self):
        with self.assertRaises(ValueError): validate_interface('192.168.123.161')
        with patch('g1_control.transport.interfaces',return_value=[{'status':'Disconnected','addresses':[{'address':'192.168.123.200','prefix':24}]}]):
            with self.assertRaisesRegex(ValueError,'disconnected'): validate_interface('192.168.123.200')


class StartupSequenceTests(unittest.TestCase):
    """The manual's mode order: power on (Zero Torque) -> Damping -> Lock Stand -> Main Operation Control."""

    def setUp(self):
        self.c = Controller(allow_robot=True, clock=Clock())
        self.sdk = FakeSDK(fsm=0)
        connect_robot(self.c, self.sdk)
        self.token = self.c.arm('browser-one', dict(clear=True, support=True, normal=True))['generation']

    def act(self, action_id):
        return self.c.action('browser-one', self.token, action_id, True)

    def test_happy_path(self):
        for action_id, fsm in (('damp', 1), ('lock_stand', 4), ('start', 500)):
            self.assertEqual(self.act(action_id)['fsm'], fsm)
        self.c.drive('browser-one', self.token, 1, [0.2, 0, 0])
        self.assertEqual(self.sdk.velocity, [0.2, 0, 0])
        self.act('wave')
        self.assertEqual(self.sdk.calls[-1], ('SetTaskId', (0,)))

    def test_order_is_enforced_before_any_rpc(self):
        before = len(self.sdk.calls)
        with self.assertRaisesRegex(ControlError, 'entered from Lock Stand'):
            self.act('start')
        with self.assertRaisesRegex(ControlError, 'entered from Damping Mode'):
            self.act('lock_stand')
        with self.assertRaisesRegex(ControlError, 'needs Main Operation Control'):
            self.act('wave')
        self.assertFalse([c for c in self.sdk.calls[before:] if c[0] != 'GetFsmId'])
        self.assertTrue(self.c.armed)

    def test_no_walking_outside_main_operation_control(self):
        self.act('damp'); self.act('lock_stand')
        with self.assertRaisesRegex(ControlError, 'Walking needs Main Operation Control'):
            self.c.drive('browser-one', self.token, 1, [0.1, 0, 0])
        self.c.drive('browser-one', self.token, 2, [0, 0, 0])  # Zero still renews the lease.
        self.assertTrue(self.c.armed)

    def test_refusal_keeps_connection_and_control(self):
        self.sdk.fsm = 1
        self.c.fsm = 4  # Stale view of the robot: the service, not the console, refuses.
        with patch.object(self.c, '_poll'):
            with self.assertRaisesRegex(ControlError, '3205'):
                self.act('start')
        self.assertTrue(self.c.connected)
        self.assertTrue(self.c.armed)

    def test_catalog_follows_the_manual(self):
        self.assertEqual(ACTIONS['damp'].label, 'Damping Mode')
        self.assertEqual(ACTIONS['lock_stand'].args, (4,))
        self.assertEqual(ACTIONS['start'].label, 'Main Operation Control')
        self.assertEqual(ACTIONS['start'].allowed_from, tuple(sorted({4} | MOTION_MODES)))
        self.assertEqual(ENTRY[0], frozenset({1}))  # Zero Torque only from Damping
        self.assertEqual(FSM_NAMES[4], 'Lock Stand')
        for action in ACTIONS.values():
            if action.group in ('Gestures', 'Arm library', 'Gait'):
                self.assertEqual(set(action.allowed_from), set(MOTION_MODES), action.id)


class HTTPTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.c=Controller()
        cls.server=ThreadingHTTPServer(('127.0.0.1',0),make_handler(cls.c,'test-token',0))
        cls.port=cls.server.server_port
        cls.server.RequestHandlerClass=make_handler(cls.c,'test-token',cls.port)
        cls.thread=threading.Thread(target=cls.server.serve_forever,daemon=True); cls.thread.start()
        cls.base=f'http://127.0.0.1:{cls.port}'

    @classmethod
    def tearDownClass(cls):
        cls.c.disconnect(); cls.server.shutdown(); cls.server.server_close(); cls.thread.join(2)

    def post(self,path,data,token='test-token',origin=None):
        headers={'Content-Type':'application/json','X-Control-Token':token}
        if origin: headers['Origin']=origin
        request=urllib.request.Request(self.base+path,data=json.dumps(data).encode(),headers=headers)
        return urllib.request.urlopen(request,timeout=3)

    def test_assets_and_config(self):
        for path in ('/','/styles.css','/app.js','/hand.js','/api/config','/api/status','/api/hand/config','/api/hand/status'):
            with urllib.request.urlopen(self.base+path,timeout=3) as response:
                self.assertEqual(response.status,200)
                self.assertIn("frame-ancestors 'none'",response.headers['Content-Security-Policy'])
        with urllib.request.urlopen(self.base+'/api/config',timeout=3) as response:
            config=json.load(response)
        self.assertEqual(config['fsm_names']['500'],'Main Operation Control')
        self.assertEqual(config['motion_modes'],[500,501,801,802])
        with urllib.request.urlopen(self.base+'/',timeout=3) as response:
            self.assertNotIn(b'Demo',response.read())

    def test_csrf_and_origin_enforced(self):
        for token,origin in (('wrong',None),('test-token','https://evil.example')):
            with self.assertRaises(urllib.error.HTTPError) as error: self.post('/api/stop',{},token,origin)
            self.assertEqual(error.exception.code,403)

    def test_host_validation(self):
        request=urllib.request.Request(self.base+'/api/status',headers={'Host':'evil.example'})
        with self.assertRaises(urllib.error.HTTPError) as error: urllib.request.urlopen(request,timeout=3)
        self.assertEqual(error.exception.code,403)

    def test_connect_and_stop(self):
        with patch('g1_control.controller.SimulatorSDK', return_value=FakeSDK()):
            with self.post('/api/connect',{'mode':'sim','address':'127.0.0.1'}) as response:
                snapshot=json.load(response)
        self.assertTrue(snapshot['connected']); self.assertEqual(snapshot['fsm_name'],'Zero Torque Mode')
        with self.post('/api/stop',{}) as response:
            self.assertTrue(json.load(response)['stop_acknowledged'])


if __name__=='__main__': unittest.main()
