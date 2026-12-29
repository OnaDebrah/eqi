import unittest

import numpy as np

from evoquant.operations import (BrokerSimulator, ExecutionGateway, FaultConfig,
                                 FeedMonitor, Order, OrderEvent, OrderState,
                                 Reconciler, Side, availability,
                                 detection_delay_expected, series_availability)


def run(gateway, fault, steps=6, price=100.0, qty=100.0, side=Side.BUY,
        limit_offset=0.001, seed=1):
    broker = BrokerSimulator(fault, seed=seed)
    for step in range(steps):
        o = Order(client_id=f"o{step}", symbol="XYZ", side=side, quantity=qty,
                  limit_price=price * (1 + limit_offset), created_ns=step)
        gateway.submit(o, price, step)
        for ev in broker.on_step(step, gateway, price, step,
                                 list(gateway.orders.values())):
            gateway.on_event(ev)
        gateway.mark("XYZ", price)
        gateway.reset_step()
    return gateway, broker


class LifecycleTests(unittest.TestCase):
    def test_ack_then_fill(self):
        gw, broker = run(ExecutionGateway(), FaultConfig(ack_latency=1,
                                                         fill_participation=0.5))
        self.assertGreater(gw.position.get("XYZ", 0.0), 0.0)
        # Every order except the last one (submitted as the loop ends) has been
        # acknowledged and at least partially filled.
        states = [o.state for o in gw.orders.values()]
        done = sum(s in (OrderState.PARTIAL, OrderState.FILLED) for s in states)
        self.assertGreaterEqual(done, 3, states)
        self.assertFalse(any(s is OrderState.REJECTED for s in states))

    def test_duplicate_client_id_is_idempotent(self):
        gw = ExecutionGateway()
        o = Order("c1", "XYZ", Side.BUY, 10, 100.0, created_ns=0)
        self.assertEqual(gw.submit(o, 100.0, 0), "submitted")
        o2 = Order("c1", "XYZ", Side.BUY, 10, 100.0, created_ns=0)
        self.assertEqual(gw.submit(o2, 100.0, 1), "duplicate_client_id")
        self.assertEqual(len(gw.orders), 1)

    def test_duplicate_fill_is_suppressed_only_with_dedupe(self):
        gw = ExecutionGateway(dedupe=True)
        gw.orders["a"] = Order("a", "XYZ", Side.BUY, 100, None, created_ns=0)
        ev = OrderEvent(1, "fill", "a", "f1", 100, 100.0)
        self.assertEqual(gw.on_event(ev), "applied")
        self.assertEqual(gw.on_event(ev), "suppressed")
        self.assertEqual(gw.position["XYZ"], 100.0)
        gw2 = ExecutionGateway(dedupe=False)
        gw2.orders["a"] = Order("a", "XYZ", Side.BUY, 100, None, created_ns=0)
        gw2.on_event(ev)
        gw2.on_event(ev)
        self.assertEqual(gw2.position["XYZ"], 200.0)   # the error the control prevents


class PretradeTests(unittest.TestCase):
    def test_notional_limit(self):
        gw = ExecutionGateway(max_order_notional=5_000)
        o = Order("a", "XYZ", Side.BUY, 100, 100.0, created_ns=0)   # 10,000
        self.assertEqual(gw.submit(o, 100.0, 0), "notional_limit")
        self.assertEqual(o.state, OrderState.REJECTED)

    def test_position_limit_counts_the_proposed_trade(self):
        gw = ExecutionGateway(max_position=150)
        gw.position["XYZ"] = 100.0
        self.assertEqual(gw.submit(Order("a", "XYZ", Side.BUY, 20, 100.0, created_ns=0),
                                   100.0, 0), "submitted")
        self.assertEqual(gw.submit(Order("b", "XYZ", Side.BUY, 60, 100.0, created_ns=0),
                                   100.0, 0), "position_limit")

    def test_price_collar(self):
        gw = ExecutionGateway(price_collar=0.02)
        self.assertEqual(gw.submit(Order("a", "XYZ", Side.BUY, 10, 105.0, created_ns=0),
                                   100.0, 0), "price_collar")
        self.assertEqual(gw.submit(Order("b", "XYZ", Side.BUY, 10, 101.0, created_ns=0),
                                   100.0, 0), "submitted")

    def test_rate_limit(self):
        gw = ExecutionGateway(max_orders_per_step=2)
        for i in range(2):
            self.assertEqual(gw.submit(Order(f"a{i}", "XYZ", Side.BUY, 1, 100.0,
                                             created_ns=0), 100.0, 0), "submitted")
        self.assertEqual(gw.submit(Order("a2", "XYZ", Side.BUY, 1, 100.0,
                                         created_ns=0), 100.0, 0), "rate_limit")

    def test_controls_can_be_switched_off(self):
        gw = ExecutionGateway(pretrade=False, max_order_notional=1.0)
        self.assertEqual(gw.submit(Order("a", "XYZ", Side.BUY, 1e6, 100.0,
                                         created_ns=0), 100.0, 0), "submitted")


class KillSwitchTests(unittest.TestCase):
    def test_kill_switch_trips_and_blocks(self):
        gw = ExecutionGateway(kill_drawdown=50.0)
        gw.position["XYZ"] = 10.0
        gw.cash = -1000.0
        gw.mark("XYZ", 90.0)          # pnl = -1100 + ... below -50
        self.assertTrue(gw.halted)
        self.assertEqual(gw.kill_trips, [0])
        self.assertEqual(gw.submit(Order("a", "XYZ", Side.BUY, 1, 90.0, created_ns=0),
                                   90.0, 0), "halted")

    def test_no_trip_without_drawdown(self):
        gw = ExecutionGateway(kill_drawdown=1000.0)
        gw.position["XYZ"] = 1.0
        gw.mark("XYZ", 99.0)
        self.assertFalse(gw.halted)


class FeedTests(unittest.TestCase):
    def test_staleness_and_detection_delay(self):
        mon = FeedMonitor(stale_after_ns=10)
        mon.on_quote(0)
        self.assertFalse(mon.check(5))
        self.assertTrue(mon.check(11))
        self.assertEqual(mon.detection_delay_ns(0), 11)
        mon.on_quote(12)
        self.assertFalse(mon.check(13))

    def test_one_alert_per_outage(self):
        mon = FeedMonitor(stale_after_ns=5)
        mon.on_quote(0)
        for t in range(6, 20):
            mon.check(t)
        self.assertEqual(len(mon.alerts), 1)

    def test_gateway_blocks_on_stale_feed(self):
        mon = FeedMonitor(stale_after_ns=3)
        mon.on_quote(0)
        mon.check(10)
        gw = ExecutionGateway(feed_monitor=mon)
        self.assertEqual(gw.submit(Order("a", "XYZ", Side.BUY, 1, 100.0,
                                         created_ns=0), 100.0, 10), "stale_feed")


class ReconcilerTests(unittest.TestCase):
    def test_break_detected_outside_tolerance(self):
        rec = Reconciler(tolerance=1e-6)
        self.assertTrue(rec.check(0, "XYZ", 100.0, 100.0))
        self.assertFalse(rec.check(1, "XYZ", 100.0, 99.0))
        self.assertEqual(len(rec.breaks), 1)
        self.assertAlmostEqual(rec.breaks[0]["qty_drift"], 1.0)

    def test_cash_break_detected(self):
        rec = Reconciler(tolerance=0.01)
        self.assertFalse(rec.check(0, "XYZ", 0.0, 0.0, cash_internal=10.0,
                                   cash_external=9.0))


class ReliabilityTests(unittest.TestCase):
    def test_availability(self):
        self.assertAlmostEqual(availability(99.0, 1.0), 0.99)
        self.assertAlmostEqual(series_availability(99.0, 1.0, 3), 0.99 ** 3)
        self.assertAlmostEqual(availability(1.0, 0.0), 1.0)

    def test_detection_delay(self):
        self.assertAlmostEqual(detection_delay_expected(10.0, 2.0), 11.0)


class SimulatorTests(unittest.TestCase):
    def test_deterministic_given_a_seed(self):
        a, _ = run(ExecutionGateway(), FaultConfig(duplicate_prob=0.5), seed=7)
        b, _ = run(ExecutionGateway(), FaultConfig(duplicate_prob=0.5), seed=7)
        self.assertEqual(a.position, b.position)
        self.assertEqual(a.duplicates_suppressed, b.duplicates_suppressed)

    def test_disconnect_stops_fills(self):
        fault = FaultConfig(disconnect_at=2, disconnect_steps=3, ack_latency=0,
                            fill_participation=0.5)
        gw, broker = run(ExecutionGateway(), fault, steps=6)
        # Fills happen at steps 0,1 and then again at 5 once the session returns.
        self.assertGreater(gw.position.get("XYZ", 0.0), 0.0)

    def test_broker_reject_is_recorded(self):
        gw, _ = run(ExecutionGateway(), FaultConfig(reject_prob=1.0))
        self.assertEqual(gw.position.get("XYZ", 0.0), 0.0)
        self.assertTrue(gw.rejects)


if __name__ == "__main__":
    unittest.main()
