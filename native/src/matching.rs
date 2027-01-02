//! Persistent, market-local matching kernel. No Python objects in book state.

use std::collections::{BTreeMap, HashMap, HashSet};

use pyo3::exceptions::{PyOverflowError, PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyBool;

use super::{exact_tuple, identifier, signed};

// Only Order.price (already quantized by Python Price) is encoded in cents.
// Midpoint, accounting and other Decimal arithmetic remain in Python.
type OrderWire = (
    i64,
    i64,
    i64,
    i64,
    Option<i64>,
    i64,
    i64,
    i64,
    i64,
    i64,
    Option<i64>,
    Option<i64>,
);
// Response v2: orders already entered through the validated 12-field
// ingress wire. Only identities and changing fields cross back to Python.
// Fill: arrival ID, resting ID, quantity, execution cents, two child IDs.
type FillWire = (i64, i64, i64, i64, Option<i64>, Option<i64>);
// Clear: ID, quantity, execution cents, arrival/waited flag, counterparty ID.
type LegWire = (i64, i64, i64, bool, i64);
// Keep final resting identity and quantity as an independent replay check.
type RestingWire = (i64, i64);
type InsertReply = (Vec<FillWire>, Option<RestingWire>, i64);
// The clear is absent in discrete mode, not merely an empty clear.
type BatchInsertReply = (InsertReply, Option<Vec<LegWire>>);
type Key = (i64, i64);

// Wire invariants mirror the existing MarketChildIds layout. Rust checks
// the range provided by Python; it never creates another allocator.
const CHILD_FLAG: i64 = 1_i64 << 62;
const CHILD_CAPACITY: i64 = 1_i64 << 42;
const MAX_MARKET_ID: i64 = (1_i64 << 20) - 1;

#[derive(Clone, Debug)]
struct Order {
    asset: i64,
    agent: i64,
    id: i64,
    root: i64,
    parent: Option<i64>,
    side: i64,
    quantity: i64,
    cents: i64,
    day: i64,
    tick: i64,
    expiry: Option<i64>,
    seq: Option<i64>,
}

impl Order {
    fn decode(value: Bound<'_, PyAny>) -> PyResult<Self> {
        let row = exact_tuple(value, "matching order")?;
        if row.len() != 12 {
            return Err(PyValueError::new_err("matching order requires 12 fields"));
        }
        let optional_id = |index| -> PyResult<Option<i64>> {
            let item = row.get_item(index)?;
            if item.is_none() {
                Ok(None)
            } else {
                identifier(&item).map(Some)
            }
        };
        let order = Self {
            asset: identifier(&row.get_item(0)?)?,
            agent: identifier(&row.get_item(1)?)?,
            id: identifier(&row.get_item(2)?)?,
            root: identifier(&row.get_item(3)?)?,
            parent: optional_id(4)?,
            side: signed(&row.get_item(5)?, "order side")?,
            quantity: signed(&row.get_item(6)?, "quantity")?,
            cents: signed(&row.get_item(7)?, "price cents")?,
            day: identifier(&row.get_item(8)?)?,
            tick: identifier(&row.get_item(9)?)?,
            expiry: optional_id(10)?,
            seq: optional_id(11)?,
        };
        if !matches!(order.side, -1 | 1)
            || order.quantity <= 0
            || !(1..=10_000_000_000).contains(&order.cents)
            || order.seq == Some(0)
            || order.root >= CHILD_FLAG
            || (order.parent.is_none() && order.id != order.root)
            || order
                .parent
                .is_some_and(|parent| parent == order.id || order.root == order.id)
        {
            return Err(PyValueError::new_err("invalid matching order"));
        }
        Ok(order)
    }

    fn wire(&self) -> OrderWire {
        (
            self.asset,
            self.agent,
            self.id,
            self.root,
            self.parent,
            self.side,
            self.quantity,
            self.cents,
            self.day,
            self.tick,
            self.expiry,
            self.seq,
        )
    }

    fn resting_key(&self) -> Key {
        (-self.side * self.cents, self.id)
    }

    fn crosses(&self, resting: &Self) -> bool {
        if self.side == 1 {
            self.cents >= resting.cents
        } else {
            self.cents <= resting.cents
        }
    }

    fn split(&mut self, quantity: i64, ids: &mut ChildRange) -> PyResult<Option<Self>> {
        if self.quantity == quantity {
            return Ok(None);
        }
        let mut remainder = self.clone();
        remainder.id = ids.next_id()?;
        remainder.parent = Some(self.id);
        remainder.quantity -= quantity;
        self.quantity = quantity;
        Ok(Some(remainder))
    }
}

// Borrow the existing Python market allocator's namespace and cursor for one
// insertion. Return the advanced cursor; never own a second persistent counter.
struct ChildRange {
    base: i64,
    next: i64,
    capacity: i64,
}

impl ChildRange {
    fn new(market: i64, base: i64, next: i64, capacity: i64) -> PyResult<Self> {
        if capacity != CHILD_CAPACITY
            || base != (CHILD_FLAG | (market * CHILD_CAPACITY))
            || next < 0
            || next > capacity
            || base.checked_add(capacity - 1).is_none()
        {
            return Err(PyValueError::new_err("invalid market child range"));
        }
        Ok(Self {
            base,
            next,
            capacity,
        })
    }

    fn next_id(&mut self) -> PyResult<i64> {
        if self.next >= self.capacity {
            return Err(PyOverflowError::new_err(
                "market child-order capacity exhausted",
            ));
        }
        let id = self.base + self.next;
        self.next += 1;
        Ok(id)
    }
}

#[derive(Default)]
struct RestingSide {
    orders: BTreeMap<Key, Order>,
    keys: HashMap<i64, Key>,
}

impl RestingSide {
    fn add(&mut self, order: Order) {
        let key = order.resting_key();
        self.keys.insert(order.id, key);
        self.orders.insert(key, order);
    }

    fn remove(&mut self, id: i64) -> Option<Order> {
        self.keys
            .remove(&id)
            .and_then(|key| self.orders.remove(&key))
    }

    fn best(&self) -> Option<i64> {
        self.orders.first_key_value().map(|(_, order)| order.cents)
    }

    fn at_volume(&self, volume: i64) -> Option<i64> {
        let mut remaining = i128::from(volume);
        for order in self.orders.values() {
            remaining -= i128::from(order.quantity);
            if remaining <= 0 {
                return Some(order.cents);
            }
        }
        None
    }
}

struct Fill {
    arrived: Order,
    waited: Order,
    price: i64,
    arrival_remainder: Option<Order>,
    resting_remainder: Option<Order>,
}

impl Fill {
    fn wire(&self) -> FillWire {
        (
            self.arrived.id,
            self.waited.id,
            self.arrived.quantity,
            self.price,
            self.arrival_remainder.as_ref().map(|order| order.id),
            self.resting_remainder.as_ref().map(|order| order.id),
        )
    }
}

struct Leg {
    order: Order,
    price: i64,
    arrived: bool,
    matched_with: i64,
}

impl Leg {
    fn key(&self) -> Key {
        // The matched queues use the opposite heap orientation from resting.
        (self.order.side * self.order.cents, self.order.id)
    }

    fn wire(self) -> LegWire {
        (
            self.order.id,
            self.order.quantity,
            self.price,
            self.arrived,
            self.matched_with,
        )
    }
}

#[derive(Default)]
struct MatchedSide {
    heap: Vec<Leg>,
}

impl MatchedSide {
    fn push(&mut self, leg: Leg) {
        // CPython heapq.heappush layout, not a sorted traversal and not
        // std::BinaryHeap's unspecified backing array ordering.
        self.heap.push(leg);
        let mut index = self.heap.len() - 1;
        while index > 0 {
            let parent = (index - 1) / 2;
            if self.heap[index].key() >= self.heap[parent].key() {
                break;
            }
            self.heap.swap(index, parent);
            index = parent;
        }
    }
}

#[pyclass(module = "daedalus_native")]
pub(crate) struct NativeBook {
    market: i64,
    buys: RestingSide,
    sells: RestingSide,
    buy_matched: MatchedSide,
    sell_matched: MatchedSide,
    matched_ids: HashSet<i64>,
    failed: bool,
}

impl NativeBook {
    fn require_ready(&self) -> PyResult<()> {
        if self.failed {
            return Err(PyRuntimeError::new_err(
                "native batch failed; discard the book",
            ));
        }
        Ok(())
    }

    fn side(&self, side: i64) -> &RestingSide {
        if side == 1 {
            &self.buys
        } else {
            &self.sells
        }
    }

    fn side_mut(&mut self, side: i64) -> &mut RestingSide {
        if side == 1 {
            &mut self.buys
        } else {
            &mut self.sells
        }
    }

    fn contains(&self, id: i64) -> bool {
        self.buys.keys.contains_key(&id)
            || self.sells.keys.contains_key(&id)
            || self.matched_ids.contains(&id)
    }

    fn add_leg(&mut self, order: Order, price: i64, arrived: bool, matched_with: i64) {
        self.matched_ids.insert(order.id);
        let side = if order.side == 1 {
            &mut self.buy_matched
        } else {
            &mut self.sell_matched
        };
        side.push(Leg {
            order,
            price,
            arrived,
            matched_with,
        });
    }

    fn check_remainder(&self, order: &Order, root_arrival: i64) -> PyResult<()> {
        if order.id == root_arrival || self.contains(order.id) {
            return Err(PyValueError::new_err("allocated child ID already in book"));
        }
        Ok(())
    }

    fn insert_order(&mut self, incoming: Order, ids: &mut ChildRange) -> PyResult<InsertReply> {
        if incoming.asset != self.market || self.contains(incoming.id) {
            return Err(PyValueError::new_err("foreign or duplicate matching order"));
        }
        let arrival_id = incoming.id;
        let opposite = -incoming.side;
        let mut remaining = Some(incoming);
        let mut fills = Vec::new();

        // Plan against immutable resting state first. Width/ID errors cannot
        // leave half of a multi-price sweep applied. No whole-book clone.
        for resting in self.side(opposite).orders.values() {
            let Some(mut arrived) = remaining.take() else {
                break;
            };
            if !arrived.crosses(resting) {
                remaining = Some(arrived);
                break;
            }
            let mut waited = resting.clone();
            let price = waited.cents;
            let quantity = arrived.quantity.min(waited.quantity);
            // Allocation order is part of the economic replay contract.
            let arrival_remainder = arrived.split(quantity, ids)?;
            let resting_remainder = waited.split(quantity, ids)?;
            for remainder in [&arrival_remainder, &resting_remainder]
                .into_iter()
                .flatten()
            {
                self.check_remainder(remainder, arrival_id)?;
            }
            remaining = arrival_remainder.clone();
            fills.push(Fill {
                arrived,
                waited,
                price,
                arrival_remainder,
                resting_remainder,
            });
        }

        // All planned insertions are now checked. Apply in exchange order.
        let output = fills.iter().map(Fill::wire).collect();
        for fill in fills {
            self.side_mut(fill.waited.side).remove(fill.waited.id);
            if let Some(remainder) = fill.resting_remainder {
                self.side_mut(remainder.side).add(remainder);
            }
            let arrived_id = fill.arrived.id;
            let waited_id = fill.waited.id;
            self.add_leg(fill.arrived, fill.price, true, waited_id);
            self.add_leg(fill.waited, fill.price, false, arrived_id);
        }
        let resting = remaining.as_ref().map(|order| (order.id, order.quantity));
        if let Some(order) = remaining {
            self.side_mut(order.side).add(order);
        }
        Ok((output, resting, ids.next))
    }

    fn clear_legs(&mut self) -> Vec<LegWire> {
        self.matched_ids.clear();
        // Settlement legs must have precisely the reference heap-array order.
        std::mem::take(&mut self.buy_matched.heap)
            .into_iter()
            .chain(std::mem::take(&mut self.sell_matched.heap))
            .map(Leg::wire)
            .collect()
    }
}

#[pymethods]
impl NativeBook {
    #[new]
    fn new(market: Bound<'_, PyAny>) -> PyResult<Self> {
        let market = identifier(&market)?;
        if market > MAX_MARKET_ID {
            return Err(PyValueError::new_err("invalid market ID"));
        }
        Ok(Self {
            market,
            buys: RestingSide::default(),
            sells: RestingSide::default(),
            buy_matched: MatchedSide::default(),
            sell_matched: MatchedSide::default(),
            matched_ids: HashSet::new(),
            failed: false,
        })
    }

    fn insert(
        &mut self,
        wire: Bound<'_, PyAny>,
        child_base: Bound<'_, PyAny>,
        next_sequence: Bound<'_, PyAny>,
        capacity: Bound<'_, PyAny>,
    ) -> PyResult<InsertReply> {
        self.require_ready()?;
        let incoming = Order::decode(wire)?;
        let mut ids = ChildRange::new(
            self.market,
            identifier(&child_base)?,
            identifier(&next_sequence)?,
            identifier(&capacity)?,
        )?;
        self.insert_order(incoming, &mut ids)
    }

    /// Insert consecutive arrivals in sealed order. Commands are handled by
    /// Python between runs. Clear every arrival in continuous mode, never
    /// between arrivals in discrete mode.
    fn insert_many(
        &mut self,
        wires: Bound<'_, PyAny>,
        child_base: Bound<'_, PyAny>,
        next_sequence: Bound<'_, PyAny>,
        capacity: Bound<'_, PyAny>,
        clear_each: Bound<'_, PyAny>,
    ) -> PyResult<Vec<BatchInsertReply>> {
        self.require_ready()?;
        if !clear_each.is_exact_instance_of::<PyBool>() {
            return Err(PyTypeError::new_err("clear_each must be an exact bool"));
        }
        let clear_each: bool = clear_each.extract()?;
        let mut ids = ChildRange::new(
            self.market,
            identifier(&child_base)?,
            identifier(&next_sequence)?,
            identifier(&capacity)?,
        )?;
        // Decode the entire input before any mutation. A malformed later
        // wire cannot cause an earlier arrival to enter the book.
        let incoming: Vec<Order> = exact_tuple(wires, "matching arrival run")?
            .iter()
            .map(Order::decode)
            .collect::<PyResult<_>>()?;
        if incoming.iter().any(|order| order.asset != self.market) {
            return Err(PyValueError::new_err("foreign matching arrival"));
        }

        let mut replies = Vec::with_capacity(incoming.len());
        for order in incoming {
            let reply = match self.insert_order(order, &mut ids) {
                Ok(reply) => reply,
                Err(error) => {
                    // Each insert is planned before committing. Earlier
                    // arrivals in this run may already have committed; no
                    // whole-book clone or unsafe retry is attempted.
                    if !replies.is_empty() {
                        self.failed = true;
                    }
                    return Err(error);
                }
            };
            let legs = clear_each.then(|| self.clear_legs());
            replies.push((reply, legs));
        }
        Ok(replies)
    }

    fn remove(&mut self, id: Bound<'_, PyAny>) -> PyResult<Option<OrderWire>> {
        self.require_ready()?;
        let id = identifier(&id)?;
        if self.matched_ids.contains(&id) {
            return Err(PyValueError::new_err("cannot cancel a matched leg"));
        }
        Ok(self
            .buys
            .remove(id)
            .or_else(|| self.sells.remove(id))
            .as_ref()
            .map(Order::wire))
    }

    fn clear(&mut self) -> PyResult<Vec<LegWire>> {
        self.require_ready()?;
        Ok(self.clear_legs())
    }

    fn best_bid(&self) -> PyResult<Option<i64>> {
        self.require_ready()?;
        Ok(self.buys.best())
    }
    fn best_ask(&self) -> PyResult<Option<i64>> {
        self.require_ready()?;
        Ok(self.sells.best())
    }

    fn at_volume(&self, side: Bound<'_, PyAny>, volume: Bound<'_, PyAny>) -> PyResult<Option<i64>> {
        self.require_ready()?;
        let side = signed(&side, "depth side")?;
        let volume = signed(&volume, "depth volume")?;
        if !matches!(side, -1 | 1) || volume <= 0 {
            return Err(PyValueError::new_err("invalid depth query"));
        }
        Ok(self.side(side).at_volume(volume))
    }

    fn resting_count(&self) -> PyResult<usize> {
        self.require_ready()?;
        Ok(self.buys.orders.len() + self.sells.orders.len())
    }
}
