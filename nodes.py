"""
Packet, Event, and node classes for the edge-to-cloud pipeline simulation.
"""

from dataclasses import dataclass, field
from typing import List, Optional, Tuple
import numpy as np

SEED = 3

@dataclass
class Packet:
    """A packet moving through the network."""
    packet_id: int
    current_node_id: int
    system_arrival_time: float 
    node_arrival_time: float = 0.0 
    node_service_start_time: float = 0.0 
    is_suspect: bool = False 
    next_node_id: Optional[int] = None
    block_start_time: float = 0.0


@dataclass(order=True)
class Event:
    """An ARRIVAL or DEPARTURE event, ordered by time then sequence_id."""
    timestamp: float
    sequence_id: int
    event_type: str = field(compare=False)  # ARRIVAL or DEPARTURE
    packet: object = field(compare=False)

class BaseNode:
    """Base node: FIFO queue, servers, and stats accumulators."""

    def __init__(
        self,
        node_id: int,
        name: str,
        num_servers: int,
        completed_packets: int = 0,
        rng: Optional[np.random.Generator] = None,
        capacity: Optional[float] = float("inf"),
        upstream_nodes: Optional[List[int]] = None,
    ):
        self.node_id = node_id
        self.name = name
        self.num_servers = num_servers
        self.completed_packets = completed_packets
        self.rng = rng if rng is not None else np.random.default_rng(seed=SEED+node_id*100)
        self.capacity = capacity 
        self.latencies = [] 
        self.queue_wait_times = [] 
        self.upstream_nodes = upstream_nodes if upstream_nodes is not None else [] # nodes that can be blocked by this one

        # State
        self.busy_servers: int = 0
        self.blocked_servers: int = 0  # servers holding a packet for a full downstream node
        self.queue: List[Packet] = []

        self.blocked_packets: List[Packet] = []  # upstream packets waiting to enter
        self.transfer_attempts: int = 0
        self.blocked_attempts: int = 0
        self.blocked_times: List[float] = []
        self.area_blocked_servers: float = 0.0

        self.area_num_in_queue: float = 0.0
        self.area_num_in_system: float = 0.0
        self.area_busy_servers: float = 0.0

    @property
    def num_in_system(self) -> int:
        return len(self.queue) + self.busy_servers + self.blocked_servers

    def has_free_server(self) -> bool:
        return self.busy_servers + self.blocked_servers < self.num_servers

    def is_full(self) -> bool:
        return self.num_in_system >= self.capacity

    def sample_service_time(self) -> float:
        """Service time in ms. Set by each node."""
        raise NotImplementedError("Subclasses must implement sample_service_time().")

    def select_next_node(self, packet: Packet) -> int:
        """Next node ID. Set by each node."""
        raise NotImplementedError("Subclasses must implement select_next_node().")


class Node1(BaseNode):
    """
    Node 1: Ingress Edge Router (G/G/3)
    Arrivals: NHPP. Service: Log-Normal (mean 4.0, std 1.2 ms). Next: Node 2.
    """

    def __init__(
        self,
        num_servers: int = 3,
        mean_ms: float = 4.0,
        std_ms: float = 1.2,
        rng: Optional[np.random.Generator] = None,
        arrival_rng: Optional[np.random.Generator] = None,
        low_rate: float = 0.5,       # packets/ms, off-peak
        peak_rate: float = 0.8,      # packets/ms, top of the peak
        peak_start: float = 0.0,     # ms, set to warm-up length
        peak_length: float = 48000.0,
    ):
        super().__init__(node_id=1, name="Node 1: Ingress Edge Router", num_servers=num_servers, rng=rng)
        self.mean_ms = mean_ms
        self.std_ms = std_ms
        self.arrival_rng = arrival_rng if arrival_rng is not None else np.random.default_rng(seed=SEED+1)

        # Convert mean/std to the normal's parameters
        variance = self.std_ms ** 2
        self.sigma_normal = float(np.sqrt(np.log(1.0 + variance / (self.mean_ms ** 2))))
        self.mu_normal = float(np.log(self.mean_ms) - 0.5 * (self.sigma_normal ** 2))

        self.low_rate = low_rate
        self.peak_rate = peak_rate
        self.peak_start = peak_start
        self.peak_length = peak_length
        self.lambda_max = max(low_rate, peak_rate)

    def sample_arrival_time(self, current_time_ms: float) -> float:
        """Next arrival time via thinning (NHPP)."""
        t = current_time_ms
        while True:

            u1 = self.arrival_rng.uniform(0.0, 1.0)
            t += -np.log(1.0 - u1) / self.lambda_max

            rate = self.arrival_rate(t)
            u2 = self.arrival_rng.uniform(0.0, 1.0)
            if u2 <= (rate / self.lambda_max):
                return t
            
    def arrival_rate(self, t: float) -> float:
        """Half-sine peak: low -> peak -> low over peak_length."""
        x = (t - self.peak_start) / self.peak_length
        if 0.0 <= x <= 1.0:
            return self.low_rate + (self.peak_rate - self.low_rate) * float(np.sin(np.pi * x))
        return self.low_rate
    
    def sample_service_time(self) -> float:
        service_time = self.rng.lognormal(mean=self.mu_normal, sigma=self.sigma_normal)
        return float(service_time)

    def select_next_node(self, packet: Packet) -> int:
        return 2


class Node2(BaseNode):
    """
    Node 2: DPI & Firewall (M/M/2)
    Service: Exponential (rate 0.5/ms, mean 2 ms). Next: Node 3 (90%) or Node 6 (10%).
    """

    def __init__(
        self,
        num_servers: int = 2,
        service_rate_per_ms: float = 0.5,
        clean_prob: float = 0.90,
        rng: Optional[np.random.Generator] = None,
        routing_rng: Optional[np.random.Generator] = None,
    ):
        super().__init__(node_id=2, name="Node 2: DPI & Firewall", num_servers=num_servers, rng=rng)
        self.service_rate_per_ms = service_rate_per_ms
        self.mean_service_ms = 1.0 / service_rate_per_ms
        self.clean_prob = clean_prob
        self.routing_rng = routing_rng if routing_rng is not None else np.random.default_rng(seed=SEED+2)

    def sample_service_time(self) -> float:
        u = self.rng.uniform(0.0, 1.0)
        return float(-self.mean_service_ms * np.log(1.0 - u))

    def select_next_node(self, packet: Packet) -> int:
        if self.routing_rng.uniform(0.0, 1.0) < self.clean_prob:
            packet.is_suspect = False
            return 3
        else:
            packet.is_suspect = True
            return 6


class Node3(BaseNode):
    """
    Node 3: Central Load Balancer (M/G/4/15)
    Service: Triangular (1, 2, 4 ms), inverse transform. Next: Node 4 (60%) or Node 5 (40%).
    """

    def __init__(
        self,
        num_servers: int = 4,
        capacity: int = 15,
        left_ms: float = 1.0,
        mode_ms: float = 2.0,
        right_ms: float = 4.0,
        cluster_a_prob: float = 0.60,
        rng: Optional[np.random.Generator] = None,
        routing_rng: Optional[np.random.Generator] = None,
        upstream_nodes: Optional[List[int]] = [2]
    ):
        super().__init__(
            node_id=3,
            name="Node 3: Central Load Balancer",
            num_servers=num_servers,
            rng=rng,
            capacity=capacity,
            upstream_nodes=upstream_nodes
        )
        self.left_ms = left_ms
        self.mode_ms = mode_ms
        self.right_ms = right_ms
        self.cluster_a_prob = cluster_a_prob
        self.routing_rng = routing_rng if routing_rng is not None else np.random.default_rng(seed=SEED+3)

    def sample_service_time(self) -> float:
        a, c, b = self.left_ms, self.mode_ms, self.right_ms
        u = self.rng.uniform(0.0, 1.0)
        split_point = (c - a) / (b - a)
        if u <= split_point:
            return float(a + np.sqrt(u * (b - a) * (c - a)))
        else:
            return float(b - np.sqrt((1.0 - u) * (b - a) * (b - c)))

    def select_next_node(self, packet: Packet) -> int:
        if self.routing_rng.uniform(0.0, 1.0) < self.cluster_a_prob:
            return 4
        else:
            return 5

class Node4(BaseNode):
    """
    Node 4: Cluster A (G/G/5)
    Service: Weibull (shape 1.5, scale 6 ms). Next: Node 7.
    """

    def __init__(
        self,
        num_servers: int = 5,
        service_shape: float = 1.5,
        service_scale: float = 6.0,
        rng: Optional[np.random.Generator] = None,
        routing_rng: Optional[np.random.Generator] = None,
    ):
        super().__init__(node_id=4, name="Node 4: Cluster A", num_servers=num_servers, rng=rng)
        self.service_shape = service_shape
        self.service_scale = service_scale
        self.routing_rng = routing_rng if routing_rng is not None else np.random.default_rng(seed=SEED+4)

    def sample_service_time(self) -> float:
        u = self.rng.uniform(0.0, 1.0)
        return float(self.service_scale * (-np.log(1.0 - u)) ** (1.0 / self.service_shape))

    def select_next_node(self, packet: Packet) -> int:
        return 7

class Node5(BaseNode):
    """
    Node 5: Cluster B (G/G/3)
    Service: Erlang (k = 3, mean 8 ms). Next: Node 7.
    """

    def __init__(
        self,
        num_servers: int = 3,
        service_shape: float = 3,
        service_mean: float = 8.0,
        rng: Optional[np.random.Generator] = None,
        routing_rng: Optional[np.random.Generator] = None,
    ):
        super().__init__(node_id=5, name="Node 5: Cluster B", num_servers=num_servers, rng=rng)
        self.service_shape = service_shape
        self.service_mean = service_mean
        self.routing_rng = routing_rng if routing_rng is not None else np.random.default_rng(seed=SEED+5)

    def sample_service_time(self) -> float:
        temp_sum = 0.0
        for _ in range(self.service_shape):
            u = self.rng.uniform(0.0, 1.0)
            temp_sum += np.log(1.0 - u)
        return float(-(self.service_mean / self.service_shape) * temp_sum)

    def select_next_node(self, packet: Packet) -> int:
        return 7

class Node6(BaseNode):
    """
    Node 6: Security Quarantine (M/G/1)
    Service: Gamma (shape 2, scale 5 ms). Next: Node 7.
    """

    def __init__(
        self,
        num_servers: int = 1,
        service_shape: float = 2.0,
        service_scale: float = 5.0,
        rng: Optional[np.random.Generator] = None,
        routing_rng: Optional[np.random.Generator] = None,
    ):
        super().__init__(node_id=5, name="Node  6:  Security Quarantine & Threat Analysis", num_servers=num_servers, rng=rng)
        self.service_shape = service_shape
        self.service_scale = service_scale
        self.routing_rng = routing_rng if routing_rng is not None else np.random.default_rng(seed=SEED+6)

    def sample_service_time(self) -> float:
        u1 = self.rng.uniform(0.0, 1.0)
        u2 = self.rng.uniform(0.0, 1.0)

        return float(-self.service_scale*(np.log(1-u1)+np.log(1-u2)))

    def select_next_node(self, packet: Packet) -> int:
        return 7

class Node7(BaseNode):
    """
    Node 7: Database Ingestion (G/G/4)
    Service: Uniform (2, 5 ms). Next: Node 8.
    """

    def __init__(
        self,
        num_servers: int = 4,
        a: float = 2.0,
        b: float = 5.0,
        rng: Optional[np.random.Generator] = None,
        routing_rng: Optional[np.random.Generator] = None,
    ):
        super().__init__(node_id=7, name="Node 7: Database Ingestion", num_servers=num_servers, rng=rng)
        self.a = a
        self.b = b
        self.routing_rng = routing_rng if routing_rng is not None else np.random.default_rng(seed=SEED+7)

    def sample_service_time(self) -> float:
        return float(self.a + (self.b-self.a)*self.rng.uniform(0.0, 1.0))

    def select_next_node(self, packet: Packet) -> int:
        return 8

class Node8(BaseNode):
    """Node 8: Sink."""

    def __init__(self):
        super().__init__(node_id=8, name="Node 8 : Sink", num_servers=0)

    def sample_service_time(self) -> float:
        raise NotImplementedError("Node 8 (Sink) does not process packets or have a service time.")

    def select_next_node(self, packet: Packet) -> int:
        raise NotImplementedError("Node 8 (Sink) is the terminal node and has no downstream node.")
