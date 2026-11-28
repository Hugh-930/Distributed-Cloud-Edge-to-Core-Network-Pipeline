import heapq
from typing import List
import numpy as np
from nodes import Packet, Event, Node1, Node2, Node3, Node4, Node5, Node6, Node7, Node8


nodes_dict = {
    1: Node1(),
    2: Node2(),
    3: Node3(),
    4: Node4(),
    5: Node5(),
    6: Node6(),
    7: Node7(),
    8: Node8(),
}

class SimulationEngine:
    def __init__(self, nodes_dict, sim_duration=None, max_packets=None, max_nodes=None):
        self.nodes = nodes_dict
        self.sim_duration = sim_duration if sim_duration is not None else float('inf')
        self.max_packets = max_packets if max_packets is not None else float('inf')
        self.max_nodes = max_nodes if max_nodes is not None else len(nodes_dict)
        self.event_list = []
        self.sim_time = 0.0
        self.packet_id_counter = 0
        self.event_sequence_counter = 0
        self.time_last_event = 0.0
        self.time_since_last_event = 0.0

    def schedule_event(self, timestamp: float, event_type: str, packet: Packet):
        """Adds an event to the event list."""
        self.event_sequence_counter += 1
        ev = Event(
            timestamp=timestamp,
            sequence_id=self.event_sequence_counter,
            event_type=event_type,
            packet=packet,
        )
        heapq.heappush(self.event_list, ev)

    def run(self):
        """Processes events in time order until sim_duration."""
        first_arr = self.nodes[1].sample_arrival_time(self.sim_time)
        self.packet_id_counter += 1
        init_pkt = Packet(self.packet_id_counter, 1, first_arr, first_arr)
        self.schedule_event(first_arr, "ARRIVAL", init_pkt)

        while self.event_list:
            ev = heapq.heappop(self.event_list)  # earliest event

            if ev.timestamp > self.sim_duration:
                break

            self.sim_time = ev.timestamp
            self.update_stats()

            if ev.event_type == "ARRIVAL":
                self.handle_arrival(ev.packet)
            elif ev.event_type == "DEPARTURE":
                self.handle_departure(ev.packet)

        self.print_report()


    def update_blocked_servers(self, upstream_nodes: List[int]):
        """Blocks upstream servers when this node is full. (Not implemented yet.)"""
        for node_id in upstream_nodes:
            if node_id in self.nodes:
                pass

    def handle_arrival(self, packet: Packet):
        """Starts service if a server is free, else queues the packet."""

        node_id = packet.current_node_id
        node = self.nodes[node_id]

        # Node 1 only: schedule the next external arrival
        if node_id == 1 and self.packet_id_counter < self.max_packets:
            self.packet_id_counter += 1
            next_arr = node.sample_arrival_time(self.sim_time)
            next_pkt = Packet(self.packet_id_counter, node_id, next_arr, next_arr)
            self.schedule_event(next_arr, "ARRIVAL", next_pkt)

        if node.has_free_server():
            node.busy_servers += 1
            serv_time = node.sample_service_time()
            packet.node_service_start_time = self.sim_time
            self.schedule_event(self.sim_time + serv_time, "DEPARTURE", packet)
        else:
            node.queue.append(packet)

        # Node full: block upstream
        if node.num_in_system >= node.capacity:
            self.update_blocked_servers(node.upstream_nodes)

    def handle_departure(self, packet: Packet):
        """Records stats, sends the packet on, and frees the server."""
        node_id = packet.current_node_id
        node = self.nodes[node_id]
        node.completed_packets += 1

        latency = self.sim_time - packet.node_arrival_time
        node.latencies.append(latency)
        time_in_queue = packet.node_service_start_time - packet.node_arrival_time
        node.queue_wait_times.append(time_in_queue)

        if node_id < self.max_nodes:
            # Send to the next node
            packet.node_arrival_time = self.sim_time
            packet.current_node_id = node.select_next_node(packet)
            packet.node_arrival_time = self.sim_time
            self.handle_arrival(packet)
        else:
            # Leaves the network
            pass

        if node.queue:
            next_pkt = node.queue.pop(0)
            next_pkt.node_service_start_time = self.sim_time
            serv_time = node.sample_service_time()
            self.schedule_event(self.sim_time + serv_time, "DEPARTURE", next_pkt)
        else:
            node.busy_servers -= 1

    def update_stats(self):
        """Adds the time since the last event to each node's areas."""

        self.time_since_last_event = self.sim_time - self.time_last_event
        self.time_last_event = self.sim_time

        if self.time_since_last_event <= 0:
            return

        for node in self.nodes.values():
            num_in_queue = len(node.queue)
            node.area_num_in_queue += num_in_queue * self.time_since_last_event

            num_in_system = node.num_in_system
            node.area_num_in_system += num_in_system * self.time_since_last_event

            node.area_busy_servers += node.busy_servers * self.time_since_last_event

    def print_report(self):
        """Prints per-node results."""
        print("\nSimulation Report:")
        for node_id, node in self.nodes.items():
            avg_queue_waiting_time = np.mean(node.queue_wait_times) if len(node.queue_wait_times)>0 else 0.0 # Wq
            avg_time_in_system = np.mean(node.latencies) if len(node.latencies)>0 else 0.0 # W
            avg_num_in_queue = node.area_num_in_queue / self.sim_time # Lq
            avg_num_in_system = node.area_num_in_system / self.sim_time # L
            throughput = node.completed_packets / self.sim_time # lambda
            avg_busy_servers = node.area_busy_servers / self.sim_time
            server_utilization = avg_busy_servers / node.num_servers if node.num_servers > 0 else 0.0

            print(f"\nNode {node_id} - {node.name}:")
            print(f"  Completed Packets: {node.completed_packets}")
            print(f"  Average Queue Waiting Time: {avg_queue_waiting_time:.4f}")
            print(f"  Average Time in System: {avg_time_in_system:.4f}")
            print(f"  Average Number in Queue: {avg_num_in_queue:.4f}")
            print(f"  Average Number in System: {avg_num_in_system:.4f}")
            print(f"  Throughput: {throughput:.4f}")
            print(f"  Average Active Servers: {avg_busy_servers:.4f}")
            print(f"  Server Utilization: {server_utilization:.4f}")

if __name__ == "__main__":
    sim_duration = 10000.0  # ms
    max_packets = None  # None = no limit
    max_nodes = len(nodes_dict)  # last node to forward to
    sim_engine = SimulationEngine(nodes_dict, sim_duration = sim_duration, max_packets = max_packets, max_nodes = max_nodes)
    sim_engine.run()