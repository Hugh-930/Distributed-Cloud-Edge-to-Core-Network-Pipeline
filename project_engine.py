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


    def handle_arrival(self, packet: Packet):
        node_id = packet.current_node_id
        node = self.nodes[node_id]

        if node_id == 1 and self.packet_id_counter < self.max_packets:
            self.packet_id_counter += 1
            next_arr = node.sample_arrival_time(self.sim_time)
            next_pkt = Packet(self.packet_id_counter, node_id, next_arr, next_arr)
            self.schedule_event(next_arr, "ARRIVAL", next_pkt)

        assert node.num_in_system < node.capacity, f"Node {node_id} over capacity"

        if node.has_free_server():
            node.busy_servers += 1
            serv_time = node.sample_service_time()
            packet.node_service_start_time = self.sim_time
            self.schedule_event(self.sim_time + serv_time, "DEPARTURE", packet)
        else:
            node.queue.append(packet)

    def handle_departure(self, packet: Packet):
        node_id = packet.current_node_id
        node = self.nodes[node_id]
        node.busy_servers -= 1

        if node_id >= self.max_nodes:
            self.finish_at_node(packet, node)
            self.start_next_in_queue(node)
            self.release_blocked(node)
            return

        next_id = node.select_next_node(packet)
        next_node = self.nodes[next_id]
        next_node.transfer_attempts += 1

        if next_node.is_full():  # server holds the packet
            node.blocked_servers += 1
            packet.next_node_id = next_id
            packet.block_start_time = self.sim_time
            next_node.blocked_attempts += 1
            next_node.blocked_packets.append(packet)
            return

        self.move_packet(packet, node, next_id)
        self.start_next_in_queue(node)
        self.release_blocked(node)

    def finish_at_node(self, packet: Packet, node):
        node.completed_packets += 1
        node.latencies.append(self.sim_time - packet.node_arrival_time)  # includes blocked time
        node.queue_wait_times.append(packet.node_service_start_time - packet.node_arrival_time)

    def move_packet(self, packet: Packet, from_node, next_id: int):
        self.finish_at_node(packet, from_node)
        packet.current_node_id = next_id
        packet.node_arrival_time = self.sim_time
        self.handle_arrival(packet)

    def start_next_in_queue(self, node):
        if node.queue:
            next_pkt = node.queue.pop(0)
            node.busy_servers += 1
            next_pkt.node_service_start_time = self.sim_time
            self.schedule_event(self.sim_time + node.sample_service_time(), "DEPARTURE", next_pkt)

    def release_blocked(self, downstream):
        while downstream.blocked_packets and not downstream.is_full():
            pkt = downstream.blocked_packets.pop(0)
            upstream = self.nodes[pkt.current_node_id]
            upstream.blocked_servers -= 1
            upstream.blocked_times.append(self.sim_time - pkt.block_start_time)
            self.move_packet(pkt, upstream, pkt.next_node_id)
            self.start_next_in_queue(upstream)
            self.release_blocked(upstream)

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
            node.area_blocked_servers += node.blocked_servers * self.time_since_last_event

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
            avg_blocked = node.area_blocked_servers / self.sim_time
            print(f"  Average Blocked Servers: {avg_blocked:.4f}")
            if node.capacity != float("inf") and node.transfer_attempts > 0:
                p_block = node.blocked_attempts / node.transfer_attempts
                print(f"  Blocking Probability: {p_block:.4f}")

if __name__ == "__main__":
    sim_duration = 10000.0  # ms
    max_packets = None  # None = no limit
    max_nodes = len(nodes_dict)  # last node to forward to
    sim_engine = SimulationEngine(nodes_dict, sim_duration = sim_duration, max_packets = max_packets, max_nodes = max_nodes)
    sim_engine.run()