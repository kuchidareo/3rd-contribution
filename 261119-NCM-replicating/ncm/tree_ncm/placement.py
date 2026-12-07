"""One serial compute slot per physical device, asynchronous dependencies between nodes."""
import heapq
from .deploy import shard_key


def parents(task):
    if task == 1: return ()
    if task == 0: return (4,5,6,7)
    return (task//2,)


def simulate(profile, allocation, devices, coordinator, shard_bytes):
    # Measured request/response body sizes include ancestor replays via the coordinator.
    done, busy, trace = {},{},[]
    previous, blockers = {}, {}
    for name,spec in devices.items():
        required = sum(shard_bytes[k] for k in {shard_key(n) for n,d in allocation.items() if d==name})
        if spec['capacity'] <= 0 or spec['bandwidth_mbps']<=0 or spec['rtt_ms']<0:
            raise ValueError(f'Invalid device/link settings: {name}')
        if required > spec['memory_mib']*2**20:
            raise ValueError(f'{name}: shard files exceed memory budget before activations')
    queue = [(0.,1)]
    volume = messages = 0
    while queue:
        ready,task = heapq.heappop(queue)
        dev = allocation[task]
        spec = devices[dev]
        row = profile[task]
        remote = dev != coordinator
        communication = (spec['rtt_ms']/1000 + (row['request_bytes']+row['response_bytes'])*8/
                         (spec['bandwidth_mbps']*1e6) + row['serialization_s']) if remote else 0
        deps = parents(task)
        blocker = max(deps,key=done.get) if deps else None
        if dev in previous and busy[dev] > ready:
            blocker = previous[dev]
        previous[dev], blockers[task] = task, blocker
        start = max(ready,busy.get(dev,0))
        finish = start + row['compute_s']/spec['capacity'] + communication
        done[task] = busy[dev] = finish
        if remote:
            volume += row['request_bytes']+row['response_bytes']
            messages += 2
        trace.append(dict(task=task,device=dev,start_s=start,end_s=finish))
        if task in (1,2,3):
            for child in (2*task,2*task+1):
                heapq.heappush(queue,(finish,child))
        elif task and all(n in done for n in parents(0)):
            heapq.heappush(queue,(max(done[n] for n in parents(0)),0))
    path = []
    node = 0
    while node is not None:
        path.append(node)
        node = blockers[node]
    return dict(critical_path=path[::-1],type='simulated',latency_s=done[0],messages=messages,body_bytes=volume,timeline=trace)
