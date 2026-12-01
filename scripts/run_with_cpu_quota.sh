#!/bin/bash
# Run a command under a cgroup-v1 CFS CPU quota, to approximate slower cores
# (docs/realtime_edge.md, "Slower cores (simulated)"). Needs root and a
# writable /sys/fs/cgroup/cpu.
#
#   scripts/run_with_cpu_quota.sh GROUP QUOTA_US CMD...
#
# QUOTA_US is CPU time per 10 ms period: 10000 = one core's worth in total,
# so `taskset -c 0-1` under 10000 is two cores at about half speed.
g=/sys/fs/cgroup/cpu/$1; mkdir -p $g
echo 10000 > $g/cpu.cfs_period_us; echo $2 > $g/cpu.cfs_quota_us
shift 2
echo $$ > $g/tasks
exec "$@"
